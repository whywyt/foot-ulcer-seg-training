"""足安随访 · YOLO 溃疡分割模型训练脚本。

基于 Ultralytics YOLOv8-Seg，从 data.yaml 读取数据集配置进行训练，并在结束后
对验证集做一次评估。面积由掩码前景像素计数得到，外接框仅用于定位。
支持数据增强预设与细粒度覆盖、迁移学习、断点续训。

用法:
    # 使用默认配置训练（默认 medical 增强，面积与颜色保真）
    python scripts/train.py

    # 指定分割权重、轮数与设备
    python scripts/train.py --weights D:/YOLOv8-ultralytics/yolov8n-seg.pt \
        --epochs 30 --imgsz 640 --device cpu

    # 使用增强预设 + 细粒度覆盖
    python scripts/train.py --aug-preset medical --degrees 15 --scale 0.05

    # 关闭数据增强（小数据集过拟合严重时慎用）
    python scripts/train.py --aug-preset none

    # 断点续训
    python scripts/train.py --weights runs/segment/ulcer/weights/last.pt --resume

    # 仅验证已有模型，不训练
    python scripts/train.py --weights runs/segment/ulcer/weights/best.pt --val-only

数据增强说明:
    分割模型的掩码直接决定面积，因此增强必须面积保真、颜色保真。默认采用
    medical 预设：关闭 mosaic/mixup/copy_paste，缩放与色彩扰动压到很低，
    仅保留不改变面积与颜色的旋转/平移/左右翻转。

    已在真实糖尿病足溃疡照片上验证过伪特征（详见 docs/训练指南.md）：
      - mosaic 会产生解剖学上不可能的四宫格拼接结构；
      - scale=0.3 会让溃疡面积波动 −51%～+69%，远超临床每周 5%~25% 的真实变化；
      - hsv_s=0.4 会让创面饱和度变化约 +16.9%，影响 Wagner 分级的颜色依据。
    因此 medical/light 预设已关闭 mosaic 并压低 scale 与 hsv。

    若只做粗定位、不依赖面积趋势，可按需使用 medium/strong。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 数据增强预设（数值含义见 Ultralytics 文档）
#
# ⚠️ 重要：分割掩码直接决定面积，本系统的下游指标是「溃疡面积」与「愈合趋势」，
#    因此增强必须满足两条约束：
#   1) 面积保真：scale / mosaic / perspective 会直接改变溃疡像素面积，
#      造成的波动（可达 −51%～+69%）远超临床真实变化（每周 5%~25%），
#      会让趋势判定被增强噪声淹没；
#   2) 颜色保真：hsv_s / hsv_h 会改变创面红色饱和度与色相，
#      而颜色正是 Wagner 分级（坏死/感染/肉芽）的重要依据。
#   因此医疗预设一律关闭 mosaic/mixup/copy_paste，并把 scale 与 hsv 压到很低。
#   详见 docs/训练指南.md「伪特征验证」一节。
AUGMENT_PRESETS: dict[str, dict[str, float]] = {
    # 不做任何增强
    "none": {
        "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0,
        "degrees": 0.0, "translate": 0.0, "scale": 0.0,
        "shear": 0.0, "perspective": 0.0,
        "flipud": 0.0, "fliplr": 0.0,
        "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
    },
    # 医疗安全预设（默认）：面积与颜色保真，仅保留几何无关的轻微扰动
    #   - mosaic/mixup/copy_paste 全关：会产生解剖学上不可能的拼接结构
    #   - scale=0.05：面积波动约 ±10%，与临床真实变化同量级，不掩盖趋势
    #   - hsv_s/hsv_v=0.15：饱和度变化约 ±7%，保留创面红色特征
    #   - degrees/translate/fliplr：仅改变位置与朝向，不改变面积与颜色
    "medical": {
        "hsv_h": 0.004, "hsv_s": 0.15, "hsv_v": 0.15,
        "degrees": 10.0, "translate": 0.1, "scale": 0.05,
        "shear": 0.0, "perspective": 0.0,
        "flipud": 0.0, "fliplr": 0.5,
        "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
    },
    # 保守增强：适合中小数据集（已关闭 mosaic，缩放与色彩仍受限）
    "light": {
        "hsv_h": 0.006, "hsv_s": 0.25, "hsv_v": 0.2,
        "degrees": 10.0, "translate": 0.1, "scale": 0.1,
        "shear": 0.0, "perspective": 0.0,
        "flipud": 0.0, "fliplr": 0.5,
        "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
    },
    # 中等增强：仅用于「只做粗定位、不依赖面积趋势」的场景
    #   ⚠️ scale=0.3 会让面积波动 −51%～+69%，不可用于面积/趋势评估
    "medium": {
        "hsv_h": 0.012, "hsv_s": 0.6, "hsv_v": 0.4,
        "degrees": 12.0, "translate": 0.1, "scale": 0.3,
        "shear": 1.0, "perspective": 0.0,
        "flipud": 0.0, "fliplr": 0.5,
        "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
    },
    # 强增强：仅用于严重过拟合的大数据集
    #   ⚠️ 含 mosaic 与 perspective，会产生解剖学不可能的结构，
    #      且面积波动超 ±100%，不建议用于本系统的面积与趋势指标
    "strong": {
        "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4,
        "degrees": 15.0, "translate": 0.12, "scale": 0.5,
        "shear": 2.0, "perspective": 0.0005,
        "flipud": 0.1, "fliplr": 0.5,
        "mosaic": 1.0, "mixup": 0.15, "copy_paste": 0.1,
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练轻量化 YOLOv8-Seg 溃疡分割模型")

    # 数据与模型
    parser.add_argument("--data", default="data/ulcer/data.yaml", help="数据集 YAML 路径（分割标签）")
    parser.add_argument("--weights", default="yolov8n-seg.pt", help="分割预训练权重；模型名会自动下载")

    # 训练核心
    parser.add_argument("--epochs", type=int, default=30, help="训练轮数")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸")
    parser.add_argument("--batch", type=int, default=8, help="批大小")
    parser.add_argument("--device", default="cpu", help="训练设备: cpu / 0 / 0,1")
    parser.add_argument("--workers", type=int, default=4, help="数据加载线程数")
    parser.add_argument("--patience", type=int, default=10, help="早停耐心值")
    parser.add_argument("--name", default="ulcer", help="本次训练 runs/segment/<name>")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--deterministic", action="store_true", help="启用确定性训练（可复现）")
    parser.add_argument("--resume", action="store_true", help="从 --weights 指定的 last.pt 断点续训")

    # 优化器与学习率
    parser.add_argument("--optimizer", default="auto", help="优化器: auto/SGD/Adam/AdamW")
    parser.add_argument("--lr0", type=float, default=None, help="初始学习率（默认交给 ultralytics）")
    parser.add_argument("--lrf", type=float, default=None, help="最终学习率倍率")
    parser.add_argument("--weight-decay", type=float, default=None, help="权重衰减")
    parser.add_argument("--warmup-epochs", type=float, default=None, help="预热轮数")
    parser.add_argument("--cos-lr", action="store_true", help="使用余弦学习率调度")
    parser.add_argument("--amp", action="store_true", help="启用自动混合精度（建议配合 GPU）")

    # 数据加载策略
    parser.add_argument("--cache", default=None, help="缓存数据: ram / disk（默认不缓存）")
    parser.add_argument("--rect", action="store_true", help="矩形训练（按原始宽高比）")
    parser.add_argument("--single-cls", action="store_true", help="把多类标签视为单类训练")
    parser.add_argument("--freeze", type=int, default=None, help="冻结前 N 层（迁移学习小数据集）")

    # 数据增强：预设 + 细粒度覆盖（默认 None 表示沿用预设值）
    parser.add_argument(
        "--aug-preset",
        choices=sorted(AUGMENT_PRESETS),
        default="medical",
        help="数据增强预设（默认 medical：面积与颜色保真，关闭 mosaic）",
    )
    parser.add_argument("--hsv-h", type=float, default=None, help="色相扰动")
    parser.add_argument("--hsv-s", type=float, default=None, help="饱和度扰动")
    parser.add_argument("--hsv-v", type=float, default=None, help="明度扰动")
    parser.add_argument("--degrees", type=float, default=None, help="旋转角度范围")
    parser.add_argument("--translate", type=float, default=None, help="平移比例")
    parser.add_argument("--scale", type=float, default=None, help="缩放比例")
    parser.add_argument("--shear", type=float, default=None, help="剪切角度")
    parser.add_argument("--perspective", type=float, default=None, help="透视变换")
    parser.add_argument("--flipud", type=float, default=None, help="上下翻转概率（医疗图像建议 0）")
    parser.add_argument("--fliplr", type=float, default=None, help="左右翻转概率")
    parser.add_argument("--mosaic", type=float, default=None, help="Mosaic 增强概率")
    parser.add_argument("--mixup", type=float, default=None, help="MixUp 增强概率")
    parser.add_argument("--copy-paste", type=float, default=None, help="Copy-Paste 增强概率")
    parser.add_argument("--close-mosaic", type=int, default=10, help="最后 N 轮关闭 Mosaic（稳定收敛）")

    # 流程控制
    parser.add_argument("--val-only", action="store_true", help="只做验证，不训练")
    parser.add_argument("--no-plots", action="store_true", help="禁用训练图表输出")
    return parser.parse_args(argv)


def build_augment_args(args: argparse.Namespace) -> dict[str, float]:
    """根据预设与命令行覆盖，构建传给 model.train() 的增强参数。

    规则：先取预设值，再用显式指定的命令行参数覆盖；始终返回完整键集。
    """
    aug = dict(AUGMENT_PRESETS[args.aug_preset])
    overrides = {
        "hsv_h": args.hsv_h,
        "hsv_s": args.hsv_s,
        "hsv_v": args.hsv_v,
        "degrees": args.degrees,
        "translate": args.translate,
        "scale": args.scale,
        "shear": args.shear,
        "perspective": args.perspective,
        "flipud": args.flipud,
        "fliplr": args.fliplr,
        "mosaic": args.mosaic,
        "mixup": args.mixup,
        "copy_paste": args.copy_paste,
    }
    for key, value in overrides.items():
        if value is not None:
            aug[key] = value
    return aug


def resolve(path_str: str) -> Path:
    """相对路径按项目根目录解析。"""
    path = Path(path_str)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("错误：未安装 ultralytics，请先执行 pip install -r requirements.txt")
        sys.exit(1)

    data_path = resolve(args.data)
    if not data_path.exists():
        print(f"错误：数据集配置不存在: {data_path}")
        print("请先运行 python scripts/make_synthetic_data.py 或准备真实数据集。")
        sys.exit(1)

    weights_path = resolve(args.weights)
    # ultralytics 支持传入模型名自动下载；仅当是本地路径样式时才检查存在性
    if ("/" in args.weights or "\\" in args.weights) and not weights_path.exists():
        print(f"错误：权重文件不存在: {weights_path}")
        sys.exit(1)

    model = YOLO(str(weights_path))
    print(f"加载模型: {args.weights}")

    if not args.val_only:
        augment = build_augment_args(args)
        print(f"增强预设: {args.aug_preset}")
        print(f"增强参数: {augment}")
        print(f"开始训练: data={data_path}, epochs={args.epochs}, imgsz={args.imgsz}, device={args.device}")

        # 仅传入显式设置的训练参数，未设置的交给 ultralytics 默认值
        train_kwargs: dict[str, object] = {
            "data": str(data_path),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            "workers": args.workers,
            "patience": args.patience,
            "name": args.name,
            "project": str(ROOT / "runs" / "segment"),
            "plots": not args.no_plots,
            "seed": args.seed,
            "optimizer": args.optimizer,
            "cos_lr": args.cos_lr,
            "close_mosaic": args.close_mosaic,
            "resume": args.resume,
            "rect": args.rect,
            "single_cls": args.single_cls,
            "amp": args.amp,
            "deterministic": args.deterministic,
        }
        optional = {
            "lr0": args.lr0,
            "lrf": args.lrf,
            "weight_decay": args.weight_decay,
            "warmup_epochs": args.warmup_epochs,
            "cache": args.cache,
            "freeze": args.freeze,
        }
        for key, value in optional.items():
            if value is not None:
                train_kwargs[key] = value

        train_kwargs.update(augment)
        model.train(**train_kwargs)

    print("开始验证评估 ...")
    metrics = model.val(data=str(data_path), device=args.device, plots=False)
    # 分割模型优先报告 mask mAP50，回退到 box mAP50（兼容检测权重）
    # Ultralytics 8.x 的分割指标对象属性名为 seg（不是 segment）
    mask = getattr(metrics, "seg", None) or getattr(metrics, "segment", None)
    box = getattr(metrics, "box", None)
    if mask is not None:
        print(f"验证完成。mask mAP50 = {getattr(mask, 'map50', 'N/A')}, "
              f"mAP50-95 = {getattr(mask, 'map', 'N/A')}")
    else:
        print("验证完成。box mAP50 =", getattr(box, "map50", "N/A") if box else "N/A")


if __name__ == "__main__":
    main()
