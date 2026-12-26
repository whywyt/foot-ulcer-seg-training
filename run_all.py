"""足安随访 · 分割训练代码一键运行入口（VS Code / 命令行通用）。

按依赖可用性自动分级执行，缺依赖不报错中断，而是跳过并给出安装提示：

    1) 生成合成分割数据集       —— 需要 numpy + Pillow（YOLO 分割多边形标签）
    2) 训练管线冒烟验证         —— 只需 torch
    3) 增强伪特征可视化         —— 只需 torch（PNG 内置解码）/ torchvision（JPEG）
    4) 真实 YOLOv8-Seg 分割训练 —— 需要 ultralytics（默认跳过，用 --yolo 开启）
    5) 分割推理与掩码面积验证   —— --yolo 且训练成功后自动执行

用法:
    python run_all.py                # 跑 1~3（基础档，秒级～分钟级）
    python run_all.py --yolo         # 再加第 4~5 步，真实分割训练与推理验证
    python run_all.py --yolo --epochs 5 --device cpu

说明:
    合成数据是程序生成的椭圆色块，训练出的模型没有实际检测能力，仅用于验证
    分割管线。真实训练请把脱敏、像素级标注的图像放入 data/ulcer/（见 README）。
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"


def available(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def run(script: str, *args: str) -> bool:
    cmd = [sys.executable, str(SCRIPTS / script), *args]
    print(f"\n$ {' '.join(cmd)}")
    rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
    if rc != 0:
        print(f"[跳过/失败] {script} 返回码 {rc}")
    return rc == 0


def main() -> None:
    # 行缓冲：让本脚本的提示与子进程输出按实际顺序显示
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:  # 极老版本 Python 无 reconfigure
        pass

    ap = argparse.ArgumentParser(description="分割训练代码一键运行")
    ap.add_argument("--yolo", action="store_true", help="执行真实 YOLOv8-Seg 分割训练（需 ultralytics）")
    ap.add_argument("--epochs", type=int, default=5, help="分割训练轮数（--yolo 时有效）")
    ap.add_argument("--device", default="cpu", help="训练设备 cpu / 0（--yolo 时有效）")
    ap.add_argument("--weights", default="yolov8n-seg.pt", help="分割预训练权重（--yolo 时有效）")
    ap.add_argument("--aug-preset", default="medical", help="增强预设（合成数据建议 none）")
    ap.add_argument("--optimizer", default="auto", help="优化器（合成数据建议 AdamW）")
    ap.add_argument("--lr0", type=float, default=None, help="初始学习率（合成数据建议 0.0003）")
    ap.add_argument("--num-train", type=int, default=16, help="合成训练图数量")
    ap.add_argument("--num-val", type=int, default=4, help="合成验证图数量")
    cli = ap.parse_args()

    print("=" * 60)
    print("足安随访 · 分割训练代码一键运行")
    print("=" * 60)
    print(f"Python: {sys.version.split()[0]}")
    for m in ("torch", "torchvision", "numpy", "PIL", "ultralytics"):
        print(f"  {m:12s} {'OK' if available(m) else '未安装'}")

    # 1) 合成分割数据
    if available("numpy") and available("PIL"):
        run("make_synthetic_data.py", "--num-train", str(cli.num_train),
            "--num-val", str(cli.num_val))
    else:
        print("\n[跳过] 合成分割数据：需要 numpy + Pillow（pip install numpy Pillow）")

    # 2) 冒烟训练（最关键，只依赖 torch）
    if available("torch"):
        ok = run("smoke_train_torch.py")
        print("[OK] 训练链路已验证：生成数据→前向→损失→反向→权重存取" if ok else "[WARN] 冒烟训练未通过")
    else:
        print("\n[跳过] 冒烟训练：需要 torch（pip install torch）")

    # 3) 增强伪特征可视化
    if available("torch"):
        run("visualize_augment.py", "--image", "data/real_sample/dfu_real.jpg",
            "--out", "runs/aug_preview")
    else:
        print("\n[跳过] 增强可视化：需要 torch")

    # 4) 真实分割训练 + 5) 掩码面积验证（可选）
    if cli.yolo:
        if available("ultralytics"):
            train_args = ["--weights", cli.weights, "--epochs", str(cli.epochs),
                          "--device", cli.device, "--aug-preset", cli.aug_preset,
                          "--optimizer", cli.optimizer]
            if cli.lr0 is not None:
                train_args += ["--lr0", str(cli.lr0)]
            trained = run("train.py", *train_args)
            if trained:
                run("verify_segment.py", "--weights", "runs/segment/ulcer/weights/best.pt")
        else:
            print("\n[跳过] YOLOv8-Seg 分割训练：需要 ultralytics")
            print("  pip install -r requirements.txt")
    else:
        print("\n[提示] 未执行真实分割训练；需要时加 --yolo。")

    print("\n" + "=" * 60)
    print("全部完成。产物在 runs/segment/；训练方法详见 README.md 与 docs/训练指南.md。")


if __name__ == "__main__":
    main()
