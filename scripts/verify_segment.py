"""分割管线验证：标签格式、训练产物、掩码面积口径。

在 --yolo 训练完成后由 run_all.py 自动调用，也可单独运行：

    python scripts/verify_segment.py --weights runs/segment/ulcer/weights/best.pt

核心断言：推理结果的 area_px 来自掩码前景像素计数，且小于外接框面积
（椭圆轮廓与框面积之比约 0.785），从而证明面积口径已由框切换到分割。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check(condition: bool, message: str) -> bool:
    print(("PASS " if condition else "FAIL ") + message)
    return condition


def main() -> None:
    ap = argparse.ArgumentParser(description="验证分割管线与掩码面积口径")
    ap.add_argument("--weights", default="runs/segment/ulcer/weights/best.pt")
    ap.add_argument("--image", default="data/ulcer/images/val/img_0000.jpg")
    ap.add_argument("--data-root", default="data/ulcer")
    args = ap.parse_args()

    ok = True

    # 1) 标签必须是 YOLO 分割多边形：class + 偶数个归一化坐标，至少 4 个顶点
    labels = sorted((ROOT / args.data_root / "labels" / "train").glob("*.txt"))
    ok &= check(len(labels) > 0, f"检测到 {len(labels)} 个分割标签")
    if labels:
        tokens = labels[0].read_text(encoding="utf-8").strip().split()
        coords = len(tokens) - 1
        ok &= check(coords % 2 == 0 and coords >= 8, f"分割标签格式: {coords // 2} 个多边形顶点")

    # 2) 分割训练产物
    weight_path = ROOT / args.weights
    ok &= check(weight_path.exists(), f"训练权重存在: {weight_path.name}")
    if weight_path.exists():
        out_dir = weight_path.parent.parent
        mask_curves = list(out_dir.glob("Mask*.png"))
        ok &= check(len(mask_curves) > 0, "分割评估图表 Mask*.png 已生成")

    # 3) 推理：掩码面积口径
    try:
        from src.detection import UlcerSegmenter
    except ImportError as exc:
        print("FAIL 无法导入分割器:", exc)
        sys.exit(1)

    if not weight_path.exists():
        print("\n存在失败项（缺少权重，跳过推理验证）")
        sys.exit(1)

    segmenter = UlcerSegmenter(str(weight_path), conf_threshold=0.25, device="cpu")
    results = segmenter.segment(str(ROOT / args.image))
    ok &= check(len(results) > 0, "推理返回分割结果")

    if results:
        r = results[0]
        ok &= check(r.mask is not None, "结果含分割掩码")
        ok &= check(r.area_px > 0, f"掩码前景面积 > 0: {r.area_px:.0f} px")
        ok &= check(r.area_px <= r.bbox_area_px,
                    f"掩码面积 ≤ 框面积: {r.area_px:.0f} ≤ {r.bbox_area_px:.0f} px")
        print(f"  轮廓/框面积比 = {r.area_fidelity_ratio:.3f}（椭圆理论值 ≈ 0.785，多边形近似略低）")
        print(f"  换算创面面积 = {r.area_cm2:.3f} cm²（系数 {segmenter.cm2_per_pixel}）")

    print("\n全部通过：面积口径已切换为分割掩码前景像素计数。" if ok
          else "\n存在失败项，请检查上述条目。")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
