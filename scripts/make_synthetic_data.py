"""生成合成 YOLO 分割数据集，用于训练流程的冒烟测试（smoke test）。

说明:
    - 这些图像是程序合成的彩色椭圆块，并非真实医疗图像，仅用于验证分割训练管线。
    - 标签为 YOLO 分割格式：class x1 y1 x2 y2 ...（归一化多边形顶点）。
    - 真实训练请替换为脱敏、人工标注（像素级 mask）的足部溃疡图像与标签。

用法:
    python scripts/make_synthetic_data.py --out data/ulcer --num-train 16 --num-val 4
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path


def make_image_and_label(
    index: int, out_image: Path, out_label: Path, num_points: int = 16
) -> None:
    """生成一张合成图像与对应的单目标 YOLO 分割标签。"""
    from PIL import Image, ImageDraw

    rng = random.Random(index)
    width, height = 640, 640

    # 背景：偏肤色的浅色底
    bg = (rng.randint(210, 235), rng.randint(180, 205), rng.randint(160, 190))
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)

    # 随机放置一个椭圆形"溃疡"区域
    rx = rng.randint(30, 70)
    ry = rng.randint(25, 60)
    cx = rng.randint(40 + rx, width - 40 - rx)
    cy = rng.randint(40 + ry, height - 40 - ry)
    dark = (rng.randint(90, 140), rng.randint(40, 80), rng.randint(40, 70))
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=dark)

    image.save(out_image)

    # YOLO 分割标签: class x1 y1 x2 y2 ...（归一化多边形顶点，按顺时针）
    points = []
    for k in range(num_points):
        theta = 2.0 * math.pi * k / num_points
        x = min(1.0, max(0.0, (cx + rx * math.cos(theta)) / width))
        y = min(1.0, max(0.0, (cy + ry * math.sin(theta)) / height))
        points.append(f"{x:.6f} {y:.6f}")
    out_label.write_text("0 " + " ".join(points) + "\n", encoding="utf-8")

    del image, draw


def main() -> None:
    parser = argparse.ArgumentParser(description="生成合成 YOLO 分割数据集（冒烟测试用）")
    parser.add_argument("--out", default="data/ulcer", help="数据集根目录")
    parser.add_argument("--num-train", type=int, default=16, help="训练集图像数")
    parser.add_argument("--num-val", type=int, default=4, help="验证集图像数")
    parser.add_argument("--num-points", type=int, default=16, help="多边形顶点数（默认 16）")
    args = parser.parse_args()

    root = Path(args.out)
    for split, count in (("train", args.num_train), ("val", args.num_val)):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            make_image_and_label(
                i, img_dir / f"img_{i:04d}.jpg", lbl_dir / f"img_{i:04d}.txt", args.num_points
            )
        print(f"生成 {split} 集 {count} 张图像（分割标签，{args.num_points} 顶点） -> {img_dir}")

    print(f"数据集已生成于 {root.resolve()}")


if __name__ == "__main__":
    main()
