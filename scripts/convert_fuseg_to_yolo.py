"""把 FUSeg 2021 (uwm-bigdata/wound-segmentation) 的二值 PNG 掩膜转成 YOLO 分割多边形标签。

来源: https://github.com/uwm-bigdata/wound-segmentation
      data/Foot Ulcer Segmentation Challenge/{train,validation}/{images,labels}
      images/*.png 为临床足溃疡照片，labels/*.png 为二值掩膜（0 背景 / 1 创面）

输出: 符合本项目 data/ulcer/ 规范的 YOLO 分割数据集
      images/{train,val}, labels/{train,val}, data.yaml
      标签格式: 0 x1 y1 x2 y2 ...（归一化多边形顶点，一图多创面写多行）

用法:
    python scripts/convert_fuseg_to_yolo.py \
        --src D:/AppGallery/2026-12-15-21-09-35/datasets/wound-segmentation/"data/Foot Ulcer Segmentation Challenge" \
        --out data/ulcer_real
    python scripts/check_dataset.py --data data/ulcer_real/data.yaml
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as exc:
    print(f"[错误] 需要 opencv-python 与 numpy：{exc}")
    sys.exit(2)


def mask_to_polygons(
    mask_path: Path, min_area_ratio: float, epsilon_ratio: float
) -> tuple[list[list[tuple[float, float]]], int, int]:
    """返回 [(归一化多边形顶点列表), ...]、图像宽、图像高。"""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"无法读取掩膜 {mask_path}")
    h, w = mask.shape[:2]
    # 二值化：兼容 0/1、0/255 以及带调色板的 PNG
    binary = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = h * w * min_area_ratio
    polys: list[list[tuple[float, float]]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon_ratio * peri, True)
        if len(approx) < 3:
            continue
        # 顶点不足 16 时改用不简化的轮廓，保证创面边界贴合
        if len(approx) < 16:
            approx = cv2.approxPolyDP(cnt, 0.0005 * peri, True)
        pts = [(float(p[0][0]) / w, float(p[0][1]) / h) for p in approx]
        pts = [(min(1.0, max(0.0, x)), min(1.0, max(0.0, y))) for x, y in pts]
        polys.append(pts)
    return polys, w, h


def convert_split(src: Path, dst_img: Path, dst_lbl: Path, args: argparse.Namespace) -> dict:
    img_dir, lbl_dir = src / "images", src / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise RuntimeError(f"缺少 images/ 或 labels/ 目录：{src}")
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    stat = {"images": 0, "polygons": 0, "no_label": 0, "empty": 0, "vertex_min": 999, "vertex_max": 0}
    for img in images:
        mask = lbl_dir / img.name
        if not mask.is_file():
            stat["no_label"] += 1
            continue
        polys, w, h = mask_to_polygons(mask, args.min_area_ratio, args.epsilon_ratio)
        shutil.copy2(img, dst_img / img.name)
        lines = []
        for pts in polys:
            stat["vertex_min"] = min(stat["vertex_min"], len(pts))
            stat["vertex_max"] = max(stat["vertex_max"], len(pts))
            lines.append("0 " + " ".join(f"{x:.6f} {y:.6f}" for x, y in pts))
        (dst_lbl / f"{img.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        stat["images"] += 1
        stat["polygons"] += len(polys)
        if not polys:
            stat["empty"] += 1
    return stat


def main() -> int:
    ap = argparse.ArgumentParser(description="FUSeg 二值掩膜 → YOLO 分割多边形标签")
    ap.add_argument("--src", required=True, help="Foot Ulcer Segmentation Challenge 目录")
    ap.add_argument("--out", default="data/ulcer_real", help="输出 YOLO 数据集根目录")
    ap.add_argument("--min-area-ratio", type=float, default=0.0002,
                    help="剔除此比例以下的细小连通域（默认 0.0002，约最小溃疡 0.04%% 的一半）")
    ap.add_argument("--epsilon-ratio", type=float, default=0.002,
                    help="轮廓简化系数，越小顶点越多（默认 0.002）")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    if not src.is_dir():
        print(f"[错误] 源目录不存在：{src}")
        return 2

    print(f"源：{src}")
    print(f"输出：{out.resolve()}")
    for split, folder in (("train", "train"), ("val", "validation")):
        s = src / folder
        if not s.is_dir():
            print(f"[跳过] 缺 {s}")
            continue
        stat = convert_split(s, out / "images" / split, out / "labels" / split, args)
        print(
            f"  {split:<5} 图像 {stat['images']:>4} | 多边形 {stat['polygons']:>4} | "
            f"顶点数 {stat['vertex_min'] if stat['vertex_min']<999 else 0}~{stat['vertex_max']} | "
            f"无掩膜 {stat['no_label']} | 空标签 {stat['empty']}"
        )

    (out / "data.yaml").write_text(
        "# FUSeg 2021（Foot Ulcer Segmentation Challenge）转换所得 YOLO 分割数据集\n"
        "# 来源: https://github.com/uwm-bigdata/wound-segmentation\n"
        "# 原标注为二值 PNG 掩膜，由 scripts/convert_fuseg_to_yolo.py 提取轮廓转为多边形\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "nc: 1\n"
        "names:\n"
        "  0: ulcer\n",
        encoding="utf-8",
    )
    print("\n已写出 data.yaml。下一步验收：")
    print(f"  python scripts/check_dataset.py --data {out}/data.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
