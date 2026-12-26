"""真实数据集接入验收脚本（对接方交付数据后，我方一键验收）。

只依赖标准库；装了 Pillow 时额外做图像可读性与尺寸检查。

用法:
    python scripts/check_dataset.py --data data/ulcer/data.yaml
    python scripts/check_dataset.py --data D:/path/to/data/ulcer/data.yaml

退出码: 0 = 全部通过；1 = 存在退回项；2 = 参数 / 配置错误。

检查项:
    1. data.yaml 完整性与 path 键（不应写）
    2. train / val 目录存在
    3. 图像与标签一一对应、同名
    4. 图像可读性 / 尺寸（需 Pillow）
    5. 标签类别 id 必须为 0
    6. 多边形顶点数 >= 3 且坐标个数为偶数
    7. 坐标归一化到 [0,1]
    8. 检测版 4 值框标签识别
    9. train / val 同名文件重叠
   10. labels/*.cache 缓存残留提示
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _setup_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def parse_yaml_simple(path: Path) -> dict:
    """极简 YAML 解析：只取顶层标量键，避免引入 PyYAML 依赖。"""
    result: dict = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line or line.startswith(" ") or line.startswith("\t") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key and value:
            result[key] = value.strip("'\"")
    return result


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.stats: dict[str, dict] = {}

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def print(self) -> int:
        print("\n" + "=" * 62)
        print("数据集验收报告")
        print("=" * 62)
        for split, s in self.stats.items():
            print(
                f"  {split:<6} 图像 {s['images']:>5} 张 | 标签 {s['labels']:>5} 个 | "
                f"多边形 {s['polygons']:>5} 个 | 标签总行数 {s['lines']:>5}"
            )
            if s["vertex_counts"]:
                lo, hi = min(s["vertex_counts"]), max(s["vertex_counts"])
                print(f"         顶点数范围 {lo}~{hi}，图像尺寸 {s['sizes'] or '未检查'}")
        print("-" * 62)
        if self.warnings:
            print(f"提示 {len(self.warnings)} 条：")
            for w in self.warnings:
                print(f"  [提示] {w}")
        if self.errors:
            print(f"不通过 {len(self.errors)} 项（需退回）：")
            for e in self.errors[:60]:
                print(f"  [退回] {e}")
            if len(self.errors) > 60:
                print(f"  ... 另有 {len(self.errors) - 60} 项未列出")
            print("=" * 62)
            print("结论：验收不通过，请数据方按上述项修正后重新交付。")
            return 1
        print("=" * 62)
        print("结论：验收通过，可进入训练（记得先删除 labels/*.cache）。")
        return 0


def check_label_file(path: Path, report: Report, s: dict) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        report.error(f"{path}: 无法读取（{exc}）")
        return

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        s["lines"] += 1
        parts = line.split()
        try:
            values = [float(v) for v in parts]
        except ValueError:
            report.error(f"{path}:{lineno} 含非数值字段 -> {line[:80]}")
            continue

        cls = values[0]
        coords = values[1:]
        if int(cls) != 0 or cls != 0.0:
            report.error(f"{path}:{lineno} 类别 id 应为 0，实际为 {parts[0]}")

        if len(coords) == 4:
            report.error(
                f"{path}:{lineno} 疑似检测版框标签（class xc yc w h，4 值）；本项目需多边形顶点"
            )
            continue
        if len(coords) < 6:
            report.error(f"{path}:{lineno} 顶点数不足 3（坐标 {len(coords)} 个）")
            continue
        if len(coords) % 2 != 0:
            report.error(f"{path}:{lineno} 坐标个数为奇数（{len(coords)}），x/y 不成对")
            continue

        s["polygons"] += 1
        s["vertex_counts"].append(len(coords) // 2)
        out = [v for v in coords if v < 0.0 or v > 1.0]
        if out:
            report.error(
                f"{path}:{lineno} 坐标未归一化，{len(out)} 个值超出 [0,1]（如 {out[0]}）"
            )


def check_split(root: Path, split: str, image_dir: str, label_dir: str, report: Report) -> None:
    img_dir = root / image_dir
    lbl_dir = root / label_dir
    if not img_dir.is_dir():
        report.error(f"缺图像目录：{img_dir}")
        return
    if not lbl_dir.is_dir():
        report.error(f"缺标签目录：{lbl_dir}")
        return

    images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    labels = {p.stem: p for p in lbl_dir.iterdir() if p.suffix.lower() == ".txt"}

    for stem in sorted(set(images) - set(labels)):
        report.error(f"{split}: 图像有图无标签 -> {images[stem].name}")
    for stem in sorted(set(labels) - set(images)):
        report.error(f"{split}: 标签无对应图像 -> {labels[stem].name}")

    s = {
        "images": len(images),
        "labels": len(labels),
        "polygons": 0,
        "lines": 0,
        "vertex_counts": [],
        "sizes": set(),
    }
    report.stats[split] = s

    try:
        from PIL import Image  # noqa: WPS433
    except ImportError:
        report.warn("未安装 Pillow，跳过图像可读性 / 尺寸检查")
        pil = None
    else:
        pil = Image

    for stem in sorted(set(images) & set(labels)):
        if pil is not None:
            try:
                with pil.open(images[stem]) as im:
                    im.verify()
                with pil.open(images[stem]) as im:
                    s["sizes"].add(im.size)
            except Exception as exc:  # noqa: BLE001
                report.error(f"{split}: 图像损坏或无法读取 -> {images[stem].name}（{exc}）")
        check_label_file(labels[stem], report, s)

    s["sizes"] = sorted(s["sizes"])
    if len(s["sizes"]) > 1:
        report.warn(f"{split}: 图像尺寸不统一（{len(s['sizes'])} 种），训练脚本会按 imgsz 自动缩放")


def main() -> int:
    _setup_stdout()
    ap = argparse.ArgumentParser(description="真实数据集接入验收")
    ap.add_argument("--data", default="data/ulcer/data.yaml", help="数据集 YAML 路径")
    args = ap.parse_args()

    yaml_path = Path(args.data).resolve()
    if not yaml_path.is_file():
        print(f"[错误] 找不到数据集配置：{yaml_path}")
        return 2
    root = yaml_path.parent
    cfg = parse_yaml_simple(yaml_path)
    print(f"数据集根目录：{root}")
    print(f"配置：train={cfg.get('train')}, val={cfg.get('val')}, nc={cfg.get('nc')}")

    report = Report()
    if "path" in cfg:
        report.error(
            f"data.yaml 含 path 键（path: {cfg['path']}）；请删除，"
            "不同 ultralytics 版本对 `path: .` 解析不一致"
        )
    if cfg.get("nc") not in (None, "1"):
        report.warn(f"nc={cfg.get('nc')}，本项目为单类 ulcer，应为 1")

    train_img = cfg.get("train", "images/train")
    val_img = cfg.get("val", "images/val")
    # Ultralytics 约定：labels 路径由 images 路径把首段 images 替换为 labels 得到
    def to_label(p: str) -> str:
        parts = Path(p).parts
        return str(Path(*(["labels"] + list(parts[1:]))) ) if parts and parts[0] == "images" else str(Path(p).parent / "labels")

    check_split(root, "train", train_img, to_label(train_img), report)
    check_split(root, "val", val_img, to_label(val_img), report)

    for cache in sorted((root / "labels").glob("*.cache")):
        report.warn(f"发现缓存文件 {cache.name}，接入新数据前请删除，避免沿用旧数据缓存")

    # train / val 同名重叠检查
    t = root / train_img
    v = root / val_img
    if t.is_dir() and v.is_dir():
        tn = {p.name for p in t.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        vn = {p.name for p in v.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        overlap = tn & vn
        if overlap:
            report.warn(
                f"train / val 存在 {len(overlap)} 个同名图像（如 {sorted(overlap)[0]}）；"
                "请确认不是同一患者/同一图像跨集（数据泄露风险）"
            )

    return report.print()


if __name__ == "__main__":
    sys.exit(main())
