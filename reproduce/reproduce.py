"""足安随访 · FUSeg 2021 10 轮分割训练一键复现工具。

自包含：仅依赖 Python 标准库（训练本身依赖见 requirements.lock.txt）。
所有路径基于本文件所在工程根目录解析，可在任意工作目录下调用。

用法（在工程根目录执行）：
    python reproduce/reproduce.py check                  # 环境 / 权重 / 数据体检
    python reproduce/reproduce.py data                  # 下载 + 转换 + 验收数据集
    python reproduce/reproduce.py train                 # 固定参数跑 10 轮全量训练
    python reproduce/reproduce.py compare              # 与基线逐轮比对并生成报告
    python reproduce/reproduce.py all                  # 一条龙（推荐）

常用选项：
    --name reproduce_run      训练输出目录名（compare 需用同名）
    --limit 50                data 阶段只下前 N 张（快速管线验证，非基线复现）
    --workers 6               下载并发数
    --skip-download           all 阶段跳过数据下载（数据已就位时）
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = HERE / "baseline"
MANIFEST = json.loads((BASE / "manifest.json").read_text(encoding="utf-8"))
EXPECTED = MANIFEST["expected"]
ENV = MANIFEST["environment"]
COLS = EXPECTED["metrics_columns"]
TOL = float(EXPECTED["tolerance"])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pkg(name: str) -> str:
    try:
        return md.version(name)
    except Exception:
        return "<未安装>"


def call(cmd: list[str], *, check: bool = True) -> int:
    print("\n$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    return subprocess.run(cmd, cwd=str(ROOT), check=check).returncode


def py(*args: str) -> list[str]:
    return [sys.executable, *args]


def find_weights() -> Path | None:
    for rel in MANIFEST["inputs"]["pretrained_weights"]["candidates"]:
        p = ROOT / rel
        if p.is_file():
            return p
    return None


def dataset_stats() -> dict:
    d = ROOT / MANIFEST["inputs"]["dataset"]["yaml"]
    root = d.parent
    out = {"yaml": d.is_file(), "path": d}
    for split in ("train", "val"):
        imgs = root / "images" / split
        labs = root / "labels" / split
        out[f"images_{split}"] = len(list(imgs.glob("*"))) if imgs.is_dir() else 0
        out[f"labels_{split}"] = len(list(labs.glob("*.txt"))) if labs.is_dir() else 0
    return out


def dataset_ready(st: dict) -> bool:
    need = MANIFEST["inputs"]["dataset"]
    return (
        st["yaml"]
        and st["images_train"] == need["train_images"]
        and st["images_val"] == need["val_images"]
        and st["labels_train"] >= need["train_images"]
        and st["labels_val"] >= need["val_images"]
    )


def print_env() -> None:
    print("=" * 68)
    print("环境")
    print("=" * 68)
    print(f"  Python      {sys.version.split()[0]}   (基线 {ENV['python']})")
    print(f"  Platform    {platform.platform()}")
    names = [k for k in ENV if k not in ("python", "device", "note")]
    for name in names:
        v = pkg(name)
        flag = "OK" if v == ENV[name] else "差异"
        print(f"  {name:<12} {v:<22} (基线 {ENV[name]})  [{flag}]")
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"  CUDA 可用   {cuda}")
        if cuda:
            print("  [警告] 检测到 GPU。基线是在 CPU 上跑的；GPU 的 cuDNN 非确定性"
                  " 可能导致逐轮数值不完全一致。")
    except Exception as exc:
        print(f"  [警告] 无法导入 torch: {exc}")


def cmd_check() -> bool:
    print_env()
    print("\n" + "=" * 68)
    print("输入校验")
    print("=" * 68)

    ok = True
    w = find_weights()
    spec = MANIFEST["inputs"]["pretrained_weights"]
    if w is None:
        print(f"  [缺失] 预训练权重，查找过: {spec['candidates']}")
        ok = False
    else:
        h, size = sha256(w), w.stat().st_size
        good = h == spec["sha256"] and size == spec["size"]
        print(f"  权重 {w.relative_to(ROOT)}  {size} B")
        print(f"    sha256 {h}")
        print(f"    基线   {spec['sha256']}  [{'OK' if good else '不匹配'}]")
        if not good:
            print("    [警告] 权重与基线不同，训练结果可能偏离；请从仓库取回原权重。")
            ok = False

    b = BASE / "results_ulcer_full_10ep.csv"
    bs = MANIFEST["inputs"]["baseline_csv"]
    bh = sha256(b) if b.is_file() else "<缺失>"
    bgood = b.is_file() and bh == bs["sha256"]
    print(f"  基线 CSV {b.relative_to(ROOT)}  sha256 {bh}  [{'OK' if bgood else '不匹配'}]")
    if not bgood:
        print("    [警告] 与基线哈希不同，常见于 Git 换行符转换（core.autocrlf）。")
        print("           比对阶段按 CSV 内容解析、不依赖字节哈希，仍可继续；")
        print("           如要严格一致，可设置 git config core.autocrlf false 后重新 clone。")
        print("           注意：若文件被改动过，比对结论不可信，请从仓库重新取回。")

    st = dataset_stats()
    need = MANIFEST["inputs"]["dataset"]
    print(f"  数据集 {need['yaml']}  存在={st['yaml']}")
    print(f"    images/train {st['images_train']}/{need['train_images']}  "
          f"labels/train {st['labels_train']}")
    print(f"    images/val   {st['images_val']}/{need['val_images']}   "
          f"labels/val   {st['labels_val']}")
    ready = dataset_ready(st)
    print(f"    状态 [{'就绪' if ready else '未就绪'}]")
    if not ready:
        print("    -> 先执行: python reproduce/reproduce.py data")
    print("\n" + ("体检通过（可开始训练）" if (ok and ready) else "体检未完全通过，请按上面提示处理"))
    return bool(ok and ready)


def cmd_data(args: argparse.Namespace) -> bool:
    st = dataset_stats()
    if dataset_ready(st):
        print("数据集已齐备，跳过下载与转换。")
    else:
        print("=" * 68)
        print("阶段 1/3 下载 FUSeg 2021（断点续传，可反复重跑）")
        print("=" * 68)
        print("[许可] uwm-bigdata/wound-segmentation 无 LICENSE 文件。")
        print("       商用 / 对外发布 / 写入论文前须向 chuanbo@uwm.edu 书面确认。")
        out_root = ROOT / "datasets" / "wound-segmentation"
        cmd = py(str(HERE / "download_fuseg.py"), "--out", str(out_root),
                 "--workers", str(args.workers))
        if args.limit:
            cmd += ["--limit", str(args.limit)]
            print(f"[提示] --limit {args.limit} 仅用于管线验证，无法复现基线指标。")
        if call(cmd, check=False) != 0:
            print("[警告] 下载脚本有失败项，可重跑续传；继续尝试转换已有文件。")

        src = out_root / "data" / "Foot Ulcer Segmentation Challenge"
        if not src.is_dir():
            print(f"[错误] 源目录不存在: {src}")
            print("       请检查下载输出，或手动放置 FUSeg 数据后重跑本命令。")
            return False

        print("\n" + "=" * 68)
        print("阶段 2/3 二值掩膜 -> YOLO 多边形")
        print("=" * 68)
        call(py("scripts/convert_fuseg_to_yolo.py", "--src", str(src),
                "--out", "data/ulcer_real"))

    print("\n" + "=" * 68)
    print("阶段 3/3 数据集验收")
    print("=" * 68)
    rc = call(py("scripts/check_dataset.py", "--data", "data/ulcer_real/data.yaml"),
              check=False)
    if rc != 0:
        print("[错误] 数据集验收未通过，请先修复后再训练。")
        return False
    return dataset_ready(dataset_stats())


def cmd_train(args: argparse.Namespace) -> bool:
    w = find_weights()
    if w is None:
        print("[错误] 找不到预训练权重，先跑 check / 从仓库获取。")
        return False
    if not dataset_ready(dataset_stats()):
        print("[错误] 数据集未就绪，先跑: python reproduce/reproduce.py data")
        return False

    cmd = py("scripts/train.py",
             "--data", "data/ulcer_real/data.yaml",
             "--weights", str(w.relative_to(ROOT)),
             "--epochs", str(args.epochs),
             "--imgsz", "640",
             "--batch", "8",
             "--device", "cpu",
             "--workers", "2",
             "--patience", "10",
             "--optimizer", "AdamW",
             "--lr0", "0.0003",
             "--aug-preset", "none",
             "--name", args.name)
    if args.epochs != EXPECTED["epochs"]:
        print(f"[警告] --epochs {args.epochs} 与基线 {EXPECTED['epochs']} 不同，"
              "compare 阶段将按前 N 轮比对。")
    print("=" * 68)
    print(f"开始固定参数训练 -> runs/segment/{args.name}")
    print("=" * 68)
    print("[提示] CPU 全量 10 轮实测约 2 小时，请勿中断。")
    t0 = time.time()
    rc = call(cmd, check=False)
    print(f"训练结束，耗时 {time.time() - t0:.0f}s")
    return rc == 0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in r]


def cmd_compare(args: argparse.Namespace) -> bool:
    mine = ROOT / "runs" / "segment" / args.name / "results.csv"
    base = BASE / "results_ulcer_full_10ep.csv"
    if not mine.is_file():
        print(f"[错误] 找不到本次结果: {mine}")
        print("       先跑 train，或用 --name 指定正确的训练目录名。")
        return False
    a, b = read_csv(base), read_csv(mine)
    n = min(len(a), len(b))
    print("=" * 68)
    print(f"逐轮比对（基线 {base.name} vs 本次 {args.name}/results.csv，容差 {TOL}）")
    print("=" * 68)
    print(f"{'epoch':>5}  {'base_mAP50':>12} {'mine_mAP50':>12} | "
          f"{'base_mAP95':>12} {'mine_mAP95':>12}  {'结果':<6}")
    maxdiff, bad = 0.0, 0
    rows = []
    for i in range(n):
        diffs = []
        for c in COLS:
            try:
                diffs.append(abs(float(a[i][c]) - float(b[i][c])))
            except (KeyError, ValueError):
                diffs.append(float("inf"))
        d = max(diffs)
        maxdiff = max(maxdiff, d)
        good = d <= TOL
        bad += 0 if good else 1
        vals = [a[i].get(c, "-") for c in COLS] + [b[i].get(c, "-") for c in COLS]
        rows.append((i + 1, *vals, "PASS" if good else "FAIL"))
        print(f"{i+1:>5}  {vals[0]:>12} {vals[2]:>12} | "
              f"{vals[1]:>12} {vals[3]:>12}  {'PASS' if good else 'FAIL':<6}")
    passed = bad == 0 and n == len(a)
    print(f"\n比对 {n} 轮，最大偏差 {maxdiff:.8f}，不通过 {bad} 轮，"
          f"基线轮数 {len(a)}，本次轮数 {len(b)}")
    print("结论: " + ("复现成功（逐轮指标与基线一致）" if passed else "与基线存在偏差"))

    report = HERE / "REPRODUCTION_REPORT.md"
    lines = [
        "# FUSeg 2021 10 轮分割训练复现报告", "",
        f"- 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 训练目录: `runs/segment/{args.name}`",
        f"- 基线: `reproduce/baseline/results_ulcer_full_10ep.csv`",
        f"- Python {sys.version.split()[0]} / ultralytics {pkg('ultralytics')} / torch {pkg('torch')}",
        f"- 容差: {TOL}", "",
        "## 训练命令", "", "```bash", " ".join(MANIFEST["train_command"]), "```", "",
        "## 逐轮比对", "",
        "| epoch | base mAP50(M) | 本次 mAP50(M) | base mAP50-95(M) | 本次 mAP50-95(M) | 结果 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    lines += [f"| {r[0]} | {r[1]} | {r[3]} | {r[2]} | {r[4]} | {r[5]} |" for r in rows]
    lines += ["", f"最大偏差 {maxdiff:.8f}；不通过 {bad} 轮。", "",
              f"**结论：{'复现成功（逐轮指标与基线一致）' if passed else '与基线存在偏差'}**", "",
              "## 预期关键值", "",
              f"- 峰值 epoch {EXPECTED['peak_epoch']}: mask mAP50 = {EXPECTED['peak_mask_mAP50']}, "
              f"mAP50-95 = {EXPECTED['peak_mask_mAP50_95']}",
              f"- best.pt 单独验证: mask mAP50 = {EXPECTED['best_val_mask_mAP50']}, "
              f"mAP50-95 = {EXPECTED['best_val_mask_mAP50_95']}, "
              f"Box mAP50 = {EXPECTED['best_val_box_mAP50']}", "",
              "## 已知限制", ""]
    lines += [f"- {c}" for c in MANIFEST["known_caveats"]]
    lines.append("")
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已写出: {report.relative_to(ROOT)}")
    return passed


def main() -> int:
    ap = argparse.ArgumentParser(description="FUSeg 2021 10 轮分割训练一键复现")
    ap.add_argument("stage", nargs="?", default="all",
                    choices=["check", "data", "train", "compare", "all"])
    ap.add_argument("--name", default="reproduce_run", help="训练输出目录名")
    ap.add_argument("--epochs", type=int, default=EXPECTED["epochs"], help="训练轮数")
    ap.add_argument("--limit", type=int, default=None, help="data 阶段只下前 N 张")
    ap.add_argument("--workers", type=int, default=6, help="下载并发数")
    ap.add_argument("--skip-download", action="store_true", help="all 阶段跳过 data")
    args = ap.parse_args()

    print(f"工程根: {ROOT}")
    if args.stage == "check":
        return 0 if cmd_check() else 1
    if args.stage == "data":
        return 0 if cmd_data(args) else 1
    if args.stage == "train":
        return 0 if cmd_train(args) else 1
    if args.stage == "compare":
        return 0 if cmd_compare(args) else 1

    # all
    if not cmd_check():
        print("\n[提示] 体检未全通过，仍尝试继续（data 阶段会补齐数据）。")
    if not args.skip_download and not dataset_ready(dataset_stats()):
        if not cmd_data(args):
            return 1
    if not cmd_train(args):
        return 1
    return 0 if cmd_compare(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
