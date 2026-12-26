"""从 uwm-bigdata/wound-segmentation 断点续传下载 FUSeg 2021 图像与掩膜。

网络较慢时可分批运行；已存在且大小正确的文件自动跳过，可随时中断后重跑。

用法:
    # 只下前 50 张训练图 + 对应掩膜（快速拿到完整足部视图样本）
    python datasets/download_fuseg.py --limit 50

    # 补全全部 train + validation（约 263 MB）
    python datasets/download_fuseg.py

    # 指定并发数
    python datasets/download_fuseg.py --workers 8
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = "uwm-bigdata/wound-segmentation"
BRANCH = "master"
PREFIX = "data/Foot Ulcer Segmentation Challenge"
TREE_API = f"https://api.github.com/repos/{REPO}/git/trees/{BRANCH}?recursive=1"
RAW = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/"
CONTENTS_API = f"https://api.github.com/repos/{REPO}/contents/"


def _api_get_json(url: str, timeout: int = 60, retries: int = 4) -> list | dict:
    """带重试的 GET+JSON；contents 接口按目录返回，单页仅几十 KB。"""
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            return json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise last_exc


def _list_dir(rel: str) -> list[dict]:
    url = CONTENTS_API + urllib.parse.quote(rel, safe="/") + f"?ref={BRANCH}"
    data = _api_get_json(url)
    if isinstance(data, dict):
        raise RuntimeError(f"目录接口返回非列表: {data}")
    return data


def get_manifest(limit: int | None) -> list[tuple[str, int]]:
    """按目录分批取清单：train/validation 各自的 images/labels 四个目录。

    相比一次性拉 git tree（~743 KB，易 IncompleteRead），每个目录响应仅几十 KB。
    """
    dirs = [
        f"{PREFIX}/{split}/{kind}"
        for split in ("train", "validation")
        for kind in ("images", "labels")
    ]
    items: list[tuple[str, int]] = []
    for d in dirs:
        try:
            entries = _list_dir(d)
        except Exception as exc:  # noqa: BLE001
            print(f"[警告] 列目录失败 {d}: {type(exc).__name__} {exc}")
            continue
        n_img = 0
        for e in entries:
            if e.get("type") != "file":
                continue
            name = e["name"].lower()
            if not (name.endswith(".png") or name.endswith(".jpg") or name.endswith(".jpeg")):
                continue
            items.append((e["path"], e.get("size", 0)))
            if "/images/" in e["path"]:
                n_img += 1
        print(f"  清单 {d.split('/')[-2]}/{d.split('/')[-1]}: {len(entries)} 条目，图像 {n_img}")
    if limit:
        images = [x for x in items if "/images/" in x[0]][:limit]
        stems = {Path(p).name for p, _ in images}
        items = images + [x for x in items if "/labels/" in x[0] and Path(x[0]).name in stems]
    return items


def fetch(item: tuple[str, int], out_root: Path, retries: int = 3) -> str:
    rel, size = item
    dest = out_root / rel
    if dest.is_file() and (size == 0 or dest.stat().st_size == size):
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = RAW + urllib.parse.quote(rel, safe="/")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                f.write(r.read())
            if size and dest.stat().st_size != size:
                raise RuntimeError(f"size mismatch {dest.stat().st_size} != {size}")
            return "ok"
        except Exception as exc:  # noqa: BLE001
            if dest.is_file():
                dest.unlink()
            if attempt == retries:
                return f"FAIL {rel}: {type(exc).__name__} {exc}"
            time.sleep(1.5 * attempt)
    return "FAIL"


def main() -> int:
    ap = argparse.ArgumentParser(description="断点续传下载 FUSeg 2021")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "wound-segmentation"),
                    help="仓库本地根目录")
    ap.add_argument("--limit", type=int, default=None, help="只下前 N 张训练图（含对应掩膜）")
    ap.add_argument("--workers", type=int, default=6, help="并发数")
    args = ap.parse_args()

    out_root = Path(args.out)
    items = get_manifest(args.limit)
    total = sum(s for _, s in items)
    print(f"待下载 {len(items)} 个文件，共 {total/1e6:.1f} MB -> {out_root}")
    t0 = time.time()
    ok = skip = 0
    fails: list[str] = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, it, out_root): it for it in items}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            res = fut.result()
            if res == "ok":
                ok += 1
            elif res == "skip":
                skip += 1
            else:
                fails.append(res)
            if i % 25 == 0 or i == len(items):
                print(f"  进度 {i}/{len(items)}  成功 {ok} 跳过 {skip} 失败 {len(fails)}  {time.time()-t0:.0f}s")
    print(f"完成：成功 {ok}，跳过 {skip}，失败 {len(fails)}，耗时 {time.time()-t0:.0f}s")
    for f in fails[:20]:
        print(" ", f)
    if fails:
        print("可重跑本脚本续传失败文件。")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
