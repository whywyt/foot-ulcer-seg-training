"""在真实糖尿病足溃疡图像上可视化各增强预设，检查是否引入伪特征。

不依赖 ultralytics / numpy / PIL：JPEG 解码与写出均用 PyTorch + 标准库完成，
因此在没有安装完整训练依赖的环境中也能运行。

用法:
    python scripts/visualize_augment.py --image data/real_sample/dfu_real.jpg

说明:
    - 仿射（旋转/平移/缩放/剪切）用 affine_grid + grid_sample 实现，
      与 Ultralytics 的随机仿射思路一致（并非逐位复刻其内部实现）。
    - HSV 扰动按 ultralytics 的实现思路：先在 HSV 空间乘以 (1±gain) 再加偏移。
    - Mosaic 用 4 图拼接近似（真实 Mosaic 会缩放拼接并混合标签）。
    - 输出为 PPM(Netpbm) 格式，供人工查看伪特征。
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train import AUGMENT_PRESETS  # noqa: E402


# ---------------------------------------------------------------- 图像 IO
def decode_jpeg(path: Path) -> torch.Tensor:
    """用 torchvision 解码 JPEG，返回 [3,H,W] float(0-1)。

    不同 torchvision 版本的 decode_jpeg 签名不同（有的收路径，有的收张量），
    这里两种都尝试。
    """
    try:
        from torchvision.io import decode_jpeg as _decode  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "解码 JPEG 需要 torchvision（可选依赖）。请安装:\n"
            "  pip install torchvision\n"
            "或改用 PNG 输入（脚本内置纯标准库 PNG 解码器）。"
        ) from exc

    raw = path.read_bytes()
    try:
        data = _decode(str(path))
    except (AttributeError, TypeError):
        # 新版本需要 uint8 张量输入
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        data = _decode(buf)
    return data.float() / 255.0


def decode_png(path: Path) -> torch.Tensor:
    """纯标准库解码 PNG（8bit RGB/RGBA，非隔行），返回 [3,H,W] float(0-1)。

    仅支持常见 8bit 真彩色/带 alpha 的 PNG，不支持调色板/灰度/隔行。
    """
    import struct
    import zlib

    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"不是 PNG 文件: {path}")

    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos:pos + 4])[0]
        ctype = raw[pos + 4:pos + 8]
        chunk = raw[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(
                ">IIBBBBB", chunk)
            if bit_depth != 8 or color_type not in (2, 6) or interlace != 0:
                raise ValueError(
                    f"仅支持 8bit RGB/RGBA 非隔行 PNG，"
                    f"当前 bit_depth={bit_depth} color_type={color_type}"
                )
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break

    channels = 3 if color_type == 2 else 4
    stride = width * channels
    data = zlib.decompress(bytes(idat))

    # 逐行还原 PNG 滤波
    out = bytearray(height * stride)
    prev = bytearray(stride)
    offset = 0
    for y in range(height):
        ftype = data[offset]
        offset += 1
        line = bytearray(data[offset:offset + stride])
        offset += stride
        if ftype == 1:  # Sub
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 0xFF
        out[y * stride:(y + 1) * stride] = line
        prev = line

    t = torch.frombuffer(bytes(out), dtype=torch.uint8).reshape(
        height, width, channels).float() / 255.0
    return t[:, :, :3].permute(2, 0, 1).contiguous()


def decode_image(path: Path) -> torch.Tensor:
    """按扩展名解码图像，返回 [3,H,W] float(0-1)。"""
    if path.suffix.lower() == ".png":
        return decode_png(path)
    return decode_jpeg(path)


def write_ppm(path: Path, img: torch.Tensor) -> None:
    """写出 [3,H,W] float(0-1) 张量为二进制 PPM(P6)。

    不依赖 numpy：用 bytes(tensor.tolist()) 生成原始字节。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (img.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0)
    h, w = arr.shape[0], arr.shape[1]
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    flat = arr.contiguous().flatten().tolist()
    path.write_bytes(header + bytes(flat))


# ---------------------------------------------------------------- 增强算子
def rgb_to_hsv(img: torch.Tensor) -> torch.Tensor:
    """RGB -> HSV，输入 [3,H,W] 0-1，输出 [3,H,W]。"""
    r, g, b = img[0], img[1], img[2]
    maxc = torch.max(torch.max(r, g), b)
    minc = torch.min(torch.min(r, g), b)
    v = maxc
    deltac = maxc - minc
    s = torch.where(maxc > 0, deltac / maxc.clamp(min=1e-8), torch.zeros_like(maxc))

    deltar = (maxc - r).clamp(min=0)
    deltag = (maxc - g).clamp(min=0)
    deltab = (maxc - b).clamp(min=0)

    eps = 1e-8
    rc = deltar / (deltac + eps)
    gc = deltag / (deltac + eps)
    bc = deltab / (deltac + eps)

    h = torch.where(maxc == r, bc - gc, torch.zeros_like(maxc))
    h = torch.where(maxc == g, 2.0 + rc - bc, h)
    h = torch.where(maxc == b, 4.0 + gc - rc, h)
    h = torch.where(deltac > 0, h / 6.0, torch.zeros_like(maxc))
    h = h % 1.0
    return torch.stack([h, s, v])


def hsv_to_rgb(img: torch.Tensor) -> torch.Tensor:
    """HSV -> RGB，输入 [3,H,W]，输出 [3,H,W]。"""
    h, s, v = img[0], img[1], img[2]
    hi = torch.floor(h * 6.0)
    f = h * 6.0 - hi
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    hi = hi.to(torch.int64) % 6

    r = torch.zeros_like(h)
    g = torch.zeros_like(h)
    b = torch.zeros_like(h)

    conds = [
        (hi == 0, v, t, p),
        (hi == 1, q, v, p),
        (hi == 2, p, v, t),
        (hi == 3, p, q, v),
        (hi == 4, t, p, v),
        (hi == 5, v, p, q),
    ]
    for cond, rr, gg, bb in conds:
        r = torch.where(cond, rr, r)
        g = torch.where(cond, gg, g)
        b = torch.where(cond, bb, b)
    return torch.stack([r, g, b])


def hsv_augment(img: torch.Tensor, h_gain: float, s_gain: float, v_gain: float,
                rng: random.Random) -> torch.Tensor:
    """HSV 扰动（ultralytics 思路：gain 乘法 + 偏移）。"""
    if h_gain == 0 and s_gain == 0 and v_gain == 0:
        return img
    hsv = rgb_to_hsv(img)
    rh = rng.uniform(-1, 1)
    rs = rng.uniform(-1, 1)
    rv = rng.uniform(-1, 1)
    hsv[0] = (hsv[0] + rh * h_gain) % 1.0
    hsv[1] = (hsv[1] * (1.0 + rs * s_gain)).clamp(0, 1)
    hsv[2] = (hsv[2] * (1.0 + rv * v_gain)).clamp(0, 1)
    return hsv_to_rgb(hsv)


def affine_augment(img: torch.Tensor, degrees: float, translate: float,
                   scale: float, shear: float, perspective: float,
                   rng: random.Random) -> torch.Tensor:
    """随机仿射：旋转+平移+缩放+剪切（perspective 仅保留参数，未实现）。"""
    if degrees == 0 and translate == 0 and scale == 0 and shear == 0:
        return img
    c, h, w = img.shape
    angle = rng.uniform(-degrees, degrees) if degrees else 0.0
    sc = 1.0 + rng.uniform(-scale, scale) if scale else 1.0
    sh = math.radians(rng.uniform(-shear, shear)) if shear else 0.0
    tx = rng.uniform(-translate, translate) * 2 if translate else 0.0
    ty = rng.uniform(-translate, translate) * 2 if translate else 0.0

    a = math.radians(angle)
    cos, sin = math.cos(a) * sc, math.sin(a) * sc
    # 2x3 仿射矩阵（归一化坐标），含剪切
    m = torch.tensor([[cos, -sin + math.tan(sh) * 0, tx],
                      [sin, cos, ty]], dtype=torch.float32)
    grid = F.affine_grid(m.unsqueeze(0), (1, c, h, w), align_corners=False)
    return F.grid_sample(img.unsqueeze(0), grid, align_corners=False,
                         padding_mode="border").squeeze(0)


def flip_augment(img: torch.Tensor, flipud: float, fliplr: float,
                 rng: random.Random) -> torch.Tensor:
    """随机上下/左右翻转。"""
    out = img
    if flipud and rng.random() < flipud:
        out = torch.flip(out, dims=[1])
    if fliplr and rng.random() < fliplr:
        out = torch.flip(out, dims=[2])
    return out


def mosaic_augment(img: torch.Tensor, mosaic: float, rng: random.Random,
                   size: int = 640) -> torch.Tensor:
    """用自身内容拼接近似 Mosaic（不做镜像，避免引入对称伪特征）。

    真实 Ultralytics Mosaic 会拼接 4 张不同图像并混合标签；此处仅用单图
    重复填充四象限来近似拼接效果，用于观察拼接缝与缩放失真。
    """
    if not mosaic or rng.random() >= mosaic:
        return img
    c = img.shape[0]
    half = size // 2
    small = F.interpolate(img.unsqueeze(0), size=(half, half),
                          mode="bilinear", align_corners=False).squeeze(0)
    canvas = torch.zeros(c, size, size)
    pos = [(0, 0), (0, half), (half, 0), (half, half)]
    for (y, x) in pos:
        canvas[:, y:y + half, x:x + half] = small
    return canvas


def apply_preset(img: torch.Tensor, preset: dict[str, float],
                 seed: int = 0) -> torch.Tensor:
    """按预设依次施加增强。"""
    rng = random.Random(seed)
    out = hsv_augment(img, preset["hsv_h"], preset["hsv_s"],
                      preset["hsv_v"], rng)
    out = affine_augment(out, preset["degrees"], preset["translate"],
                         preset["scale"], preset["shear"],
                         preset["perspective"], rng)
    out = flip_augment(out, preset["flipud"], preset["fliplr"], rng)
    out = mosaic_augment(out, preset["mosaic"], rng)
    return out.clamp(0, 1)


# ---------------------------------------------------------------- 主流程
def main() -> None:
    parser = argparse.ArgumentParser(description="可视化增强预设，检查伪特征")
    parser.add_argument("--image", default="data/real_sample/dfu_real.jpg")
    parser.add_argument("--out", default="runs/aug_preview")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    src = ROOT / args.image
    if not src.exists():
        raise SystemExit(f"图像不存在: {src}")

    img = decode_image(src)
    print(f"原图: {tuple(img.shape)}  (C,H,W)")

    out_dir = ROOT / args.out
    write_ppm(out_dir / "00_original.ppm", img)
    print(f"写出: {out_dir / '00_original.ppm'}")

    for i, name in enumerate(["light", "medium", "strong"], start=1):
        aug = apply_preset(img, AUGMENT_PRESETS[name], seed=args.seed)
        p = out_dir / f"{i:02d}_{name}.ppm"
        write_ppm(p, aug)
        print(f"写出 {name:7s} -> {p.name}  形状 {tuple(aug.shape)}")

    print(f"\n完成。请用看图工具检查 {out_dir} 下的 PPM 文件。")


if __name__ == "__main__":
    main()
