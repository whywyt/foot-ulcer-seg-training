"""训练管线冒烟验证（仅依赖 PyTorch，无需 ultralytics/numpy/PIL）。

用途：在依赖受限的环境中验证「数据生成 -> YOLO 标签解析 -> 模型前向 ->
损失计算 -> 反向传播 -> 权重保存/加载」这条训练链路是否完整可用。

注意：这是管线验证，用极小 CNN 代替 YOLO，并非真实 Ultralytics YOLO 训练。
真实训练请使用 scripts/train.py（需要 ultralytics 及其依赖）。

用法:
    python scripts/smoke_train_torch.py
"""

from __future__ import annotations

import random
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "smoke"
CKPT = ROOT / "runs" / "smoke" / "best.pt"


def make_synthetic_data(num: int = 32, size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """生成合成图像与目标张量，并落盘 YOLO 格式标签，模拟真实数据准备流程。"""
    random.seed(42)
    torch.manual_seed(42)
    images: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    label_dir = DATA_DIR / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    for i in range(num):
        # 浅色背景 + 一个深色"溃疡"块
        img = torch.full((3, size, size), 0.85) + 0.1 * torch.rand(3, size, size)
        x = random.randint(8, size - 24)
        y = random.randint(8, size - 24)
        w = random.randint(10, 20)
        h = random.randint(10, 20)
        img[:, y : y + h, x : x + w] = 0.15

        # YOLO 归一化标签: class xc yc w h
        xc, yc = (x + w / 2) / size, (y + h / 2) / size
        wn, hn = w / size, h / size
        (label_dir / f"img_{i:03d}.txt").write_text(
            f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n", encoding="utf-8"
        )

        images.append(img)
        targets.append(torch.tensor([xc, yc, wn, hn]))

    return torch.stack(images), torch.stack(targets)


def parse_yolo_label(path: Path) -> torch.Tensor:
    """解析单行 YOLO 标签，返回归一化的 [xc, yc, w, h]。"""
    parts = path.read_text(encoding="utf-8").strip().split()
    if not parts or parts[0] != "0":
        raise ValueError(f"非法标签: {path}")
    return torch.tensor([float(v) for v in parts[1:5]])


class TinyDetector(nn.Module):
    """极简回归网络，输出归一化的 [xc, yc, w, h]，仅用于 torch 训练管线冒烟验证（与分割标签无关）。"""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 16 * 16, 32), nn.ReLU(),
            nn.Linear(32, 4), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    print("=== 训练管线冒烟验证（PyTorch，无需 ultralytics）===")
    images, targets = make_synthetic_data()
    print(f"生成合成数据: images={tuple(images.shape)}, targets={tuple(targets.shape)}")

    # 校验标签落盘/解析链路
    parsed = parse_yolo_label(DATA_DIR / "labels" / "img_000.txt")
    print(f"标签解析校验: {parsed.tolist()}")

    model = TinyDetector()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.SmoothL1Loss()

    losses: list[float] = []
    for epoch in range(1, 31):
        optimizer.zero_grad()
        preds = model(images)
        loss = criterion(preds, targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:2d}  loss={loss.item():.6f}")

    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CKPT)
    loaded = TinyDetector()
    loaded.load_state_dict(torch.load(CKPT, weights_only=True))
    print(f"权重保存/加载成功: {CKPT}")

    assert losses[-1] < losses[0], "损失未下降，训练链路异常"
    print(f"验证通过: loss {losses[0]:.6f} -> {losses[-1]:.6f}（下降 {100*(1-losses[-1]/losses[0]):.1f}%）")


if __name__ == "__main__":
    main()
