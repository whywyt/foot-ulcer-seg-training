"""轻量化 YOLO 溃疡分割器。

对 Ultralytics YOLOv8-Seg 的薄封装：加载分割模型、执行推理，并输出结构化的
分割结果。面积取自**掩码前景像素计数**（真实创面轮廓），而非外接框面积。

若未安装 ultralytics 或缺少权重，可退化为无结果返回，便于在无模型环境下
运行演示与测试。为兼容既有调用方，保留 ``UlcerDetector`` / ``DetectionResult``
名称，并新增 ``UlcerSegmenter`` 别名。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class DetectionResult:
    """单个溃疡区域的分割结果。

    area_px 是掩码前景像素数，等同于真实创面轮廓面积；bbox 由掩码外接
    矩形反推，仅用于定位与展示，不再参与面积计算。
    """

    bbox: tuple[float, float, float, float]  # x_min, y_min, x_max, y_max（来自掩码）
    confidence: float
    area_px: float  # 掩码前景像素数
    area_cm2: float
    bbox_area_px: float = 0.0  # 外接框面积，仅供对照，不用于趋势判定
    mask: Any | None = None  # torch Tensor (H, W)，前景为 True

    @property
    def center(self) -> tuple[float, float]:
        """返回掩码外接框的中心点。"""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area_fidelity_ratio(self) -> float:
        """掩码面积 / 外接框面积；椭圆约 0.785，越小说明轮廓越不规则。"""
        if self.bbox_area_px <= 0:
            return 1.0
        return self.area_px / self.bbox_area_px


class UlcerDetector:
    """轻量化 YOLO 溃疡分割器。

    参数:
        model_path: 分割权重路径，例如 ``yolov8n-seg.pt``。
        conf_threshold: 置信度阈值。
        iou_threshold: NMS IoU 阈值。
        cm2_per_pixel: 像素到平方厘米的面积换算系数。
        device: 推理设备，``auto`` / ``cpu`` / ``cuda``。
    """

    def __init__(
        self,
        model_path: str = "yolov8n-seg.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        cm2_per_pixel: float = 0.0009,
        device: str = "auto",
    ) -> None:
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.cm2_per_pixel = cm2_per_pixel
        self.device = device
        self._model: Any | None = None
        self._load_error: str | None = None

    def load_model(self) -> bool:
        """尝试加载 YOLO 分割模型，成功返回 True。"""
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError:
            self._load_error = "未安装 ultralytics，无法加载模型"
            return False

        if not Path(self.model_path).exists():
            self._load_error = f"模型权重不存在: {self.model_path}"
            return False

        try:
            self._model = YOLO(self.model_path)
            return True
        except Exception as exc:  # pragma: no cover - 依赖真实模型
            self._load_error = f"模型加载失败: {exc}"
            return False

    def detect(self, image: Any) -> list[DetectionResult]:
        """对图像执行分割，返回掩码面积结果列表。

        若模型输出不含掩码（例如误加载了检测权重），会退化为外接框面积，
        并在结果的 ``bbox_area_px`` 中标记，避免上游静默使用错误口径。
        """
        if self._model is None and not self.load_model():
            return []

        results = self._model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )

        detections: list[DetectionResult] = []
        for result in results:
            masks = getattr(result, "masks", None)
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                confidence = float(box.conf[0].item())
                bbox_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)

                mask_tensor = None
                if masks is not None and i < len(masks):
                    try:
                        mask_tensor = masks[i].data[0]
                    except (IndexError, AttributeError):
                        mask_tensor = None

                if mask_tensor is not None:
                    # 掩码前景像素计数 = 真实轮廓面积（关键口径）
                    area_px = float(mask_tensor.sum().item())
                    try:
                        bx1, by1, bx2, by2 = (float(v) for v in masks[i].xyxy[0].tolist())
                        bbox = (bx1, by1, bx2, by2)
                    except (IndexError, AttributeError):
                        bbox = (x1, y1, x2, y2)
                else:
                    # 降级：非分割权重，退回框面积
                    area_px = bbox_area
                    bbox = (x1, y1, x2, y2)

                detections.append(
                    DetectionResult(
                        bbox=bbox,
                        confidence=confidence,
                        area_px=area_px,
                        area_cm2=area_px * self.cm2_per_pixel,
                        bbox_area_px=bbox_area,
                        mask=mask_tensor,
                    )
                )
        return detections

    # 语义化别名：强调这是分割而非检测
    def segment(self, image: Any) -> list[DetectionResult]:
        """``detect`` 的语义化别名。"""
        return self.detect(image)


# 语义化别名，便于新代码使用
UlcerSegmenter = UlcerDetector
