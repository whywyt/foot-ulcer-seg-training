"""分割与分级模块。"""

from .yolo_detector import UlcerDetector, UlcerSegmenter, DetectionResult
from .wagner_grade import WagnerGrade, UlcerFeatures, grade_ulcer

__all__ = [
    "UlcerDetector",
    "UlcerSegmenter",
    "DetectionResult",
    "WagnerGrade",
    "UlcerFeatures",
    "grade_ulcer",
]
