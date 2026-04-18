from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class AnnotationType(str, Enum):
    DETECT = "detect"
    SEGMENT = "segment"
    POSE = "pose"


@dataclass
class ClassDef:
    class_id: int
    name: str
    color: str


@dataclass
class Keypoint:
    x: float
    y: float
    visible: int = 2


@dataclass
class Annotation:
    ann_type: AnnotationType
    class_id: int
    box: tuple[float, float, float, float]
    polygon: list[tuple[float, float]] = field(default_factory=list)
    keypoints: list[Keypoint] = field(default_factory=list)
    selected_vertex: int = -1


@dataclass
class ImageRecord:
    image_path: Path
    label_path: Path
    ann_type: AnnotationType | None = None
    annotations: list[Annotation] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    annotated: bool = False


@dataclass
class ValidationIssue:
    severity: str
    code: str
    message: str
    file_path: Path
    pair_path: Path | None = None
    line_no: int = 0
