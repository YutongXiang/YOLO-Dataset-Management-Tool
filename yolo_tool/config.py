from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from PyQt6.QtCore import QStandardPaths

from .models import ClassDef


DEFAULT_CLASSES = [
    ClassDef(0, "person", "#ff6b6b"),
    ClassDef(1, "car", "#4dabf7"),
    ClassDef(2, "object", "#51cf66"),
]

ANNOTATION_LINE_WIDTH_MIN = 0.2
ANNOTATION_LINE_WIDTH_MAX = 2.0
ANNOTATION_LINE_WIDTH_DEFAULT = 1.0


def clamp_annotation_line_width(value: float | int) -> float:
    return max(ANNOTATION_LINE_WIDTH_MIN, min(float(value), ANNOTATION_LINE_WIDTH_MAX))


class ConfigManager:
    def __init__(self) -> None:
        base_dir = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppConfigLocation))
        self.config_dir = base_dir / "yolo_annotation_tool"
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.config_dir / "config.json"
        self.data = self._load()

    def _load(self) -> dict:
        if not self.config_path.exists():
            return self.default_data()
        try:
            return json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self.default_data()

    @staticmethod
    def default_data() -> dict:
        return {
            "classes": [asdict(item) for item in DEFAULT_CLASSES],
            "pose_keypoints": 17,
            "annotation_line_width": ANNOTATION_LINE_WIDTH_DEFAULT,
            "recent_images_dir": "",
            "recent_labels_dir": "",
            "recent_export_dir": "",
            "window_geometry": "",
            "main_splitter_state": "",
            "root_splitter_state": "",
        }

    def save(self) -> None:
        self.config_path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get_classes(self) -> list[ClassDef]:
        result = []
        for item in self.data.get("classes", []):
            result.append(ClassDef(int(item["class_id"]), str(item["name"]), str(item["color"])))
        return sorted(result, key=lambda value: value.class_id)

    def set_classes(self, items: list[ClassDef]) -> None:
        self.data["classes"] = [asdict(item) for item in sorted(items, key=lambda value: value.class_id)]
        self.save()

    def get_pose_keypoints(self) -> int:
        return int(self.data.get("pose_keypoints", 17))

    def set_pose_keypoints(self, count: int) -> None:
        self.data["pose_keypoints"] = int(count)
        self.save()

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def set(self, key: str, value) -> None:
        self.data[key] = value
        self.save()
