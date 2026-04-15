from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .models import Annotation, AnnotationType, ClassDef, ImageRecord, Keypoint

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def supported_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def infer_annotation_type(tokens: list[str]) -> AnnotationType | None:
    if len(tokens) < 5:
        return None
    payload = tokens[1:]
    if len(payload) == 4:
        return AnnotationType.DETECT
    if len(payload) >= 7 and (len(payload) - 4) % 3 == 0:
        return AnnotationType.POSE
    if len(payload) >= 6 and len(payload) % 2 == 0:
        return AnnotationType.SEGMENT
    return None


def load_dataset_records(images_dir: Path, labels_dir: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    if not images_dir.exists():
        return records
    for image_path in sorted(images_dir.iterdir()):
        if image_path.is_file() and supported_image(image_path):
            label_path = labels_dir / f"{image_path.stem}.txt"
            records.append(ImageRecord(image_path=image_path, label_path=label_path))
    return records


def resolve_dataset_roots_from_image_set(images_dir: Path) -> tuple[Path, Path, Path, str]:
    images_dir = images_dir.resolve()
    if not images_dir.exists() or not images_dir.is_dir():
        raise FileNotFoundError(f"图片集目录不存在：{images_dir}")
    images_root = images_dir.parent
    if images_root.name.lower() != "images":
        raise ValueError("所选目录必须是 dataset/images 下的图片集目录，例如 dataset/images/train")
    dataset_root = images_root.parent
    labels_root = dataset_root / "labels"
    split_name = images_dir.name
    labels_dir = labels_root / split_name
    if not labels_dir.exists() or not labels_dir.is_dir():
        raise FileNotFoundError(f"未找到对应标签集目录：{labels_dir}")
    return dataset_root, images_root, labels_root, split_name


def discover_image_sets(images_root: Path, labels_root: Path) -> list[tuple[str, Path, Path]]:
    if not images_root.exists() or images_root.name.lower() != "images":
        raise FileNotFoundError(f"图片根目录不存在或目录名不是 images：{images_root}")
    if not labels_root.exists() or labels_root.name.lower() != "labels":
        raise FileNotFoundError(f"标签根目录不存在或目录名不是 labels：{labels_root}")

    image_sets: list[tuple[str, Path, Path]] = []
    for images_dir in sorted(images_root.iterdir()):
        if not images_dir.is_dir():
            continue
        labels_dir = labels_root / images_dir.name
        if not labels_dir.exists() or not labels_dir.is_dir():
            raise FileNotFoundError(f"图片集 {images_dir.name} 缺少对应标签集目录：{labels_dir}")
        image_sets.append((images_dir.name, images_dir, labels_dir))
    if not image_sets:
        raise FileNotFoundError(f"未在 {images_root} 下找到任何图片集目录")
    return image_sets


def ensure_label_path(images_dir: Path, labels_dir: Path, image_path: Path) -> Path:
    relative_name = image_path.stem + ".txt"
    labels_dir.mkdir(parents=True, exist_ok=True)
    return labels_dir / relative_name


def parse_yolo_label_file(
    label_path: Path,
    image_size: tuple[int, int],
    classes: list[ClassDef],
) -> tuple[AnnotationType | None, list[Annotation], list[str]]:
    issues: list[str] = []
    annotations: list[Annotation] = []
    ann_type: AnnotationType | None = None
    if not label_path.exists():
        return ann_type, annotations, issues

    width, height = image_size
    class_ids = {item.class_id for item in classes}
    for index, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        inferred_type = infer_annotation_type(parts)
        if inferred_type is None:
            issues.append(f"第 {index} 行标签格式无法识别")
            continue
        if ann_type is None:
            ann_type = inferred_type
        elif ann_type != inferred_type:
            issues.append(f"第 {index} 行标签类型与文件其他行不一致")
            continue

        try:
            class_id = int(float(parts[0]))
            if class_id not in class_ids:
                issues.append(f"第 {index} 行类别 ID {class_id} 未在配置中定义")
            values = [float(item) for item in parts[1:]]
        except ValueError:
            issues.append(f"第 {index} 行存在非法数字")
            continue

        if inferred_type == AnnotationType.DETECT:
            cx, cy, bw, bh = values
            x1 = (cx - bw / 2) * width
            y1 = (cy - bh / 2) * height
            x2 = (cx + bw / 2) * width
            y2 = (cy + bh / 2) * height
            annotations.append(
                Annotation(
                    ann_type=inferred_type,
                    class_id=class_id,
                    box=(x1, y1, x2, y2),
                )
            )
        elif inferred_type == AnnotationType.SEGMENT:
            points = []
            for point_index in range(0, len(values), 2):
                points.append((values[point_index] * width, values[point_index + 1] * height))
            xs = [item[0] for item in points]
            ys = [item[1] for item in points]
            annotations.append(
                Annotation(
                    ann_type=inferred_type,
                    class_id=class_id,
                    box=(min(xs), min(ys), max(xs), max(ys)),
                    polygon=points,
                )
            )
        else:
            cx, cy, bw, bh = values[:4]
            x1 = (cx - bw / 2) * width
            y1 = (cy - bh / 2) * height
            x2 = (cx + bw / 2) * width
            y2 = (cy + bh / 2) * height
            keypoints = []
            pose_values = values[4:]
            for keypoint_index in range(0, len(pose_values), 3):
                px = pose_values[keypoint_index] * width
                py = pose_values[keypoint_index + 1] * height
                pv = int(pose_values[keypoint_index + 2])
                keypoints.append(Keypoint(px, py, pv))
            annotations.append(
                Annotation(
                    ann_type=inferred_type,
                    class_id=class_id,
                    box=(x1, y1, x2, y2),
                    keypoints=keypoints,
                )
            )
    return ann_type, annotations, issues


def _normalize_point(point: tuple[float, float], image_size: tuple[int, int]) -> tuple[float, float]:
    width, height = image_size
    return clamp(point[0] / width, 0.0, 1.0), clamp(point[1] / height, 0.0, 1.0)


def _normalize_box(box: tuple[float, float, float, float], image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    width, height = image_size
    x1, y1, x2, y2 = box
    left = clamp(min(x1, x2), 0.0, width)
    top = clamp(min(y1, y2), 0.0, height)
    right = clamp(max(x1, x2), 0.0, width)
    bottom = clamp(max(y1, y2), 0.0, height)
    cx = ((left + right) / 2.0) / width
    cy = ((top + bottom) / 2.0) / height
    bw = (right - left) / width
    bh = (bottom - top) / height
    return cx, cy, bw, bh


def save_yolo_label_file(
    label_path: Path,
    annotations: list[Annotation],
    image_size: tuple[int, int],
) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    if not annotations:
        if label_path.exists():
            label_path.unlink()
        return

    lines: list[str] = []
    for ann in annotations:
        class_id = int(ann.class_id)
        if ann.ann_type == AnnotationType.DETECT:
            cx, cy, bw, bh = _normalize_box(ann.box, image_size)
            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        elif ann.ann_type == AnnotationType.SEGMENT:
            coords = []
            for point in ann.polygon:
                x, y = _normalize_point(point, image_size)
                coords.append(f"{x:.6f}")
                coords.append(f"{y:.6f}")
            lines.append(f"{class_id} {' '.join(coords)}")
        else:
            cx, cy, bw, bh = _normalize_box(ann.box, image_size)
            parts = [str(class_id), f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
            for item in ann.keypoints:
                px, py = _normalize_point((item.x, item.y), image_size)
                parts.extend([f"{px:.6f}", f"{py:.6f}", str(int(item.visible))])
            lines.append(" ".join(parts))
    label_path.write_text("\n".join(lines), encoding="utf-8")


def copy_annotations(items: list[Annotation]) -> list[Annotation]:
    copied: list[Annotation] = []
    for item in items:
        copied.append(
            Annotation(
                ann_type=item.ann_type,
                class_id=item.class_id,
                box=tuple(item.box),
                polygon=[tuple(point) for point in item.polygon],
                keypoints=[replace(keypoint) for keypoint in item.keypoints],
            )
        )
    return copied
