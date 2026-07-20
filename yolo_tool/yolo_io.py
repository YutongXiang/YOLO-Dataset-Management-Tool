from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PyQt6.QtGui import QImageReader

from .models import Annotation, AnnotationType, ClassDef, ImageRecord, Keypoint

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DATASET_LAYOUT_SPLIT = "split"
DATASET_LAYOUT_FLAT = "flat"
ROOT_IMAGE_SET_NAME = "__root__"
MAX_SAFE_IMAGE_PIXELS = 60_000_000
ProgressCallback = Callable[[str, int, int], None]


@dataclass(frozen=True)
class DatasetResolution:
    dataset_root: Path
    images_root: Path
    labels_root: Path
    active_set_name: str
    layout_mode: str


def supported_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def normalize_user_path(path: Path) -> Path:
    expanded = path.expanduser()
    return expanded if expanded.is_absolute() else (Path.cwd() / expanded)


def safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def safe_is_symlink(path: Path) -> bool:
    try:
        return path.is_symlink()
    except OSError:
        return False


def safe_is_reparse_dir(path: Path) -> bool:
    if not safe_is_dir(path):
        return False
    if safe_is_symlink(path):
        return True
    try:
        attributes = getattr(path.stat(follow_symlinks=False), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attributes & 0x400)


def safe_is_dataset_child_dir(path: Path) -> bool:
    return safe_is_dir(path) and not safe_is_reparse_dir(path)


def ensure_directory(path: Path, description: str, allow_missing: bool = False) -> Path:
    normalized = normalize_user_path(path)
    try:
        exists = normalized.exists()
    except OSError as exc:
        raise OSError(f"无法访问{description}：{normalized}\n{exc}") from exc
    if not exists:
        if allow_missing:
            return normalized
        raise FileNotFoundError(f"{description}不存在：{normalized}")
    try:
        is_dir = normalized.is_dir()
    except OSError as exc:
        raise OSError(f"无法访问{description}：{normalized}\n{exc}") from exc
    if not is_dir:
        raise ValueError(f"{description}不是目录：{normalized}")
    return normalized


def _is_reparse_dir(entry: os.DirEntry) -> bool:
    try:
        import stat
        st = entry.stat(follow_symlinks=False)
        return bool(st.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except (OSError, AttributeError):
        return False


def _iter_directory(path: Path, description: str) -> list[Path]:
    try:
        entries: list[Path] = []
        with os.scandir(path) as iterator:
            for entry in iterator:
                try:
                    entry_path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        if entry.is_symlink() or _is_reparse_dir(entry):
                            continue
                    entries.append(entry_path)
                except OSError:
                    continue
        entries.sort(key=lambda p: p.name)
        return entries
    except OSError as exc:
        raise OSError(f"无法读取{description}：{path}\n{exc}") from exc


def _has_label_file(path: Path) -> bool:
    """Return True if the label file exists (regardless of content size).

    An empty label file still counts as 'annotated' because it means the user
    has intentionally generated a blank label for this image.
    """
    try:
        return path.exists()
    except OSError:
        return False

# Backward compatibility alias
_has_nonempty_file = _has_label_file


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


def _emit_progress(progress: ProgressCallback | None, message: str, current: int, total: int) -> None:
    if progress is None:
        return
    progress(message, current, total)


def format_exception_message(exc: BaseException) -> str:
    detail = str(exc).strip()
    if detail:
        return f"{type(exc).__name__}: {detail}"
    return f"{type(exc).__name__}: 未提供更多错误信息。"


def read_text_file(path: Path, description: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, MemoryError) as exc:
        raise OSError(f"{description}无法读取：{path}\n{format_exception_message(exc)}") from exc


def read_text_lines(path: Path, description: str) -> list[str]:
    return read_text_file(path, description).splitlines()


def _check_image_pixel_budget(image_path: Path, width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError(f"图片尺寸无效：{image_path} ({width}x{height})")
    pixels = width * height
    if pixels > MAX_SAFE_IMAGE_PIXELS:
        raise MemoryError(
            f"图片分辨率过大，已阻止加载以避免内存溢出：{image_path}\n"
            f"当前尺寸：{width}x{height}，像素数：{pixels:,}，上限：{MAX_SAFE_IMAGE_PIXELS:,}"
        )


def _inspect_image_size(image_path: Path) -> tuple[int, int] | None:
    reader = QImageReader(str(image_path))
    size = reader.size()
    if not size.isValid():
        return None
    return size.width(), size.height()


def load_rgb_image(image_path: Path) -> tuple[np.ndarray, tuple[int, int]]:
    if not safe_exists(image_path):
        raise FileNotFoundError(f"图片不存在：{image_path}")

    inspected_size = _inspect_image_size(image_path)
    if inspected_size is not None:
        _check_image_pixel_budget(image_path, inspected_size[0], inspected_size[1])

    try:
        raw = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    except (cv2.error, OSError, MemoryError) as exc:
        raise RuntimeError(f"图片解码失败：{image_path}\n{format_exception_message(exc)}") from exc
    if raw is None or raw.size == 0:
        raise ValueError(f"无法读取图片内容：{image_path}")

    height, width = raw.shape[:2]
    _check_image_pixel_budget(image_path, width, height)

    try:
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    except (cv2.error, MemoryError) as exc:
        raise RuntimeError(f"图片颜色转换失败：{image_path}\n{format_exception_message(exc)}") from exc
    return rgb, (width, height)


def load_dataset_records(
    images_dir: Path,
    labels_dir: Path,
    progress: ProgressCallback | None = None,
    progress_message: str | None = None,
) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    if not safe_exists(images_dir):
        return records
    image_paths = _iter_directory(images_dir, "图片目录")
    total = len(image_paths)
    message = progress_message or f"正在扫描图片：{images_dir.name}"
    if total == 0:
        _emit_progress(progress, message, 0, 0)
        return records
    for index, image_path in enumerate(image_paths, start=1):
        try:
            is_file = image_path.is_file()
        except OSError:
            _emit_progress(progress, message, index, total)
            continue
        if is_file and supported_image(image_path):
            label_path = labels_dir / f"{image_path.stem}.txt"
            records.append(ImageRecord(image_path=image_path, label_path=label_path, annotated=_has_nonempty_file(label_path)))
        _emit_progress(progress, message, index, total)
    return records


def resolve_dataset_roots_from_image_set(images_dir: Path) -> tuple[Path, Path, Path, str]:
    images_dir = ensure_directory(images_dir, "图片目录")
    images_root = images_dir.parent
    if images_root.name.lower() != "images":
        raise ValueError("所选目录必须是 dataset/images 下的图片集目录，例如 dataset/images/train")
    dataset_root = images_root.parent
    labels_root = dataset_root / "labels"
    split_name = images_dir.name
    labels_dir = labels_root / split_name
    ensure_directory(labels_dir, "对应标签集目录")
    return dataset_root, images_root, labels_root, split_name


def discover_image_sets(images_root: Path, labels_root: Path) -> list[tuple[str, Path, Path]]:
    images_root = ensure_directory(images_root, "图片根目录")
    labels_root = ensure_directory(labels_root, "标签根目录")
    if images_root.name.lower() != "images":
        raise FileNotFoundError(f"图片根目录不存在或目录名不是 images：{images_root}")
    if labels_root.name.lower() != "labels":
        raise FileNotFoundError(f"标签根目录不存在或目录名不是 labels：{labels_root}")

    image_sets: list[tuple[str, Path, Path]] = []
    for images_dir in _iter_directory(images_root, "图片根目录"):
        if not safe_is_dir(images_dir):
            continue
        labels_dir = labels_root / images_dir.name
        if not safe_is_dir(labels_dir):
            raise FileNotFoundError(f"图片集 {images_dir.name} 缺少对应标签集目录：{labels_dir}")
        image_sets.append((images_dir.name, images_dir, labels_dir))
    if not image_sets:
        raise FileNotFoundError(f"未在 {images_root} 下找到任何图片集目录")
    return image_sets


def _has_supported_images(path: Path) -> bool:
    for child in _iter_directory(path, "图片目录"):
        try:
            if child.is_file() and supported_image(child):
                return True
        except OSError:
            continue
    return False


def _subdirectories(path: Path, description: str) -> list[Path]:
    return [child for child in _iter_directory(path, description) if safe_is_dataset_child_dir(child)]


def detect_dataset_layout(images_root: Path, labels_root: Path) -> str:
    images_root = ensure_directory(images_root, "图片根目录")
    labels_root = ensure_directory(labels_root, "标签根目录")
    if images_root.name.lower() != "images":
        raise FileNotFoundError(f"图片根目录不存在或目录名不是 images：{images_root}")
    if labels_root.name.lower() != "labels":
        raise FileNotFoundError(f"标签根目录不存在或目录名不是 labels：{labels_root}")

    image_dirs = _subdirectories(images_root, "图片根目录")
    label_dirs = _subdirectories(labels_root, "标签根目录")
    has_root_images = _has_supported_images(images_root)

    if has_root_images and image_dirs:
        raise ValueError(f"图片根目录结构混合，不能同时包含图片文件与图片集子目录：{images_root}")
    if label_dirs and not image_dirs and not has_root_images:
        raise ValueError(f"图片根目录与标签根目录结构不匹配：{images_root}")

    if image_dirs:
        for images_dir in image_dirs:
            labels_dir = labels_root / images_dir.name
            if not safe_is_dir(labels_dir):
                raise FileNotFoundError(f"图片集 {images_dir.name} 缺少对应标签集目录：{labels_dir}")
        return DATASET_LAYOUT_SPLIT
    return DATASET_LAYOUT_FLAT


def resolve_dataset_roots_from_path(selected_path: Path) -> DatasetResolution:
    selected_path = ensure_directory(selected_path, "数据集路径")

    if safe_is_dir(selected_path / "images") and safe_is_dir(selected_path / "labels"):
        dataset_root = selected_path
        images_root = dataset_root / "images"
        labels_root = dataset_root / "labels"
        layout_mode = detect_dataset_layout(images_root, labels_root)
        active_set_name = ROOT_IMAGE_SET_NAME if layout_mode == DATASET_LAYOUT_FLAT else discover_image_sets(images_root, labels_root)[0][0]
        return DatasetResolution(dataset_root, images_root, labels_root, active_set_name, layout_mode)

    if selected_path.name.lower() == "images":
        dataset_root = selected_path.parent
        images_root = selected_path
        labels_root = dataset_root / "labels"
        layout_mode = detect_dataset_layout(images_root, labels_root)
        active_set_name = ROOT_IMAGE_SET_NAME if layout_mode == DATASET_LAYOUT_FLAT else discover_image_sets(images_root, labels_root)[0][0]
        return DatasetResolution(dataset_root, images_root, labels_root, active_set_name, layout_mode)

    images_root = selected_path.parent
    if images_root.name.lower() != "images":
        raise ValueError("所选目录必须是 dataset 根目录、dataset/images 或 dataset/images/<split>，且要符合分集或平铺结构。")
    dataset_root = images_root.parent
    labels_root = dataset_root / "labels"
    layout_mode = detect_dataset_layout(images_root, labels_root)
    if layout_mode != DATASET_LAYOUT_SPLIT:
        raise ValueError(f"所选目录不是 dataset/images/<split> 形式的图片集：{selected_path}")
    labels_dir = labels_root / selected_path.name
    ensure_directory(labels_dir, "对应标签集目录")
    return DatasetResolution(dataset_root, images_root, labels_root, selected_path.name, DATASET_LAYOUT_SPLIT)


def discover_image_sets(images_root: Path, labels_root: Path) -> list[tuple[str, Path, Path]]:
    layout_mode = detect_dataset_layout(images_root, labels_root)
    image_sets: list[tuple[str, Path, Path]] = []
    if layout_mode == DATASET_LAYOUT_FLAT:
        image_sets.append((ROOT_IMAGE_SET_NAME, images_root, labels_root))
    else:
        for images_dir in _iter_directory(images_root, "图片根目录"):
            if not safe_is_dir(images_dir):
                continue
            labels_dir = labels_root / images_dir.name
            if not safe_is_dir(labels_dir):
                raise FileNotFoundError(f"图片集 {images_dir.name} 缺少对应标签集目录：{labels_dir}")
            image_sets.append((images_dir.name, images_dir, labels_dir))
    if not image_sets:
        raise FileNotFoundError(f"未在 {images_root} 下找到任何可加载的图片集")
    return image_sets


def ensure_label_path(images_dir: Path, labels_dir: Path, image_path: Path) -> Path:
    return labels_dir / (image_path.stem + ".txt")


def detect_dataset_annotation_type(
    labels_dir: Path,
    progress: ProgressCallback | None = None,
    progress_message: str | None = None,
) -> tuple[AnnotationType | None, bool]:
    found_types: set[AnnotationType] = set()
    first_found: AnnotationType | None = None
    if not safe_exists(labels_dir):
        return None, False
    label_paths = _iter_directory(labels_dir, "标签目录")
    total = len(label_paths)
    message = progress_message or f"正在检测标注类型：{labels_dir.name}"
    if total == 0:
        _emit_progress(progress, message, 0, 0)
        return None, False
    for index, label_path in enumerate(label_paths, start=1):
        try:
            if not label_path.is_file() or label_path.suffix.lower() != ".txt":
                _emit_progress(progress, message, index, total)
                continue
            for raw_line in read_text_lines(label_path, "标签文件"):
                line = raw_line.strip()
                if not line:
                    continue
                ann_type = infer_annotation_type(line.split())
                if ann_type is not None:
                    found_types.add(ann_type)
                    if first_found is None:
                        first_found = ann_type
                break
        except (OSError, UnicodeError, MemoryError):
            _emit_progress(progress, message, index, total)
            continue
        _emit_progress(progress, message, index, total)
    return first_found, len(found_types) > 1


def collect_label_class_ids(
    labels_dir: Path,
    progress: ProgressCallback | None = None,
    progress_message: str | None = None,
) -> list[int]:
    class_ids: set[int] = set()
    if not safe_exists(labels_dir):
        return []
    label_paths = _iter_directory(labels_dir, "标签目录")
    total = len(label_paths)
    message = progress_message or f"正在统计类别 ID：{labels_dir.name}"
    if total == 0:
        _emit_progress(progress, message, 0, 0)
        return []
    for index, label_path in enumerate(label_paths, start=1):
        try:
            if not label_path.is_file() or label_path.suffix.lower() != ".txt":
                _emit_progress(progress, message, index, total)
                continue
            for raw_line in read_text_lines(label_path, "标签文件"):
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                try:
                    class_ids.add(int(float(parts[0])))
                except (IndexError, ValueError):
                    continue
        except (OSError, UnicodeError, MemoryError):
            _emit_progress(progress, message, index, total)
            continue
        _emit_progress(progress, message, index, total)
    return sorted(class_ids)


def inspect_dataset_keypoint_count(
    label_dirs: list[Path],
    progress: ProgressCallback | None = None,
    progress_message: str | None = None,
) -> tuple[int, bool, str]:
    expected_type: AnnotationType | None = None
    expected_pose_keypoints = 0
    found_nonempty = False
    total_dirs = len(label_dirs)

    if total_dirs == 0:
        _emit_progress(progress, progress_message or "正在检查关键点数量", 0, 0)
        return 0, True, "当前数据集没有合法非空标签，请先设置关键点数量。"

    for dir_index, labels_dir in enumerate(label_dirs, start=1):
        dir_message = progress_message or f"正在检查关键点数量：{labels_dir.name}"
        if not safe_exists(labels_dir):
            _emit_progress(progress, dir_message, dir_index, total_dirs)
            continue
        label_paths = _iter_directory(labels_dir, "标签目录")
        label_total = len(label_paths)
        if label_total == 0:
            _emit_progress(progress, dir_message, dir_index, total_dirs)
            continue
        for label_index, label_path in enumerate(label_paths, start=1):
            try:
                if not label_path.is_file() or label_path.suffix.lower() != ".txt":
                    _emit_progress(progress, dir_message, label_index, label_total)
                    continue
                lines = read_text_lines(label_path, "标签文件")
            except (OSError, UnicodeError, MemoryError) as exc:
                return 0, True, f"标签文件无法读取：{label_path}\n{format_exception_message(exc)}"

            for index, raw_line in enumerate(lines, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                found_nonempty = True
                parts = line.split()
                ann_type = infer_annotation_type(parts)
                if ann_type is None:
                    return 0, True, f"非空标签格式无法识别：{label_path.name} 第 {index} 行"

                pose_keypoints = 0
                if ann_type == AnnotationType.POSE:
                    pose_keypoints = (len(parts) - 5) // 3

                if expected_type is None:
                    expected_type = ann_type
                    expected_pose_keypoints = pose_keypoints
                    continue

                if ann_type != expected_type:
                    return 0, True, "检测到非空标签数据格式不一致，请手动设置关键点数量。"
                if ann_type == AnnotationType.POSE and pose_keypoints != expected_pose_keypoints:
                    return 0, True, "检测到姿态标签中的关键点数量不一致，请手动设置关键点数量。"
            _emit_progress(progress, dir_message, label_index, label_total)
        _emit_progress(progress, dir_message, label_total, label_total)

    if not found_nonempty:
        return 0, True, "当前数据集没有合法非空标签，请先设置关键点数量。"
    return expected_pose_keypoints, False, ""


def parse_yolo_label_file(
    label_path: Path,
    image_size: tuple[int, int],
    classes: list[ClassDef],
) -> tuple[AnnotationType | None, list[Annotation], list[str]]:
    issues: list[str] = []
    annotations: list[Annotation] = []
    ann_type: AnnotationType | None = None
    if not safe_exists(label_path):
        return ann_type, annotations, issues

    width, height = image_size
    class_ids = {item.class_id for item in classes}
    try:
        lines = read_text_lines(label_path, "标签文件")
    except (OSError, UnicodeError, MemoryError) as exc:
        issues.append(f"标签文件无法读取：{format_exception_message(exc)}")
        return ann_type, annotations, issues

    for index, raw_line in enumerate(lines, start=1):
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
