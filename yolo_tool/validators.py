from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2

from .models import AnnotationType, ClassDef, ValidationIssue
from .yolo_io import IMAGE_EXTENSIONS, format_exception_message, infer_annotation_type, read_text_lines, safe_exists

ProgressCallback = Callable[[str, int, int], None]


@dataclass
class ValidationScanResult:
    issues: list[ValidationIssue]
    class_image_counts: dict[int, int]


def _emit_progress(progress: ProgressCallback | None, message: str, current: int, total: int) -> None:
    if progress is None:
        return
    progress(message, current, total)


def _append_issue(
    result: list[ValidationIssue],
    severity: str,
    code: str,
    message: str,
    file_path: Path,
    pair_path: Path | None = None,
    line_no: int = 0,
) -> None:
    result.append(
        ValidationIssue(
            severity=severity,
            code=code,
            message=message,
            file_path=file_path,
            pair_path=pair_path,
            line_no=line_no,
        )
    )


def _collect_files(path: Path, suffixes: set[str], description: str) -> dict[str, Path]:
    if not safe_exists(path):
        return {}
    try:
        with os.scandir(path) as iterator:
            entries = sorted(iterator, key=lambda entry: entry.name)
    except OSError as exc:
        raise OSError(f"Failed to read {description}: {path}\n{exc}") from exc

    result: dict[str, Path] = {}
    for entry in entries:
        try:
            suffix = Path(entry.name).suffix.lower()
            if entry.is_file() and suffix in suffixes:
                result[Path(entry.name).stem] = Path(entry.path)
        except OSError:
            continue
    return result


def _collect_image_class_ids(label_path: Path) -> set[int]:
    try:
        lines = read_text_lines(label_path, "标签文件")
    except (OSError, UnicodeError, MemoryError):
        return set()

    image_class_ids: set[int] = set()
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if infer_annotation_type(parts) is None:
            continue
        try:
            class_id = int(float(parts[0]))
        except ValueError:
            continue
        image_class_ids.add(class_id)
    return image_class_ids


def collect_class_image_counts(
    images_dir: Path,
    labels_dir: Path,
    progress: ProgressCallback | None = None,
    progress_message: str | None = None,
) -> dict[int, int]:
    counts: dict[int, int] = {}
    image_files = _collect_files(images_dir, IMAGE_EXTENSIONS, "images directory")
    label_files = _collect_files(labels_dir, {".txt"}, "labels directory")
    stems = list(image_files.keys())
    total = len(stems)
    message = progress_message or f"正在统计类别图片数：{images_dir.name}"

    if total == 0:
        _emit_progress(progress, message, 0, 0)
        return counts

    for index, stem in enumerate(stems, start=1):
        label_path = label_files.get(stem)
        if label_path is None:
            _emit_progress(progress, message, index, total)
            continue
        for class_id in _collect_image_class_ids(label_path):
            counts[class_id] = counts.get(class_id, 0) + 1
        _emit_progress(progress, message, index, total)
    return counts


def _check_black_image(image_path: Path) -> tuple[bool, str | None]:
    try:
        raw = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    except (cv2.error, OSError, MemoryError) as exc:
        return False, format_exception_message(exc)
    if raw is None or raw.size == 0:
        return False, "图片无法读取或内容为空。"
    try:
        return cv2.countNonZero(raw) == 0, None
    except (cv2.error, MemoryError) as exc:
        return False, format_exception_message(exc)


def _collect_black_image_stems(
    image_files: dict[str, Path],
    progress: ProgressCallback | None = None,
    progress_message: str | None = None,
) -> tuple[set[str], dict[str, str]]:
    if not image_files:
        _emit_progress(progress, progress_message or "正在检查黑图", 0, 0)
        return set(), {}

    stems = list(image_files.keys())
    paths = [image_files[stem] for stem in stems]
    total = len(paths)
    message = progress_message or "正在检查黑图"
    max_workers = min(len(paths), max(1, min(os.cpu_count() or 1, 8)))
    if max_workers <= 1 or len(paths) < 32:
        black_stems: set[str] = set()
        read_errors: dict[str, str] = {}
        for index, (stem, image_path) in enumerate(zip(stems, paths), start=1):
            is_black, error_message = _check_black_image(image_path)
            if error_message:
                read_errors[stem] = error_message
            elif is_black:
                black_stems.add(stem)
            _emit_progress(progress, message, index, total)
        return black_stems, read_errors

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        black_stems: set[str] = set()
        read_errors: dict[str, str] = {}
        black_flags = executor.map(_check_black_image, paths)
        for index, (stem, black_result) in enumerate(zip(stems, black_flags), start=1):
            is_black, error_message = black_result
            if error_message:
                read_errors[stem] = error_message
            elif is_black:
                black_stems.add(stem)
            _emit_progress(progress, message, index, total)
        return black_stems, read_errors


def validate_dataset_with_class_counts(
    images_dir: Path,
    labels_dir: Path,
    classes: list[ClassDef],
    pose_keypoints: int,
    progress: ProgressCallback | None = None,
) -> ValidationScanResult:
    result: list[ValidationIssue] = []
    class_image_counts: dict[int, int] = {}
    class_ids = {item.class_id for item in classes}
    _emit_progress(progress, "正在扫描图片和标签文件...", 0, 0)
    image_files = _collect_files(images_dir, IMAGE_EXTENSIONS, "images directory")
    label_files = _collect_files(labels_dir, {".txt"}, "labels directory")
    black_image_stems, image_read_errors = _collect_black_image_stems(
        image_files,
        progress=progress,
        progress_message="正在检查黑图",
    )

    image_items = list(image_files.items())
    image_total = len(image_items)
    if image_total == 0:
        _emit_progress(progress, "正在检查图片与标签对应关系", 0, 0)
    for index, (stem, image_path) in enumerate(image_items, start=1):
        if stem in image_read_errors:
            _append_issue(result, "error", "image_read_error", f"图片无法读取：{image_read_errors[stem]}", image_path)
        if stem in black_image_stems:
            _append_issue(result, "error", "black_image", "图片为全黑，请检查数据是否损坏或导出异常", image_path)
        if stem not in label_files:
            _append_issue(result, "warning", "missing_label", "图片缺少对应标签文件", image_path)
        _emit_progress(progress, "正在检查图片与标签对应关系", index, image_total)

    label_items = list(label_files.items())
    label_total = len(label_items)
    if label_total == 0:
        _emit_progress(progress, "正在检查孤立标签文件", 0, 0)
    for index, (stem, label_path) in enumerate(label_items, start=1):
        if stem not in image_files:
            _append_issue(result, "error", "missing_image", "标签缺少对应图片文件", label_path)
        _emit_progress(progress, "正在检查孤立标签文件", index, label_total)

    if label_total == 0:
        _emit_progress(progress, "正在校验标签内容", 0, 0)
    for index, (stem, label_path) in enumerate(label_items, start=1):
        image_path = image_files.get(stem)
        if image_path is None:
            _emit_progress(progress, "正在校验标签内容", index, label_total)
            continue
        try:
            lines = read_text_lines(label_path, "标签文件")
        except (OSError, UnicodeError, MemoryError) as exc:
            _append_issue(result, "error", "label_read_error", f"标签文件无法读取: {exc}", label_path, image_path)
            _emit_progress(progress, "正在校验标签内容", index, label_total)
            continue

        image_class_ids: set[int] = set()
        for index, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            ann_type = infer_annotation_type(parts)
            if ann_type is None:
                _append_issue(result, "error", "invalid_format", "标签格式无法识别", label_path, image_path, index)
                continue
            try:
                class_id = int(float(parts[0]))
                numbers = [float(item) for item in parts[1:]]
            except ValueError:
                _append_issue(result, "error", "invalid_number", "标签存在非法数字", label_path, image_path, index)
                continue

            image_class_ids.add(class_id)
            if class_id not in class_ids:
                _append_issue(result, "error", "unknown_class", f"类别 ID {class_id} 不存在", label_path, image_path, index)

            if ann_type == AnnotationType.DETECT:
                cx, cy, bw, bh = numbers
                if not all(0.0 <= item <= 1.0 for item in [cx, cy, bw, bh]) or bw <= 0 or bh <= 0:
                    _append_issue(result, "error", "bbox_out_of_range", "检测框坐标越界或宽高非法", label_path, image_path, index)
            elif ann_type == AnnotationType.SEGMENT:
                if len(numbers) < 6 or len(numbers) % 2 != 0:
                    _append_issue(result, "error", "segment_points", "分割点数量错误", label_path, image_path, index)
                    continue
                if not all(0.0 <= item <= 1.0 for item in numbers):
                    _append_issue(result, "error", "segment_out_of_range", "分割点坐标越界", label_path, image_path, index)
            else:
                if len(numbers) < 4 or (len(numbers) - 4) % 3 != 0:
                    _append_issue(result, "error", "pose_format", "姿态标签格式错误", label_path, image_path, index)
                    continue
                bbox = numbers[:4]
                if not all(0.0 <= item <= 1.0 for item in bbox) or bbox[2] <= 0 or bbox[3] <= 0:
                    _append_issue(result, "error", "pose_bbox", "姿态框坐标越界或宽高非法", label_path, image_path, index)
                point_count = (len(numbers) - 4) // 3
                if point_count != pose_keypoints:
                    _append_issue(
                        result,
                        "error",
                        "pose_kpt_count",
                        f"关键点数量错误，应为 {pose_keypoints} 实际为 {point_count}",
                        label_path,
                        image_path,
                        index,
                    )
                for offset in range(4, len(numbers), 3):
                    px, py, pv = numbers[offset : offset + 3]
                    if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
                        _append_issue(result, "error", "pose_point", "关键点坐标越界", label_path, image_path, index)
                        break
                    if int(pv) not in (0, 1, 2):
                        _append_issue(result, "error", "pose_visibility", "关键点可见性必须为 0/1/2", label_path, image_path, index)
                        break

        for class_id in image_class_ids:
            class_image_counts[class_id] = class_image_counts.get(class_id, 0) + 1
        _emit_progress(progress, "正在校验标签内容", index, label_total)

    return ValidationScanResult(issues=result, class_image_counts=class_image_counts)


def validate_dataset(
    images_dir: Path,
    labels_dir: Path,
    classes: list[ClassDef],
    pose_keypoints: int,
) -> list[ValidationIssue]:
    return validate_dataset_with_class_counts(images_dir, labels_dir, classes, pose_keypoints).issues
