from __future__ import annotations

from pathlib import Path

from .models import AnnotationType, ClassDef, ValidationIssue
from .yolo_io import IMAGE_EXTENSIONS, infer_annotation_type, safe_exists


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
        items = sorted(path.iterdir())
    except OSError as exc:
        raise OSError(f"无法读取{description}：{path}\n{exc}") from exc

    result: dict[str, Path] = {}
    for item in items:
        try:
            if item.is_file() and item.suffix.lower() in suffixes:
                result[item.stem] = item
        except OSError:
            continue
    return result


def validate_dataset(
    images_dir: Path,
    labels_dir: Path,
    classes: list[ClassDef],
    pose_keypoints: int,
) -> list[ValidationIssue]:
    result: list[ValidationIssue] = []
    class_ids = {item.class_id for item in classes}
    image_files = _collect_files(images_dir, IMAGE_EXTENSIONS, "图片目录")
    label_files = _collect_files(labels_dir, {".txt"}, "标签目录")

    for stem, image_path in image_files.items():
        if stem not in label_files:
            _append_issue(result, "warning", "missing_label", "图片缺少对应标签文件", image_path)
    for stem, label_path in label_files.items():
        if stem not in image_files:
            _append_issue(result, "error", "missing_image", "标签缺少对应图片文件", label_path)

    for stem, label_path in label_files.items():
        if stem not in image_files:
            continue
        try:
            lines = label_path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            _append_issue(result, "error", "label_read_error", f"标签文件无法读取: {exc}", label_path, image_files[stem])
            continue
        for index, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            ann_type = infer_annotation_type(parts)
            if ann_type is None:
                _append_issue(result, "error", "invalid_format", "标签格式无法识别", label_path, image_files[stem], index)
                continue
            try:
                class_id = int(float(parts[0]))
                numbers = [float(item) for item in parts[1:]]
            except ValueError:
                _append_issue(result, "error", "invalid_number", "标签存在非法数字", label_path, image_files[stem], index)
                continue

            if class_id not in class_ids:
                _append_issue(result, "error", "unknown_class", f"类别 ID {class_id} 不存在", label_path, image_files[stem], index)

            if ann_type == AnnotationType.DETECT:
                cx, cy, bw, bh = numbers
                if not all(0.0 <= item <= 1.0 for item in [cx, cy, bw, bh]) or bw <= 0 or bh <= 0:
                    _append_issue(result, "error", "bbox_out_of_range", "检测框坐标越界或宽高非法", label_path, image_files[stem], index)
            elif ann_type == AnnotationType.SEGMENT:
                if len(numbers) < 6 or len(numbers) % 2 != 0:
                    _append_issue(result, "error", "segment_points", "分割点数量错误", label_path, image_files[stem], index)
                    continue
                if not all(0.0 <= item <= 1.0 for item in numbers):
                    _append_issue(result, "error", "segment_out_of_range", "分割点坐标越界", label_path, image_files[stem], index)
            else:
                if len(numbers) < 4 or (len(numbers) - 4) % 3 != 0:
                    _append_issue(result, "error", "pose_format", "姿态标签格式错误", label_path, image_files[stem], index)
                    continue
                bbox = numbers[:4]
                if not all(0.0 <= item <= 1.0 for item in bbox) or bbox[2] <= 0 or bbox[3] <= 0:
                    _append_issue(result, "error", "pose_bbox", "姿态框坐标越界或宽高非法", label_path, image_files[stem], index)
                point_count = (len(numbers) - 4) // 3
                if point_count != pose_keypoints:
                    _append_issue(
                        result,
                        "error",
                        "pose_kpt_count",
                        f"关键点数量错误，应为 {pose_keypoints} 实际为 {point_count}",
                        label_path,
                        image_files[stem],
                        index,
                    )
                for offset in range(4, len(numbers), 3):
                    px, py, pv = numbers[offset : offset + 3]
                    if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
                        _append_issue(result, "error", "pose_point", "关键点坐标越界", label_path, image_files[stem], index)
                        break
                    if int(pv) not in (0, 1, 2):
                        _append_issue(result, "error", "pose_visibility", "关键点可见性必须为 0/1/2", label_path, image_files[stem], index)
                        break
    return result
