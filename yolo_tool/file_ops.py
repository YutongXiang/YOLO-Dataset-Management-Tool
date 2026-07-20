from __future__ import annotations

from collections import Counter
import shutil
from pathlib import Path

from .yolo_io import (
    DATASET_LAYOUT_FLAT,
    DATASET_LAYOUT_SPLIT,
    ROOT_IMAGE_SET_NAME,
    detect_dataset_layout,
    discover_image_sets,
    resolve_dataset_roots_from_path,
    supported_image,
)


def delete_bound_pair(image_path: Path | None = None, label_path: Path | None = None) -> list[Path]:
    deleted: list[Path] = []
    for candidate in [image_path, label_path]:
        if candidate and candidate.exists():
            candidate.unlink()
            deleted.append(candidate)
    return deleted


def copy_or_move_pairs(
    image_paths: list[Path],
    labels_dir: Path,
    target_images_dir: Path,
    target_labels_dir: Path,
    move: bool,
) -> list[str]:
    target_images_dir.mkdir(parents=True, exist_ok=True)
    target_labels_dir.mkdir(parents=True, exist_ok=True)
    logs: list[str] = []
    for image_path in image_paths:
        if not supported_image(image_path):
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        dest_image = target_images_dir / image_path.name
        dest_label = target_labels_dir / f"{image_path.stem}.txt"
        action = shutil.move if move else shutil.copy2
        action(str(image_path), str(dest_image))
        logs.append(f"{'移动' if move else '复制'}图片: {image_path.name}")
        if label_path.exists():
            action(str(label_path), str(dest_label))
            logs.append(f"{'移动' if move else '复制'}标签: {label_path.name}")
    return logs


def copy_or_move_image_sets(
    set_names: list[str],
    images_root: Path,
    labels_root: Path,
    target_root: Path,
    move: bool,
) -> list[str]:
    target_images_root = target_root / "images"
    target_labels_root = target_root / "labels"
    target_images_root.mkdir(parents=True, exist_ok=True)
    target_labels_root.mkdir(parents=True, exist_ok=True)

    logs: list[str] = []
    action = shutil.move if move else shutil.copytree
    for set_name in set_names:
        source_images = images_root / set_name
        source_labels = labels_root / set_name
        target_images = target_images_root / set_name
        target_labels = target_labels_root / set_name
        if not source_images.exists() or not source_labels.exists():
            raise FileNotFoundError(f"图片集或标签集不存在：{set_name}")
        if target_images.exists() or target_labels.exists():
            raise FileExistsError(f"目标数据集中已存在同名图片集：{set_name}")
        if move:
            shutil.move(str(source_images), str(target_images))
            shutil.move(str(source_labels), str(target_labels))
        else:
            shutil.copytree(str(source_images), str(target_images))
            shutil.copytree(str(source_labels), str(target_labels))
        logs.append(f"{'移动' if move else '复制'}图片集：{set_name}")
    return logs


def batch_rename_pairs(
    image_paths: list[Path],
    labels_dir: Path,
    prefix: str,
    start_index: int = 1,
) -> list[str]:
    logs: list[str] = []
    for offset, image_path in enumerate(sorted(image_paths), start=start_index):
        new_stem = f"{prefix}_{offset:04d}"
        new_image = image_path.with_name(new_stem + image_path.suffix.lower())
        label_path = labels_dir / f"{image_path.stem}.txt"
        new_label = labels_dir / f"{new_stem}.txt"
        image_path.rename(new_image)
        logs.append(f"重命名图片: {image_path.name} -> {new_image.name}")
        if label_path.exists():
            label_path.rename(new_label)
            logs.append(f"重命名标签: {label_path.name} -> {new_label.name}")
    return logs


def batch_rename_image_sets(
    set_names: list[str],
    images_root: Path,
    labels_root: Path,
    prefix: str,
    start_index: int = 1,
) -> list[str]:
    logs: list[str] = []
    ordered = sorted(set_names)
    temp_pairs: list[tuple[Path, Path, Path, Path, str, str]] = []

    for offset, set_name in enumerate(ordered, start=start_index):
        new_name = f"{prefix}_{offset:04d}"
        source_images = images_root / set_name
        source_labels = labels_root / set_name
        target_images = images_root / new_name
        target_labels = labels_root / new_name
        if not source_images.exists() or not source_labels.exists():
            raise FileNotFoundError(f"图片集或标签集不存在：{set_name}")
        if target_images.exists() or target_labels.exists():
            raise FileExistsError(f"目标图片集名称已存在：{new_name}")
        temp_images = images_root / f"__renaming__{set_name}"
        temp_labels = labels_root / f"__renaming__{set_name}"
        source_images.rename(temp_images)
        source_labels.rename(temp_labels)
        temp_pairs.append((temp_images, temp_labels, target_images, target_labels, set_name, new_name))

    for temp_images, temp_labels, target_images, target_labels, old_name, new_name in temp_pairs:
        temp_images.rename(target_images)
        temp_labels.rename(target_labels)
        logs.append(f"重命名图片集：{old_name} -> {new_name}")
    return logs


def split_dataset(
    image_paths: list[Path],
    labels_dir: Path,
    output_root: Path,
    train_ratio: float,
    val_ratio: float,
) -> list[str]:
    logs: list[str] = []
    ordered = sorted(image_paths)
    total = len(ordered)
    total_ratio = train_ratio + val_ratio
    train_end = int(total * (train_ratio / total_ratio)) if total_ratio > 0 else 0
    groups = {
        "train": ordered[:train_end],
        "val": ordered[train_end:],
    }
    for group_name, group_paths in groups.items():
        group_images = output_root / group_name / "images"
        group_labels = output_root / group_name / "labels"
        group_images.mkdir(parents=True, exist_ok=True)
        group_labels.mkdir(parents=True, exist_ok=True)
        for image_path in group_paths:
            shutil.copy2(str(image_path), str(group_images / image_path.name))
            label_path = labels_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                shutil.copy2(str(label_path), str(group_labels / label_path.name))
        logs.append(f"{group_name} 集合导出 {len(group_paths)} 项")
    return logs


def split_image_sets(
    set_names: list[str],
    images_root: Path,
    labels_root: Path,
    output_root: Path,
    train_ratio: float,
    val_ratio: float,
) -> list[str]:
    all_images: list[Path] = []
    image_to_labels_dir: dict[Path, Path] = {}
    for set_name in sorted(set_names):
        source_images = images_root / set_name
        source_labels = labels_root / set_name
        if not source_images.exists() or not source_labels.exists():
            raise FileNotFoundError(f"图片集或标签集不存在：{set_name}")
        for image_path in sorted(source_images.iterdir()):
            if image_path.is_file() and supported_image(image_path):
                all_images.append(image_path)
                image_to_labels_dir[image_path] = source_labels

    logs: list[str] = []
    ordered = sorted(all_images)
    total = len(ordered)
    total_ratio = train_ratio + val_ratio
    train_end = int(total * (train_ratio / total_ratio)) if total_ratio > 0 else 0
    groups = {
        "train": ordered[:train_end],
        "val": ordered[train_end:],
    }
    for group_name, group_paths in groups.items():
        group_images = output_root / "images" / group_name
        group_labels = output_root / "labels" / group_name
        group_images.mkdir(parents=True, exist_ok=True)
        group_labels.mkdir(parents=True, exist_ok=True)
        for image_path in group_paths:
            shutil.copy2(str(image_path), str(group_images / image_path.name))
            label_path = image_to_labels_dir[image_path] / f"{image_path.stem}.txt"
            if not label_path.exists():
                raise FileNotFoundError(f"缺少对应标签文件：{label_path}")
            shutil.copy2(str(label_path), str(group_labels / label_path.name))
        logs.append(f"{group_name} 集合导出 {len(group_paths)} 项")
    return logs


def merge_datasets(source_roots: list[Path], target_root: Path, set_names: list[str] | None = None) -> list[str]:
    logs: list[str] = []
    target_images_root = target_root / "images"
    target_labels_root = target_root / "labels"
    target_images_root.mkdir(parents=True, exist_ok=True)
    target_labels_root.mkdir(parents=True, exist_ok=True)
    selected_sets = set(set_names or [])
    for source_root in source_roots:
        source_images_root = source_root / "images"
        source_labels_root = source_root / "labels"
        if not source_images_root.exists() or not source_labels_root.exists():
            raise FileNotFoundError(f"数据集结构不完整，缺少 images 或 labels：{source_root}")
        for source_images in sorted(source_images_root.iterdir()):
            if not source_images.is_dir():
                continue
            set_name = source_images.name
            if selected_sets and set_name not in selected_sets:
                continue
            source_labels = source_labels_root / set_name
            if not source_labels.exists() or not source_labels.is_dir():
                raise FileNotFoundError(f"图片集 {set_name} 缺少对应标签集：{source_labels}")
            target_images = target_images_root / set_name
            target_labels = target_labels_root / set_name
            target_images.mkdir(parents=True, exist_ok=True)
            target_labels.mkdir(parents=True, exist_ok=True)
            for image_path in sorted(source_images.iterdir()):
                if not image_path.is_file() or not supported_image(image_path):
                    continue
                dest_image = target_images / image_path.name
                if dest_image.exists():
                    dest_image = target_images / f"{source_root.name}_{image_path.name}"
                shutil.copy2(str(image_path), str(dest_image))
                label_path = source_labels / f"{image_path.stem}.txt"
                if not label_path.exists():
                    raise FileNotFoundError(f"缺少对应标签文件：{label_path}")
                dest_label = target_labels / f"{dest_image.stem}.txt"
                shutil.copy2(str(label_path), str(dest_label))
                logs.append(f"合并图片集 {set_name}：{dest_image.name}")
        if selected_sets:
            missing = [name for name in selected_sets if not (source_images_root / name).exists() or not (source_labels_root / name).exists()]
            if missing:
                raise FileNotFoundError(f"源数据集 {source_root} 缺少图片集或标签集：{', '.join(missing)}")
    return logs


def _layout_label(layout_mode: str) -> str:
    return "dataset/images + dataset/labels" if layout_mode == DATASET_LAYOUT_FLAT else "dataset/images/<split> + dataset/labels/<split>"


def _iter_image_files(images_dir: Path) -> list[Path]:
    image_files: list[Path] = []
    for image_path in sorted(images_dir.iterdir()):
        if image_path.is_file() and supported_image(image_path):
            image_files.append(image_path)
    return image_files


def _resolve_target_layout(target_root: Path, source_layout_mode: str) -> tuple[str, Path, Path]:
    target_images_root = target_root / "images"
    target_labels_root = target_root / "labels"
    has_images_root = target_images_root.exists()
    has_labels_root = target_labels_root.exists()

    if has_images_root or has_labels_root:
        if not has_images_root or not has_labels_root:
            raise FileNotFoundError(f"目标数据集结构不完整，缺少 images 或 labels：{target_root}")
        target_layout_mode = detect_dataset_layout(target_images_root, target_labels_root)
        if target_layout_mode != source_layout_mode:
            raise ValueError(
                f"目标数据集结构为 {_layout_label(target_layout_mode)}，"
                f"与当前数据集结构 {_layout_label(source_layout_mode)} 不一致。"
            )
        return target_layout_mode, target_images_root, target_labels_root

    return source_layout_mode, target_images_root, target_labels_root


def copy_or_move_pairs(
    image_paths: list[Path],
    labels_dir: Path,
    target_images_dir: Path,
    target_labels_dir: Path,
    move: bool,
) -> list[str]:
    valid_images = [image_path for image_path in image_paths if supported_image(image_path)]
    label_paths_by_image = {image_path: labels_dir / f"{image_path.stem}.txt" for image_path in valid_images}
    has_labels_to_copy = any(label_path.exists() for label_path in label_paths_by_image.values())

    for image_path in valid_images:
        label_path = label_paths_by_image[image_path]
        dest_image = target_images_dir / image_path.name
        dest_label = target_labels_dir / f"{image_path.stem}.txt"
        if dest_image.exists():
            raise FileExistsError(f"目标图片已存在：{dest_image}")
        if label_path.exists() and dest_label.exists():
            raise FileExistsError(f"目标标签已存在：{dest_label}")

    if not valid_images:
        return []

    logs: list[str] = []
    target_images_dir.mkdir(parents=True, exist_ok=True)
    if has_labels_to_copy:
        target_labels_dir.mkdir(parents=True, exist_ok=True)
    for image_path in image_paths:
        if not supported_image(image_path):
            continue
        label_path = label_paths_by_image[image_path]
        dest_image = target_images_dir / image_path.name
        dest_label = target_labels_dir / f"{image_path.stem}.txt"
        action = shutil.move if move else shutil.copy2
        action(str(image_path), str(dest_image))
        logs.append(f"{'移动' if move else '复制'}图片: {image_path.name}")
        if label_path.exists():
            action(str(label_path), str(dest_label))
            logs.append(f"{'移动' if move else '复制'}标签: {label_path.name}")
    return logs


def copy_or_move_image_sets(
    set_names: list[str],
    image_sets: dict[str, tuple[Path, Path]],
    target_root: Path,
    move: bool,
    source_layout_mode: str,
) -> list[str]:
    target_layout_mode, target_images_root, target_labels_root = _resolve_target_layout(target_root, source_layout_mode)
    logs: list[str] = []

    if source_layout_mode == DATASET_LAYOUT_FLAT:
        if set_names != [ROOT_IMAGE_SET_NAME]:
            raise ValueError("平铺结构只包含一个图片集，不能按多个图片集执行复制或移动。")
        if target_layout_mode != DATASET_LAYOUT_FLAT:
            raise ValueError("平铺结构数据集只能复制或移动到同为平铺结构的目标数据集。")
        source_images, source_labels = image_sets[ROOT_IMAGE_SET_NAME]
        logs.extend(copy_or_move_pairs(_iter_image_files(source_images), source_labels, target_images_root, target_labels_root, move))
        return logs

    transfer_plan: list[tuple[str, Path, Path, Path, Path]] = []
    for set_name in set_names:
        if set_name not in image_sets:
            raise FileNotFoundError(f"图片集或标签集不存在：{set_name}")
        source_images, source_labels = image_sets[set_name]
        target_images = target_images_root / set_name
        target_labels = target_labels_root / set_name
        if target_images.exists() or target_labels.exists():
            raise FileExistsError(f"目标数据集中已存在同名图片集：{set_name}")
        transfer_plan.append((set_name, source_images, source_labels, target_images, target_labels))

    if not transfer_plan:
        return logs

    target_images_root.mkdir(parents=True, exist_ok=True)
    target_labels_root.mkdir(parents=True, exist_ok=True)
    for set_name, source_images, source_labels, target_images, target_labels in transfer_plan:
        if move:
            shutil.move(str(source_images), str(target_images))
            shutil.move(str(source_labels), str(target_labels))
        else:
            shutil.copytree(str(source_images), str(target_images))
            shutil.copytree(str(source_labels), str(target_labels))
        logs.append(f"{'移动' if move else '复制'}图片集：{set_name}")
    return logs


def split_image_sets(
    set_names: list[str],
    image_sets: dict[str, tuple[Path, Path]],
    output_root: Path,
    train_ratio: float,
    val_ratio: float,
) -> list[str]:
    all_images: list[Path] = []
    image_to_labels_dir: dict[Path, Path] = {}
    for set_name in sorted(set_names):
        if set_name not in image_sets:
            raise FileNotFoundError(f"图片集或标签集不存在：{set_name}")
        source_images, source_labels = image_sets[set_name]
        for image_path in _iter_image_files(source_images):
            all_images.append(image_path)
            image_to_labels_dir[image_path] = source_labels

    logs: list[str] = []
    ordered = sorted(all_images)
    total = len(ordered)
    total_ratio = train_ratio + val_ratio
    train_end = int(total * (train_ratio / total_ratio)) if total_ratio > 0 else 0
    groups = {
        "train": ordered[:train_end],
        "val": ordered[train_end:],
    }
    for group_name, group_paths in groups.items():
        group_images = output_root / "images" / group_name
        group_labels = output_root / "labels" / group_name
        group_images.mkdir(parents=True, exist_ok=True)
        group_labels.mkdir(parents=True, exist_ok=True)
        for image_path in group_paths:
            shutil.copy2(str(image_path), str(group_images / image_path.name))
            label_path = image_to_labels_dir[image_path] / f"{image_path.stem}.txt"
            if not label_path.exists():
                raise FileNotFoundError(f"缺少对应标签文件：{label_path}")
            shutil.copy2(str(label_path), str(group_labels / label_path.name))
        logs.append(f"{group_name} 集合导出 {len(group_paths)} 项")
    return logs


def merge_datasets(
    source_roots: list[Path],
    target_root: Path,
    set_names: list[str] | None = None,
    expected_layout_mode: str = DATASET_LAYOUT_SPLIT,
) -> list[str]:
    target_layout_mode, target_images_root, target_labels_root = _resolve_target_layout(target_root, expected_layout_mode)
    selected_sets = set(set_names or [])
    logs: list[str] = []

    for source_root in source_roots:
        resolution = resolve_dataset_roots_from_path(source_root)
        if resolution.layout_mode != expected_layout_mode:
            raise ValueError(
                f"源数据集 {source_root} 的结构为 {_layout_label(resolution.layout_mode)}，"
                f"与当前数据集结构 {_layout_label(expected_layout_mode)} 不一致。"
            )
        source_image_sets = {name: (img_dir, lbl_dir) for name, img_dir, lbl_dir in discover_image_sets(resolution.images_root, resolution.labels_root)}

        if expected_layout_mode == DATASET_LAYOUT_FLAT:
            if selected_sets and ROOT_IMAGE_SET_NAME not in selected_sets:
                raise FileNotFoundError("当前平铺数据集只包含一个图片集。")
            source_images, source_labels = source_image_sets[ROOT_IMAGE_SET_NAME]
            image_files = _iter_image_files(source_images)
            for image_path in image_files:
                label_path = source_labels / f"{image_path.stem}.txt"
                if not label_path.exists():
                    raise FileNotFoundError(f"缺少对应标签文件：{label_path}")
            if not image_files:
                continue
            target_images_root.mkdir(parents=True, exist_ok=True)
            if any((source_labels / f"{image_path.stem}.txt").exists() for image_path in image_files):
                target_labels_root.mkdir(parents=True, exist_ok=True)
            for image_path in image_files:
                dest_image = target_images_root / image_path.name
                if dest_image.exists():
                    dest_image = target_images_root / f"{resolution.dataset_root.name}_{image_path.name}"
                shutil.copy2(str(image_path), str(dest_image))
                label_path = source_labels / f"{image_path.stem}.txt"
                dest_label = target_labels_root / f"{dest_image.stem}.txt"
                shutil.copy2(str(label_path), str(dest_label))
                logs.append(f"合并图片集：{dest_image.name}")
            continue

        required_sets = sorted(selected_sets) if selected_sets else sorted(source_image_sets)
        missing = [name for name in required_sets if name not in source_image_sets]
        if missing:
            raise FileNotFoundError(f"源数据集 {source_root} 缺少图片集或标签集：{', '.join(missing)}")
        for set_name in required_sets:
            source_images, source_labels = source_image_sets[set_name]
            target_images = target_images_root / set_name
            target_labels = target_labels_root / set_name
            image_files = _iter_image_files(source_images)
            for image_path in image_files:
                label_path = source_labels / f"{image_path.stem}.txt"
                if not label_path.exists():
                    raise FileNotFoundError(f"缺少对应标签文件：{label_path}")
            if not image_files:
                continue
            target_images.mkdir(parents=True, exist_ok=True)
            target_labels.mkdir(parents=True, exist_ok=True)
            for image_path in image_files:
                dest_image = target_images / image_path.name
                if dest_image.exists():
                    dest_image = target_images / f"{resolution.dataset_root.name}_{image_path.name}"
                shutil.copy2(str(image_path), str(dest_image))
                label_path = source_labels / f"{image_path.stem}.txt"
                dest_label = target_labels / f"{dest_image.stem}.txt"
                shutil.copy2(str(label_path), str(dest_label))
                logs.append(f"合并图片集 {set_name}：{dest_image.name}")

    return logs


def resolve_target_pair_dirs(target_root: Path, source_layout_mode: str, source_set_name: str) -> tuple[Path, Path]:
    _, target_images_root, target_labels_root = _resolve_target_layout(target_root, source_layout_mode)
    if source_layout_mode == DATASET_LAYOUT_FLAT:
        return target_images_root, target_labels_root

    if source_set_name == ROOT_IMAGE_SET_NAME:
        raise ValueError("分集数据集缺少有效的图片集名称。")

    target_images_dir = target_images_root / source_set_name
    target_labels_dir = target_labels_root / source_set_name
    if not target_images_dir.is_dir() or not target_labels_dir.is_dir():
        raise FileNotFoundError(
            f"目标数据集缺少对应目录：{target_images_dir} 或 {target_labels_dir}"
        )
    return target_images_dir, target_labels_dir


def batch_rename_pairs(
    image_paths: list[Path],
    labels_dir: Path,
    prefix: str,
    start_index: int = 1,
) -> list[str]:
    ordered = sorted(image_paths)
    rename_plan: list[tuple[Path, Path, Path, Path | None]] = []
    for offset, image_path in enumerate(ordered, start=start_index):
        new_stem = f"{prefix}_{offset:04d}"
        source_label = labels_dir / f"{image_path.stem}.txt"
        target_label = labels_dir / f"{new_stem}.txt" if source_label.exists() else None
        rename_plan.append(
            (
                image_path,
                image_path.with_name(new_stem + image_path.suffix.lower()),
                source_label,
                target_label,
            )
        )

    source_images = {source for source, _, _, _ in rename_plan}
    source_labels = {source_label for _, _, source_label, target_label in rename_plan if target_label is not None}
    for _, target_image, _, target_label in rename_plan:
        if target_image.exists() and target_image not in source_images:
            raise FileExistsError(f"目标图片已存在：{target_image}")
        if target_label is not None and target_label.exists() and target_label not in source_labels:
            raise FileExistsError(f"目标标签已存在：{target_label}")

    temp_plan: list[tuple[Path, Path, Path | None, Path | None]] = []
    for index, (source_image, target_image, source_label, target_label) in enumerate(rename_plan, start=1):
        temp_image = source_image.with_name(f"__renaming__{index:04d}__{source_image.name}")
        source_image.rename(temp_image)
        temp_label: Path | None = None
        if target_label is not None and source_label.exists():
            temp_label = source_label.with_name(f"__renaming__{index:04d}__{source_label.name}")
            source_label.rename(temp_label)
        temp_plan.append((temp_image, target_image, temp_label, target_label))

    for temp_image, target_image, temp_label, target_label in temp_plan:
        temp_image.rename(target_image)
        if temp_label is not None and target_label is not None:
            temp_label.rename(target_label)

    logs: list[str] = []
    for source_image, target_image, source_label, target_label in rename_plan:
        logs.append(f"重命名图片: {source_image.name} -> {target_image.name}")
        if target_label is not None:
            logs.append(f"重命名标签: {source_label.name} -> {target_label.name}")
    return logs


def _load_label_class_counter(label_path: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    if not label_path.exists():
        return counts
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        try:
            class_id = int(float(parts[0]))
        except (IndexError, ValueError) as exc:
            raise ValueError(f"标签文件格式无法识别：{label_path}") from exc
        counts[class_id] += 1
    return counts


def _record_assignment_priority(
    record: tuple[Path, Path, Counter[int]],
    remaining_by_class: dict[int, set[int]],
) -> tuple[float, int, int, str]:
    image_path, _, class_counts = record
    if not class_counts:
        return (float("inf"), 0, 0, image_path.name.lower())
    rarest_remaining = min(len(remaining_by_class[class_id]) for class_id in class_counts)
    return (
        float(rarest_remaining),
        -len(class_counts),
        -sum(class_counts.values()),
        image_path.name.lower(),
    )


def _normalized_train_ratio(train_ratio: float, val_ratio: float) -> float:
    total = float(train_ratio) + float(val_ratio)
    if total <= 0:
        raise ValueError("训练集与验证集比例之和必须大于 0。")
    if total > 1.0:
        raise ValueError("训练集与验证集比例之和不能大于 1。")
    return float(train_ratio) / total


def _balanced_split_records(
    image_entries: list[tuple[Path, Path]],
    train_ratio: float,
    val_ratio: float,
) -> dict[str, list[tuple[Path, Path]]]:
    normalized_train = _normalized_train_ratio(train_ratio, val_ratio)
    total_images = len(image_entries)
    if total_images == 0:
        return {"train": [], "val": []}

    normalized_val = 1.0 - normalized_train
    records: list[tuple[Path, Path, Counter[int]]] = []
    total_class_counts: Counter[int] = Counter()
    total_class_image_counts: Counter[int] = Counter()
    for image_path, labels_dir in sorted(image_entries):
        label_path = labels_dir / f"{image_path.stem}.txt"
        class_counts = _load_label_class_counter(label_path)
        total_class_counts.update(class_counts)
        total_class_image_counts.update(class_counts.keys())
        records.append((image_path, labels_dir, class_counts))

    target_train_images = round(total_images * normalized_train)
    split_targets = {"train": target_train_images, "val": total_images - target_train_images}
    split_remaining = dict(split_targets)
    desired_image_counts = {
        "train": {class_id: count * normalized_train for class_id, count in total_class_image_counts.items()},
        "val": {class_id: count * normalized_val for class_id, count in total_class_image_counts.items()},
    }
    desired_label_counts = {
        "train": {class_id: count * normalized_train for class_id, count in total_class_counts.items()},
        "val": {class_id: count * normalized_val for class_id, count in total_class_counts.items()},
    }
    remaining_by_class: dict[int, set[int]] = {}
    for index, (_, _, class_counts) in enumerate(records):
        for class_id in class_counts:
            remaining_by_class.setdefault(class_id, set()).add(index)

    assignments: dict[str, list[tuple[Path, Path]]] = {"train": [], "val": []}
    unassigned = set(range(len(records)))

    def choose_split(class_counts: Counter[int]) -> str:
        available = [split_name for split_name in ("train", "val") if split_remaining[split_name] > 0]
        if not available:
            raise ValueError("训练集与验证集容量分配失败。")
        if not class_counts:
            return max(
                available,
                key=lambda split_name: (
                    split_remaining[split_name] / max(1, split_targets[split_name]),
                    split_remaining[split_name],
                    split_name == "train",
                ),
            )

        best_split = available[0]
        best_score: tuple[float, float, float, int, int] | None = None
        for split_name in available:
            remaining_capacity = split_remaining[split_name]
            image_need = sum(desired_image_counts[split_name].get(class_id, 0.0) for class_id in class_counts)
            label_need = sum(
                desired_label_counts[split_name].get(class_id, 0.0) * count
                for class_id, count in class_counts.items()
            )
            score = (
                image_need / remaining_capacity,
                label_need / remaining_capacity,
                split_remaining[split_name] / max(1, split_targets[split_name]),
                split_remaining[split_name],
                1 if split_name == "train" else 0,
            )
            if best_score is None or score > best_score:
                best_split = split_name
                best_score = score
        return best_split

    def assign(index: int, split_name: str) -> None:
        image_path, labels_dir, class_counts = records[index]
        assignments[split_name].append((image_path, labels_dir))
        split_remaining[split_name] -= 1
        for class_id, count in class_counts.items():
            desired_image_counts[split_name][class_id] -= 1
            desired_label_counts[split_name][class_id] -= count
            remaining_by_class[class_id].discard(index)
        unassigned.discard(index)

    while True:
        candidate_classes = [class_id for class_id, indices in remaining_by_class.items() if indices]
        if not candidate_classes:
            break
        next_class = min(
            candidate_classes,
            key=lambda class_id: (
                len(remaining_by_class[class_id]),
                -max(desired_image_counts["train"].get(class_id, 0.0), desired_image_counts["val"].get(class_id, 0.0)),
                class_id,
            ),
        )
        candidate_index = min(
            remaining_by_class[next_class],
            key=lambda index: _record_assignment_priority(records[index], remaining_by_class),
        )
        assign(candidate_index, choose_split(records[candidate_index][2]))

    for index in sorted(
        unassigned,
        key=lambda item: _record_assignment_priority(records[item], remaining_by_class),
    ):
        assign(index, choose_split(records[index][2]))

    return assignments


def split_dataset(
    image_paths: list[Path],
    labels_dir: Path,
    output_root: Path,
    train_ratio: float,
    val_ratio: float,
) -> list[str]:
    grouped = _balanced_split_records([(image_path, labels_dir) for image_path in image_paths], train_ratio, val_ratio)
    logs: list[str] = []
    for group_name, entries in grouped.items():
        if not entries:
            continue
        group_images = output_root / "images" / group_name
        group_labels = output_root / "labels" / group_name
        group_images.mkdir(parents=True, exist_ok=True)
        group_labels.mkdir(parents=True, exist_ok=True)
        for image_path, source_labels_dir in entries:
            shutil.copy2(str(image_path), str(group_images / image_path.name))
            label_path = source_labels_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                shutil.copy2(str(label_path), str(group_labels / label_path.name))
        logs.append(f"{group_name} 集合导出 {len(entries)} 项")
    return logs


def split_image_sets(
    set_names: list[str],
    image_sets: dict[str, tuple[Path, Path]],
    output_root: Path,
    train_ratio: float,
    val_ratio: float,
) -> list[str]:
    image_entries: list[tuple[Path, Path]] = []
    for set_name in sorted(set_names):
        if set_name not in image_sets:
            raise FileNotFoundError(f"图片集或标签集不存在：{set_name}")
        source_images, source_labels = image_sets[set_name]
        for image_path in _iter_image_files(source_images):
            image_entries.append((image_path, source_labels))
            label_path = source_labels / f"{image_path.stem}.txt"
            if not label_path.exists():
                raise FileNotFoundError(f"缺少对应标签文件：{label_path}")

    grouped = _balanced_split_records(image_entries, train_ratio, val_ratio)
    logs: list[str] = []
    for group_name, entries in grouped.items():
        if not entries:
            continue
        group_images = output_root / "images" / group_name
        group_labels = output_root / "labels" / group_name
        group_images.mkdir(parents=True, exist_ok=True)
        group_labels.mkdir(parents=True, exist_ok=True)
        for image_path, source_labels_dir in entries:
            shutil.copy2(str(image_path), str(group_images / image_path.name))
            label_path = source_labels_dir / f"{image_path.stem}.txt"
            shutil.copy2(str(label_path), str(group_labels / label_path.name))
        logs.append(f"{group_name} 集合导出 {len(entries)} 项")
    return logs
