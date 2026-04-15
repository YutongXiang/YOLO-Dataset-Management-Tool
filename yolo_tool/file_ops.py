from __future__ import annotations

import shutil
from pathlib import Path

from .yolo_io import supported_image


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
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    groups = {
        "train": ordered[:train_end],
        "val": ordered[train_end:val_end],
        "test": ordered[val_end:],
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
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    groups = {
        "train": ordered[:train_end],
        "val": ordered[train_end:val_end],
        "test": ordered[val_end:],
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
