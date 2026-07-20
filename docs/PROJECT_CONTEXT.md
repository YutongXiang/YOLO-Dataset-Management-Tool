# Project Context

Last Updated: 2026-07-01

## Project Summary

This repository contains a fully offline YOLO dataset management and annotation desktop tool built with Python, PyQt6, and OpenCV.

Primary goals:
- support YOLOv8 `detect`, `segment`, and `pose`
- provide local dataset browsing, annotation, validation, and file management
- run without any network access
- support packaging as a desktop executable

## Current State

Implemented major areas:
- PyQt6 desktop application entry and main window
- annotation canvas with image pan/zoom and visual rendering
- manual annotation for detect / segment / pose
- local class management with persisted class IDs, names, and colors
- right-side selected-annotation tools now include a click-to-relabel mode for batch class changes across multiple existing annotations
- automatic YOLO label parsing and saving
- per-dataset class configuration prompt when opening a new dataset; blank/cancel falls back to auto-generated classes derived from detected label IDs
- dataset-level keypoint count now comes from the current dataset instead of a global persisted pose setting
- dataset validation, issue table, and per-class image-count report table
- batch data tools in the right panel, including **生成空标签** for creating empty label files on selected images
- copy/move/export now work on selected images in the current image list and write files into the matching target dataset directory instead of copying whole image-set folders, and they only create destination directories when files are actually written
- selected-image rename now renames image files and matching YOLO label files in the current active directory pair instead of renaming image-set directories
- raw label preview tab in the right panel that shows the full current label file content for manual verification
- data-tools help dialog via the right-top `?` button
- dataset loading now auto-recognizes both standard split and flat dataset layouts
- flat-layout datasets appear in the left image-set list as a single synthetic set named `全部图片`
- the top-left loader still supports manual pairing of an image directory and a label directory when the selected path is outside the standard layouts
- current image-set annotation progress display with current position, completed count, remaining count, and progress bar
- image list visual marking for already annotated images
- left panel image-name locate input that jumps to the matching current image by exact or partial filename match
- left image-set and image lists now use fine-grained custom mouse-wheel scrolling at about `12px` per wheel event
- the main left image list is now a compact filename-only list with a small checkbox area on the left for batch-selection state
- the main left image list now separates browsing from batch selection: each row has a small checkbox for bulk operations, while clicking the filename area switches the current previewed image
- draggable left / center / right panes plus draggable bottom log area with persisted splitter layout
- compact multi-row center toolbar plus wrapping path/meta labels so pane resizing stays usable on narrower window widths
- the top `标注工具` area now uses a denser two-row layout to keep more space available for the image canvas
- the top toolbar now includes a `视觉增强` button that opens two sliders for display-only saturation and contrast adjustment on the current image, helping target edges stand out without changing source files or labels
- annotation overlay line width is user-adjustable from the center toolbar in the range `0.2-2.0px`, defaults to `1.0px`, and is persisted locally
- each annotation box label shows the pixel dimensions (`W×H`) alongside the class name for quick size reference
- focus annotation mode that hides side panels and log output while keeping only the essential annotation controls around the canvas
- segment and pose annotations render per-point indices starting from `0`, matching the saved label order
- selected annotations can be nudged by single-pixel steps from the keyboard for fine alignment, and holding `V` hides all annotation overlays so the original image can be compared directly
- dataset loading and validation run in background worker threads so path checks, structure discovery, and large-directory scans do not freeze the UI
- directory iteration hardened against Windows reparse points and symlinks to prevent hangs during dataset scanning
- dataset load result handlers wrapped in try/except to ensure progress dialogs are always dismissed on errors
- large dataset loading now shows a modal progress dialog with stage text and scanned-file counts while image records, label types, class IDs, and keypoint metadata are being scanned in the background
- after background scanning finishes, the left image list is now populated in UI batches instead of inserting every row in one synchronous burst, reducing post-load freezes on very large image sets
- one-click validation now reuses the active image set's label scan for the per-class report instead of reparsing that set twice, and black-image detection uses a lighter grayscale path with bounded parallel workers to reduce large-dataset validation time
- one-click validation now shows a modal progress dialog while black-image detection, image/label pair checks, label-content validation, and per-set class-image counting are running in the background
- the main left image list no longer renders thumbnails and stays as a compact filename + checkbox list
- path normalization no longer relies on `Path.resolve()` during load entry, reducing Windows path stalls on problematic locations
- after loading or reloading data, the app now defaults to the first unfinished image; if everything is already annotated it falls back to the dataset's first image
- the default jump-to-first-unfinished image set is now decided during the background load task instead of triggering an extra synchronous rescan on the UI thread after load
- dataset split now stratifies selected images by image-level class presence first so each class appears in `train` and `val` as evenly as the requested ratio allows, and then uses label-instance counts as a secondary tie-breaker
- dataset image opening now decodes the current image once and reuses that result for display, reducing peak memory usage when auto-opening large images after dataset load
- unreadable images, oversized images, label decode failures, canvas display-build failures, and background load exceptions are now surfaced as visible errors instead of silently clearing or crashing

Main files:
- [main.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/main.py)
- [yolo_tool/main_window.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/main_window.py)
- [yolo_tool/canvas.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/canvas.py)
- [yolo_tool/yolo_io.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/yolo_io.py)
- [yolo_tool/file_ops.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/file_ops.py)
- [yolo_tool/validators.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/validators.py)

## Supported Dataset Layouts

The app auto-recognizes two standard dataset layouts:

```text
split layout
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── ...
└── labels/
    ├── train/
    ├── val/
    └── ...

flat layout
dataset/
├── images/
└── labels/
```

Important implications:
- the top-left loader can accept `dataset/`, `dataset/images/`, or `dataset/images/<split>/` and resolves the matching labels path automatically when one of the two supported layouts is detected
- split-layout datasets expose one image set per subdirectory such as `train` or `val`
- flat-layout datasets expose a single image set named `全部图片`
- batch copy/move/split/merge/export operate on the discovered image-set mapping for the current dataset layout
- selected-image rename works in the current active image/label directory pair and is no longer tied to image-set directory renaming
- copy/move/export/merge require the target/source datasets to use the same recognized layout as the currently loaded dataset
- copy/move/export/merge no longer pre-create empty target `images` / `labels` roots or empty split subdirectories before data is successfully written
- the top-left loader can still bypass standard layout detection when the user manually provides both an image directory and a label directory
- manual pairing is intended for browsing / annotation / save / validation on a single loaded directory pair

Relevant code:
- [yolo_tool/yolo_io.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/yolo_io.py)
- [yolo_tool/file_ops.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/file_ops.py)

## Interaction Rules

These interaction rules are intentional and should be preserved unless the user asks to change them.

Canvas navigation and editing:
- switching to previous/next image resets the view to fit the window
- left-drag on blank space pans the image
- left-drag on an existing box / polygon point / keypoint edits the existing annotation
- box / point hit detection is intentionally tighter near annotation edges so drawing close to existing labels is less likely to mis-select them
- when the canvas has a selected annotation, `Left` / `Right` / `Up` / `Down` nudge the selection by exactly `1px`; otherwise `Left` / `Right` keep their image-navigation behavior
- holding `V` temporarily hides all annotation overlays and creation hints until the key is released or canvas focus is lost
- `Delete` deletes the selected annotation first; only falls back to deleting selected images when no annotation is selected

Creation flow:
- detect and pose do not create a new box immediately on left-drag
- user must press `W` to arm box creation
- after `W`, the canvas shows a visual reminder and the next left-drag creates the new box without preferring nearby existing-annotation selection
- after one successful new box creation, the canvas returns to normal edit/pan behavior
- `Esc` cancels the armed creation state

Mode constraints:
- one dataset is treated as having a single annotation task type
- existing labels are scanned to infer and lock the task type
- if the dataset is initially empty, the task type is locked on first save

Path loading:
- if the selected path matches either supported standard layout, the app loads the full dataset image-set mapping automatically
- if the selected path does not match a standard layout, the user may still manually choose image and label directories and load them as a single active pair
- manual-pair loading does not silently guess a label directory
- `清空目录` clears the image/label paths and removes the currently loaded dataset from the UI without changing recent-directory history
- inaccessible, invalid, or missing directories should raise a visible warning/error instead of blocking the main window
- opening an image no longer creates the label directory eagerly; label directories are created only when saving annotations
- switching images refreshes the right-side `标签预览` panel to show the current image's full raw label text
- saving or clearing a dataset also refreshes the `标签预览` panel so it never shows stale label content
- after loading a dataset or reloading the active data after file operations, the UI selects the first unfinished image by default; if none remain, it selects the first image in the current dataset/default image-set order
- the left image search box locates within the current loaded image list by filename; exact full-name / stem matches win before partial matches
- the main left image list intentionally shows filenames only so more rows stay visible at once
- in the main left image list, only clicking the small checkbox changes the batch-selected image set; clicking the rest of the row changes the currently displayed image instead
- the main left image-list checkbox hit area follows the actual Qt check-indicator position and is slightly expanded, reducing missed clicks under different DPI/scaling settings
- after one-click validation, the lower report table summarizes per-class image counts for the loaded image sets; in split datasets it includes separate columns such as `train` and `val`

Class behavior:
- opening a new dataset prompts the user to set classes for that dataset instead of silently reusing the previous dataset's class list
- if the user leaves the prompt empty or cancels, the app generates neutral default classes like `class_0`, `class_1`, ... from the detected label IDs; for an empty dataset it creates a default starting class
- the top class selector controls the class used for newly created annotations
- the right-side selected-annotation class selector edits only the currently selected annotation(s)
- the right-side selected-annotation panel also provides a separate target-class control for click-to-relabel mode; while enabled, single left-clicking an existing annotation applies that target class to the clicked annotation
- changing the selected annotation class must not silently change the class for future newly created annotations

Keypoint-count behavior:
- the right-side control is now `关键点数量`
- when opening a new dataset, the app inspects non-empty labels across the current dataset
- if all non-empty labels are valid and consistent:
  - detect / segment datasets resolve to keypoint count `0`
  - pose datasets resolve to the shared pose keypoint count from the labels
- if non-empty labels are missing, invalid, or inconsistent, the app asks the user to set the keypoint count and defaults to `0`
- the resolved or user-set keypoint count is then used for all newly created annotations in that dataset during the current session
- pose creation is blocked while the current dataset keypoint count is `0` so the app does not accidentally save pose boxes as detect-format labels

Current shortcuts:
- `Ctrl+O`: load image set
- `Ctrl+S`: save current annotations
- `Ctrl+Z`: undo
- `Ctrl+Y`: redo
- `F11`: toggle focus annotation mode / fullscreen annotation
- `Left` / `Right`: previous / next image, or nudge the selected canvas annotation horizontally by `1px`
- `Up` / `Down`: nudge the selected canvas annotation vertically by `1px`
- `A` / `D`: previous / next image
- `1` / `2` / `3` / `4`: select / detect / segment / pose
- hold `V`: temporarily hide annotation overlays and show the raw image
- `W`: arm new detect/pose box creation
- `Delete`: delete selected annotation or selected images depending on focus/state

Layout and progress behavior:
- the main window uses resizable splitters for left panel, center canvas, right tools, and the bottom log panel
- splitter dragging uses a preview handle and applies the resize on release to avoid choppy live repaints with large images
- splitter positions are persisted locally and restored on next launch
- annotation progress for the active image set is shown in the center panel and is based on label file existence (empty label files count as annotated)
- dataset/image-set loading now surfaces a dedicated modal progress dialog rather than appearing stalled during large scans
- the left image-set list and image list use fine-grained custom wheel handling plus per-pixel scrolling so nearby selected items remain easier to keep in view while browsing
- entering focus annotation mode hides the left panel, right panel, and log output, and keeps the canvas plus essential toolbar controls visible
- the `视觉增强` dialog adjusts only the rendered image appearance for the current viewing session; it does not modify image files, annotation geometry, or saved YOLO label content
- the center toolbar line-width control changes the rendered annotation stroke thickness only; it does not change saved YOLO label data
- the line-width control is a one-decimal `px` value clamped to `0.2-2.0`, and saved values outside that range are normalized on load
- annotation strokes participate in canvas zoom like image-space geometry, so zooming in makes them appear thicker on screen and zooming out makes them appear thinner
- the right-side issue table uses interactive column widths so file/code/line/message columns can all be resized by dragging the header separators
- dataset split pools all images from the selected image sets and only writes `train` / `val`; balancing prioritizes per-class image presence before per-class label-instance counts

## Data Tools Behavior

The right-side data tools currently behave as follows:

- 一键校验: validates the active image set and refreshes class-image-count report table
- 删除异常文件: removes files listed in validation issue table
- 删除所选图片: deletes selected images + matching labels from the current active directory pair
- 复制选中图片 / 移动选中图片: copies/moves selected images + labels to a target dataset
- 重命名选中图片: batch renames selected images + labels with prefix + index
- 数据集拆分: splits selected image sets into train/val with stratified balancing
- 数据集合并: merges other datasets into the current one
- 导出选中图片: exports selected images + labels to split-layout output
- 生成空标签: creates empty .txt label files for selected images that have no label yet; images with existing non-empty labels are skipped and reported as errors

- validation works on the currently active image set
- validation raises a blocking error dialog when one or more `black_image` issues are found, while still listing those issues in the table for direct location
- one-click validation also refreshes a class report table below the issue list:
  - rows are class IDs
  - columns are loaded image sets, prioritizing `train` and `val` when present
  - each cell counts how many images in that image set contain the class at least once
- delete selected images works on selected images in the image list
- bulk copy works on selected images from the current image list and supports both recognized split and flat dataset layouts
- bulk move works on selected images from the current image list and supports both recognized split and flat dataset layouts
- bulk rename works on selected images from the current image list and synchronizes matching label filenames
- delete / copy / move / rename / export now read the checkbox state from the main left image list rather than the highlighted current row, so browsing the current image does not disturb the batch selection set
- split works on selected image sets from the left image-set list and writes:
  - `output/images/train|val`
  - `output/labels/train|val`
- split now removes `test` output, still requires `train_ratio + val_ratio <= 1`, does not export the remaining ratio as a separate set, prioritizes balancing image-level class presence across `train` and `val`, and only creates non-empty output directories; label-instance counts are used only as a secondary tie-breaker
- merge auto-detects each selected source dataset path, but the source and target layouts must match the currently loaded dataset layout
- export copies the selected images to another dataset root with the same recognized layout and the corresponding target directory
- copy / move / export / merge now avoid leaving empty target directories behind when there is nothing to write or when validation fails before copying starts
- in manual-pair mode, validation, delete-selected-images, and selected-image rename still work on the active pair
- in manual-pair mode, bulk copy/move/split/merge/export are blocked because they still depend on a recognized dataset layout

There is a built-in help dialog describing these flows in the UI.

## Persistence

Local persistent config is handled by [yolo_tool/config.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/config.py).

Currently persisted items include:
- classes
- class colors
- pose keypoint count
- annotation line width
- recent directories
- window geometry
- splitter layout state

## Known Risks / Notes

- Shell output in this environment may show Chinese text with mojibake, but the source files themselves are still the repository truth.
- The current codebase has grown inside `main_window.py`; future refactoring may be useful if the UI logic continues to expand.
- Batch operations now support both recognized standard layouts, but they still do not attempt automatic cross-layout conversion.
- Validation currently operates on the active image set rather than the whole dataset root, while the per-class image-count report may still aggregate across the loaded image sets.
- Background loading keeps the UI responsive, but batch file tools are still synchronous and may need the same treatment later if very large datasets become common.
- Very large images are now blocked by a conservative pixel-count guard during open to avoid OpenCV/Qt allocation spikes exhausting process memory.

## Open Items

Potential future work:
- refactor large UI modules into smaller widgets/services
- improve issue-report UX and bulk-fix workflows
- add tests for dataset structure resolution and file operations across both split and flat layouts
- add tests for image-level class-stratified train/val splitting, including sparse classes, multi-class images, and large per-image label-count skews
- add GUI-level tests for background dataset loading / validation and the compact left image-list behavior
- add tests for per-dataset class prompt behavior, including sparse class IDs and empty-label datasets
- add GUI-level tests for keyboard nudging, hold-to-compare original-image mode, and default jump-to-first-unfinished behavior
- add GUI-level tests for image-name locate behavior and black-image validation error dialogs
- add GUI-level tests for the main left image-list checkbox behavior, especially checkbox hit area, current-row browsing, and batch-operation selection reads
- add tests for validation class-report aggregation, especially per-class unique-image counting across `train` and `val`
- add tests for oversized-image open failure, unreadable-image failure, and malformed label decoding during dataset load/open
- add clearer disabled-state UI for locked task types
- consider whether focus annotation mode should allow user-customizable visible controls
- decide whether splitter live-resize vs preview-resize should become a user preference
- expand documentation for packaging and release workflow
- decide whether manual directory-pair mode should eventually support copy/move/export/split flows too

## Update Protocol

Whenever behavior changes, update this file:
- refresh `Last Updated`
- keep `Current State` aligned with the code
- revise `Interaction Rules` if UX behavior changes
- remove outdated notes rather than letting them accumulate

This file should always describe the current repository truth, not historical discussion.
