# Project Context

Last Updated: 2026-04-18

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
- automatic YOLO label parsing and saving
- per-dataset class configuration prompt when opening a new dataset; blank/cancel falls back to auto-generated classes derived from detected label IDs
- dataset-level keypoint count now comes from the current dataset instead of a global persisted pose setting
- dataset validation and issue table
- batch data tools in the right panel
- raw label preview tab in the right panel that shows the full current label file content for manual verification
- data-tools help dialog via the right-top `?` button
- dataset image-set discovery based on fixed folder structure
- current image-set annotation progress display with current position, completed count, remaining count, and progress bar
- image list visual marking for already annotated images
- draggable left / center / right panes plus draggable bottom log area with persisted splitter layout
- compact multi-row center toolbar plus wrapping path/meta labels so pane resizing stays usable on narrower window widths
- the top `标注工具` area now uses a denser two-row layout to keep more space available for the image canvas
- annotation overlay line width is user-adjustable from the center toolbar in the range `0.2-2.0px`, defaults to `1.0px`, and is persisted locally
- focus annotation mode that hides side panels and log output while keeping only the essential annotation controls around the canvas
- segment and pose annotations render per-point indices starting from `0`, matching the saved label order
- top-left dataset loading that now supports either:
  - standard `dataset/images/<split>` auto-discovery with matching `dataset/labels/<split>`
  - manual pairing of an image directory and a label directory for direct loading
- the left path action row now provides `清空目录` to clear both path inputs and reset the UI back to the unloaded state
- dataset loading and validation run in background worker threads so path checks, split discovery, and large-directory scans do not freeze the UI
- image-list thumbnails are populated incrementally after the records load instead of blocking the first screen render
- path normalization no longer relies on `Path.resolve()` during manual/standard load entry, reducing Windows path stalls on problematic locations

Main files:
- [main.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/main.py)
- [yolo_tool/main_window.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/main_window.py)
- [yolo_tool/canvas.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/canvas.py)
- [yolo_tool/yolo_io.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/yolo_io.py)
- [yolo_tool/file_ops.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/file_ops.py)
- [yolo_tool/validators.py](/D:/Python_Projects/YOLO/yolo_annotation_tool/yolo_tool/validators.py)

## Preferred Dataset Structure

Most batch dataset tools still assume this structure:

```text
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── ...
├── labels/
│   ├── train/
│   ├── val/
│   └── ...
```

Important implications:
- the user selects an image-set directory such as `dataset/images/train`
- the tool automatically resolves the matching label-set directory as `dataset/labels/train`
- if the matching label-set directory does not exist, the tool reports an error
- batch copy/move/rename/split/merge/export all operate on selected image sets
- source and target datasets are expected to follow the same structure
- the top-left loader can also bypass this structure when the user manually provides both an image directory and a label directory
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
- if the selected image directory matches `dataset/images/<split>` and the paired `dataset/labels/<split>` exists, the app loads the full dataset image-set list
- otherwise, the user may manually choose image and label directories and load them as a single active pair
- manual-pair loading does not silently guess a label directory; the user must provide it when not using the standard structure
- `清空目录` clears the image/label paths and removes the currently loaded dataset from the UI without changing recent-directory history
- inaccessible, invalid, or missing directories should raise a visible warning/error instead of blocking the main window
- opening an image no longer creates the label directory eagerly; label directories are created only when saving annotations
- switching images refreshes the right-side `标签预览` panel to show the current image's full raw label text
- saving or clearing a dataset also refreshes the `标签预览` panel so it never shows stale label content

Class behavior:
- opening a new dataset prompts the user to set classes for that dataset instead of silently reusing the previous dataset's class list
- if the user leaves the prompt empty or cancels, the app generates neutral default classes like `class_0`, `class_1`, ... from the detected label IDs; for an empty dataset it creates a default starting class
- the top class selector controls the class used for newly created annotations
- the right-side selected-annotation class selector edits only the currently selected annotation(s)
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
- `Left` / `Right`: previous / next image
- `A` / `D`: previous / next image
- `1` / `2` / `3` / `4`: select / detect / segment / pose
- `W`: arm new detect/pose box creation
- `Delete`: delete selected annotation or selected images depending on focus/state

Layout and progress behavior:
- the main window uses resizable splitters for left panel, center canvas, right tools, and the bottom log panel
- splitter dragging uses a preview handle and applies the resize on release to avoid choppy live repaints with large images
- splitter positions are persisted locally and restored on next launch
- annotation progress for the active image set is shown in the center panel and is based on non-empty YOLO label files
- entering focus annotation mode hides the left panel, right panel, and log output, and keeps the canvas plus essential toolbar controls visible
- the center toolbar line-width control changes the rendered annotation stroke thickness only; it does not change saved YOLO label data
- the line-width control is a one-decimal `px` value clamped to `0.2-2.0`, and saved values outside that range are normalized on load
- annotation strokes participate in canvas zoom like image-space geometry, so zooming in makes them appear thicker on screen and zooming out makes them appear thinner
- the right-side issue table uses interactive column widths so file/code/line/message columns can all be resized by dragging the header separators

## Data Tools Behavior

The right-side data tools currently behave as follows:

- validation works on the currently active image set
- delete selected images works on selected images in the image list
- bulk copy works on selected image sets from the left image-set list
- bulk move works on selected image sets from the left image-set list
- bulk rename works on selected image sets from the left image-set list
- split works on selected image sets from the left image-set list and writes:
  - `output/images/train|val|test`
  - `output/labels/train|val|test`
- merge expects source datasets with the same required structure and merges only the selected image-set names
- export copies the selected image sets to another dataset root
- in manual-pair mode, validation and delete-selected-images still work on the active pair
- in manual-pair mode, bulk copy/move/rename/split/merge/export are blocked because they still depend on the standard dataset layout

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
- Batch operations still assume strict dataset structure; manual directory-pair mode currently protects these actions instead of trying to reinterpret them.
- Validation currently operates on the active image set rather than the whole dataset root.
- Background loading keeps the UI responsive, but batch file tools are still synchronous and may need the same treatment later if very large datasets become common.

## Open Items

Potential future work:
- refactor large UI modules into smaller widgets/services
- improve issue-report UX and bulk-fix workflows
- add tests for dataset structure resolution and file operations
- add GUI-level tests for background dataset loading / validation and lazy thumbnail population
- add tests for per-dataset class prompt behavior, including sparse class IDs and empty-label datasets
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
