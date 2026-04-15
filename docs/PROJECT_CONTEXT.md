# Project Context

Last Updated: 2026-04-15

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
- dataset validation and issue table
- batch data tools in the right panel
- data-tools help dialog via the right-top `?` button
- dataset image-set discovery based on fixed folder structure
- top-left dataset loading that now supports either:
  - standard `dataset/images/<split>` auto-discovery with matching `dataset/labels/<split>`
  - manual pairing of an image directory and a label directory for direct loading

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
- `Delete` deletes the selected annotation first; only falls back to deleting selected images when no annotation is selected

Creation flow:
- detect and pose do not create a new box immediately on left-drag
- user must press `W` to arm box creation
- after `W`, the canvas shows a visual reminder and the next left-drag creates the new box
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

Class behavior:
- the top class selector controls the class used for newly created annotations
- the right-side selected-annotation class selector edits only the currently selected annotation(s)
- changing the selected annotation class must not silently change the class for future newly created annotations

Current shortcuts:
- `Ctrl+O`: load image set
- `Ctrl+S`: save current annotations
- `Ctrl+Z`: undo
- `Ctrl+Y`: redo
- `Left` / `Right`: previous / next image
- `A` / `D`: previous / next image
- `1` / `2` / `3` / `4`: select / detect / segment / pose
- `W`: arm new detect/pose box creation
- `Delete`: delete selected annotation or selected images depending on focus/state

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
- recent directories
- window geometry

## Known Risks / Notes

- Shell output in this environment may show Chinese text with mojibake, but the source files themselves are still the repository truth.
- The current codebase has grown inside `main_window.py`; future refactoring may be useful if the UI logic continues to expand.
- Batch operations still assume strict dataset structure; manual directory-pair mode currently protects these actions instead of trying to reinterpret them.
- Validation currently operates on the active image set rather than the whole dataset root.

## Open Items

Potential future work:
- refactor large UI modules into smaller widgets/services
- improve issue-report UX and bulk-fix workflows
- add tests for dataset structure resolution and file operations
- add clearer disabled-state UI for locked task types
- expand documentation for packaging and release workflow
- decide whether manual directory-pair mode should eventually support copy/move/export/split flows too

## Update Protocol

Whenever behavior changes, update this file:
- refresh `Last Updated`
- keep `Current State` aligned with the code
- revise `Interaction Rules` if UX behavior changes
- remove outdated notes rather than letting them accumulate

This file should always describe the current repository truth, not historical discussion.
