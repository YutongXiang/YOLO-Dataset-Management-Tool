# Repository Instructions

## Start Here

When Codex enters this repository, read [docs/PROJECT_CONTEXT.md](/D:/Python_Projects/YOLO/yolo_annotation_tool/docs/PROJECT_CONTEXT.md) before making changes.

That file is the persistent project memory for:
- current product scope
- dataset structure assumptions
- implemented interaction rules
- important architectural notes
- known risks / next steps

## Required Workflow

1. Read [docs/PROJECT_CONTEXT.md](/D:/Python_Projects/YOLO/yolo_annotation_tool/docs/PROJECT_CONTEXT.md).
2. Inspect the relevant code before editing.
3. Preserve the current UX and dataset assumptions unless the user explicitly changes them.
4. After any meaningful behavior change, update `docs/PROJECT_CONTEXT.md`:
   - `Last Updated`
   - `Current State`
   - `Interaction Rules`
   - `Open Items`
5. Keep the context document concise but accurate. It should describe the current truth of the repo, not old plans.

## Project-Specific Constraints

- This is a fully offline local desktop tool built with `Python + PyQt6 + OpenCV`.
- Dataset structure is strongly assumed to be:
  - `dataset/images/<split>/...`
  - `dataset/labels/<split>/...`
- Bulk data tools operate on selected image sets (`train`, `val`, etc.), not on arbitrary directories.
- A dataset is treated as having only one annotation task type at a time: `detect`, `segment`, or `pose`.
- The drawing workflow has custom interaction rules; do not casually simplify them.

## Update Rule

If you change behavior and do not update [docs/PROJECT_CONTEXT.md](/D:/Python_Projects/YOLO/yolo_annotation_tool/docs/PROJECT_CONTEXT.md), the repository context is considered stale.
