from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PyQt6.QtWidgets import QWidget
from PyQt6.QtWidgets import QSizePolicy

from .config import ANNOTATION_LINE_WIDTH_DEFAULT, clamp_annotation_line_width
from .models import Annotation, AnnotationType, ClassDef, Keypoint
from .yolo_io import copy_annotations, format_exception_message, load_rgb_image


class AnnotationCanvas(QWidget):
    annotations_changed = pyqtSignal(list)
    status_message = pyqtSignal(str)
    selection_changed = pyqtSignal(int)
    error_message = pyqtSignal(str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(240, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

        self.image_path: Path | None = None
        self.image_size = (0, 0)
        self._rgb_image = None
        self._pixmap = QPixmap()
        self._display_saturation = 100
        self._display_contrast = 100
        self.annotations: list[Annotation] = []
        self.classes: list[ClassDef] = []
        self.current_class_id = 0
        self.current_tool = "select"
        self.pose_keypoint_count = 17
        self.annotation_line_width = float(ANNOTATION_LINE_WIDTH_DEFAULT)
        self._box_creation_armed = False

        self.scale_factor = 1.0
        self.offset = QPointF(0.0, 0.0)
        self._fit_pending = False

        self._selected_indices: set[int] = set()
        self._hover_ann_index = -1
        self._hover_mode: str | None = None
        self._hover_handle_index = -1
        self._drag_mode: str | None = None
        self._drag_ann_index = -1
        self._drag_handle_index = -1
        self._drag_start_image = QPointF()
        self._last_pan_pos = QPointF()
        self._selection_rect: QRectF | None = None
        self._temp_box: QRectF | None = None
        self._current_polygon: list[tuple[float, float]] = []
        self._pose_box: QRectF | None = None
        self._pose_keypoints: list[Keypoint] = []
        self._cursor_image_pos = QPointF()

        self._history: list[list[Annotation]] = []
        self._history_index = -1
        self._drag_dirty = False
        self._compare_original_only = False
        self._click_relabel_class_id: int | None = None

    def set_classes(self, classes: list[ClassDef]) -> None:
        self.classes = classes
        if classes and self.current_class_id not in {item.class_id for item in classes}:
            self.current_class_id = classes[0].class_id
        self.update()

    def set_current_class_id(self, class_id: int) -> None:
        self.current_class_id = class_id

    def set_pose_keypoint_count(self, count: int) -> None:
        self.pose_keypoint_count = max(0, int(count))

    def set_annotation_line_width(self, width: float) -> None:
        self.annotation_line_width = float(clamp_annotation_line_width(width))
        self.update()

    def set_click_relabel_class_id(self, class_id: int | None) -> None:
        self._click_relabel_class_id = None if class_id is None else int(class_id)
        self.update()

    def set_visual_enhancement(self, saturation: int, contrast: int) -> None:
        previous_saturation = self._display_saturation
        previous_contrast = self._display_contrast
        self._display_saturation = max(0, min(200, int(saturation)))
        self._display_contrast = max(0, min(200, int(contrast)))
        try:
            self._refresh_display_pixmap()
        except (cv2.error, OSError, RuntimeError, MemoryError, ValueError) as exc:
            self._display_saturation = previous_saturation
            self._display_contrast = previous_contrast
            try:
                self._refresh_display_pixmap()
            except Exception:
                self._pixmap = QPixmap()
            self.error_message.emit("显示失败", f"无法应用视觉增强设置。\n{format_exception_message(exc)}")
            return
        self.update()

    def has_selection(self) -> bool:
        return bool(self._selected_indices)

    def selected_class_id(self) -> int:
        if not self._selected_indices:
            return -1
        index = next(iter(self._selected_indices))
        if 0 <= index < len(self.annotations):
            return int(self.annotations[index].class_id)
        return -1

    def set_selected_annotations_class(self, class_id: int) -> bool:
        if not self._selected_indices:
            return False
        changed = False
        for index in sorted(self._selected_indices):
            if 0 <= index < len(self.annotations) and self.annotations[index].class_id != class_id:
                self.annotations[index].class_id = class_id
                changed = True
        if changed:
            self._commit_history("已更新选中标注类别。")
        else:
            self._emit_selection_changed()
            self.update()
        return changed

    def nudge_selected_annotations(self, dx: int, dy: int) -> bool:
        if not self._selected_indices or not self._can_edit_existing_annotation():
            return False
        if dx == 0 and dy == 0:
            return False
        self._move_annotations(sorted(self._selected_indices), float(dx), float(dy))
        self._commit_history("已微调选中标注。")
        return True

    def set_tool(self, tool: str) -> None:
        self.current_tool = tool
        self._box_creation_armed = False
        self.cancel_temporary_state()
        if tool == "segment":
            self.status_message.emit("分割模式：左键逐点绘制，右键/双击/Enter 完成。")
        elif tool == "pose":
            self.status_message.emit("姿态模式：默认左键拖动画布，按 W 后拖出框，再依次点击关键点。")
        elif tool == "detect":
            self.status_message.emit("检测模式：默认左键拖动画布，按 W 后拖拽创建新框。")
        else:
            self.status_message.emit("选择模式：点击框体选中并拖拽编辑，空白处左键拖动画布。")
        self.update()

    def arm_box_creation(self) -> bool:
        if self.current_tool not in {"detect", "pose"}:
            return False
        if self.current_tool == "pose" and self.pose_keypoint_count <= 0:
            self.status_message.emit("当前关键点数量为 0，请先设置关键点数量后再创建姿态标注。")
            return False
        if self.current_tool == "pose" and self._pose_box is not None:
            return False
        self._box_creation_armed = True
        self.setCursor(Qt.CursorShape.CrossCursor)
        if self.current_tool == "detect":
            self.status_message.emit("已进入新建检测框状态：请左键拖拽创建一个新框。")
        else:
            self.status_message.emit("已进入新建姿态框状态：请左键拖拽创建框。")
        self.update()
        return True

    def load_image(self, image_path: Path, annotations: list[Annotation]) -> None:
        rgb, _image_size = load_rgb_image(image_path)
        self.load_image_data(image_path, rgb, annotations)

    def load_image_data(self, image_path: Path, rgb_image: np.ndarray, annotations: list[Annotation]) -> None:
        self.image_path = image_path
        if rgb_image is None or getattr(rgb_image, "size", 0) == 0:
            self.clear_view()
            raise ValueError(f"图片内容为空：{image_path}")
        self._rgb_image = np.ascontiguousarray(rgb_image)
        height, width, _ = self._rgb_image.shape
        self.image_size = (width, height)
        try:
            self._refresh_display_pixmap()
        except (cv2.error, OSError, RuntimeError, MemoryError, ValueError) as exc:
            self.clear_view()
            raise RuntimeError(f"图片显示构建失败：{image_path}\n{format_exception_message(exc)}") from exc
        self.annotations = copy_annotations(annotations)
        self._selected_indices.clear()
        self._compare_original_only = False
        self.cancel_temporary_state()
        self._history = [copy_annotations(self.annotations)]
        self._history_index = 0
        self._fit_pending = True
        self._box_creation_armed = False
        self._emit_selection_changed()
        self.update()

    def clear_view(self) -> None:
        self.image_path = None
        self.image_size = (0, 0)
        self._rgb_image = None
        self._pixmap = QPixmap()
        self.annotations = []
        self._selected_indices.clear()
        self._compare_original_only = False
        self.cancel_temporary_state()
        self._history = [[]]
        self._history_index = 0
        self._box_creation_armed = False
        self._emit_selection_changed()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_pending and not self._pixmap.isNull():
            self.fit_to_window()

    def fit_to_window(self) -> None:
        if self._pixmap.isNull():
            return
        width, height = self.image_size
        scale_x = (self.width() - 20) / max(width, 1)
        scale_y = (self.height() - 20) / max(height, 1)
        self.scale_factor = max(0.05, min(scale_x, scale_y))
        self.offset = QPointF(
            (self.width() - width * self.scale_factor) / 2.0,
            (self.height() - height * self.scale_factor) / 2.0,
        )
        self._fit_pending = False
        self.update()

    def zoom(self, factor: float, anchor: QPointF | None = None) -> None:
        if self._pixmap.isNull():
            return
        old_scale = self.scale_factor
        self.scale_factor = max(0.05, min(20.0, self.scale_factor * factor))
        if anchor is None:
            anchor = QPointF(self.width() / 2.0, self.height() / 2.0)
        image_before = self.widget_to_image(anchor, old_scale)
        self.offset = QPointF(
            anchor.x() - image_before.x() * self.scale_factor,
            anchor.y() - image_before.y() * self.scale_factor,
        )
        self.update()

    def reset_zoom(self) -> None:
        self.fit_to_window()

    def get_annotations(self) -> list[Annotation]:
        return copy_annotations(self.annotations)

    def clear_annotations(self) -> None:
        if not self.annotations:
            return
        self.annotations = []
        self._selected_indices.clear()
        self._commit_history("已清空当前图片标注。")

    def delete_selected(self) -> None:
        if not self._selected_indices:
            return
        self.annotations = [ann for index, ann in enumerate(self.annotations) if index not in self._selected_indices]
        self._selected_indices.clear()
        self._commit_history("已删除选中标注。")

    def undo(self) -> None:
        if self._history_index <= 0:
            return
        self._history_index -= 1
        self.annotations = copy_annotations(self._history[self._history_index])
        self._selected_indices.clear()
        self.update()
        self._emit_selection_changed()
        self.annotations_changed.emit(copy_annotations(self.annotations))
        self.status_message.emit("已撤销。")

    def redo(self) -> None:
        if self._history_index >= len(self._history) - 1:
            return
        self._history_index += 1
        self.annotations = copy_annotations(self._history[self._history_index])
        self._selected_indices.clear()
        self.update()
        self._emit_selection_changed()
        self.annotations_changed.emit(copy_annotations(self.annotations))
        self.status_message.emit("已重做。")

    def cancel_temporary_state(self) -> None:
        self._drag_mode = None
        self._drag_ann_index = -1
        self._drag_handle_index = -1
        self._drag_dirty = False
        self._selection_rect = None
        self._temp_box = None
        self._current_polygon = []
        self._pose_box = None
        self._pose_keypoints = []
        self._hover_ann_index = -1
        self._hover_mode = None
        self._hover_handle_index = -1
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#10151d"))
        if self._pixmap.isNull():
            painter.setPen(QColor("#cdd6f4"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "请先加载数据集")
            return

        painter.save()
        painter.translate(self.offset)
        painter.scale(self.scale_factor, self.scale_factor)
        painter.drawPixmap(0, 0, self._pixmap)

        if not self._compare_original_only:
            for index, ann in enumerate(self.annotations):
                selected = index in self._selected_indices
                hovered = index == self._hover_ann_index
                self._draw_annotation(painter, ann, selected, hovered)
            self._draw_temporary_items(painter)
        painter.restore()

        if not self._compare_original_only and self._selection_rect is not None:
            pen = self._build_pen(QColor("#ffd43b"), Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.image_rect_to_widget(self._selection_rect))
        if not self._compare_original_only:
            self._draw_creation_hint(painter)

    def _draw_annotation(self, painter: QPainter, ann: Annotation, selected: bool, hovered: bool) -> None:
        color = self._class_color(ann.class_id)
        pen = self._build_pen(color)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        x1, y1, x2, y2 = ann.box
        rect = QRectF(x1, y1, x2 - x1, y2 - y1).normalized()

        if ann.ann_type in (AnnotationType.DETECT, AnnotationType.POSE):
            painter.drawRect(rect)

        if ann.ann_type == AnnotationType.SEGMENT and ann.polygon:
            polygon = QPolygonF([QPointF(x, y) for x, y in ann.polygon])
            fill = QColor(color)
            fill.setAlpha(60)
            painter.setBrush(fill)
            painter.drawPolygon(polygon)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for point_index, (x, y) in enumerate(ann.polygon):
                self._draw_point_marker(painter, QPointF(x, y), point_index, color)

        if ann.ann_type == AnnotationType.POSE:
            for keypoint_index, keypoint in enumerate(ann.keypoints):
                if keypoint.visible == 0:
                    continue
                self._draw_point_marker(painter, QPointF(keypoint.x, keypoint.y), keypoint_index, color)

        self._draw_class_label(painter, rect, ann.class_id, color)

        if selected or hovered:
            select_pen = self._build_pen(QColor("#ffffff"), Qt.PenStyle.DashLine)
            painter.setPen(select_pen)
            if selected:
                painter.drawRect(rect)
            for handle in self._ann_handles(ann):
                painter.setBrush(QColor("#ffffff") if selected else QColor(color))
                painter.drawRect(
                    QRectF(
                        handle.x() - 3.5 / self.scale_factor,
                        handle.y() - 3.5 / self.scale_factor,
                        7.0 / self.scale_factor,
                        7.0 / self.scale_factor,
                    )
                )
                painter.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_class_label(self, painter: QPainter, rect: QRectF, class_id: int, color: QColor) -> None:
        class_name = self._class_name(class_id)
        font = QFont(painter.font())
        font.setPointSizeF(max(6.0 / self.scale_factor, 3.0))
        painter.setFont(font)
        box_w = max(0, round(rect.width()))
        box_h = max(0, round(rect.height()))
        label_text = f"{class_id}: {class_name} | {box_w}\u00d7{box_h}"
        metrics = painter.fontMetrics()
        text_width = metrics.horizontalAdvance(label_text)
        text_height = metrics.height()
        padding_x = 10.0 / self.scale_factor
        padding_y = 4.0 / self.scale_factor
        label_width = text_width + padding_x
        label_height = text_height + padding_y
        label_x = max(0.0, min(rect.left(), self.image_size[0] - label_width))
        if rect.top() > label_height + 4.0 / self.scale_factor:
            label_y = rect.top() - label_height - 3.0 / self.scale_factor
        else:
            label_y = max(0.0, min(self.image_size[1] - label_height, rect.top() + 3.0 / self.scale_factor))
        label_rect = QRectF(
            label_x,
            label_y,
            label_width,
            label_height,
        )
        fill = QColor(color)
        fill.setAlpha(220)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawRoundedRect(label_rect, 3.0 / self.scale_factor, 3.0 / self.scale_factor)
        painter.setPen(QColor("#ffffff"))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawText(
            QRectF(
                label_rect.left() + 5.0 / self.scale_factor,
                label_rect.top(),
                label_rect.width() - 6.0 / self.scale_factor,
                label_rect.height(),
            ),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            label_text,
        )

    def _draw_temporary_items(self, painter: QPainter) -> None:
        temp_pen = self._build_pen(QColor("#ffd43b"))
        painter.setPen(temp_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self._temp_box is not None:
            painter.drawRect(self._temp_box)

        if self._current_polygon:
            polygon_points = [QPointF(x, y) for x, y in self._current_polygon]
            for point_index, point in enumerate(polygon_points):
                self._draw_point_marker(painter, point, point_index, QColor("#ffd43b"))
            if len(polygon_points) > 1:
                painter.drawPolyline(QPolygonF(polygon_points))
            cursor_point = QPointF(self._cursor_image_pos.x(), self._cursor_image_pos.y())
            if polygon_points:
                painter.drawLine(polygon_points[-1], cursor_point)

        if self._pose_box is not None:
            painter.drawRect(self._pose_box)
            for index, keypoint in enumerate(self._pose_keypoints):
                if keypoint.visible == 0:
                    continue
                self._draw_point_marker(painter, QPointF(keypoint.x, keypoint.y), index, QColor("#ffd43b"))

    def _draw_point_marker(self, painter: QPainter, point: QPointF, index: int, color: QColor) -> None:
        radius = 4.0 / self.scale_factor
        painter.save()
        painter.setPen(self._build_pen(color))
        painter.setBrush(color)
        painter.drawEllipse(point, radius, radius)

        font = QFont(painter.font())
        font.setPointSizeF(max(7.0 / self.scale_factor, 3.5))
        painter.setFont(font)
        text = str(index)
        metrics = painter.fontMetrics()
        padding_x = 6.0 / self.scale_factor
        padding_y = 3.0 / self.scale_factor
        label_width = metrics.horizontalAdvance(text) + padding_x
        label_height = metrics.height() + padding_y
        label_rect = QRectF(
            point.x() + 6.0 / self.scale_factor,
            point.y() - label_height - 4.0 / self.scale_factor,
            label_width,
            label_height,
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(10, 14, 20, 205))
        painter.drawRoundedRect(label_rect, 3.0 / self.scale_factor, 3.0 / self.scale_factor)
        painter.setPen(QColor("#ffffff"))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _draw_creation_hint(self, painter: QPainter) -> None:
        if self._click_relabel_class_id is not None:
            hint_color = QColor("#ff922b")
            painter.setPen(self._build_pen(hint_color, Qt.PenStyle.DashLine, max(1.0, self.annotation_line_width)))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(self.rect().adjusted(6, 6, -6, -6), 10, 10)

            class_name = self._class_name(self._click_relabel_class_id)
            text = f"点击改类：左键单击标注框应用 {self._click_relabel_class_id}: {class_name}"

            font = QFont(painter.font())
            font.setPointSize(max(font.pointSize(), 11))
            painter.setFont(font)
            metrics = painter.fontMetrics()
            hint_rect = QRectF(
                (self.width() - metrics.horizontalAdvance(text) - 28) / 2.0,
                16.0,
                metrics.horizontalAdvance(text) + 28,
                metrics.height() + 12,
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(63, 32, 11, 235))
            painter.drawRoundedRect(hint_rect, 10, 10)
            painter.setPen(hint_color)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawText(hint_rect, Qt.AlignmentFlag.AlignCenter, text)
            return

        if not self._box_creation_armed or self._temp_box is not None:
            return
        hint_color = QColor("#ffd43b")
        painter.setPen(self._build_pen(hint_color, Qt.PenStyle.DashLine, max(1.0, self.annotation_line_width)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(self.rect().adjusted(6, 6, -6, -6), 10, 10)

        text = "新建框模式：左键拖拽创建，Esc 取消"
        if self.current_tool == "pose":
            text = "新建姿态框模式：左键拖拽创建，Esc 取消"

        font = QFont(painter.font())
        font.setPointSize(max(font.pointSize(), 11))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        hint_rect = QRectF(
            (self.width() - metrics.horizontalAdvance(text) - 28) / 2.0,
            16.0,
            metrics.horizontalAdvance(text) + 28,
            metrics.height() + 12,
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 34, 56, 235))
        painter.drawRoundedRect(hint_rect, 10, 10)
        painter.setPen(hint_color)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawText(hint_rect, Qt.AlignmentFlag.AlignCenter, text)

    def _build_pen(
        self,
        color: QColor,
        style: Qt.PenStyle = Qt.PenStyle.SolidLine,
        width: float | None = None,
    ) -> QPen:
        pen = QPen(color)
        pen.setStyle(style)
        pen.setWidthF(self.annotation_line_width if width is None else float(width))
        pen.setCosmetic(False)
        return pen

    def _refresh_display_pixmap(self) -> None:
        if self._rgb_image is None:
            self._pixmap = QPixmap()
            return
        display_image = self._build_display_image()
        if display_image.size == 0:
            raise ValueError("显示图像为空。")
        height, width, _ = display_image.shape
        image = QImage(
            display_image.data,
            width,
            height,
            display_image.strides[0],
            QImage.Format.Format_RGB888,
        )
        if image.isNull():
            raise RuntimeError("QImage 创建失败。")
        pixmap = QPixmap.fromImage(image.copy())
        if pixmap.isNull():
            raise RuntimeError("QPixmap 创建失败。")
        self._pixmap = pixmap

    def _build_display_image(self) -> np.ndarray:
        if self._rgb_image is None:
            return np.zeros((0, 0, 3), dtype=np.uint8)

        saturation_factor = self._display_saturation / 100.0
        contrast_factor = self._display_contrast / 100.0

        try:
            display = self._rgb_image.astype(np.float32)
            if abs(saturation_factor - 1.0) > 1e-6:
                hsv = cv2.cvtColor(display / 255.0, cv2.COLOR_RGB2HSV)
                hsv[..., 1] = np.clip(hsv[..., 1] * saturation_factor, 0.0, 1.0)
                display = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB) * 255.0

            if abs(contrast_factor - 1.0) > 1e-6:
                display = (display - 127.5) * contrast_factor + 127.5

            return np.clip(display, 0.0, 255.0).astype(np.uint8)
        except (cv2.error, MemoryError, ValueError) as exc:
            raise RuntimeError(f"构建显示图像失败：{format_exception_message(exc)}") from exc

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = 1.15 if event.angleDelta().y() > 0 else 0.87
        self.zoom(delta, event.position())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixmap.isNull():
            return
        self.setFocus()
        image_pos = self.widget_to_image(event.position())
        self._cursor_image_pos = image_pos

        if event.button() == Qt.MouseButton.MiddleButton:
            self._drag_mode = "pan"
            self._last_pan_pos = event.position()
            return

        if event.button() == Qt.MouseButton.LeftButton and self._click_relabel_class_id is not None:
            hit = self._hit_test(image_pos)
            if hit is not None:
                ann_index, _, _ = hit
                self._selected_indices = {ann_index}
                if 0 <= ann_index < len(self.annotations):
                    annotation = self.annotations[ann_index]
                    if annotation.class_id != self._click_relabel_class_id:
                        annotation.class_id = self._click_relabel_class_id
                        self._commit_history(
                            f"已通过点击将标注类别更新为 {self._click_relabel_class_id}: "
                            f"{self._class_name(self._click_relabel_class_id)}。"
                        )
                    else:
                        self._emit_selection_changed()
                        self.update()
                return

        if event.button() == Qt.MouseButton.LeftButton and self._can_edit_existing_annotation():
            hit = self._hit_test(image_pos)
            if hit is not None:
                ann_index, mode, handle_index = hit
                if ann_index not in self._selected_indices:
                    self._selected_indices = {ann_index}
                    self._emit_selection_changed()
                self._drag_mode = mode
                self._drag_ann_index = ann_index
                self._drag_handle_index = handle_index
                self._drag_start_image = image_pos
                self._drag_dirty = False
                self.update()
                return

        if self.current_tool == "detect" and event.button() == Qt.MouseButton.LeftButton and self._box_creation_armed:
            self._drag_mode = "create_box"
            self._drag_start_image = image_pos
            self._temp_box = QRectF(image_pos, image_pos)
            return

        if self.current_tool == "segment":
            if event.button() == Qt.MouseButton.RightButton:
                self.finish_polygon()
                return
            if event.button() == Qt.MouseButton.LeftButton:
                self._current_polygon.append((image_pos.x(), image_pos.y()))
                self.update()
                return

        if self.current_tool == "pose":
            if self._pose_box is None and event.button() == Qt.MouseButton.LeftButton and self._box_creation_armed:
                self._drag_mode = "create_pose_box"
                self._drag_start_image = image_pos
                self._temp_box = QRectF(image_pos, image_pos)
                return
            if self._pose_box is not None:
                if event.button() == Qt.MouseButton.LeftButton:
                    self._pose_keypoints.append(Keypoint(image_pos.x(), image_pos.y(), 2))
                    self._check_pose_complete()
                    self.update()
                    return
                if event.button() == Qt.MouseButton.RightButton:
                    self._pose_keypoints.append(Keypoint(0.0, 0.0, 0))
                    self._check_pose_complete()
                    self.update()
                    return

        if event.button() == Qt.MouseButton.LeftButton:
            self._selected_indices.clear()
            self._emit_selection_changed()
            self._drag_mode = "pan"
            self._last_pan_pos = event.position()
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pixmap.isNull():
            return
        image_pos = self.widget_to_image(event.position())
        self._cursor_image_pos = image_pos

        if self._drag_mode == "pan":
            delta = event.position() - self._last_pan_pos
            self.offset += delta
            self._last_pan_pos = event.position()
            self.update()
            return

        if self._drag_mode in {"create_box", "create_pose_box"}:
            self._temp_box = QRectF(self._drag_start_image, image_pos).normalized()
            self.update()
            return

        if self._drag_mode == "marquee":
            self._selection_rect = QRectF(self._drag_start_image, image_pos).normalized()
            self.update()
            return

        if self._drag_ann_index >= 0 and self._drag_mode:
            delta = image_pos - self._drag_start_image
            self._apply_drag(self._drag_ann_index, self._drag_mode, self._drag_handle_index, image_pos, delta)
            self._drag_start_image = image_pos
            self._drag_dirty = True
            self.update()
            return
        self._update_hover_state(image_pos)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._pixmap.isNull():
            return
        image_pos = self.widget_to_image(event.position())
        if self._drag_mode == "create_box" and self._temp_box is not None:
            if self._temp_box.width() > 4 and self._temp_box.height() > 4:
                self.annotations.append(
                    Annotation(
                        ann_type=AnnotationType.DETECT,
                        class_id=self.current_class_id,
                        box=(self._temp_box.left(), self._temp_box.top(), self._temp_box.right(), self._temp_box.bottom()),
                    )
                )
                self._selected_indices = {len(self.annotations) - 1}
                self._box_creation_armed = False
                self._commit_history("检测框已保存。")
            else:
                self._temp_box = None
                self._drag_mode = None
                self._box_creation_armed = False
                self.setCursor(Qt.CursorShape.ArrowCursor)
                self.update()
            return

        if self._drag_mode == "create_pose_box" and self._temp_box is not None:
            if self._temp_box.width() > 4 and self._temp_box.height() > 4:
                if self.pose_keypoint_count <= 0:
                    self._box_creation_armed = False
                    self.setCursor(Qt.CursorShape.ArrowCursor)
                    self.cancel_temporary_state()
                    self.status_message.emit("当前关键点数量为 0，请先设置关键点数量后再创建姿态标注。")
                    return
                self._pose_box = QRectF(self._temp_box)
                self._temp_box = None
                self._drag_mode = None
                self._box_creation_armed = False
                self.setCursor(Qt.CursorShape.ArrowCursor)
                self.status_message.emit(f"请继续点击 {self.pose_keypoint_count} 个关键点，右键可跳过。")
                self.update()
            else:
                self._box_creation_armed = False
                self.setCursor(Qt.CursorShape.ArrowCursor)
                self.cancel_temporary_state()
            return

        if self._drag_mode == "marquee" and self._selection_rect is not None:
            selected = set()
            for index, ann in enumerate(self.annotations):
                if self._selection_rect.intersects(self._ann_rect(ann)):
                    selected.add(index)
            self._selected_indices = selected
            self._emit_selection_changed()
            self._selection_rect = None
            self._drag_mode = None
            self.update()
            return

        if self._drag_ann_index >= 0 and self._drag_mode not in {"pan", "marquee"}:
            self._drag_mode = None
            self._drag_ann_index = -1
            self._drag_handle_index = -1
            if self._drag_dirty:
                self._commit_history("标注已更新。")
            else:
                self._drag_dirty = False
                self.update()
            return

        self._drag_mode = None
        self._drag_ann_index = -1
        self._drag_handle_index = -1
        self._cursor_image_pos = image_pos
        self._update_hover_state(image_pos)
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self.current_tool == "segment" and event.button() == Qt.MouseButton.LeftButton:
            self.finish_polygon()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_V:
            if not event.isAutoRepeat() and not self._compare_original_only:
                self._compare_original_only = True
                self.update()
            event.accept()
            return
        delta = {
            Qt.Key.Key_Up: (0, -1),
            Qt.Key.Key_Down: (0, 1),
        }.get(event.key())
        if delta is not None and event.modifiers() in (
            Qt.KeyboardModifier.NoModifier,
            Qt.KeyboardModifier.KeypadModifier,
        ):
            if self.nudge_selected_annotations(*delta):
                event.accept()
                return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.current_tool == "segment":
            self.finish_polygon()
            return
        if event.key() == Qt.Key.Key_W:
            if not self.arm_box_creation():
                self.status_message.emit("当前模式无需按 W 新建框，或姿态框尚未完成。")
            return
        if event.key() == Qt.Key.Key_Escape:
            self._box_creation_armed = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.cancel_temporary_state()
            self.status_message.emit("已取消当前临时操作。")
            return
        if event.key() == Qt.Key.Key_Delete:
            self.delete_selected()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_V:
            if not event.isAutoRepeat() and self._compare_original_only:
                self._compare_original_only = False
                self.update()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:
        if self._compare_original_only:
            self._compare_original_only = False
            self.update()
        super().focusOutEvent(event)

    def finish_polygon(self) -> None:
        if len(self._current_polygon) < 3:
            self._current_polygon = []
            self.update()
            return
        xs = [point[0] for point in self._current_polygon]
        ys = [point[1] for point in self._current_polygon]
        self.annotations.append(
            Annotation(
                ann_type=AnnotationType.SEGMENT,
                class_id=self.current_class_id,
                box=(min(xs), min(ys), max(xs), max(ys)),
                polygon=list(self._current_polygon),
            )
        )
        self._selected_indices = {len(self.annotations) - 1}
        self._emit_selection_changed()
        self._current_polygon = []
        self._commit_history("分割标注已保存。")

    def _check_pose_complete(self) -> None:
        if self._pose_box is None:
            return
        if self.pose_keypoint_count <= 0:
            self.status_message.emit("当前关键点数量为 0，请先设置关键点数量。")
            return
        if len(self._pose_keypoints) < self.pose_keypoint_count:
            self.status_message.emit(f"姿态关键点进度：{len(self._pose_keypoints)}/{self.pose_keypoint_count}")
            return
        self.annotations.append(
            Annotation(
                ann_type=AnnotationType.POSE,
                class_id=self.current_class_id,
                box=(self._pose_box.left(), self._pose_box.top(), self._pose_box.right(), self._pose_box.bottom()),
                keypoints=[Keypoint(item.x, item.y, item.visible) for item in self._pose_keypoints],
            )
        )
        self._selected_indices = {len(self.annotations) - 1}
        self._emit_selection_changed()
        self._pose_box = None
        self._pose_keypoints = []
        self._commit_history("姿态标注已保存。")

    def _apply_drag(
        self,
        ann_index: int,
        mode: str,
        handle_index: int,
        image_pos: QPointF,
        delta: QPointF,
    ) -> None:
        if ann_index >= len(self.annotations):
            return
        if mode == "move_ann":
            self._move_annotations(sorted(self._selected_indices or {ann_index}), delta.x(), delta.y())
            return

        ann = self.annotations[ann_index]
        if mode == "resize_box":
            rect = self._ann_rect(ann)
            anchors = {
                0: rect.bottomRight(),
                1: rect.bottomLeft(),
                2: rect.topLeft(),
                3: rect.topRight(),
            }
            anchor = anchors.get(handle_index, rect.bottomRight())
            left = min(anchor.x(), image_pos.x())
            top = min(anchor.y(), image_pos.y())
            right = max(anchor.x(), image_pos.x())
            bottom = max(anchor.y(), image_pos.y())
            ann.box = (left, top, right, bottom)
            return
        if mode == "move_polygon_vertex" and 0 <= handle_index < len(ann.polygon):
            ann.polygon[handle_index] = (image_pos.x(), image_pos.y())
            xs = [point[0] for point in ann.polygon]
            ys = [point[1] for point in ann.polygon]
            ann.box = (min(xs), min(ys), max(xs), max(ys))
            return
        if mode == "move_keypoint" and 0 <= handle_index < len(ann.keypoints):
            ann.keypoints[handle_index].x = image_pos.x()
            ann.keypoints[handle_index].y = image_pos.y()

    def _ann_rect(self, ann: Annotation) -> QRectF:
        x1, y1, x2, y2 = ann.box
        return QRectF(x1, y1, x2 - x1, y2 - y1).normalized()

    def _hit_test(self, point: QPointF) -> tuple[int, str, int] | None:
        for index in list(self._selected_indices) + [item for item in range(len(self.annotations)) if item not in self._selected_indices]:
            ann = self.annotations[index]
            if ann.ann_type == AnnotationType.SEGMENT:
                for handle_index, handle_point in enumerate(self._ann_handles(ann)):
                    if self._point_near(point, handle_point):
                        return index, "move_polygon_vertex", handle_index
            else:
                for handle_index, handle_point in enumerate(self._ann_handles(ann)[:4]):
                    if self._point_near(point, handle_point):
                        return index, "resize_box", handle_index
                if ann.ann_type == AnnotationType.POSE:
                    for keypoint_index, keypoint in enumerate(ann.keypoints):
                        if keypoint.visible != 0 and self._point_near(point, QPointF(keypoint.x, keypoint.y)):
                            return index, "move_keypoint", keypoint_index
            if self._annotation_contains(ann, point):
                return index, "move_ann", -1
        return None

    def _ann_handles(self, ann: Annotation) -> list[QPointF]:
        rect = self._ann_rect(ann)
        handles = [
            rect.topLeft(),
            rect.topRight(),
            rect.bottomRight(),
            rect.bottomLeft(),
        ]
        if ann.ann_type == AnnotationType.SEGMENT:
            return [QPointF(x, y) for x, y in ann.polygon]
        if ann.ann_type == AnnotationType.POSE:
            return handles + [QPointF(item.x, item.y) for item in ann.keypoints if item.visible != 0]
        return handles

    def _annotation_contains(self, ann: Annotation, point: QPointF) -> bool:
        if ann.ann_type in (AnnotationType.DETECT, AnnotationType.POSE):
            rect = self._ann_rect(ann)
            inner_margin = max(3.0 / self.scale_factor, 1.5)
            if rect.width() > inner_margin * 2 and rect.height() > inner_margin * 2:
                rect = rect.adjusted(inner_margin, inner_margin, -inner_margin, -inner_margin)
            return rect.contains(point)
        if ann.polygon:
            path = QPainterPath()
            polygon = QPolygonF([QPointF(x, y) for x, y in ann.polygon])
            path.addPolygon(polygon)
            return path.contains(point)
        return False

    def _point_near(self, point: QPointF, target: QPointF) -> bool:
        radius = max(6.0 / self.scale_factor, 3.5)
        return (point.x() - target.x()) ** 2 + (point.y() - target.y()) ** 2 <= radius ** 2

    def _class_name(self, class_id: int) -> str:
        for item in self.classes:
            if item.class_id == class_id:
                return item.name
        return f"class_{class_id}"

    def _can_edit_existing_annotation(self) -> bool:
        if self._box_creation_armed and self.current_tool in {"detect", "pose"}:
            return False
        if self.current_tool == "segment" and self._current_polygon:
            return False
        if self.current_tool == "pose" and self._pose_box is not None:
            return False
        return True

    def _class_color(self, class_id: int) -> QColor:
        for item in self.classes:
            if item.class_id == class_id:
                return QColor(item.color)
        return QColor("#74c0fc")

    def _update_hover_state(self, point: QPointF) -> None:
        hit = self._hit_test(point)
        if hit is None:
            self._hover_ann_index = -1
            self._hover_mode = None
            self._hover_handle_index = -1
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        self._hover_ann_index, self._hover_mode, self._hover_handle_index = hit
        if self._click_relabel_class_id is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            return
        if self._hover_mode == "move_ann":
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def widget_to_image(self, point: QPointF, scale_override: float | None = None) -> QPointF:
        scale = scale_override if scale_override is not None else self.scale_factor
        return QPointF((point.x() - self.offset.x()) / scale, (point.y() - self.offset.y()) / scale)

    def image_rect_to_widget(self, rect: QRectF) -> QRectF:
        return QRectF(
            rect.left() * self.scale_factor + self.offset.x(),
            rect.top() * self.scale_factor + self.offset.y(),
            rect.width() * self.scale_factor,
            rect.height() * self.scale_factor,
        )

    def _commit_history(self, message: str) -> None:
        self._drag_mode = None
        self._drag_ann_index = -1
        self._drag_handle_index = -1
        self._selection_rect = None
        self._temp_box = None
        if self._history_index < len(self._history) - 1:
            self._history = self._history[: self._history_index + 1]
        self._history.append(copy_annotations(self.annotations))
        self._history_index = len(self._history) - 1
        self._emit_selection_changed()
        self.update()
        self.annotations_changed.emit(copy_annotations(self.annotations))
        self.status_message.emit(message)

    def _emit_selection_changed(self) -> None:
        self.selection_changed.emit(self.selected_class_id())

    def _move_annotations(self, targets: list[int], dx: float, dy: float) -> None:
        for target_index in targets:
            if not (0 <= target_index < len(self.annotations)):
                continue
            ann = self.annotations[target_index]
            x1, y1, x2, y2 = ann.box
            ann.box = (x1 + dx, y1 + dy, x2 + dx, y2 + dy)
            if ann.polygon:
                ann.polygon = [(x + dx, y + dy) for x, y in ann.polygon]
            if ann.keypoints:
                for keypoint in ann.keypoints:
                    if keypoint.visible == 0:
                        continue
                    keypoint.x += dx
                    keypoint.y += dy
