from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
from PyQt6.QtCore import QObject, QRect, QThread, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QProgressBar,
    QPushButton,
    QSlider,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QStyle,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .canvas import AnnotationCanvas
from .config import (
    ANNOTATION_LINE_WIDTH_DEFAULT,
    ANNOTATION_LINE_WIDTH_MAX,
    ANNOTATION_LINE_WIDTH_MIN,
    ConfigManager,
    DEFAULT_CLASSES,
    clamp_annotation_line_width,
)
from .file_ops import (
    batch_rename_image_sets,
    batch_rename_pairs,
    copy_or_move_image_sets,
    copy_or_move_pairs,
    delete_bound_pair,
    merge_datasets,
    resolve_target_pair_dirs,
    split_dataset,
    split_image_sets,
)
from .models import AnnotationType, ClassDef, ValidationIssue
from .validators import collect_class_image_counts, validate_dataset, validate_dataset_with_class_counts
from .yolo_io import (
    DATASET_LAYOUT_FLAT,
    DATASET_LAYOUT_SPLIT,
    ROOT_IMAGE_SET_NAME,
    collect_label_class_ids,
    copy_annotations,
    detect_dataset_annotation_type,
    discover_image_sets,
    detect_dataset_layout,
    ensure_directory,
    ensure_label_path,
    format_exception_message,
    infer_annotation_type,
    inspect_dataset_keypoint_count,
    load_rgb_image,
    load_dataset_records,
    normalize_user_path,
    parse_yolo_label_file,
    read_text_file,
    resolve_dataset_roots_from_path,
    safe_exists,
    save_yolo_label_file,
)


class ClassEditDialog(QDialog):
    def __init__(self, parent=None, class_def: ClassDef | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("类别编辑")
        self.resize(360, 160)

        self.id_spin = QSpinBox()
        self.id_spin.setRange(0, 99999)
        self.name_edit = QLineEdit()
        self.color_button = QPushButton("选择颜色")
        self.color_preview = QLabel("      ")
        self.color_preview.setFixedWidth(48)
        self.color_value = class_def.color if class_def else "#ff6b6b"
        self._apply_color()
        self.color_button.clicked.connect(self.pick_color)

        form = QFormLayout()
        form.addRow("类别 ID", self.id_spin)
        form.addRow("类别名称", self.name_edit)
        row = QHBoxLayout()
        row.addWidget(self.color_button)
        row.addWidget(self.color_preview)
        row.addStretch(1)
        form.addRow("标注颜色", row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

        if class_def:
            self.id_spin.setValue(class_def.class_id)
            self.name_edit.setText(class_def.name)

    def _apply_color(self) -> None:
        self.color_preview.setStyleSheet(f"background:{self.color_value}; border:1px solid #1c2331;")

    def pick_color(self) -> None:
        color = QColorDialog.getColor(QColor(self.color_value), self, "选择标注颜色")
        if color.isValid():
            self.color_value = color.name()
            self._apply_color()

    def get_value(self) -> ClassDef:
        return ClassDef(self.id_spin.value(), self.name_edit.text().strip(), self.color_value)


class SplitDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("数据集拆分")
        self.resize(320, 180)
        self.train_spin = QDoubleSpinBox()
        self.val_spin = QDoubleSpinBox()
        self.train_spin.setRange(0.0, 1.0)
        self.val_spin.setRange(0.0, 1.0)
        self.train_spin.setSingleStep(0.05)
        self.val_spin.setSingleStep(0.05)
        self.train_spin.setValue(0.7)
        self.val_spin.setValue(0.2)

        form = QFormLayout()
        form.addRow("训练集比例", self.train_spin)
        form.addRow("验证集比例", self.val_spin)
        form.addRow("测试集比例", QLabel("自动为 1 - 训练 - 验证"))

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def ratios(self) -> tuple[float, float]:
        return self.train_spin.value(), self.val_spin.value()


class VisualEnhancementDialog(QDialog):
    def __init__(self, saturation: int, contrast: int, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("视觉增强")
        self.setModal(True)
        self.resize(360, 180)

        self.saturation_slider = QSlider(Qt.Orientation.Horizontal)
        self.saturation_slider.setRange(0, 200)
        self.saturation_slider.setValue(int(saturation))
        self.saturation_value_label = QLabel()

        self.contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_slider.setRange(0, 200)
        self.contrast_slider.setValue(int(contrast))
        self.contrast_value_label = QLabel()

        self.saturation_slider.valueChanged.connect(self._update_value_labels)
        self.contrast_slider.valueChanged.connect(self._update_value_labels)

        form = QFormLayout()
        form.addRow("饱和度", self._build_slider_row(self.saturation_slider, self.saturation_value_label))
        form.addRow("对比度", self._build_slider_row(self.contrast_slider, self.contrast_value_label))

        reset_button = QPushButton("重置")
        close_button = QPushButton("关闭")
        reset_button.clicked.connect(self.reset_values)
        close_button.clicked.connect(self.accept)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        button_row.addWidget(reset_button)
        button_row.addWidget(close_button)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(button_row)

        self._update_value_labels()

    @staticmethod
    def _build_slider_row(slider: QSlider, value_label: QLabel) -> QWidget:
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(slider, 1)
        row_layout.addWidget(value_label)
        return row_widget

    def _update_value_labels(self) -> None:
        self.saturation_value_label.setText(f"{self.saturation_slider.value()}%")
        self.contrast_value_label.setText(f"{self.contrast_slider.value()}%")

    def reset_values(self) -> None:
        self.saturation_slider.setValue(100)
        self.contrast_slider.setValue(100)


class FineWheelListWidget(QListWidget):
    def __init__(self, wheel_step_px: int = 12, parent=None) -> None:
        super().__init__(parent)
        self._wheel_step_px = max(1, int(wheel_step_px))

    def wheelEvent(self, event) -> None:
        pixel_delta_y = event.pixelDelta().y()
        delta_y = pixel_delta_y if pixel_delta_y != 0 else event.angleDelta().y()
        if delta_y == 0:
            super().wheelEvent(event)
        scroll_delta = self._wheel_step_px if delta_y > 0 else -self._wheel_step_px
        scrollbar = self.verticalScrollBar()
        scrollbar.setValue(scrollbar.value() - scroll_delta)
        event.accept()


class CheckOnlyImageListWidget(FineWheelListWidget):
    def _checkbox_hit_rect(self, item: QListWidgetItem) -> QRect:
        item_rect = self.visualItemRect(item)
        if not item_rect.isValid():
            return QRect()

        option = QStyleOptionViewItem()
        self.initViewItemOption(option)
        option.rect = item_rect
        option.features |= QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        option.checkState = item.checkState()

        indicator_rect = self.style().subElementRect(
            QStyle.SubElement.SE_ItemViewItemCheckIndicator,
            option,
            self,
        )
        if not indicator_rect.isValid():
            indicator_width = self.style().pixelMetric(QStyle.PixelMetric.PM_IndicatorWidth, None, self)
            indicator_height = self.style().pixelMetric(QStyle.PixelMetric.PM_IndicatorHeight, None, self)
            indicator_rect = QRect(
                item_rect.left() + 8,
                item_rect.center().y() - max(1, indicator_height) // 2,
                max(1, indicator_width),
                max(1, indicator_height),
            )

        expanded_rect = indicator_rect.adjusted(-6, -4, 10, 4)
        return expanded_rect.intersected(item_rect)

    @staticmethod
    def _toggle_item_check_state(item: QListWidgetItem) -> None:
        item.setCheckState(
            Qt.CheckState.Unchecked
            if item.checkState() == Qt.CheckState.Checked
            else Qt.CheckState.Checked
        )

    def mousePressEvent(self, event) -> None:
        position = event.position().toPoint()
        item = self.itemAt(position)
        if item is None:
            super().mousePressEvent(event)
            return
        if event.button() == Qt.MouseButton.LeftButton and self._checkbox_hit_rect(item).contains(position):
            self._toggle_item_check_state(item)
            self.setFocus()
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            item = self.currentItem()
            if item is not None:
                self._toggle_item_check_state(item)
                event.accept()
                return
        super().keyPressEvent(event)


class SplitDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("数据集拆分")
        self.resize(360, 180)
        self.train_spin = QDoubleSpinBox()
        self.val_spin = QDoubleSpinBox()
        self.train_spin.setRange(0.0, 1.0)
        self.val_spin.setRange(0.0, 1.0)
        self.train_spin.setSingleStep(0.05)
        self.val_spin.setSingleStep(0.05)
        self.train_spin.setValue(0.7)
        self.val_spin.setValue(0.3)

        form = QFormLayout()
        form.addRow("训练集比例", self.train_spin)
        form.addRow("验证集比例", self.val_spin)
        form.addRow("拆分说明", QLabel("仅输出 train / val；且 train + val 需 <= 1"))

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def ratios(self) -> tuple[float, float]:
        return self.train_spin.value(), self.val_spin.value()


@dataclass
class ImageSetLoadResult:
    token: int
    set_name: str
    images_dir: Path
    labels_dir: Path
    records: list
    dataset_annotation_type: AnnotationType | None
    mixed_annotation_types: bool
    label_class_ids: list[int]


@dataclass
class DatasetLoadResult:
    token: int
    manual_path_mode: bool
    dataset_layout_mode: str
    dataset_root: Path
    images_root: Path
    labels_root: Path
    image_sets: list[tuple[str, Path, Path]]
    dataset_class_ids: list[int]
    dataset_keypoint_count: int
    dataset_keypoint_requires_input: bool
    dataset_keypoint_message: str
    default_set_name: str
    active_set_name: str
    active_set: ImageSetLoadResult
    prompt_for_classes: bool


@dataclass
class ValidationRunResult:
    token: int
    issues: list[ValidationIssue]
    class_image_counts_by_set: dict[str, dict[int, int]]


class TaskCancelled(Exception):
    """Raised when a background task is cancelled via the progress dialog."""


class BackgroundWorker(QObject):
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(str, int, int)
    cancelled = pyqtSignal()

    def __init__(self, func: Callable[..., object]) -> None:
        super().__init__()
        self._func = func
        self._cancel_flag = False

    def cancel(self) -> None:
        self._cancel_flag = True

    def run(self) -> None:
        try:
            try:
                result = self._func(self._emit_progress)
            except TypeError:
                try:
                    result = self._func()
                except Exception as exc:
                    self.failed.emit(format_exception_message(exc))
                    return
            if self._cancel_flag:
                self.cancelled.emit()
                return
            self.finished.emit(result)
        except TaskCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(format_exception_message(exc))

    def _is_cancelled(self) -> bool:
        return self._cancel_flag

    def _emit_progress(self, message: str, current: int, total: int) -> None:
        if self._cancel_flag:
            raise TaskCancelled()
        self.progress.emit(message, int(current), int(total))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.config = ConfigManager()
        self.class_defs = self.config.get_classes()
        self.dataset_root = Path()
        self.images_root = Path()
        self.labels_root = Path()
        self.images_dir = Path()
        self.labels_dir = Path()
        self.image_sets: dict[str, tuple[Path, Path]] = {}
        self.current_set_name = ""
        self.manual_path_mode = False
        self.dataset_layout_mode = DATASET_LAYOUT_SPLIT
        self.records = []
        self.validation_issues: list[ValidationIssue] = []
        self.current_row = -1
        self._loading_image = False
        self._syncing_class_combo = False
        self._syncing_selected_class_combo = False
        self._syncing_click_relabel_combo = False
        self._updating_tool_combo = False
        self.dataset_annotation_type: AnnotationType | None = None
        self._focus_mode = False
        self._focus_optional_widgets: list[QWidget] = []
        self._pre_focus_main_state = b""
        self._pre_focus_root_state = b""
        self._pre_focus_maximized = False
        self._pre_focus_fullscreen = False
        self._dataset_task_thread: QThread | None = None
        self._dataset_task_worker: BackgroundWorker | None = None
        self._validation_task_thread: QThread | None = None
        self._validation_task_worker: BackgroundWorker | None = None
        self._load_progress_dialog: QProgressDialog | None = None
        self._image_list_build_timer = QTimer(self)
        self._image_list_build_timer.setSingleShot(True)
        self._image_list_build_timer.timeout.connect(self._build_next_image_list_batch)
        self._pending_image_set_result: ImageSetLoadResult | None = None
        self._pending_image_list_default_row = -1
        self._pending_image_list_display_name = ""
        self._image_list_build_index = 0
        self._load_token = 0
        self._validation_token = 0
        self._thumbnail_token = 0
        self._thumbnail_rows: list[int] = []
        self._image_list_batch_size = 400
        self.dataset_keypoint_count = 0
        self.display_saturation = 100
        self.display_contrast = 100
        try:
            configured_line_width = float(
                self.config.get("annotation_line_width", ANNOTATION_LINE_WIDTH_DEFAULT)
            )
        except (TypeError, ValueError):
            configured_line_width = ANNOTATION_LINE_WIDTH_DEFAULT
        self.annotation_line_width = clamp_annotation_line_width(configured_line_width)
        self._thumbnail_timer = QTimer(self)
        self._thumbnail_timer.timeout.connect(self._load_next_thumbnail_batch)

        self.setWindowTitle("YOLO 数据集管理与标注工具")
        self.resize(1580, 980)
        self._build_ui()
        self._apply_style()
        self._bind_shortcuts()
        self._load_geometry()
        self._load_splitter_state()
        self._refresh_class_views()
        self.canvas.set_classes(self.class_defs)
        self.canvas.set_pose_keypoint_count(self.dataset_keypoint_count)
        self.canvas.set_annotation_line_width(self.annotation_line_width)
        self.canvas.set_visual_enhancement(self.display_saturation, self.display_contrast)
        self._on_tool_changed()

    def _build_ui(self) -> None:
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("准备就绪")

        central = QWidget()
        self.setCentralWidget(central)

        self.root_splitter = QSplitter(Qt.Orientation.Vertical)
        self.root_splitter.setObjectName("rootSplitter")
        self.root_splitter.setHandleWidth(10)
        self.root_splitter.setOpaqueResize(False)
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setObjectName("mainSplitter")
        self.main_splitter.setHandleWidth(10)
        self.main_splitter.setOpaqueResize(False)
        self.root_splitter.addWidget(self.main_splitter)

        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setMaximumHeight(180)
        self.root_splitter.addWidget(self.log_output)
        self.root_splitter.setStretchFactor(0, 6)
        self.root_splitter.setStretchFactor(1, 1)

        self.left_panel = self._build_left_panel()
        self.center_panel = self._build_center_panel()
        self.right_panel = self._build_right_panel()
        self.left_panel.setMinimumWidth(180)
        self.right_panel.setMinimumWidth(220)
        self.center_panel.setMinimumWidth(260)

        self.main_splitter.addWidget(self.left_panel)
        self.main_splitter.addWidget(self.center_panel)
        self.main_splitter.addWidget(self.right_panel)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setSizes([320, 920, 360])

        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.root_splitter)

    def _build_left_panel(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        clear_button = QPushButton("清空目录")
        clear_button.clicked.connect(self.clear_dataset_paths)
        apply_path_button = QPushButton("应用目录")
        apply_path_button.clicked.connect(self.apply_dataset_paths)
        browse_images_button = QPushButton("图片目录")
        browse_labels_button = QPushButton("标签目录")
        browse_images_button.clicked.connect(self.browse_images_dir)
        browse_labels_button.clicked.connect(self.browse_labels_dir)

        self.images_dir_edit = QLineEdit()
        self.labels_dir_edit = QLineEdit()
        self.images_dir_edit.setPlaceholderText("图片目录")
        self.labels_dir_edit.setPlaceholderText("标签目录")
        self.images_dir_edit.returnPressed.connect(self.apply_dataset_paths)
        self.labels_dir_edit.returnPressed.connect(self.apply_dataset_paths)

        self.images_dir_label = QLabel("图片目录：未加载")
        self.labels_dir_label = QLabel("标签目录：未加载")
        self.dataset_info_label = QLabel("数据集：0 张图片")
        for label in (self.images_dir_label, self.labels_dir_label, self.dataset_info_label):
            label.setWordWrap(True)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        nav_row = QHBoxLayout()
        prev_button = QPushButton("上一张")
        next_button = QPushButton("下一张")
        prev_button.clicked.connect(self.show_previous_image)
        next_button.clicked.connect(self.show_next_image)
        nav_row.addWidget(prev_button)
        nav_row.addWidget(next_button)

        self.image_set_list = FineWheelListWidget(wheel_step_px=12)
        self.image_set_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.image_set_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.image_set_list.verticalScrollBar().setSingleStep(12)
        self.image_set_list.currentRowChanged.connect(self._on_image_set_changed)
        self.image_set_list.itemSelectionChanged.connect(self._update_dataset_info)

        self.image_list = CheckOnlyImageListWidget(wheel_step_px=12)
        self.image_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.image_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.image_list.verticalScrollBar().setSingleStep(12)
        self.image_list.setUniformItemSizes(True)
        self.image_list.setSpacing(0)
        self.image_list.currentRowChanged.connect(self.open_image_at_row)
        self.image_list.itemSelectionChanged.connect(self._update_dataset_info)
        self.image_list.itemChanged.connect(lambda *_args: self._update_dataset_info())
        self.image_name_search_edit = QLineEdit()
        self.image_name_search_edit.setPlaceholderText("输入图片名后回车定位")
        self.image_name_search_edit.returnPressed.connect(self.locate_image_by_name)
        locate_image_button = QPushButton("定位图片")
        locate_image_button.clicked.connect(self.locate_image_by_name)

        path_row_1 = QHBoxLayout()
        path_row_1.addWidget(self.images_dir_edit, 1)
        path_row_1.addWidget(browse_images_button)

        path_row_2 = QHBoxLayout()
        path_row_2.addWidget(self.labels_dir_edit, 1)
        path_row_2.addWidget(browse_labels_button)

        action_row = QHBoxLayout()
        action_row.addWidget(clear_button)
        action_row.addWidget(apply_path_button)

        search_row = QHBoxLayout()
        search_row.addWidget(self.image_name_search_edit, 1)
        search_row.addWidget(locate_image_button)

        layout.addLayout(path_row_1)
        layout.addLayout(path_row_2)
        layout.addLayout(action_row)
        layout.addWidget(self.images_dir_label)
        layout.addWidget(self.labels_dir_label)
        layout.addWidget(QLabel("图片集"))
        layout.addWidget(self.image_set_list)
        layout.addWidget(self.dataset_info_label)
        layout.addLayout(nav_row)
        layout.addLayout(search_row)
        layout.addWidget(self.image_list, 1)
        return widget

    def _build_center_panel(self) -> QWidget:
        widget = QWidget()
        widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(widget)

        self.canvas = AnnotationCanvas()
        self.canvas.annotations_changed.connect(self._on_canvas_annotations_changed)
        self.canvas.status_message.connect(self._show_status)
        self.canvas.selection_changed.connect(self._on_canvas_selection_changed)
        self.canvas.error_message.connect(self._show_canvas_error)

        toolbar_group = QGroupBox("标注工具")
        toolbar_group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        toolbar_layout = QVBoxLayout(toolbar_group)
        toolbar_top_row = QHBoxLayout()
        toolbar_bottom_row = QHBoxLayout()
        toolbar_layout.setContentsMargins(10, 12, 10, 10)
        toolbar_layout.setSpacing(6)
        toolbar_top_row.setSpacing(6)
        toolbar_bottom_row.setSpacing(6)

        self.tool_combo = QComboBox()
        self.tool_combo.addItem("选择/编辑", "select")
        self.tool_combo.addItem("检测", "detect")
        self.tool_combo.addItem("分割", "segment")
        self.tool_combo.addItem("姿态", "pose")
        self.tool_combo.currentIndexChanged.connect(self._on_tool_changed)
        self.tool_combo.setMaximumWidth(118)
        self.tool_combo.setFixedHeight(30)

        self.class_combo = QComboBox()
        self.class_combo.currentIndexChanged.connect(self._on_class_changed)
        self.class_combo.setMinimumWidth(170)
        self.class_combo.setFixedHeight(30)
        self.class_color_preview = QLabel("    ")
        self.class_color_preview.setFixedWidth(22)
        self.class_color_preview.setStyleSheet("border:1px solid #d7deea; border-radius:4px;")

        self.line_width_spin = QDoubleSpinBox()
        self.line_width_spin.setRange(ANNOTATION_LINE_WIDTH_MIN, ANNOTATION_LINE_WIDTH_MAX)
        self.line_width_spin.setSingleStep(0.1)
        self.line_width_spin.setDecimals(1)
        self.line_width_spin.setSuffix(" px")
        self.line_width_spin.setValue(self.annotation_line_width)
        self.line_width_spin.setFixedWidth(112)
        self.line_width_spin.setFixedHeight(30)
        self.line_width_spin.valueChanged.connect(self._on_annotation_line_width_changed)

        zoom_in_button = QPushButton("放大")
        zoom_out_button = QPushButton("缩小")
        reset_zoom_button = QPushButton("适应窗口")
        save_button = QPushButton("保存")
        undo_button = QPushButton("撤销")
        redo_button = QPushButton("重做")
        clear_button = QPushButton("清空当前")
        delete_ann_button = QPushButton("删除标注")
        apply_class_button = QPushButton("应用到选中")
        visual_enhancement_button = QPushButton("视觉增强")
        prev_image_button = QPushButton("上一张")
        next_image_button = QPushButton("下一张")
        self.focus_mode_button = QPushButton("专注标注")
        self.focus_mode_button.setCheckable(True)

        zoom_in_button.clicked.connect(lambda: self.canvas.zoom(1.15))
        zoom_out_button.clicked.connect(lambda: self.canvas.zoom(0.87))
        reset_zoom_button.clicked.connect(self.canvas.reset_zoom)
        save_button.clicked.connect(self.save_current_annotations)
        undo_button.clicked.connect(self.canvas.undo)
        redo_button.clicked.connect(self.canvas.redo)
        clear_button.clicked.connect(self.clear_current_annotations)
        delete_ann_button.clicked.connect(self.canvas.delete_selected)
        apply_class_button.clicked.connect(self.apply_current_class_to_selection)
        visual_enhancement_button.clicked.connect(self.show_visual_enhancement_dialog)
        prev_image_button.clicked.connect(self.show_previous_image)
        next_image_button.clicked.connect(self.show_next_image)
        self.focus_mode_button.clicked.connect(self.toggle_focus_mode)
        zoom_in_button.setText("+")
        zoom_out_button.setText("-")
        reset_zoom_button.setText("适配")
        save_button.setText("保存")
        undo_button.setText("撤销")
        redo_button.setText("重做")
        clear_button.setText("清空")
        delete_ann_button.setText("删标注")
        apply_class_button.setText("应用")
        visual_enhancement_button.setText("视觉增强")
        prev_image_button.setText("<")
        next_image_button.setText(">")
        self.focus_mode_button.setText("专注")
        for button in (
            zoom_in_button,
            zoom_out_button,
            reset_zoom_button,
            save_button,
            undo_button,
            redo_button,
            clear_button,
            delete_ann_button,
            apply_class_button,
            visual_enhancement_button,
            prev_image_button,
            next_image_button,
            self.focus_mode_button,
        ):
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.setProperty("compact", True)
            button.setFixedHeight(30)

        tool_label = QLabel("工具")
        class_label = QLabel("当前类别")
        line_width_label = QLabel("线宽")

        toolbar_top_row.addWidget(tool_label)
        toolbar_top_row.addWidget(self.tool_combo)
        toolbar_top_row.addWidget(class_label)
        toolbar_top_row.addWidget(self.class_combo, 1)
        toolbar_top_row.addWidget(self.class_color_preview)
        toolbar_top_row.addWidget(line_width_label)
        toolbar_top_row.addWidget(self.line_width_spin)
        toolbar_top_row.addWidget(apply_class_button)
        toolbar_top_row.addWidget(visual_enhancement_button)
        toolbar_top_row.addStretch(1)
        toolbar_top_row.addWidget(self.focus_mode_button)

        toolbar_bottom_row.addWidget(prev_image_button)
        toolbar_bottom_row.addWidget(next_image_button)
        toolbar_bottom_row.addWidget(zoom_in_button)
        toolbar_bottom_row.addWidget(zoom_out_button)
        toolbar_bottom_row.addWidget(reset_zoom_button)
        toolbar_bottom_row.addWidget(save_button)
        toolbar_bottom_row.addWidget(undo_button)
        toolbar_bottom_row.addWidget(redo_button)
        toolbar_bottom_row.addWidget(clear_button)
        toolbar_bottom_row.addWidget(delete_ann_button)
        toolbar_bottom_row.addStretch(1)

        toolbar_layout.addLayout(toolbar_top_row)
        toolbar_layout.addLayout(toolbar_bottom_row)

        progress_widget = QWidget()
        toolbar_group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        progress_widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        progress_layout = QHBoxLayout(progress_widget)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        progress_layout.setSpacing(10)
        self.image_position_label = QLabel("当前位置：0/0")
        self.annotation_progress_label = QLabel("标注进度：0/0")
        self.focus_mode_hint_label = QLabel("F11 全屏标注")
        self.annotation_progress_bar = QProgressBar()
        self.annotation_progress_bar.setMinimum(0)
        self.annotation_progress_bar.setMaximum(1)
        self.annotation_progress_bar.setValue(0)
        self.annotation_progress_bar.setFormat("0%")
        self.annotation_progress_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        progress_layout.addWidget(self.image_position_label)
        progress_layout.addWidget(self.annotation_progress_label)
        progress_layout.addWidget(self.annotation_progress_bar, 1)
        progress_layout.addWidget(self.focus_mode_hint_label)

        self.image_meta_label = QLabel("当前图片：未加载")
        self.image_meta_label.setWordWrap(True)
        self.image_meta_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._focus_optional_widgets = [apply_class_button, clear_button, delete_ann_button]

        layout.addWidget(toolbar_group)
        layout.addWidget(progress_widget)
        layout.addWidget(self.image_meta_label)
        layout.addWidget(self.canvas, 1)
        return widget

    def _build_right_panel(self) -> QWidget:
        widget = QWidget()
        widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(widget)

        header_row = QHBoxLayout()
        header_row.addStretch(1)
        help_button = QPushButton("?")
        help_button.setFixedSize(30, 30)
        help_button.setToolTip("查看数据工具操作指南")
        help_button.clicked.connect(self.show_data_tools_guide)
        header_row.addWidget(help_button)

        tabs = QTabWidget()
        tabs.addTab(self._build_class_tab(), "类别管理")
        tabs.addTab(self._build_tools_tab(), "数据工具")
        tabs.addTab(self._build_label_preview_tab(), "标签预览")
        layout.addLayout(header_row)
        layout.addWidget(tabs)
        return widget

    def _build_class_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        selected_group = QGroupBox("选中标注")
        selected_layout = QFormLayout(selected_group)
        self.selected_ann_info_label = QLabel("未选中标注")
        self.selected_ann_class_combo = QComboBox()
        self.selected_ann_class_combo.setEnabled(False)
        self.selected_ann_class_combo.currentIndexChanged.connect(self._on_selected_annotation_class_changed)
        self.click_relabel_class_combo = QComboBox()
        self.click_relabel_class_combo.currentIndexChanged.connect(self._on_click_relabel_class_changed)
        self.click_relabel_toggle_button = QPushButton("点击改类")
        self.click_relabel_toggle_button.setCheckable(True)
        self.click_relabel_toggle_button.toggled.connect(self._on_click_relabel_toggled)
        self.click_relabel_toggle_button.setProperty("compact", True)
        self.click_relabel_toggle_button.setFixedHeight(30)
        self.click_relabel_hint_label = QLabel("选择目标类别后开启，左键单击标注框即可连续修改类别。")
        self.click_relabel_hint_label.setWordWrap(True)
        selected_layout.addRow("当前状态", self.selected_ann_info_label)
        selected_layout.addRow("当前类别", self.selected_ann_class_combo)
        selected_layout.addRow("批量改类", self.click_relabel_class_combo)
        selected_layout.addRow("", self.click_relabel_toggle_button)
        selected_layout.addRow("", self.click_relabel_hint_label)

        self.class_table = QTableWidget(0, 3)
        self.class_table.setHorizontalHeaderLabels(["ID", "名称", "颜色"])
        self.class_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.class_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.class_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.class_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.class_table.itemSelectionChanged.connect(self._sync_class_combo_from_table)

        button_row = QHBoxLayout()
        add_button = QPushButton("新增类别")
        edit_button = QPushButton("编辑类别")
        delete_button = QPushButton("删除类别")
        add_button.clicked.connect(self.add_class)
        edit_button.clicked.connect(self.edit_class)
        delete_button.clicked.connect(self.delete_class)
        button_row.addWidget(add_button)
        button_row.addWidget(edit_button)
        button_row.addWidget(delete_button)

        self.pose_count_spin = QSpinBox()
        self.pose_count_spin.setRange(0, 256)
        self.pose_count_spin.setValue(self.dataset_keypoint_count)
        self.pose_count_spin.valueChanged.connect(self._on_pose_count_changed)

        form = QFormLayout()
        form.addRow("关键点数量", self.pose_count_spin)

        layout.addWidget(selected_group)
        layout.addWidget(self.class_table, 1)
        layout.addLayout(button_row)
        layout.addLayout(form)
        return widget

    def _build_tools_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        validate_button = QPushButton("一键校验")
        validate_button.clicked.connect(self.run_validation)
        delete_issue_button = QPushButton("删除异常文件")
        delete_issue_button.clicked.connect(self.delete_selected_issues)
        delete_selected_button = QPushButton("删除所选图片")
        delete_selected_button.clicked.connect(self.delete_selected_images)
        copy_button = QPushButton("复制选中图片")
        move_button = QPushButton("移动选中图片")
        rename_button = QPushButton("重命名选中图片")
        split_button = QPushButton("数据集拆分")
        merge_button = QPushButton("数据集合并")
        export_button = QPushButton("导出选中图片")
        empty_label_button = QPushButton("生成空标签")

        copy_button.clicked.connect(lambda: self.copy_or_move_selected(move=False))
        move_button.clicked.connect(lambda: self.copy_or_move_selected(move=True))
        rename_button.clicked.connect(self.rename_selected_images)
        split_button.clicked.connect(self.split_current_dataset)
        merge_button.clicked.connect(self.merge_other_datasets)
        export_button.clicked.connect(self.export_current_dataset)
        empty_label_button.clicked.connect(self.generate_empty_labels)

        self.issue_table = QTableWidget(0, 5)
        self.issue_table.setHorizontalHeaderLabels(["级别", "编码", "文件", "行号", "说明"])
        issue_header = self.issue_table.horizontalHeader()
        issue_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        issue_header.setStretchLastSection(False)
        self.issue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.issue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.issue_table.cellDoubleClicked.connect(self.locate_issue_row)
        self.class_report_summary_label = QLabel("类别图片数报告：未生成")
        self.class_report_summary_label.setWordWrap(True)
        self.class_report_table = QTableWidget(0, 0)
        self.class_report_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.class_report_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.class_report_table.verticalHeader().setVisible(False)
        class_report_header = self.class_report_table.horizontalHeader()
        class_report_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        class_report_header.setStretchLastSection(True)

        layout.addWidget(validate_button)
        layout.addWidget(delete_issue_button)
        layout.addWidget(delete_selected_button)
        layout.addWidget(copy_button)
        layout.addWidget(move_button)
        layout.addWidget(rename_button)
        layout.addWidget(split_button)
        layout.addWidget(merge_button)
        layout.addWidget(export_button)
        layout.addWidget(empty_label_button)
        layout.addWidget(self.issue_table, 1)
        layout.addWidget(self.class_report_summary_label)
        layout.addWidget(self.class_report_table, 1)
        return widget

    def _build_label_preview_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        self.label_preview_path_label = QLabel("当前标签文件：未加载")
        self.label_preview_path_label.setWordWrap(True)

        self.label_preview_text = QTextEdit()
        self.label_preview_text.setReadOnly(True)
        self.label_preview_text.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.label_preview_text.setPlaceholderText("切换图片后将在这里显示当前图片的完整标签内容。")

        layout.addWidget(self.label_preview_path_label)
        layout.addWidget(self.label_preview_text, 1)
        return widget

    def _refresh_label_preview(self, label_path: Path | None = None) -> None:
        current_label_path = label_path
        if current_label_path is None and 0 <= self.current_row < len(self.records):
            current_label_path = self.records[self.current_row].label_path

        if not current_label_path:
            self.label_preview_path_label.setText("当前标签文件：未加载")
            self.label_preview_text.clear()
            return

        self.label_preview_path_label.setText(f"当前标签文件：{current_label_path}")
        if not current_label_path.exists():
            self.label_preview_text.setPlainText("（无标签文件）")
            return

        try:
            content = read_text_file(current_label_path, "标签文件")
        except (OSError, UnicodeError, MemoryError) as exc:
            self.label_preview_text.setPlainText(f"读取标签失败：{exc}")
            return

        if content.strip():
            self.label_preview_text.setPlainText(content)
        else:
            self.label_preview_text.setPlainText("（空标签 — 标签文件存在但无内容，已计入标注进度）")

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
                background: #f5f7fb;
                color: #1c2331;
            }
            QMainWindow, QTabWidget::pane, QGroupBox {
                background: #f5f7fb;
            }
            QPushButton {
                background: #17324d;
                color: white;
                border: 0;
                border-radius: 8px;
                padding: 8px 12px;
            }
            QPushButton:hover {
                background: #20486f;
            }
            QPushButton:checked {
                background: #c05621;
            }
            QPushButton:checked:hover {
                background: #dd6b20;
            }
            QPushButton[compact="true"] {
                padding: 5px 10px;
                border-radius: 7px;
            }
            QListWidget, QTableWidget, QTextEdit, QComboBox, QLineEdit {
                background: white;
                border: 1px solid #d7deea;
                border-radius: 8px;
                padding: 4px;
            }
            QSpinBox, QDoubleSpinBox {
                background: white;
                border: 1px solid #d7deea;
                border-radius: 8px;
                padding: 3px 24px 3px 6px;
            }
            QHeaderView::section {
                background: #e9eef6;
                padding: 6px;
                border: 0;
                border-bottom: 1px solid #d7deea;
            }
            QGroupBox {
                border: 1px solid #d7deea;
                border-radius: 10px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QProgressBar {
                background: white;
                border: 1px solid #d7deea;
                border-radius: 7px;
                min-height: 16px;
                text-align: center;
            }
            QProgressBar::chunk {
                background: #2f9e44;
                border-radius: 6px;
            }
            QSplitter::handle {
                background: #d7deea;
                border-radius: 4px;
            }
            QSplitter::handle:hover {
                background: #a5b4c7;
            }
            """
        )

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+O"), self, self.load_dataset_dialog)
        QShortcut(QKeySequence("Ctrl+S"), self, self.save_current_annotations)
        QShortcut(QKeySequence("Ctrl+Z"), self, self.canvas.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, self.canvas.redo)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, lambda: self._handle_arrow_shortcut(Qt.Key.Key_Left))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, lambda: self._handle_arrow_shortcut(Qt.Key.Key_Right))
        QShortcut(QKeySequence("A"), self, self.show_previous_image)
        QShortcut(QKeySequence("D"), self, self.show_next_image)
        QShortcut(QKeySequence("1"), self, lambda: self._set_tool_by_value("select"))
        QShortcut(QKeySequence("2"), self, lambda: self._set_tool_by_value("detect"))
        QShortcut(QKeySequence("3"), self, lambda: self._set_tool_by_value("segment"))
        QShortcut(QKeySequence("4"), self, lambda: self._set_tool_by_value("pose"))
        QShortcut(QKeySequence(Qt.Key.Key_F11), self, self.toggle_focus_mode)
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, self._delete_context)

    def _handle_arrow_shortcut(self, key: Qt.Key) -> None:
        if self.canvas.hasFocus() and self.canvas.has_selection():
            delta_map = {
                Qt.Key.Key_Left: (-1, 0),
                Qt.Key.Key_Right: (1, 0),
                Qt.Key.Key_Up: (0, -1),
                Qt.Key.Key_Down: (0, 1),
            }
            delta = delta_map.get(key)
            if delta is not None:
                self.canvas.nudge_selected_annotations(*delta)
                return
        if key == Qt.Key.Key_Left:
            self.show_previous_image()
        elif key == Qt.Key.Key_Right:
            self.show_next_image()

    def _load_geometry(self) -> None:
        raw = self.config.get("window_geometry", "")
        if raw:
            self.restoreGeometry(bytes.fromhex(raw))

    def _load_splitter_state(self) -> None:
        self._restore_splitter_state(self.main_splitter, self.config.get("main_splitter_state", ""))
        self._restore_splitter_state(self.root_splitter, self.config.get("root_splitter_state", ""))

    @staticmethod
    def _restore_splitter_state(splitter: QSplitter, raw: str) -> None:
        if raw:
            try:
                splitter.restoreState(bytes.fromhex(raw))
            except ValueError:
                return

    def _save_splitter_state(self) -> None:
        if self._focus_mode:
            main_state = self._pre_focus_main_state or bytes(self.main_splitter.saveState())
            root_state = self._pre_focus_root_state or bytes(self.root_splitter.saveState())
        else:
            main_state = bytes(self.main_splitter.saveState())
            root_state = bytes(self.root_splitter.saveState())
        self.config.set("main_splitter_state", main_state.hex())
        self.config.set("root_splitter_state", root_state.hex())

    def closeEvent(self, event) -> None:
        if self._focus_mode:
            self._exit_focus_mode(silent=True)
        self._save_splitter_state()
        self.config.set("window_geometry", bytes(self.saveGeometry()).hex())
        super().closeEvent(event)

    def _refresh_class_views(self) -> None:
        self.class_table.setRowCount(0)
        current_class_value = self.class_combo.currentData()
        selected_class_value = self.selected_ann_class_combo.currentData()
        click_relabel_value = self.click_relabel_class_combo.currentData()
        self.class_combo.blockSignals(True)
        self.selected_ann_class_combo.blockSignals(True)
        self.click_relabel_class_combo.blockSignals(True)
        self.class_combo.clear()
        self.selected_ann_class_combo.clear()
        self.click_relabel_class_combo.clear()
        for class_def in self.class_defs:
            row = self.class_table.rowCount()
            self.class_table.insertRow(row)
            id_item = QTableWidgetItem(str(class_def.class_id))
            name_item = QTableWidgetItem(class_def.name)
            color_item = QTableWidgetItem(class_def.color)
            color_item.setBackground(QColor(class_def.color))
            self.class_table.setItem(row, 0, id_item)
            self.class_table.setItem(row, 1, name_item)
            self.class_table.setItem(row, 2, color_item)
            self.class_combo.addItem(f"{class_def.class_id} - {class_def.name}", class_def.class_id)
            self.selected_ann_class_combo.addItem(f"{class_def.class_id} - {class_def.name}", class_def.class_id)
            self.click_relabel_class_combo.addItem(f"{class_def.class_id} - {class_def.name}", class_def.class_id)
        self.class_combo.blockSignals(False)
        self.selected_ann_class_combo.blockSignals(False)
        self.click_relabel_class_combo.blockSignals(False)
        if self.class_defs:
            self._restore_combo_value(self.class_combo, current_class_value)
            self._restore_combo_value(self.selected_ann_class_combo, selected_class_value)
            self._restore_combo_value(self.click_relabel_class_combo, click_relabel_value)
            self.canvas.set_current_class_id(int(self.class_combo.currentData()))
        else:
            self.click_relabel_toggle_button.setChecked(False)
        self._update_class_color_preview()
        self._sync_click_relabel_mode()

    @staticmethod
    def _restore_combo_value(combo: QComboBox, value: object) -> None:
        if combo.count() <= 0:
            return
        if value is not None:
            for index in range(combo.count()):
                if combo.itemData(index) == value:
                    combo.setCurrentIndex(index)
                    return
        combo.setCurrentIndex(0)

    def _sync_click_relabel_mode(self) -> None:
        target_value = self.click_relabel_class_combo.currentData()
        enabled = self.click_relabel_toggle_button.isChecked() and target_value is not None
        self.canvas.set_click_relabel_class_id(int(target_value) if enabled else None)
        self.click_relabel_toggle_button.setEnabled(target_value is not None)
        self.click_relabel_toggle_button.setText("退出点击改类" if enabled else "点击改类")

    @staticmethod
    def _default_class_color(index: int) -> str:
        if index < len(DEFAULT_CLASSES):
            return DEFAULT_CLASSES[index].color
        palette = [
            "#ff922b",
            "#845ef7",
            "#20c997",
            "#f06595",
            "#339af0",
            "#94d82d",
            "#fcc419",
            "#ff6b6b",
        ]
        return palette[index % len(palette)]

    def _build_default_classes_for_ids(self, class_ids: list[int]) -> list[ClassDef]:
        if not class_ids:
            return [ClassDef(0, "class_0", self._default_class_color(0))]
        result: list[ClassDef] = []
        for index, class_id in enumerate(sorted(class_ids)):
            result.append(ClassDef(class_id, f"class_{class_id}", self._default_class_color(index)))
        return result

    def _apply_dataset_classes(self, classes: list[ClassDef], source_text: str) -> None:
        self.class_defs = sorted(classes, key=lambda item: item.class_id)
        self.config.set_classes(self.class_defs)
        self._refresh_class_views()
        self.canvas.set_classes(self.class_defs)
        self.log(source_text)

    def _set_dataset_keypoint_count(self, count: int, source_text: str | None = None) -> None:
        normalized = max(0, int(count))
        self.dataset_keypoint_count = normalized
        self.pose_count_spin.blockSignals(True)
        self.pose_count_spin.setValue(normalized)
        self.pose_count_spin.blockSignals(False)
        self.canvas.set_pose_keypoint_count(normalized)
        if source_text:
            self.log(source_text)

    def _configure_dataset_keypoint_count(self, count: int, requires_input: bool, message: str) -> None:
        if not requires_input:
            self._set_dataset_keypoint_count(count, f"已从当前数据集自动读取关键点数量：{count}")
            return

        value, ok = QInputDialog.getInt(
            self,
            "设置关键点数量",
            f"{message}\n\n请输入当前数据集的关键点数量：",
            0,
            0,
            256,
            1,
        )
        if not ok:
            value = 0
        self._set_dataset_keypoint_count(value, f"当前数据集关键点数量已设置为 {value}")

    def _configure_classes_for_dataset(self, label_class_ids: list[int]) -> None:
        detected_ids = sorted(set(label_class_ids))
        default_classes = self._build_default_classes_for_ids(detected_ids)
        if detected_ids:
            prompt = (
                f"检测到当前数据集标签中出现 {len(detected_ids)} 个类别 ID："
                f"{', '.join(str(item) for item in detected_ids)}。\n"
                "请输入类别名称，使用英文逗号分隔；留空或取消将自动生成默认类别。"
            )
        else:
            prompt = (
                "当前数据集还没有现成标签。\n"
                "请输入类别名称，使用英文逗号分隔；留空或取消将创建默认类别。"
            )

        text, ok = QInputDialog.getText(self, "设置数据集类别", prompt)
        if not ok or not text.strip():
            self._apply_dataset_classes(default_classes, "已为当前数据集应用默认类别配置。")
            return

        names = [item.strip() for item in text.replace("，", ",").replace("\n", ",").split(",") if item.strip()]
        if not names:
            self._apply_dataset_classes(default_classes, "已为当前数据集应用默认类别配置。")
            return

        if detected_ids:
            if len(names) != len(detected_ids):
                QMessageBox.warning(
                    self,
                    "类别数量不匹配",
                    f"当前数据集检测到 {len(detected_ids)} 个类别 ID，请输入同样数量的类别名称；本次将改用默认类别。",
                )
                self._apply_dataset_classes(default_classes, "类别数量不匹配，已回退为默认类别配置。")
                return
            custom_classes = [
                ClassDef(class_id, names[index], self._default_class_color(index))
                for index, class_id in enumerate(detected_ids)
            ]
        else:
            custom_classes = [
                ClassDef(index, name, self._default_class_color(index))
                for index, name in enumerate(names)
            ]
        self._apply_dataset_classes(custom_classes, "已为当前数据集应用用户设置的类别配置。")

    def _show_status(self, message: str) -> None:
        self.statusBar().showMessage(message, 5000)
        self.log(message)

    def _show_canvas_error(self, title: str, message: str) -> None:
        self.log(message.replace("\n", " | "))
        QMessageBox.warning(self, title, message)

    def log(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_output.append(f"[{timestamp}] {message}")

    def _show_load_progress_dialog(self, title: str, label_text: str) -> None:
        if self._load_progress_dialog is None:
            dialog = QProgressDialog(self)
            dialog.setMinimumDuration(0)
            dialog.setWindowModality(Qt.WindowModality.WindowModal)
            dialog.setAutoClose(False)
            dialog.setAutoReset(False)
            dialog.setCancelButtonText("取消")
            dialog.canceled.connect(self._cancel_dataset_task)
            self._load_progress_dialog = dialog
        self._load_progress_dialog.setWindowTitle(title)
        self._load_progress_dialog.setLabelText(label_text)
        self._load_progress_dialog.setRange(0, 0)
        self._load_progress_dialog.setValue(0)
        self._load_progress_dialog.show()

    def _update_load_progress(self, message: str, current: int, total: int) -> None:
        if self._load_progress_dialog is None:
            return
        self._load_progress_dialog.setLabelText(message)
        if total > 0:
            self._load_progress_dialog.setRange(0, total)
            self._load_progress_dialog.setValue(max(0, min(current, total)))
        else:
            self._load_progress_dialog.setRange(0, 0)
        self.statusBar().showMessage(message)

    def _hide_load_progress_dialog(self) -> None:
        if self._load_progress_dialog is None:
            return
        self._load_progress_dialog.hide()

    def _cancel_dataset_task(self) -> None:
        """Cancel the currently running dataset load task."""
        worker = getattr(self, "_dataset_task_worker", None)
        if worker is not None:
            worker.cancel()
        self._hide_load_progress_dialog()
        self.log("已取消数据集加载。")
        self.statusBar().showMessage("已取消数据集加载。", 5000)

    def _cancel_validation_task(self) -> None:
        """Cancel the currently running validation task."""
        worker = getattr(self, "_validation_task_worker", None)
        if worker is not None:
            worker.cancel()
        self._hide_validation_progress_dialog()
        self.log("已取消校验。")
        self.statusBar().showMessage("已取消校验。", 5000)

    def _show_validation_progress_dialog(self, label_text: str) -> None:
        self._show_load_progress_dialog("一键校验", label_text)

    def _update_validation_progress(self, message: str, current: int, total: int) -> None:
        self._update_load_progress(message, current, total)

    def _hide_validation_progress_dialog(self) -> None:
        self._hide_load_progress_dialog()

    def _prepare_image_list_build(self, result: ImageSetLoadResult, display_set_name: str) -> None:
        self._image_list_build_timer.stop()
        self._pending_image_set_result = result
        self._pending_image_list_display_name = display_set_name
        self._pending_image_list_default_row = self._default_image_row(self.records)
        self._image_list_build_index = 0

        self.image_list.blockSignals(True)
        self.image_list.clear()
        self.image_list.blockSignals(False)
        self._update_progress_summary()
        self.statusBar().showMessage(f"正在填充图片列表 {display_set_name} ...")
        self._image_list_build_timer.start(0)

    def _build_next_image_list_batch(self) -> None:
        result = self._pending_image_set_result
        if result is None:
            return

        start = self._image_list_build_index
        end = min(start + self._image_list_batch_size, len(self.records))
        self.image_list.blockSignals(True)
        for index in range(start, end):
            record = self.records[index]
            item = QListWidgetItem(record.image_path.name)
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.image_list.addItem(item)
            self._update_image_list_item_state(index)
        self.image_list.blockSignals(False)

        self._image_list_build_index = end
        self.statusBar().showMessage(
            f"正在填充图片列表 {self._pending_image_list_display_name} ... {end}/{len(self.records)}"
        )

        if end < len(self.records):
            self._image_list_build_timer.start(0)
            return

        self._finalize_image_set_load_ui(result, self._pending_image_list_display_name, self._pending_image_list_default_row)
        self._pending_image_set_result = None
        self._pending_image_list_display_name = ""
        self._pending_image_list_default_row = -1
        self._image_list_build_index = 0
        self._hide_load_progress_dialog()

    def _finalize_image_set_load_ui(self, result: ImageSetLoadResult, display_set_name: str, default_row: int) -> None:
        try:
            if default_row >= 0:
                self.image_list.setCurrentRow(default_row)
            else:
                self.canvas.clear_view()
                self.image_meta_label.setText("当前图片：未加载")
                self._refresh_label_preview()
                self._update_progress_summary()
            self._sync_tool_with_dataset_type()
            if result.mixed_annotation_types:
                self.log("检测到当前数据集存在多种标注类型，工具将按首个类型锁定，建议先清理数据。")
            self.log(f"已加载图片集 {display_set_name}，图片 {len(self.records)} 张。")
            self.statusBar().showMessage(f"已加载图片集 {display_set_name}，图片 {len(self.records)} 张。", 5000)
        except Exception as exc:
            self.log(f"完成图片集加载 UI 时出错：{format_exception_message(exc)}")

    def _start_background_task(
        self,
        task_type: str,
        func: Callable[[], object],
        on_success: Callable[[object], None],
        on_error: Callable[[str], None],
        on_progress: Callable[[str, int, int], None] | None = None,
    ) -> bool:
        thread_attr = f"_{task_type}_task_thread"
        worker_attr = f"_{task_type}_task_worker"
        current_thread = getattr(self, thread_attr, None)
        if current_thread is not None and current_thread.isRunning():
            return False

        thread = QThread(self)
        worker = BackgroundWorker(func)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(on_success)
        worker.failed.connect(on_error)
        worker.cancelled.connect(lambda: thread.quit())
        if on_progress is not None:
            worker.progress.connect(on_progress)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.cancelled.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        worker.cancelled.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: setattr(self, thread_attr, None))
        thread.finished.connect(lambda: setattr(self, worker_attr, None))
        setattr(self, thread_attr, thread)
        setattr(self, worker_attr, worker)
        thread.start()
        return True

    def _build_image_set_load_result(
        self,
        token: int,
        set_name: str,
        images_dir: Path,
        labels_dir: Path,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> ImageSetLoadResult:
        display_set_name = self._display_image_set_name(set_name)
        dataset_annotation_type, mixed_annotation_types = detect_dataset_annotation_type(
            labels_dir,
            progress=progress,
            progress_message=f"正在检测标注类型：{display_set_name}",
        )
        label_class_ids = collect_label_class_ids(
            labels_dir,
            progress=progress,
            progress_message=f"正在统计类别 ID：{display_set_name}",
        )
        records = load_dataset_records(
            images_dir,
            labels_dir,
            progress=progress,
            progress_message=f"正在扫描图片：{display_set_name}",
        )
        return ImageSetLoadResult(
            token=token,
            set_name=set_name,
            images_dir=images_dir,
            labels_dir=labels_dir,
            records=records,
            dataset_annotation_type=dataset_annotation_type,
            mixed_annotation_types=mixed_annotation_types,
            label_class_ids=label_class_ids,
        )

    @staticmethod
    def _display_image_set_name(set_name: str) -> str:
        return "全部图片" if set_name == ROOT_IMAGE_SET_NAME else set_name

    def _choose_default_image_set(
        self,
        image_sets: list[tuple[str, Path, Path]],
        preloaded_records: dict[str, list] | None = None,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> tuple[str, Path, Path]:
        if not image_sets:
            raise FileNotFoundError("未找到可加载的图片集。")
        total_sets = len(image_sets)
        cached_records = preloaded_records or {}
        for index, (set_name, images_dir, labels_dir) in enumerate(image_sets, start=1):
            records = cached_records.get(set_name)
            if records is None:
                records = load_dataset_records(
                    images_dir,
                    labels_dir,
                    progress=progress,
                    progress_message=f"正在检查未完成图片集：{self._display_image_set_name(set_name)}",
                )
            if any(not record.annotated for record in records):
                if progress is not None:
                    progress("正在确定默认图片集", index, total_sets)
                return set_name, images_dir, labels_dir
            if progress is not None:
                progress("正在确定默认图片集", index, total_sets)
        return image_sets[0]

    @staticmethod
    def _infer_layout_mode_from_image_sets(image_sets: list[tuple[str, Path, Path]]) -> str:
        if len(image_sets) == 1 and image_sets[0][0] == ROOT_IMAGE_SET_NAME:
            return DATASET_LAYOUT_FLAT
        return DATASET_LAYOUT_SPLIT

    @staticmethod
    def _default_image_row(records: list) -> int:
        if not records:
            return -1
        for index, record in enumerate(records):
            if not record.annotated:
                return index
        return 0

    def _start_standard_dataset_load(
        self,
        dataset_root: Path,
        images_root: Path,
        labels_root: Path,
        active_set_name: str,
        prompt_for_classes: bool = True,
    ) -> None:
        if self._dataset_task_thread is not None and self._dataset_task_thread.isRunning():
            QMessageBox.information(self, "正在加载", "当前已有数据集加载任务，请稍候。")
            return
        self._load_token += 1
        token = self._load_token
        self._show_load_progress_dialog("加载数据集", "正在准备加载数据集...")

        def task(progress: Callable[[str, int, int], None]) -> DatasetLoadResult:
            progress("正在识别图片集...", 0, 0)
            image_sets = discover_image_sets(images_root, labels_root)
            dataset_layout_mode = self._infer_layout_mode_from_image_sets(image_sets)
            total_sets = len(image_sets)
            dataset_class_ids_set: set[int] = set()
            for index, (set_name, _img_dir, lbl_dir) in enumerate(image_sets, start=1):
                dataset_class_ids_set.update(
                    collect_label_class_ids(
                        lbl_dir,
                        progress=progress,
                        progress_message=f"正在汇总类别：{self._display_image_set_name(set_name)}",
                    )
                )
                progress(f"正在汇总类别：{self._display_image_set_name(set_name)}", index, total_sets)
            dataset_class_ids = sorted(dataset_class_ids_set)
            dataset_keypoint_count, dataset_keypoint_requires_input, dataset_keypoint_message = inspect_dataset_keypoint_count(
                [lbl_dir for _, _, lbl_dir in image_sets],
                progress=progress,
                progress_message="正在检查关键点数量",
            )
            mapping = {name: (img_dir, lbl_dir) for name, img_dir, lbl_dir in image_sets}
            if active_set_name not in mapping:
                raise FileNotFoundError(f"未找到图片集：{active_set_name}")
            active_images_dir, active_labels_dir = mapping[active_set_name]
            active_result = self._build_image_set_load_result(
                token,
                active_set_name,
                active_images_dir,
                active_labels_dir,
                progress=progress,
            )
            default_set_name, _, _ = self._choose_default_image_set(
                image_sets,
                preloaded_records={active_set_name: active_result.records},
                progress=progress,
            )
            return DatasetLoadResult(
                token=token,
                manual_path_mode=False,
                dataset_layout_mode=dataset_layout_mode,
                dataset_root=dataset_root,
                images_root=images_root,
                labels_root=labels_root,
                image_sets=image_sets,
                dataset_class_ids=dataset_class_ids,
                dataset_keypoint_count=dataset_keypoint_count,
                dataset_keypoint_requires_input=dataset_keypoint_requires_input,
                dataset_keypoint_message=dataset_keypoint_message,
                default_set_name=default_set_name,
                active_set_name=active_set_name,
                active_set=active_result,
                prompt_for_classes=prompt_for_classes,
            )

        if not self._start_background_task(
            "dataset",
            task,
            self._apply_dataset_load_result,
            self._on_dataset_load_failed,
            on_progress=self._update_load_progress,
        ):
            self._hide_load_progress_dialog()
            QMessageBox.information(self, "正在加载", "当前已有数据集加载任务，请稍候。")
            return
        self.statusBar().showMessage("正在加载数据集...")

    def _start_manual_dataset_load(self, images_dir: Path, labels_dir: Path, prompt_for_classes: bool = True) -> None:
        if self._dataset_task_thread is not None and self._dataset_task_thread.isRunning():
            QMessageBox.information(self, "正在加载", "当前已有数据集加载任务，请稍候。")
            return
        self._load_token += 1
        token = self._load_token
        self._show_load_progress_dialog("加载目录", "正在准备加载图片与标签目录...")

        def task(progress: Callable[[str, int, int], None]) -> DatasetLoadResult:
            normalized_images = ensure_directory(images_dir, "图片目录")
            normalized_labels = ensure_directory(labels_dir, "标签目录", allow_missing=True)
            set_name = normalized_images.name or "当前目录"
            active_result = self._build_image_set_load_result(
                token,
                set_name,
                normalized_images,
                normalized_labels,
                progress=progress,
            )
            dataset_keypoint_count, dataset_keypoint_requires_input, dataset_keypoint_message = inspect_dataset_keypoint_count(
                [normalized_labels],
                progress=progress,
                progress_message="正在检查关键点数量",
            )
            return DatasetLoadResult(
                token=token,
                manual_path_mode=True,
                dataset_layout_mode="manual",
                dataset_root=normalized_images.parent,
                images_root=normalized_images.parent,
                labels_root=normalized_labels.parent,
                image_sets=[(set_name, normalized_images, normalized_labels)],
                dataset_class_ids=active_result.label_class_ids,
                dataset_keypoint_count=dataset_keypoint_count,
                dataset_keypoint_requires_input=dataset_keypoint_requires_input,
                dataset_keypoint_message=dataset_keypoint_message,
                default_set_name=set_name,
                active_set_name=set_name,
                active_set=active_result,
                prompt_for_classes=prompt_for_classes,
            )

        if not self._start_background_task(
            "dataset",
            task,
            self._apply_dataset_load_result,
            self._on_dataset_load_failed,
            on_progress=self._update_load_progress,
        ):
            self._hide_load_progress_dialog()
            QMessageBox.information(self, "正在加载", "当前已有数据集加载任务，请稍候。")
            return
        self.statusBar().showMessage("正在加载图片与标签目录...")

    def _apply_dataset_load_result(self, result: object) -> None:
        if not isinstance(result, DatasetLoadResult) or result.token != self._load_token:
            return
        try:
            self._hide_load_progress_dialog()
            self.manual_path_mode = result.manual_path_mode
            self.dataset_layout_mode = result.dataset_layout_mode
            self.dataset_root = result.dataset_root
            self.images_root = result.images_root
            self.labels_root = result.labels_root
            self.image_sets = {name: (img_dir, lbl_dir) for name, img_dir, lbl_dir in result.image_sets}
            default_set_name = result.default_set_name
            self._populate_image_set_list(default_set_name)
            if result.prompt_for_classes:
                self._configure_dataset_keypoint_count(
                    result.dataset_keypoint_count,
                    result.dataset_keypoint_requires_input,
                    result.dataset_keypoint_message,
                )
            if result.prompt_for_classes:
                self._configure_classes_for_dataset(result.dataset_class_ids)
            if default_set_name != result.active_set_name:
                self._start_image_set_load(default_set_name)
                return
            self._apply_image_set_load_result(result.active_set)
        except Exception as exc:
            self._hide_load_progress_dialog()
            self.log(f"应用数据集加载结果时出错：{format_exception_message(exc)}")
            QMessageBox.warning(self, "加载错误", f"处理数据集时发生意外错误：\n{format_exception_message(exc)}")
        finally:
            self._hide_load_progress_dialog()

    def _start_image_set_load(self, set_name: str) -> None:
        if set_name not in self.image_sets:
            QMessageBox.warning(self, "图片集错误", f"未找到图片集：{set_name}")
            return
        self._load_token += 1
        token = self._load_token
        images_dir, labels_dir = self.image_sets[set_name]
        display_set_name = self._display_image_set_name(set_name)
        self._show_load_progress_dialog("加载图片集", f"正在准备加载图片集：{display_set_name}")

        def task(progress: Callable[[str, int, int], None]) -> ImageSetLoadResult:
            return self._build_image_set_load_result(token, set_name, images_dir, labels_dir, progress=progress)

        if not self._start_background_task(
            "dataset",
            task,
            self._apply_image_set_load_result,
            self._on_dataset_load_failed,
            on_progress=self._update_load_progress,
        ):
            self._hide_load_progress_dialog()
            QMessageBox.information(self, "正在加载", "当前已有图片集加载任务，请稍候。")
            return
        self.statusBar().showMessage(f"正在加载图片集 {display_set_name} ...")

    def _apply_image_set_load_result(self, result: object) -> None:
        if not isinstance(result, ImageSetLoadResult) or result.token != self._load_token:
            return
        try:
            self._hide_load_progress_dialog()
            display_set_name = self._display_image_set_name(result.set_name)
            self.current_set_name = result.set_name
            self.images_dir = result.images_dir
            self.labels_dir = result.labels_dir
            self.images_dir_edit.setText(str(result.images_dir))
            self.labels_dir_edit.setText(str(result.labels_dir))
            self.dataset_annotation_type = result.dataset_annotation_type
            self.records = result.records
            self.image_list.blockSignals(True)
            self.image_list.clear()
            for index, record in enumerate(self.records):
                item = QListWidgetItem(record.image_path.name)
                item.setData(Qt.ItemDataRole.UserRole, index)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                item.setCheckState(Qt.CheckState.Unchecked)
                self.image_list.addItem(item)
            self.image_list.blockSignals(False)
            self._refresh_image_list_progress_marks()

            self.images_dir_label.setText(f"图片集目录：{result.images_dir}")
            self.labels_dir_label.setText(f"标签集目录：{result.labels_dir}")
            self.validation_issues = []
            self.issue_table.setRowCount(0)
            self._clear_class_report_table()
            self.current_row = -1
            self._update_dataset_info()

            default_row = self._default_image_row(self.records)
            if default_row >= 0:
                self.image_list.setCurrentRow(default_row)
            else:
                self.canvas.clear_view()
                self.image_meta_label.setText("当前图片：未加载")
                self._refresh_label_preview()
                self._update_progress_summary()
            self._sync_tool_with_dataset_type()
            if result.mixed_annotation_types:
                self.log("检测到当前数据集存在多种标注类型，工具将按首个类型锁定，建议先清理数据。")
            self.log(f"已加载图片集 {result.set_name}，图片 {len(self.records)} 张。")
            self.statusBar().showMessage(f"已加载图片集 {result.set_name}，图片 {len(self.records)} 张。", 5000)
        except Exception as exc:
            self._hide_load_progress_dialog()
            self.log(f"应用图片集加载结果时出错：{format_exception_message(exc)}")
            QMessageBox.warning(self, "加载错误", f"处理图片集时发生意外错误：\n{format_exception_message(exc)}")
        finally:
            self._hide_load_progress_dialog()

    def _on_dataset_load_failed(self, message: str) -> None:
        self._thumbnail_timer.stop()
        self._image_list_build_timer.stop()
        self._pending_image_set_result = None
        self._hide_load_progress_dialog()
        self.statusBar().showMessage("加载失败", 5000)
        QMessageBox.warning(self, "加载失败", message)

    def _queue_thumbnail_loading(self) -> None:
        self._thumbnail_timer.stop()
        self._thumbnail_token += 1
        self._thumbnail_rows = []

    def _load_next_thumbnail_batch(self) -> None:
        self._thumbnail_timer.stop()

    def browse_images_dir(self) -> None:
        start_dir = self.images_dir_edit.text().strip() or self.config.get("recent_images_dir", str(Path.cwd()))
        selected = QFileDialog.getExistingDirectory(self, "选择数据集目录", start_dir)
        if selected:
            self.images_dir_edit.setText(selected)

    def browse_labels_dir(self) -> None:
        start_dir = self.labels_dir_edit.text().strip() or self.config.get("recent_labels_dir", str(Path.cwd()))
        selected = QFileDialog.getExistingDirectory(self, "选择标签集目录", start_dir)
        if selected:
            self.labels_dir_edit.setText(selected)

    def clear_dataset_paths(self) -> None:
        self._load_token += 1
        self._validation_token += 1
        self._thumbnail_timer.stop()
        self._image_list_build_timer.stop()
        self._pending_image_set_result = None
        self._hide_load_progress_dialog()
        self._hide_validation_progress_dialog()

        self.dataset_root = Path()
        self.images_root = Path()
        self.labels_root = Path()
        self.images_dir = Path()
        self.labels_dir = Path()
        self.image_sets = {}
        self.current_set_name = ""
        self.manual_path_mode = False
        self.dataset_layout_mode = DATASET_LAYOUT_SPLIT
        self.records = []
        self.validation_issues = []
        self.current_row = -1
        self.dataset_annotation_type = None

        self.images_dir_edit.clear()
        self.labels_dir_edit.clear()
        self.image_name_search_edit.clear()
        self.images_dir_label.setText("图片目录：未加载")
        self.labels_dir_label.setText("标签目录：未加载")

        self.image_set_list.blockSignals(True)
        self.image_set_list.clear()
        self.image_set_list.blockSignals(False)
        self.image_list.blockSignals(True)
        self.image_list.clear()
        self.image_list.blockSignals(False)

        self.issue_table.setRowCount(0)
        self._clear_class_report_table()
        self.canvas.clear_view()
        self.image_meta_label.setText("当前图片：未加载")
        self._refresh_label_preview()
        self._set_dataset_keypoint_count(0)
        self._update_dataset_info()
        self.statusBar().showMessage("已清空目录，当前未加载数据集。", 5000)
        self.log("已清空目录，恢复到未加载数据集状态。")

    def _try_resolve_standard_dataset(self, images_dir: Path) -> tuple[Path, Path, Path, str] | None:
        try:
            return resolve_dataset_roots_from_path(images_dir)
        except (FileNotFoundError, ValueError, OSError):
            return None

    @staticmethod
    def _resolved_active_paths(resolved) -> tuple[Path, Path]:
        if resolved.active_set_name == ROOT_IMAGE_SET_NAME:
            return resolved.images_root, resolved.labels_root
        return resolved.images_root / resolved.active_set_name, resolved.labels_root / resolved.active_set_name

    def _load_manual_dataset(self, images_dir: Path, labels_dir: Path) -> None:
        self._start_manual_dataset_load(images_dir, labels_dir, prompt_for_classes=True)

    def _require_standard_dataset_layout(self, action_text: str, allow_flat: bool = True) -> bool:
        if self.manual_path_mode:
            QMessageBox.information(
                self,
                "当前为手动目录模式",
                f"{action_text} 需要先加载可识别的数据集结构。\n"
                "请先加载 dataset/images/<split> + dataset/labels/<split> 或 dataset/images + dataset/labels。",
            )
            return False
        if not allow_flat and self.dataset_layout_mode == DATASET_LAYOUT_FLAT:
            QMessageBox.information(
                self,
                "当前为平铺数据集",
                f"{action_text} 需要可独立命名的图片集子目录。\n"
                "当前数据集为 dataset/images + dataset/labels 平铺结构，不包含可重命名的图片集子目录。",
            )
            return False
        return True

    def load_dataset_dialog(self) -> None:
        start_dir = self.config.get("recent_images_dir", str(Path.cwd()))
        selected = QFileDialog.getExistingDirectory(self, "选择数据集目录", start_dir)
        if not selected:
            return
        selected_path = normalize_user_path(Path(selected))
        resolved = self._try_resolve_standard_dataset(selected_path)
        if resolved is None:
            QMessageBox.warning(
                self,
                "路径错误",
                "所选目录无法识别为数据集。\n"
                "支持以下两种结构：\n"
                "1. dataset/images/<split> 与 dataset/labels/<split>\n"
                "2. dataset/images 与 dataset/labels",
            )
            return
        images_dir, labels_dir = self._resolved_active_paths(resolved)
        self.images_dir_edit.setText(str(images_dir))
        self.labels_dir_edit.setText(str(labels_dir))
        self.config.set("recent_images_dir", str(images_dir))
        self.config.set("recent_labels_dir", str(labels_dir))
        self._start_standard_dataset_load(
            resolved.dataset_root,
            resolved.images_root,
            resolved.labels_root,
            resolved.active_set_name,
        )

    def apply_dataset_paths(self) -> None:
        images_text = self.images_dir_edit.text().strip()
        if not images_text:
            QMessageBox.warning(self, "\u8def\u5f84\u9519\u8bef", "\u8bf7\u8f93\u5165\u56fe\u7247\u76ee\u5f55\u3002")
            return
        images_dir = normalize_user_path(Path(images_text))
        try:
            ensure_directory(images_dir, "图片目录")
        except (FileNotFoundError, ValueError, OSError) as exc:
            QMessageBox.warning(self, "\u8def\u5f84\u9519\u8bef", str(exc))
            return

        labels_text = self.labels_dir_edit.text().strip()
        resolved = self._try_resolve_standard_dataset(images_dir)
        if not labels_text:
            if resolved is None:
                QMessageBox.warning(
                    self,
                    "\u8def\u5f84\u9519\u8bef",
                    "\u5f53\u524d\u56fe\u7247\u76ee\u5f55\u4e0d\u7b26\u5408 dataset/images/<split> \u7ed3\u6784\uff0c"
                    "\u8bf7\u5148\u624b\u52a8\u9009\u62e9\u6807\u7b7e\u76ee\u5f55\u518d\u5e94\u7528\u3002",
                )
                return
            dataset_root, images_root, labels_root, split_name = resolved
            images_dir = images_root / split_name
            labels_dir = labels_root / split_name
            self.images_dir_edit.setText(str(images_dir))
            self.labels_dir_edit.setText(str(labels_dir))
            self.config.set("recent_images_dir", str(images_dir))
            self.config.set("recent_labels_dir", str(labels_dir))
            self._start_standard_dataset_load(dataset_root, images_root, labels_root, split_name)
            return

        labels_dir = normalize_user_path(Path(labels_text))
        try:
            ensure_directory(labels_dir, "标签目录", allow_missing=True)
        except (FileNotFoundError, ValueError, OSError) as exc:
            QMessageBox.warning(self, "\u8def\u5f84\u9519\u8bef", str(exc))
            return
        if resolved is not None:
            dataset_root, images_root, labels_root, split_name = resolved
            standard_labels_dir = labels_root / split_name
            if labels_dir == standard_labels_dir:
                images_dir = images_root / split_name
                labels_dir = standard_labels_dir
                self.images_dir_edit.setText(str(images_dir))
                self.labels_dir_edit.setText(str(labels_dir))
                self.config.set("recent_images_dir", str(images_dir))
                self.config.set("recent_labels_dir", str(labels_dir))
                self._start_standard_dataset_load(dataset_root, images_root, labels_root, split_name)
                return

        self.images_dir_edit.setText(str(images_dir))
        self.labels_dir_edit.setText(str(labels_dir))
        self.config.set("recent_images_dir", str(images_dir))
        self.config.set("recent_labels_dir", str(labels_dir))
        self._load_manual_dataset(images_dir, labels_dir)

    def load_dataset(
        self,
        dataset_root: Path,
        images_root: Path,
        labels_root: Path,
        active_set_name: str,
        prompt_for_classes: bool = True,
    ) -> None:
        self._start_standard_dataset_load(
            dataset_root,
            images_root,
            labels_root,
            active_set_name,
            prompt_for_classes=prompt_for_classes,
        )

    def _start_image_set_load(self, set_name: str) -> None:
        if set_name not in self.image_sets:
            QMessageBox.warning(self, "图片集错误", f"未找到图片集：{set_name}")
            return
        display_set_name = self._display_image_set_name(set_name)
        self._load_token += 1
        token = self._load_token
        images_dir, labels_dir = self.image_sets[set_name]
        self._show_load_progress_dialog("加载图片集", f"正在准备加载图片集：{display_set_name}")

        def task(progress: Callable[[str, int, int], None]) -> ImageSetLoadResult:
            return self._build_image_set_load_result(token, set_name, images_dir, labels_dir, progress=progress)

        if not self._start_background_task(
            "dataset",
            task,
            self._apply_image_set_load_result,
            self._on_dataset_load_failed,
            on_progress=self._update_load_progress,
        ):
            self._hide_load_progress_dialog()
            QMessageBox.information(self, "正在加载", "当前已有图片集加载任务，请稍候。")
            return
        self.statusBar().showMessage(f"正在加载图片集 {display_set_name} ...")

    def _apply_image_set_load_result(self, result: object) -> None:
        if not isinstance(result, ImageSetLoadResult) or result.token != self._load_token:
            return
        display_set_name = self._display_image_set_name(result.set_name)
        self.current_set_name = result.set_name
        self.images_dir = result.images_dir
        self.labels_dir = result.labels_dir
        self.images_dir_edit.setText(str(result.images_dir))
        self.labels_dir_edit.setText(str(result.labels_dir))
        self.dataset_annotation_type = result.dataset_annotation_type
        self.records = result.records

        self.images_dir_label.setText(f"图片集目录：{result.images_dir}")
        self.labels_dir_label.setText(f"标签集目录：{result.labels_dir}")
        self.validation_issues = []
        self.issue_table.setRowCount(0)
        self._clear_class_report_table()
        self.current_row = -1
        self._update_dataset_info()
        self._prepare_image_list_build(result, display_set_name)

    def _populate_image_set_list(self, active_set_name: str) -> None:
        self.image_set_list.blockSignals(True)
        self.image_set_list.clear()
        for set_name in self.image_sets:
            item = QListWidgetItem(self._display_image_set_name(set_name))
            item.setData(Qt.ItemDataRole.UserRole, set_name)
            self.image_set_list.addItem(item)
            if set_name == active_set_name:
                item.setSelected(True)
        for index in range(self.image_set_list.count()):
            item = self.image_set_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == active_set_name:
                self.image_set_list.setCurrentRow(index)
                break
        self.image_set_list.blockSignals(False)

    def load_image_set(self, set_name: str) -> None:
        self._start_image_set_load(set_name)

    def _update_dataset_info(self) -> None:
        selected_images = len(self._selected_image_indices())
        selected_sets = len(self._selected_image_set_names())
        if self.manual_path_mode:
            mode_text = "手动目录"
        elif self.dataset_layout_mode == DATASET_LAYOUT_FLAT:
            mode_text = "平铺数据集"
        else:
            mode_text = "当前图片集"
        current_name = self._display_image_set_name(self.current_set_name) if self.current_set_name else "未加载"
        annotated_count, total_count, percent = self._annotation_progress()
        self.dataset_info_label.setText(
            f"{mode_text}：{current_name} | 图片 {len(self.records)} 张 | "
            f"已标注 {annotated_count}/{total_count} ({percent}%) | "
            f"已选图片集 {selected_sets} 个 | 已选图片 {selected_images} 张"
        )
        self._update_progress_summary()

    def _on_image_set_changed(self, row: int) -> None:
        if row < 0 or row >= self.image_set_list.count():
            return
        item = self.image_set_list.item(row)
        set_name = str(item.data(Qt.ItemDataRole.UserRole))
        self.load_image_set(set_name)

    def _selected_image_set_names(self) -> list[str]:
        names = []
        for item in self.image_set_list.selectedItems():
            names.append(str(item.data(Qt.ItemDataRole.UserRole)))
        if not names and self.current_set_name:
            return [self.current_set_name]
        return sorted(set(names))

    def open_image_at_row(self, row: int) -> None:
        if row < 0 or row >= len(self.records):
            return
        record = self.records[row]
        label_path = ensure_label_path(self.images_dir, self.labels_dir, record.image_path)
        record.label_path = label_path
        self.current_row = row
        self._refresh_label_preview(label_path)
        try:
            rgb_image, image_size = load_rgb_image(record.image_path)
            ann_type, annotations, issues = parse_yolo_label_file(label_path, image_size, self.class_defs)
            record.ann_type = ann_type
            record.annotations = annotations
            record.annotated = bool(annotations)
            record.issues = issues
            self._loading_image = True
            self.canvas.load_image_data(record.image_path, rgb_image, annotations)
            self.canvas.reset_zoom()
        except Exception as exc:
            self._loading_image = False
            self.canvas.clear_view()
            record.ann_type = None
            record.annotations = []
            record.annotated = False
            record.issues = [format_exception_message(exc)]
            self.image_meta_label.setText(f"当前图片：{record.image_path.name} | 打开失败")
            self._update_image_list_item_state(row)
            self._update_progress_summary()
            self.log(f"打开图片失败：{record.image_path} | {format_exception_message(exc)}")
            QMessageBox.warning(self, "读取失败", f"无法打开图片：{record.image_path}\\n{format_exception_message(exc)}")
            return
        finally:
            self._loading_image = False
        ann_name = ann_type.value if ann_type else "未标注"
        self.image_meta_label.setText(
            f"?????{record.image_path.name} | ???{image_size[0]}x{image_size[1]} | ????{len(annotations)} | ???{ann_name}"
        )
        self._update_image_list_item_state(row)
        self._update_progress_summary()
        if issues:
            self.log(f"{record.image_path.name} ???????{'?'.join(issues)}")

    def _on_canvas_annotations_changed(self, annotations: list) -> None:
        if self._loading_image or self.current_row < 0:
            return
        self.records[self.current_row].annotations = copy_annotations(annotations)
        self.save_current_annotations()

    def save_current_annotations(self) -> None:
        if self.current_row < 0 or self.current_row >= len(self.records):
            return
        record = self.records[self.current_row]
        if not self.canvas.image_size[0]:
            return
        annotations = self.canvas.get_annotations()
        self._ensure_dataset_annotation_type(annotations)
        save_yolo_label_file(record.label_path, annotations, self.canvas.image_size)
        record.annotations = annotations
        record.annotated = bool(annotations)
        self._refresh_label_preview(record.label_path)
        self.log(f"已保存标签：{record.label_path.name}")
        self._update_image_list_item_state(self.current_row)
        self._update_dataset_info()
        self._update_current_meta()

    def _update_current_meta(self) -> None:
        if self.current_row < 0 or self.current_row >= len(self.records):
            return
        record = self.records[self.current_row]
        self.image_meta_label.setText(
            f"当前图片：{record.image_path.name} | 尺寸：{self.canvas.image_size[0]}x{self.canvas.image_size[1]} | 标注数：{len(record.annotations)}"
        )
        self._update_progress_summary()

    def clear_current_annotations(self) -> None:
        if self.current_row < 0:
            return
        if QMessageBox.question(self, "确认清空", "确定清空当前图片的所有标注吗？") == QMessageBox.StandardButton.Yes:
            self.canvas.clear_annotations()

    def show_previous_image(self) -> None:
        if not self.records:
            return
        row = max(0, self.image_list.currentRow() - 1)
        self.image_list.setCurrentRow(row)

    def show_next_image(self) -> None:
        if not self.records:
            return
        row = min(len(self.records) - 1, self.image_list.currentRow() + 1)
        self.image_list.setCurrentRow(row)

    def _find_record_row_by_image_name(self, query: str) -> tuple[int, bool]:
        normalized = query.strip().casefold()
        if not normalized:
            return -1, False
        partial_row = -1
        for index, record in enumerate(self.records):
            file_name = record.image_path.name.casefold()
            file_stem = record.image_path.stem.casefold()
            if normalized == file_name or normalized == file_stem:
                return index, True
            if partial_row < 0 and (normalized in file_name or normalized in file_stem):
                partial_row = index
        return partial_row, False

    def _focus_image_row(self, row: int) -> None:
        if row < 0 or row >= len(self.records):
            return
        previous_row = self.image_list.currentRow()
        self.image_list.setCurrentRow(row)
        item = self.image_list.item(row)
        if item is not None:
            self.image_list.scrollToItem(item)
        self.image_list.setFocus()
        if row == previous_row:
            self.open_image_at_row(row)

    def locate_image_by_name(self) -> None:
        if not self.records:
            QMessageBox.information(self, "提示", "请先加载数据集。")
            return
        query = self.image_name_search_edit.text().strip()
        if not query:
            QMessageBox.information(self, "提示", "请输入要定位的图片名。")
            return
        row, exact_match = self._find_record_row_by_image_name(query)
        if row < 0:
            QMessageBox.information(self, "定位结果", f"未找到图片：{query}")
            return
        self._focus_image_row(row)
        target_name = self.records[row].image_path.name
        match_text = "精确匹配" if exact_match else "模糊匹配"
        self.statusBar().showMessage(f"已定位到图片：{target_name}（{match_text}）", 5000)
        self.log(f"已按图片名定位：{target_name}（{match_text}）")

    def _is_record_annotated(self, record) -> bool:
        if record.annotations:
            return True
        return bool(getattr(record, "annotated", False)) or self._record_has_label_file(record)

    def _record_has_label_file(self, record) -> bool:
        """Return True if the record has a label file on disk (even if empty)."""
        label_path = getattr(record, "label_path", None)
        if label_path is None:
            return False
        try:
            return label_path.exists()
        except OSError:
            return False

    def _annotation_progress(self) -> tuple[int, int, int]:
        total = len(self.records)
        if total == 0:
            return 0, 0, 0
        annotated = sum(1 for record in self.records if self._is_record_annotated(record))
        return annotated, total, round(annotated * 100 / total)

    def _refresh_image_list_progress_marks(self) -> None:
        for row in range(len(self.records)):
            self._update_image_list_item_state(row)

    def _update_image_list_item_state(self, row: int) -> None:
        if row < 0 or row >= len(self.records) or row >= self.image_list.count():
            return
        record = self.records[row]
        item = self.image_list.item(row)
        annotated = self._is_record_annotated(record)
        prefix = "✓ " if annotated else ""
        item.setText(f"{prefix}{record.image_path.name}")
        item.setToolTip("已标注" if annotated else "未标注")

    def _update_progress_summary(self) -> None:
        annotated_count, total_count, percent = self._annotation_progress()
        current_index = self.current_row + 1 if 0 <= self.current_row < len(self.records) else 0
        remaining_count = max(total_count - annotated_count, 0)
        self.image_position_label.setText(f"当前位置：{current_index}/{total_count}")
        self.annotation_progress_label.setText(
            f"标注进度：{annotated_count}/{total_count} | 剩余 {remaining_count} 张"
        )
        self.annotation_progress_bar.setMaximum(max(total_count, 1))
        self.annotation_progress_bar.setValue(annotated_count)
        self.annotation_progress_bar.setFormat(f"{percent}%")

    def toggle_focus_mode(self) -> None:
        if self._focus_mode:
            self._exit_focus_mode()
            return
        self._enter_focus_mode()

    def _enter_focus_mode(self) -> None:
        if self._focus_mode:
            return
        self._focus_mode = True
        self._pre_focus_main_state = bytes(self.main_splitter.saveState())
        self._pre_focus_root_state = bytes(self.root_splitter.saveState())
        self._pre_focus_maximized = self.isMaximized()
        self._pre_focus_fullscreen = self.isFullScreen()
        self.left_panel.hide()
        self.right_panel.hide()
        self.log_output.hide()
        for widget in self._focus_optional_widgets:
            widget.hide()
        self.focus_mode_button.setChecked(True)
        self.focus_mode_button.setText("退出专注")
        self.focus_mode_hint_label.setText("F11 退出专注")
        self.main_splitter.setSizes([0, 1, 0])
        self.root_splitter.setSizes([1, 0])
        if not self._pre_focus_fullscreen:
            self.showFullScreen()
        self.canvas.setFocus()
        self.statusBar().showMessage("已进入专注标注模式，按 F11 退出。", 5000)

    def _exit_focus_mode(self, silent: bool = False) -> None:
        if not self._focus_mode:
            return
        self._focus_mode = False
        self.left_panel.show()
        self.right_panel.show()
        self.log_output.show()
        for widget in self._focus_optional_widgets:
            widget.show()
        self.focus_mode_button.setChecked(False)
        self.focus_mode_button.setText("专注标注")
        self.focus_mode_hint_label.setText("F11 全屏标注")
        if not self._pre_focus_fullscreen:
            if self._pre_focus_maximized:
                self.showMaximized()
            else:
                self.showNormal()
        if self._pre_focus_main_state:
            self.main_splitter.restoreState(self._pre_focus_main_state)
        if self._pre_focus_root_state:
            self.root_splitter.restoreState(self._pre_focus_root_state)
        self.canvas.setFocus()
        if not silent:
            self.statusBar().showMessage("已退出专注标注模式。", 5000)

    def _on_tool_changed(self) -> None:
        if self._updating_tool_combo:
            return
        tool = self.tool_combo.currentData()
        if tool == "select":
            self.canvas.set_tool(tool)
            return
        if tool == "pose" and self.dataset_keypoint_count <= 0:
            self._show_status("当前关键点数量为 0，请先设置关键点数量后再使用姿态标注。")
            self._updating_tool_combo = True
            try:
                self._set_tool_by_value("select")
            finally:
                self._updating_tool_combo = False
            self.canvas.set_tool("select")
            return
        if self.dataset_annotation_type is not None and tool != self.dataset_annotation_type.value:
            self._show_status(f"当前数据集已锁定为 {self._annotation_type_text(self.dataset_annotation_type)} 标注。")
            self._sync_tool_with_dataset_type()
            return
        self.canvas.set_tool(tool)

    def _set_tool_by_value(self, tool: str) -> None:
        for index in range(self.tool_combo.count()):
            if self.tool_combo.itemData(index) == tool:
                self.tool_combo.setCurrentIndex(index)
                return

    def _on_class_changed(self) -> None:
        if self._syncing_class_combo:
            return
        self._update_class_color_preview()
        value = self.class_combo.currentData()
        if value is not None:
            self.canvas.set_current_class_id(int(value))

    def _update_class_color_preview(self) -> None:
        value = self.class_combo.currentData()
        color = "#ffffff"
        if value is not None:
            for item in self.class_defs:
                if item.class_id == int(value):
                    color = item.color
                    break
        self.class_color_preview.setStyleSheet(
            f"background:{color}; border:1px solid #d7deea; border-radius:4px;"
        )

    def _on_canvas_selection_changed(self, class_id: int) -> None:
        if class_id < 0:
            self.selected_ann_info_label.setText("未选中标注")
            self.selected_ann_class_combo.setEnabled(False)
            return
        self.selected_ann_info_label.setText("已选中 1 个或多个标注")
        self.selected_ann_class_combo.setEnabled(True)
        self._syncing_selected_class_combo = True
        try:
            for index in range(self.selected_ann_class_combo.count()):
                if int(self.selected_ann_class_combo.itemData(index)) == class_id:
                    self.selected_ann_class_combo.setCurrentIndex(index)
                    break
        finally:
            self._syncing_selected_class_combo = False

    def apply_current_class_to_selection(self) -> None:
        value = self.class_combo.currentData()
        if value is None:
            return
        if not self.canvas.has_selection():
            QMessageBox.information(self, "提示", "请先选中要修改类别的标注。")
            return
        changed = self.canvas.set_selected_annotations_class(int(value))
        if changed:
            self.log(f"已将选中标注类别更新为 {self.class_combo.currentText()}")

    def _on_selected_annotation_class_changed(self) -> None:
        if self._syncing_selected_class_combo:
            return
        value = self.selected_ann_class_combo.currentData()
        if value is None or not self.canvas.has_selection():
            return
        changed = self.canvas.set_selected_annotations_class(int(value))
        if changed:
            self.log(f"右侧面板已更新选中标注类别为 {self.selected_ann_class_combo.currentText()}")

    def _on_click_relabel_class_changed(self) -> None:
        if self._syncing_click_relabel_combo:
            return
        self._sync_click_relabel_mode()

    def _on_click_relabel_toggled(self, checked: bool) -> None:
        if checked and self.click_relabel_class_combo.currentData() is None:
            self.click_relabel_toggle_button.setChecked(False)
            return
        self._sync_click_relabel_mode()
        if checked:
            self.log(f"已开启点击改类模式，目标类别：{self.click_relabel_class_combo.currentText()}")
        else:
            self.log("已退出点击改类模式。")

    def _detect_dataset_annotation_type(self, labels_dir: Path) -> AnnotationType | None:
        found_types: set[AnnotationType] = set()
        first_found: AnnotationType | None = None
        if not labels_dir.exists():
            return None
        for label_path in sorted(labels_dir.glob("*.txt")):
            try:
                for raw_line in label_path.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    ann_type = infer_annotation_type(line.split())
                    if ann_type is not None:
                        found_types.add(ann_type)
                        if first_found is None:
                            first_found = ann_type
                    break
            except OSError:
                continue
        if len(found_types) > 1:
            self.log("检测到当前数据集存在多种标注类型，工具将按首个类型锁定，建议先清理数据。")
        return first_found

    def _annotation_type_text(self, ann_type: AnnotationType) -> str:
        mapping = {
            AnnotationType.DETECT: "检测",
            AnnotationType.SEGMENT: "分割",
            AnnotationType.POSE: "姿态",
        }
        return mapping.get(ann_type, ann_type.value)

    def _sync_tool_with_dataset_type(self) -> None:
        if self.dataset_annotation_type is None:
            return
        self._updating_tool_combo = True
        try:
            self._set_tool_by_value(self.dataset_annotation_type.value)
        finally:
            self._updating_tool_combo = False
        self.canvas.set_tool(self.dataset_annotation_type.value)

    def _ensure_dataset_annotation_type(self, annotations: list) -> None:
        if self.dataset_annotation_type is not None or not annotations:
            return
        ann_type = annotations[0].ann_type
        if ann_type in (AnnotationType.DETECT, AnnotationType.SEGMENT, AnnotationType.POSE):
            self.dataset_annotation_type = ann_type
            self._sync_tool_with_dataset_type()
            self.log(f"当前数据集标注类型已锁定为：{self._annotation_type_text(ann_type)}")

    def _sync_class_combo_from_table(self) -> None:
        rows = self.class_table.selectionModel().selectedRows()
        if not rows:
            return
        class_id = int(self.class_table.item(rows[0].row(), 0).text())
        for index in range(self.class_combo.count()):
            if int(self.class_combo.itemData(index)) == class_id:
                self.class_combo.setCurrentIndex(index)
                return

    def add_class(self) -> None:
        dialog = ClassEditDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        new_class = dialog.get_value()
        if not new_class.name:
            QMessageBox.warning(self, "输入错误", "类别名称不能为空。")
            return
        if new_class.class_id in {item.class_id for item in self.class_defs}:
            QMessageBox.warning(self, "输入错误", "类别 ID 已存在。")
            return
        self.class_defs.append(new_class)
        self.class_defs.sort(key=lambda item: item.class_id)
        self.config.set_classes(self.class_defs)
        self._refresh_class_views()
        self.canvas.set_classes(self.class_defs)
        self.log(f"已新增类别：{new_class.name}")

    def edit_class(self) -> None:
        rows = self.class_table.selectionModel().selectedRows()
        if not rows:
            QMessageBox.information(self, "提示", "请先选中一个类别。")
            return
        row = rows[0].row()
        current = self.class_defs[row]
        dialog = ClassEditDialog(self, current)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        updated = dialog.get_value()
        if not updated.name:
            QMessageBox.warning(self, "输入错误", "类别名称不能为空。")
            return
        duplicated = {item.class_id for index, item in enumerate(self.class_defs) if index != row}
        if updated.class_id in duplicated:
            QMessageBox.warning(self, "输入错误", "类别 ID 已存在。")
            return
        self.class_defs[row] = updated
        self.class_defs.sort(key=lambda item: item.class_id)
        self.config.set_classes(self.class_defs)
        self._refresh_class_views()
        self.canvas.set_classes(self.class_defs)
        self.log(f"已更新类别：{updated.name}")

    def delete_class(self) -> None:
        rows = self.class_table.selectionModel().selectedRows()
        if not rows:
            QMessageBox.information(self, "提示", "请先选中一个类别。")
            return
        row = rows[0].row()
        target = self.class_defs[row]
        if QMessageBox.question(self, "确认删除", f"确定删除类别 {target.name} 吗？") != QMessageBox.StandardButton.Yes:
            return
        self.class_defs.pop(row)
        self.config.set_classes(self.class_defs)
        self._refresh_class_views()
        self.canvas.set_classes(self.class_defs)
        self.log(f"已删除类别：{target.name}")

    def _on_pose_count_changed(self, value: int) -> None:
        self.dataset_keypoint_count = int(value)
        self.canvas.set_pose_keypoint_count(self.dataset_keypoint_count)
        self.log(f"关键点数量已设置为 {self.dataset_keypoint_count}")
        return
        self.log(f"姿态关键点数量已设置为 {value}")

    def _on_annotation_line_width_changed(self, value: float) -> None:
        self.annotation_line_width = clamp_annotation_line_width(value)
        self.canvas.set_annotation_line_width(self.annotation_line_width)
        self.config.set("annotation_line_width", round(self.annotation_line_width, 1))
        self.log(f"标注线宽已设置为 {self.annotation_line_width:.1f}px")

    def show_visual_enhancement_dialog(self) -> None:
        dialog = VisualEnhancementDialog(self.display_saturation, self.display_contrast, self)
        dialog.saturation_slider.valueChanged.connect(self._on_display_saturation_changed)
        dialog.contrast_slider.valueChanged.connect(self._on_display_contrast_changed)
        dialog.exec()

    def _on_display_saturation_changed(self, value: int) -> None:
        self.display_saturation = int(value)
        self.canvas.set_visual_enhancement(self.display_saturation, self.display_contrast)

    def _on_display_contrast_changed(self, value: int) -> None:
        self.display_contrast = int(value)
        self.canvas.set_visual_enhancement(self.display_saturation, self.display_contrast)

    def run_validation(self) -> None:
        if not safe_exists(self.images_dir):
            QMessageBox.information(self, "提示", "请先加载数据集。")
            return
        if self._validation_task_thread is not None and self._validation_task_thread.isRunning():
            QMessageBox.information(self, "正在校验", "当前已有校验任务，请稍候。")
            return
        self._validation_token += 1
        token = self._validation_token
        self._show_validation_progress_dialog("正在准备校验当前图片集...")

        images_dir = self.images_dir
        labels_dir = self.labels_dir
        class_defs = list(self.class_defs)
        dataset_keypoint_count = self.dataset_keypoint_count
        report_targets = self._validation_report_targets()

        def task(progress: Callable[[str, int, int], None]) -> ValidationRunResult:
            validation_result = validate_dataset_with_class_counts(
                images_dir,
                labels_dir,
                class_defs,
                dataset_keypoint_count,
                progress=progress,
            )
            class_image_counts_by_set: dict[str, dict[int, int]] = {}
            total_reports = len(report_targets)
            for index, (set_name, report_images_dir, report_labels_dir) in enumerate(report_targets, start=1):
                if report_images_dir == images_dir and report_labels_dir == labels_dir:
                    class_image_counts_by_set[set_name] = validation_result.class_image_counts
                    progress(f"正在汇总类别图片数：{self._display_image_set_name(set_name)}", index, total_reports)
                    continue
                class_image_counts_by_set[set_name] = collect_class_image_counts(
                    report_images_dir,
                    report_labels_dir,
                    progress=progress,
                    progress_message=f"正在汇总类别图片数：{self._display_image_set_name(set_name)}",
                )
                progress(f"正在汇总类别图片数：{self._display_image_set_name(set_name)}", index, total_reports)
            return ValidationRunResult(token, validation_result.issues, class_image_counts_by_set)

        if not self._start_background_task(
            "validation",
            task,
            self._apply_validation_result,
            self._on_validation_failed,
            on_progress=self._update_validation_progress,
        ):
            self._hide_validation_progress_dialog()
            QMessageBox.information(self, "正在校验", "当前已有校验任务，请稍候。")
            return
        self.statusBar().showMessage("正在校验当前图片集...")
        return
        if not self.images_dir.exists():
            QMessageBox.information(self, "提示", "请先加载数据集。")
            return
        self.validation_issues = validate_dataset(
            self.images_dir,
            self.labels_dir,
            self.class_defs,
            self.dataset_keypoint_count,
        )
        self.issue_table.setRowCount(0)
        for issue in self.validation_issues:
            row = self.issue_table.rowCount()
            self.issue_table.insertRow(row)
            self.issue_table.setItem(row, 0, QTableWidgetItem(issue.severity))
            self.issue_table.setItem(row, 1, QTableWidgetItem(issue.code))
            self.issue_table.setItem(row, 2, QTableWidgetItem(issue.file_path.name))
            self.issue_table.setItem(row, 3, QTableWidgetItem(str(issue.line_no)))
            self.issue_table.setItem(row, 4, QTableWidgetItem(issue.message))
        self.log(f"校验完成，共发现 {len(self.validation_issues)} 个问题。")
        self.statusBar().showMessage(f"校验完成，共发现 {len(self.validation_issues)} 个问题。")

    def _apply_validation_result(self, result: object) -> None:
        if not isinstance(result, ValidationRunResult):
            return
        if result.token != self._validation_token:
            return
        self._hide_validation_progress_dialog()
        self.validation_issues = result.issues
        self._populate_issue_table()
        self._populate_class_report_table(result.class_image_counts_by_set)
        self.log(f"校验完成，共发现 {len(self.validation_issues)} 个问题。")
        self.statusBar().showMessage(f"校验完成，共发现 {len(self.validation_issues)} 个问题。", 5000)

        black_image_issues = [issue for issue in self.validation_issues if issue.code == "black_image"]
        if black_image_issues:
            sample_names = "、".join(issue.file_path.name for issue in black_image_issues[:5])
            suffix = "" if len(black_image_issues) <= 5 else f"\n等共 {len(black_image_issues)} 张图片。"
            QMessageBox.critical(
                self,
                "校验发现全黑图片",
                "一键校验发现全黑图片，请检查数据是否损坏或导出异常。\n\n"
                f"{sample_names}{suffix}",
            )

    def _on_validation_failed(self, message: str) -> None:
        self._hide_validation_progress_dialog()
        self.statusBar().showMessage("校验失败", 5000)
        QMessageBox.warning(self, "校验失败", message)

    def locate_issue_row(self, row: int, _column: int) -> None:
        if row < 0 or row >= len(self.validation_issues):
            return
        issue = self.validation_issues[row]
        target = issue.pair_path if issue.pair_path and safe_exists(issue.pair_path) else issue.file_path
        if target.suffix.lower() == ".txt":
            QMessageBox.information(self, "定位结果", f"异常文件：{target}")
            return
        for index, record in enumerate(self.records):
            if record.image_path == target:
                self._focus_image_row(index)
                self.log(f"已定位问题图片：{target.name}")
                return
        QMessageBox.information(self, "定位结果", f"异常文件：{target}")

    def delete_selected_issues(self) -> None:
        rows = sorted({item.row() for item in self.issue_table.selectedItems()})
        if not rows:
            QMessageBox.information(self, "提示", "请先选中异常项。")
            return
        if QMessageBox.question(self, "确认删除", "确定删除选中的异常文件及其绑定文件吗？") != QMessageBox.StandardButton.Yes:
            return
        for row in reversed(rows):
            issue = self.validation_issues[row]
            image_path = issue.file_path if issue.file_path.suffix.lower() != ".txt" else issue.pair_path
            label_path = issue.file_path if issue.file_path.suffix.lower() == ".txt" else issue.pair_path
            deleted = delete_bound_pair(image_path=image_path, label_path=label_path)
            if deleted:
                self.log(f"已删除异常文件：{', '.join(item.name for item in deleted)}")
        self._reload_current_image_set()
        self.run_validation()

    def _selected_image_indices(self) -> list[int]:
        indices: list[int] = []
        for row in range(self.image_list.count()):
            item = self.image_list.item(row)
            if item is None or item.checkState() != Qt.CheckState.Checked:
                continue
            index = item.data(Qt.ItemDataRole.UserRole)
            if isinstance(index, int) and 0 <= index < len(self.records):
                indices.append(index)
        return sorted(indices)

    def _selected_image_paths(self) -> list[Path]:
        return [self.records[index].image_path for index in self._selected_image_indices()]

    def delete_selected_images(self) -> None:
        image_paths = self._selected_image_paths()
        if not image_paths:
            QMessageBox.information(self, "提示", "请先在左侧选中图片。")
            return
        if QMessageBox.question(self, "确认删除", "确定删除所选图片以及对应标签吗？") != QMessageBox.StandardButton.Yes:
            return
        for image_path in image_paths:
            label_path = self.labels_dir / f"{image_path.stem}.txt"
            deleted = delete_bound_pair(image_path=image_path, label_path=label_path)
            if deleted:
                self.log(f"已删除文件：{', '.join(item.name for item in deleted)}")
        self._reload_current_image_set()

    def generate_empty_labels(self) -> None:
        """Generate empty label files for selected images.

        Scans all selected images in the current image list. If an image already
        has a label file (empty or not), it is reported as a conflict and skipped.
        Only images that have no label file at all get a new empty .txt label file.
        """
        image_paths = self._selected_image_paths()
        if not image_paths:
            QMessageBox.information(self, "提示", "请先在左侧选中要生成空标签的图片。")
            return

        conflicts: list[str] = []
        created = 0
        skipped = 0

        for image_path in image_paths:
            label_path = self.labels_dir / f"{image_path.stem}.txt"
            if label_path.exists():
                conflicts.append(image_path.name)
                skipped += 1
                continue
            # Create empty label file
            try:
                ensure_directory(self.labels_dir, "标签目录")
                label_path.write_text("", encoding="utf-8")
                created += 1
            except (OSError, PermissionError) as exc:
                self.log(f"无法为 {image_path.name} 创建空标签：{format_exception_message(exc)}")
                skipped += 1
                continue

        summary_parts = []
        if created:
            summary_parts.append(f"成功生成 {created} 个空标签")
        if skipped:
            summary_parts.append(f"跳过 {skipped} 个已有标签文件的图片")
        if conflicts:
            summary_parts.append("以下图片已有标签文件：\n" + "\n".join(conflicts[:20]))
            if len(conflicts) > 20:
                summary_parts[-1] += f"\n... 共 {len(conflicts)} 张图片已有标签文件。"
            QMessageBox.warning(
                self,
                "部分图片已有标签文件",
                f"共 {len(conflicts)} 张图片已有标签文件（含空标签），已跳过。\n\n"
                + "\n".join(conflicts[:15])
                + ("\n..." if len(conflicts) > 15 else ""),
            )

        message = " | ".join(summary_parts) if summary_parts else "没有需要生成空标签的图片。"
        self.log(message)
        self.statusBar().showMessage(message, 10000)

        if created:
            self._reload_current_image_set()

    def copy_or_move_selected(self, move: bool) -> None:
        if not self._require_standard_dataset_layout("\u6279\u91cf\u590d\u5236/\u79fb\u52a8"):
            return
        set_names = self._selected_image_set_names()
        if not set_names:
            QMessageBox.information(self, "提示", "请先在左侧选择要处理的图片集。")
            return
        target_root = QFileDialog.getExistingDirectory(self, "选择目标数据集目录", self.config.get("recent_export_dir", str(Path.cwd())))
        if not target_root:
            return
        target_root_path = Path(target_root)
        try:
            logs = copy_or_move_image_sets(set_names, self.images_root, self.labels_root, target_root_path, move=move)
        except (FileNotFoundError, FileExistsError) as exc:
            QMessageBox.warning(self, "操作失败", str(exc))
            return
        self.config.set("recent_export_dir", str(target_root_path))
        for message in logs:
            self.log(message)
        if move:
            remaining_sets = [name for name in self.image_sets if name not in set_names]
            self.current_set_name = remaining_sets[0] if remaining_sets else ""
            if self.current_set_name:
                self._reload_current_image_set()
            else:
                self.image_set_list.clear()
                self.image_list.clear()
                self.canvas.clear_view()

    def rename_selected_images(self) -> None:
        if not self._require_standard_dataset_layout("\u6279\u91cf\u91cd\u547d\u540d"):
            return
        set_names = self._selected_image_set_names()
        if not set_names:
            QMessageBox.information(self, "提示", "请先在左侧选择要重命名的图片集。")
            return
        prefix, ok = QInputDialog.getText(self, "批量重命名", "请输入文件名前缀")
        if not ok or not prefix.strip():
            return
        start_index, ok = QInputDialog.getInt(self, "起始编号", "请输入起始编号", 1, 1, 999999)
        if not ok:
            return
        old_current = self.current_set_name
        try:
            logs = batch_rename_image_sets(set_names, self.images_root, self.labels_root, prefix.strip(), start_index)
        except (FileNotFoundError, FileExistsError) as exc:
            QMessageBox.warning(self, "操作失败", str(exc))
            return
        for message in logs:
            self.log(message)
        if old_current in set_names:
            renamed_order = sorted(set_names)
            old_index = renamed_order.index(old_current)
            self.current_set_name = f"{prefix.strip()}_{start_index + old_index:04d}"
        self._reload_current_image_set()

    def split_current_dataset(self) -> None:
        if not self._require_standard_dataset_layout("\u6570\u636e\u96c6\u62c6\u5206"):
            return
        set_names = self._selected_image_set_names()
        if not set_names:
            QMessageBox.information(self, "提示", "请先在左侧选择要拆分的图片集。")
            return
        dialog = SplitDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        train_ratio, val_ratio = dialog.ratios()
        if train_ratio <= 0 or val_ratio <= 0:
            QMessageBox.warning(self, "比例错误", "训练集与验证集比例都必须大于 0。")
            return
        if train_ratio + val_ratio > 1.0:
            QMessageBox.warning(self, "比例错误", "训练集与验证集比例之和不能大于 1。")
            return
        output_dir = QFileDialog.getExistingDirectory(self, "选择拆分输出目录", self.config.get("recent_export_dir", str(Path.cwd())))
        if not output_dir:
            return
        try:
            logs = split_image_sets(set_names, self.images_root, self.labels_root, Path(output_dir), train_ratio, val_ratio)
        except FileNotFoundError as exc:
            QMessageBox.warning(self, "操作失败", str(exc))
            return
        self.config.set("recent_export_dir", output_dir)
        for message in logs:
            self.log(message)

    def merge_other_datasets(self) -> None:
        if not self._require_standard_dataset_layout("\u6570\u636e\u96c6\u5408\u5e76"):
            return
        set_names = self._selected_image_set_names()
        if not set_names:
            QMessageBox.information(self, "提示", "请先在左侧选择要合并的图片集。")
            return
        sources: list[Path] = []
        while True:
            selected = QFileDialog.getExistingDirectory(self, "选择待合并数据集根目录", self.config.get("recent_export_dir", str(Path.cwd())))
            if not selected:
                break
            sources.append(Path(selected))
            if QMessageBox.question(self, "继续添加", "是否继续添加更多数据集？") != QMessageBox.StandardButton.Yes:
                break
        if not sources:
            return
        output_dir = QFileDialog.getExistingDirectory(self, "选择合并输出目录", self.config.get("recent_export_dir", str(Path.cwd())))
        if not output_dir:
            return
        try:
            logs = merge_datasets(sources, Path(output_dir), set_names=set_names)
        except FileNotFoundError as exc:
            QMessageBox.warning(self, "合并失败", str(exc))
            return
        self.config.set("recent_export_dir", output_dir)
        for message in logs:
            self.log(message)

    def export_current_dataset(self) -> None:
        if not self._require_standard_dataset_layout("\u5bfc\u51fa\u5f53\u524d\u6570\u636e\u96c6"):
            return
        set_names = self._selected_image_set_names()
        if not set_names:
            QMessageBox.information(self, "提示", "请先在左侧选择要导出的图片集。")
            return
        output_dir = QFileDialog.getExistingDirectory(self, "选择导出目录", self.config.get("recent_export_dir", str(Path.cwd())))
        if not output_dir:
            return
        try:
            logs = copy_or_move_image_sets(set_names, self.images_root, self.labels_root, Path(output_dir), move=False)
        except (FileNotFoundError, FileExistsError) as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        self.config.set("recent_export_dir", output_dir)
        for message in logs:
            self.log(message)

    def _populate_image_set_list(self, active_set_name: str) -> None:
        self.image_set_list.blockSignals(True)
        self.image_set_list.clear()
        for set_name in self.image_sets:
            item = QListWidgetItem(self._display_image_set_name(set_name))
            item.setData(Qt.ItemDataRole.UserRole, set_name)
            self.image_set_list.addItem(item)
            if set_name == active_set_name:
                item.setSelected(True)
        for index in range(self.image_set_list.count()):
            item = self.image_set_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == active_set_name:
                self.image_set_list.setCurrentRow(index)
                break
        self.image_set_list.blockSignals(False)

    def _update_dataset_info(self) -> None:
        selected_images = len(self._selected_image_indices())
        selected_sets = len(self._selected_image_set_names())
        if self.manual_path_mode:
            mode_text = "手动目录"
        elif self.dataset_layout_mode == DATASET_LAYOUT_FLAT:
            mode_text = "平铺数据集"
        else:
            mode_text = "当前图片集"
        current_name = self._display_image_set_name(self.current_set_name) if self.current_set_name else "未加载"
        annotated_count, total_count, percent = self._annotation_progress()
        self.dataset_info_label.setText(
            f"{mode_text}：{current_name} | 图片 {len(self.records)} 张 | "
            f"已标注 {annotated_count}/{total_count} ({percent}%) | "
            f"已选图片集 {selected_sets} 个 | 已选图片 {selected_images} 张"
        )
        self._update_progress_summary()

    def _clear_class_report_table(self) -> None:
        self.class_report_summary_label.setText("类别图片数报告：未生成")
        self.class_report_table.clear()
        self.class_report_table.setRowCount(0)
        self.class_report_table.setColumnCount(0)

    def _populate_issue_table(self) -> None:
        self.issue_table.setRowCount(0)
        for issue in self.validation_issues:
            row = self.issue_table.rowCount()
            self.issue_table.insertRow(row)
            self.issue_table.setItem(row, 0, QTableWidgetItem(issue.severity))
            self.issue_table.setItem(row, 1, QTableWidgetItem(issue.code))
            self.issue_table.setItem(row, 2, QTableWidgetItem(issue.file_path.name))
            self.issue_table.setItem(row, 3, QTableWidgetItem(str(issue.line_no)))
            self.issue_table.setItem(row, 4, QTableWidgetItem(issue.message))

    def _validation_report_targets(self) -> list[tuple[str, Path, Path]]:
        if self.manual_path_mode:
            if safe_exists(self.images_dir):
                return [(self.current_set_name or "manual", self.images_dir, self.labels_dir)]
            return []
        if self.dataset_layout_mode == DATASET_LAYOUT_SPLIT and self.image_sets:
            preferred_order = ["train", "val"]
            ordered_names = [name for name in preferred_order if name in self.image_sets]
            ordered_names.extend(name for name in self.image_sets if name not in ordered_names)
            return [(name, *self.image_sets[name]) for name in ordered_names]
        if self.current_set_name and self.current_set_name in self.image_sets:
            images_dir, labels_dir = self.image_sets[self.current_set_name]
            return [(self.current_set_name, images_dir, labels_dir)]
        if safe_exists(self.images_dir):
            fallback_name = self.current_set_name or ROOT_IMAGE_SET_NAME
            return [(fallback_name, self.images_dir, self.labels_dir)]
        return []

    def _populate_class_report_table(self, class_image_counts_by_set: dict[str, dict[int, int]]) -> None:
        ordered_set_names = list(class_image_counts_by_set.keys())
        known_class_names = {item.class_id: item.name for item in self.class_defs}
        class_ids = sorted(
            set(known_class_names.keys()).union(
                class_id
                for set_counts in class_image_counts_by_set.values()
                for class_id in set_counts
            )
        )
        if not ordered_set_names or not class_ids:
            self._clear_class_report_table()
            self.class_report_summary_label.setText("类别图片数报告：当前没有可统计的类别图片。")
            return

        headers = ["类别序号", "类别名称"]
        headers.extend(f"{self._display_image_set_name(set_name)}图片张数" for set_name in ordered_set_names)
        headers.append("合计图片张数")

        self.class_report_table.clear()
        self.class_report_table.setColumnCount(len(headers))
        self.class_report_table.setHorizontalHeaderLabels(headers)
        self.class_report_table.setRowCount(0)

        for class_id in class_ids:
            row = self.class_report_table.rowCount()
            self.class_report_table.insertRow(row)
            self.class_report_table.setItem(row, 0, QTableWidgetItem(str(class_id)))
            self.class_report_table.setItem(row, 1, QTableWidgetItem(known_class_names.get(class_id, f"class_{class_id}")))
            class_total = 0
            for column, set_name in enumerate(ordered_set_names, start=2):
                count = class_image_counts_by_set.get(set_name, {}).get(class_id, 0)
                class_total += count
                self.class_report_table.setItem(row, column, QTableWidgetItem(str(count)))
            self.class_report_table.setItem(row, len(headers) - 1, QTableWidgetItem(str(class_total)))

        self.class_report_summary_label.setText(
            f"类别图片数报告：共 {len(class_ids)} 个类别，已按图片集统计对应图片张数。"
        )

    def _reload_current_image_set(self) -> None:
        if not self.current_set_name:
            return
        if self.manual_path_mode:
            self._start_manual_dataset_load(self.images_dir, self.labels_dir, prompt_for_classes=False)
            return
        if not safe_exists(self.images_root) or not safe_exists(self.labels_root):
            return
        self.load_dataset(self.dataset_root, self.images_root, self.labels_root, self.current_set_name, prompt_for_classes=False)

    def apply_dataset_paths(self) -> None:
        images_text = self.images_dir_edit.text().strip()
        if not images_text:
            QMessageBox.warning(self, "路径错误", "请输入图片目录。")
            return
        images_dir = normalize_user_path(Path(images_text))
        try:
            ensure_directory(images_dir, "图片目录")
        except (FileNotFoundError, ValueError, OSError) as exc:
            QMessageBox.warning(self, "路径错误", str(exc))
            return

        labels_text = self.labels_dir_edit.text().strip()
        resolved = self._try_resolve_standard_dataset(images_dir)
        if resolved is not None:
            resolved_images_dir, resolved_labels_dir = self._resolved_active_paths(resolved)
            if not labels_text or normalize_user_path(Path(labels_text)) == resolved_labels_dir:
                self.images_dir_edit.setText(str(resolved_images_dir))
                self.labels_dir_edit.setText(str(resolved_labels_dir))
                self.config.set("recent_images_dir", str(resolved_images_dir))
                self.config.set("recent_labels_dir", str(resolved_labels_dir))
                self._start_standard_dataset_load(
                    resolved.dataset_root,
                    resolved.images_root,
                    resolved.labels_root,
                    resolved.active_set_name,
                )
                return

        if not labels_text:
            QMessageBox.warning(
                self,
                "路径错误",
                "当前图片目录无法自动识别为支持的数据集结构，请手动选择标签目录后再应用。",
            )
            return

        labels_dir = normalize_user_path(Path(labels_text))
        try:
            ensure_directory(labels_dir, "标签目录", allow_missing=True)
        except (FileNotFoundError, ValueError, OSError) as exc:
            QMessageBox.warning(self, "路径错误", str(exc))
            return
        self.images_dir_edit.setText(str(images_dir))
        self.labels_dir_edit.setText(str(labels_dir))
        self.config.set("recent_images_dir", str(images_dir))
        self.config.set("recent_labels_dir", str(labels_dir))
        self._load_manual_dataset(images_dir, labels_dir)

    def copy_or_move_selected(self, move: bool) -> None:
        if not self._require_standard_dataset_layout("复制/移动选中图片"):
            return
        image_paths = self._selected_image_paths()
        if not image_paths:
            QMessageBox.information(self, "提示", "请先在左下方图片列表中选中要处理的图片。")
            return
        target_root = QFileDialog.getExistingDirectory(self, "选择目标数据集目录", self.config.get("recent_export_dir", str(Path.cwd())))
        if not target_root:
            return
        target_root_path = Path(target_root)
        try:
            target_images_dir, target_labels_dir = resolve_target_pair_dirs(
                target_root_path,
                self.dataset_layout_mode,
                self.current_set_name,
            )
            logs = copy_or_move_pairs(
                image_paths,
                self.labels_dir,
                target_images_dir,
                target_labels_dir,
                move=move,
            )
        except (FileNotFoundError, FileExistsError, ValueError, OSError) as exc:
            QMessageBox.warning(self, "操作失败", str(exc))
            return
        self.config.set("recent_export_dir", str(target_root_path))
        for message in logs:
            self.log(message)
        if move:
            self._reload_current_image_set()

    def rename_selected_images(self) -> None:
        image_paths = self._selected_image_paths()
        if not image_paths:
            QMessageBox.information(self, "提示", "请先在左下方图片列表中选中要重命名的图片。")
            return
        prefix, ok = QInputDialog.getText(self, "批量重命名", "请输入文件名前缀")
        if not ok or not prefix.strip():
            return
        start_index, ok = QInputDialog.getInt(self, "起始编号", "请输入起始编号", 1, 1, 999999)
        if not ok:
            return
        try:
            logs = batch_rename_pairs(image_paths, self.labels_dir, prefix.strip(), start_index)
        except (FileNotFoundError, FileExistsError, OSError) as exc:
            QMessageBox.warning(self, "操作失败", str(exc))
            return
        for message in logs:
            self.log(message)
        self._reload_current_image_set()

    def split_current_dataset(self) -> None:
        if not self._require_standard_dataset_layout("数据集拆分"):
            return
        set_names = self._selected_image_set_names()
        if not set_names:
            QMessageBox.information(self, "提示", "请先在左侧选择要拆分的图片集。")
            return
        dialog = SplitDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        train_ratio, val_ratio = dialog.ratios()
        if train_ratio <= 0 or val_ratio <= 0:
            QMessageBox.warning(self, "比例错误", "训练集与验证集比例都必须大于 0。")
            return
        if train_ratio + val_ratio > 1.0:
            QMessageBox.warning(self, "比例错误", "训练集与验证集比例之和不能大于 1。")
            return
        output_dir = QFileDialog.getExistingDirectory(self, "选择拆分输出目录", self.config.get("recent_export_dir", str(Path.cwd())))
        if not output_dir:
            return
        try:
            logs = split_image_sets(set_names, self.image_sets, Path(output_dir), train_ratio, val_ratio)
        except (FileNotFoundError, ValueError) as exc:
            QMessageBox.warning(self, "操作失败", str(exc))
            return
        self.config.set("recent_export_dir", output_dir)
        for message in logs:
            self.log(message)

    def merge_other_datasets(self) -> None:
        if not self._require_standard_dataset_layout("数据集合并"):
            return
        set_names = self._selected_image_set_names()
        if not set_names:
            QMessageBox.information(self, "提示", "请先在左侧选择要合并的图片集。")
            return
        sources: list[Path] = []
        while True:
            selected = QFileDialog.getExistingDirectory(self, "选择待合并数据集目录", self.config.get("recent_export_dir", str(Path.cwd())))
            if not selected:
                break
            sources.append(Path(selected))
            if QMessageBox.question(self, "继续添加", "是否继续添加更多数据集？") != QMessageBox.StandardButton.Yes:
                break
        if not sources:
            return
        output_dir = QFileDialog.getExistingDirectory(self, "选择合并输出目录", self.config.get("recent_export_dir", str(Path.cwd())))
        if not output_dir:
            return
        try:
            logs = merge_datasets(
                sources,
                Path(output_dir),
                set_names=set_names,
                expected_layout_mode=self.dataset_layout_mode,
            )
        except (FileNotFoundError, ValueError) as exc:
            QMessageBox.warning(self, "合并失败", str(exc))
            return
        self.config.set("recent_export_dir", output_dir)
        for message in logs:
            self.log(message)

    def export_current_dataset(self) -> None:
        if not self._require_standard_dataset_layout("导出选中图片"):
            return
        image_paths = self._selected_image_paths()
        if not image_paths:
            QMessageBox.information(self, "提示", "请先在左下方图片列表中选中要导出的图片。")
            return
        output_dir = QFileDialog.getExistingDirectory(self, "选择导出目录", self.config.get("recent_export_dir", str(Path.cwd())))
        if not output_dir:
            return
        try:
            target_images_dir, target_labels_dir = resolve_target_pair_dirs(
                Path(output_dir),
                self.dataset_layout_mode,
                self.current_set_name,
            )
            logs = copy_or_move_pairs(
                image_paths,
                self.labels_dir,
                target_images_dir,
                target_labels_dir,
                move=False,
            )
        except (FileNotFoundError, FileExistsError, ValueError, OSError) as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        self.config.set("recent_export_dir", output_dir)
        for message in logs:
            self.log(message)

    def _delete_context(self) -> None:
        if self.canvas.has_selection():
            self.canvas.delete_selected()
        elif self.image_list.hasFocus():
            self.delete_selected_images()
        else:
            self.canvas.delete_selected()

    def show_data_tools_guide(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("数据工具操作指南")
        dialog.resize(760, 560)

        guide_text = QTextEdit()
        guide_text.setReadOnly(True)
        guide_text.setPlainText(
            "数据工具会优先读取当前加载的数据集结构，现支持两种自动识别格式：\n\n"
            "1. 分集结构\n"
            "dataset/images/<图片集>\n"
            "dataset/labels/<图片集>\n\n"
            "2. 平铺结构\n"
            "dataset/images\n"
            "dataset/labels\n\n"
            "加载说明\n"
            "- 顶部目录选择支持从 dataset 根目录、dataset/images 或 dataset/images/<split> 自动识别。\n"
            "- 如果图片目录本身不符合以上两种结构，仍可手动指定图片目录和标签目录作为当前活动目录对。\n\n"
            "工具行为\n"
            "- 一键校验、删除选中图片：对当前活动图片目录生效，分集和平铺都可用；一键校验还会同时刷新下方的类别图片数报告表。\n"
            "- 复制选中图片、移动选中图片、导出选中图片：按左下方图片列表中的选中图片工作，并把图片与同名标签写入目标数据集的对应目录。\n"
            "- 对于分集结构，目标目录会使用当前图片集名称对应的 `images/<split>` 与 `labels/<split>`；对于平铺结构，目标目录会使用 `images/` 与 `labels/`。\n"
            "- 数据集拆分：会把所选图片集中的全部图片汇总后，仅输出到 images/train、images/val 与对应 labels 子目录；train 与 val 的输入比例之和仍需小于等于 1，剩余比例不再单独生成 test。拆分时会优先按每张图片包含的类别做分层，让各类别出现在 train/val 中的图片数尽量贴近目标比例；若同类目标框数量差异较大，再用标签实例数做次级平衡。\n"
            "- 数据集合并：源数据集和当前数据集需要是同一种结构，程序会按同名图片集或平铺根目录读取。\n"
            "- 重命名选中图片：按左下方图片列表中的选中图片工作，并同步重命名对应标签。\n"
            "- 生成空标签：按左下方图片列表中的选中图片工作，为没有标签文件的图片创建空标签供训练使用；已有标签内容的图片会被跳过并提示。\n\n"
            "注意事项\n"
            "- 平铺结构在左侧会显示为单一图片集[全部图片]。\n"
            "- 复制、移动、重命名、拆分、合并、导出都以左侧[图片集]选中项为准。\n"
            "- 删除所选图片是按下方图片列表中的单张图片执行。\n"
            "- 如果程序提示找不到对应标签集、图片集或目标同名目录，请先检查目录结构。"
        )

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
        buttons.clicked.connect(dialog.accept)

        layout = QVBoxLayout(dialog)
        layout.addWidget(guide_text)
        layout.addWidget(buttons)
        dialog.exec()
