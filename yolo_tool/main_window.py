from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QIcon, QKeySequence, QPixmap, QShortcut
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
    QPushButton,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .canvas import AnnotationCanvas
from .config import ConfigManager
from .file_ops import (
    batch_rename_image_sets,
    batch_rename_pairs,
    copy_or_move_image_sets,
    copy_or_move_pairs,
    delete_bound_pair,
    merge_datasets,
    split_dataset,
    split_image_sets,
)
from .models import AnnotationType, ClassDef, ValidationIssue
from .validators import validate_dataset
from .yolo_io import (
    copy_annotations,
    discover_image_sets,
    ensure_label_path,
    infer_annotation_type,
    load_dataset_records,
    parse_yolo_label_file,
    resolve_dataset_roots_from_image_set,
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
        self.records = []
        self.validation_issues: list[ValidationIssue] = []
        self.current_row = -1
        self._loading_image = False
        self._syncing_class_combo = False
        self._syncing_selected_class_combo = False
        self._updating_tool_combo = False
        self.dataset_annotation_type: AnnotationType | None = None

        self.setWindowTitle("YOLO 数据集管理与标注工具")
        self.resize(1580, 980)
        self._build_ui()
        self._apply_style()
        self._bind_shortcuts()
        self._load_geometry()
        self._refresh_class_views()
        self.canvas.set_classes(self.class_defs)
        self.canvas.set_pose_keypoint_count(self.config.get_pose_keypoints())
        self._on_tool_changed()

    def _build_ui(self) -> None:
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("准备就绪")

        central = QWidget()
        self.setCentralWidget(central)

        root_splitter = QSplitter(Qt.Orientation.Vertical)
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        root_splitter.addWidget(main_splitter)

        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setMaximumHeight(180)
        root_splitter.addWidget(self.log_output)
        root_splitter.setStretchFactor(0, 5)
        root_splitter.setStretchFactor(1, 1)

        left_panel = self._build_left_panel()
        center_panel = self._build_center_panel()
        right_panel = self._build_right_panel()

        main_splitter.addWidget(left_panel)
        main_splitter.addWidget(center_panel)
        main_splitter.addWidget(right_panel)
        main_splitter.setSizes([320, 860, 380])

        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(root_splitter)

    def _build_left_panel(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        load_button = QPushButton("选择目录")
        load_button.clicked.connect(self.load_dataset_dialog)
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

        nav_row = QHBoxLayout()
        prev_button = QPushButton("上一张")
        next_button = QPushButton("下一张")
        prev_button.clicked.connect(self.show_previous_image)
        next_button.clicked.connect(self.show_next_image)
        nav_row.addWidget(prev_button)
        nav_row.addWidget(next_button)

        self.image_set_list = QListWidget()
        self.image_set_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.image_set_list.currentRowChanged.connect(self._on_image_set_changed)
        self.image_set_list.itemSelectionChanged.connect(self._update_dataset_info)

        self.image_list = QListWidget()
        self.image_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.image_list.currentRowChanged.connect(self.open_image_at_row)
        self.image_list.itemSelectionChanged.connect(self._update_dataset_info)
        self.image_list.setIconSize(QPixmap(96, 96).size())

        path_row_1 = QHBoxLayout()
        path_row_1.addWidget(self.images_dir_edit, 1)
        path_row_1.addWidget(browse_images_button)

        path_row_2 = QHBoxLayout()
        path_row_2.addWidget(self.labels_dir_edit, 1)
        path_row_2.addWidget(browse_labels_button)

        action_row = QHBoxLayout()
        action_row.addWidget(load_button)
        action_row.addWidget(apply_path_button)

        layout.addLayout(path_row_1)
        layout.addLayout(path_row_2)
        layout.addLayout(action_row)
        layout.addWidget(self.images_dir_label)
        layout.addWidget(self.labels_dir_label)
        layout.addWidget(QLabel("图片集"))
        layout.addWidget(self.image_set_list)
        layout.addWidget(self.dataset_info_label)
        layout.addLayout(nav_row)
        layout.addWidget(self.image_list, 1)
        return widget

    def _build_center_panel(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)

        self.canvas = AnnotationCanvas()
        self.canvas.annotations_changed.connect(self._on_canvas_annotations_changed)
        self.canvas.status_message.connect(self._show_status)
        self.canvas.selection_changed.connect(self._on_canvas_selection_changed)

        toolbar_group = QGroupBox("标注工具")
        toolbar_layout = QHBoxLayout(toolbar_group)

        self.tool_combo = QComboBox()
        self.tool_combo.addItem("选择/编辑", "select")
        self.tool_combo.addItem("检测", "detect")
        self.tool_combo.addItem("分割", "segment")
        self.tool_combo.addItem("姿态", "pose")
        self.tool_combo.currentIndexChanged.connect(self._on_tool_changed)

        self.class_combo = QComboBox()
        self.class_combo.currentIndexChanged.connect(self._on_class_changed)
        self.class_color_preview = QLabel("    ")
        self.class_color_preview.setFixedWidth(28)
        self.class_color_preview.setStyleSheet("border:1px solid #d7deea; border-radius:4px;")

        zoom_in_button = QPushButton("放大")
        zoom_out_button = QPushButton("缩小")
        reset_zoom_button = QPushButton("适应窗口")
        save_button = QPushButton("保存")
        undo_button = QPushButton("撤销")
        redo_button = QPushButton("重做")
        clear_button = QPushButton("清空当前")
        delete_ann_button = QPushButton("删除标注")
        apply_class_button = QPushButton("应用到选中")

        zoom_in_button.clicked.connect(lambda: self.canvas.zoom(1.15))
        zoom_out_button.clicked.connect(lambda: self.canvas.zoom(0.87))
        reset_zoom_button.clicked.connect(self.canvas.reset_zoom)
        save_button.clicked.connect(self.save_current_annotations)
        undo_button.clicked.connect(self.canvas.undo)
        redo_button.clicked.connect(self.canvas.redo)
        clear_button.clicked.connect(self.clear_current_annotations)
        delete_ann_button.clicked.connect(self.canvas.delete_selected)
        apply_class_button.clicked.connect(self.apply_current_class_to_selection)

        toolbar_layout.addWidget(QLabel("工具"))
        toolbar_layout.addWidget(self.tool_combo)
        toolbar_layout.addWidget(QLabel("当前类别"))
        toolbar_layout.addWidget(self.class_combo)
        toolbar_layout.addWidget(self.class_color_preview)
        toolbar_layout.addWidget(apply_class_button)
        toolbar_layout.addWidget(zoom_in_button)
        toolbar_layout.addWidget(zoom_out_button)
        toolbar_layout.addWidget(reset_zoom_button)
        toolbar_layout.addWidget(save_button)
        toolbar_layout.addWidget(undo_button)
        toolbar_layout.addWidget(redo_button)
        toolbar_layout.addWidget(clear_button)
        toolbar_layout.addWidget(delete_ann_button)
        toolbar_layout.addStretch(1)

        self.image_meta_label = QLabel("当前图片：未加载")

        layout.addWidget(toolbar_group)
        layout.addWidget(self.image_meta_label)
        layout.addWidget(self.canvas, 1)
        return widget

    def _build_right_panel(self) -> QWidget:
        widget = QWidget()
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
        selected_layout.addRow("当前状态", self.selected_ann_info_label)
        selected_layout.addRow("标注类别", self.selected_ann_class_combo)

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
        self.pose_count_spin.setRange(1, 256)
        self.pose_count_spin.setValue(self.config.get_pose_keypoints())
        self.pose_count_spin.valueChanged.connect(self._on_pose_count_changed)

        form = QFormLayout()
        form.addRow("姿态关键点数量", self.pose_count_spin)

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
        copy_button = QPushButton("批量复制")
        move_button = QPushButton("批量移动")
        rename_button = QPushButton("批量重命名")
        split_button = QPushButton("数据集拆分")
        merge_button = QPushButton("数据集合并")
        export_button = QPushButton("导出当前数据集")

        copy_button.clicked.connect(lambda: self.copy_or_move_selected(move=False))
        move_button.clicked.connect(lambda: self.copy_or_move_selected(move=True))
        rename_button.clicked.connect(self.rename_selected_images)
        split_button.clicked.connect(self.split_current_dataset)
        merge_button.clicked.connect(self.merge_other_datasets)
        export_button.clicked.connect(self.export_current_dataset)

        self.issue_table = QTableWidget(0, 5)
        self.issue_table.setHorizontalHeaderLabels(["级别", "编码", "文件", "行号", "说明"])
        self.issue_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.issue_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.issue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.issue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.issue_table.cellDoubleClicked.connect(self.locate_issue_row)

        layout.addWidget(validate_button)
        layout.addWidget(delete_issue_button)
        layout.addWidget(delete_selected_button)
        layout.addWidget(copy_button)
        layout.addWidget(move_button)
        layout.addWidget(rename_button)
        layout.addWidget(split_button)
        layout.addWidget(merge_button)
        layout.addWidget(export_button)
        layout.addWidget(self.issue_table, 1)
        return widget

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
            QListWidget, QTableWidget, QTextEdit, QComboBox, QSpinBox, QLineEdit, QDoubleSpinBox {
                background: white;
                border: 1px solid #d7deea;
                border-radius: 8px;
                padding: 4px;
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
            """
        )

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+O"), self, self.load_dataset_dialog)
        QShortcut(QKeySequence("Ctrl+S"), self, self.save_current_annotations)
        QShortcut(QKeySequence("Ctrl+Z"), self, self.canvas.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, self.canvas.redo)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, self.show_previous_image)
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, self.show_next_image)
        QShortcut(QKeySequence("A"), self, self.show_previous_image)
        QShortcut(QKeySequence("D"), self, self.show_next_image)
        QShortcut(QKeySequence("1"), self, lambda: self._set_tool_by_value("select"))
        QShortcut(QKeySequence("2"), self, lambda: self._set_tool_by_value("detect"))
        QShortcut(QKeySequence("3"), self, lambda: self._set_tool_by_value("segment"))
        QShortcut(QKeySequence("4"), self, lambda: self._set_tool_by_value("pose"))
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, self._delete_context)

    def _load_geometry(self) -> None:
        raw = self.config.get("window_geometry", "")
        if raw:
            self.restoreGeometry(bytes.fromhex(raw))

    def closeEvent(self, event) -> None:
        self.config.set("window_geometry", bytes(self.saveGeometry()).hex())
        super().closeEvent(event)

    def _refresh_class_views(self) -> None:
        self.class_table.setRowCount(0)
        self.class_combo.blockSignals(True)
        self.selected_ann_class_combo.blockSignals(True)
        self.class_combo.clear()
        self.selected_ann_class_combo.clear()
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
        self.class_combo.blockSignals(False)
        self.selected_ann_class_combo.blockSignals(False)
        if self.class_defs:
            self.class_combo.setCurrentIndex(0)
            self.canvas.set_current_class_id(self.class_defs[0].class_id)
            self.selected_ann_class_combo.setCurrentIndex(0)
        self._update_class_color_preview()

    def _show_status(self, message: str) -> None:
        self.statusBar().showMessage(message, 5000)
        self.log(message)

    def log(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_output.append(f"[{timestamp}] {message}")

    def browse_images_dir(self) -> None:
        start_dir = self.images_dir_edit.text().strip() or self.config.get("recent_images_dir", str(Path.cwd()))
        selected = QFileDialog.getExistingDirectory(self, "选择图片集目录", start_dir)
        if selected:
            self.images_dir_edit.setText(selected)

    def browse_labels_dir(self) -> None:
        start_dir = self.labels_dir_edit.text().strip() or self.config.get("recent_labels_dir", str(Path.cwd()))
        selected = QFileDialog.getExistingDirectory(self, "选择标签集目录", start_dir)
        if selected:
            self.labels_dir_edit.setText(selected)

    def _try_resolve_standard_dataset(self, images_dir: Path) -> tuple[Path, Path, Path, str] | None:
        try:
            return resolve_dataset_roots_from_image_set(images_dir)
        except (FileNotFoundError, ValueError):
            return None

    def _load_manual_dataset(self, images_dir: Path, labels_dir: Path) -> None:
        images_dir = images_dir.resolve()
        labels_dir = labels_dir.resolve()
        if not images_dir.exists() or not images_dir.is_dir():
            raise FileNotFoundError(f"\u56fe\u7247\u76ee\u5f55\u4e0d\u5b58\u5728\uff1a{images_dir}")
        if labels_dir.exists() and not labels_dir.is_dir():
            raise ValueError(f"\u6807\u7b7e\u8def\u5f84\u4e0d\u662f\u76ee\u5f55\uff1a{labels_dir}")

        set_name = images_dir.name or "\u5f53\u524d\u76ee\u5f55"
        self.manual_path_mode = True
        self.dataset_root = images_dir.parent
        self.images_root = images_dir.parent
        self.labels_root = labels_dir.parent
        self.image_sets = {set_name: (images_dir, labels_dir)}
        self._populate_image_set_list(set_name)
        self.load_image_set(set_name)

    def _require_standard_dataset_layout(self, action_text: str) -> bool:
        if not self.manual_path_mode:
            return True
        QMessageBox.information(
            self,
            "\u5f53\u524d\u4e3a\u624b\u52a8\u76ee\u5f55\u6a21\u5f0f",
            f"{action_text}\u4ecd\u4f9d\u8d56\u6807\u51c6 dataset/images/<split> \u4e0e dataset/labels/<split> \u7ed3\u6784\uff0c"
            "\u8bf7\u5148\u52a0\u8f7d\u6807\u51c6\u7ed3\u6784\u7684\u6570\u636e\u96c6\u3002",
        )
        return False

    def load_dataset_dialog(self) -> None:
        start_dir = self.config.get("recent_images_dir", str(Path.cwd()))
        selected = QFileDialog.getExistingDirectory(self, "选择图片集目录", start_dir)
        if not selected:
            return
        images_dir = Path(selected)
        resolved = self._try_resolve_standard_dataset(images_dir)
        if resolved is None:
            self.images_dir_edit.setText(str(images_dir.resolve()))
            self._show_status(
                "\u6240\u9009\u56fe\u7247\u76ee\u5f55\u4e0d\u7b26\u5408\u6807\u51c6 images/labels \u7ed3\u6784\uff0c"
                "\u8bf7\u518d\u624b\u52a8\u9009\u62e9\u6807\u7b7e\u76ee\u5f55\u540e\u70b9\u51fb\u201c\u5e94\u7528\u76ee\u5f55\u201d\u3002"
            )
            return
        _, _, _, split_name = resolved
        labels_dir = images_dir.parent.parent / "labels" / split_name
        self.images_dir_edit.setText(str(images_dir))
        self.labels_dir_edit.setText(str(labels_dir))
        self.apply_dataset_paths()
        return
        try:
            _, _, _, split_name = resolve_dataset_roots_from_image_set(images_dir)
            labels_dir = images_dir.parent.parent / "labels" / split_name
        except (FileNotFoundError, ValueError) as exc:
            QMessageBox.warning(self, "路径错误", str(exc))
            return
        self.images_dir_edit.setText(str(images_dir))
        self.labels_dir_edit.setText(str(labels_dir))
        self.apply_dataset_paths()

    def apply_dataset_paths(self) -> None:
        images_text = self.images_dir_edit.text().strip()
        if not images_text:
            QMessageBox.warning(self, "\u8def\u5f84\u9519\u8bef", "\u8bf7\u8f93\u5165\u56fe\u7247\u76ee\u5f55\u3002")
            return
        images_dir = Path(images_text).resolve()
        if not images_dir.exists() or not images_dir.is_dir():
            QMessageBox.warning(self, "\u8def\u5f84\u9519\u8bef", f"\u56fe\u7247\u76ee\u5f55\u4e0d\u5b58\u5728\uff1a{images_dir}")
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
            try:
                self.load_dataset(dataset_root, images_root, labels_root, split_name)
            except (FileNotFoundError, ValueError) as exc:
                QMessageBox.warning(self, "\u52a0\u8f7d\u5931\u8d25", str(exc))
            return

        labels_dir = Path(labels_text).resolve()
        if labels_dir.exists() and not labels_dir.is_dir():
            QMessageBox.warning(self, "\u8def\u5f84\u9519\u8bef", f"\u6807\u7b7e\u8def\u5f84\u4e0d\u662f\u76ee\u5f55\uff1a{labels_dir}")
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
                try:
                    self.load_dataset(dataset_root, images_root, labels_root, split_name)
                except (FileNotFoundError, ValueError) as exc:
                    QMessageBox.warning(self, "\u52a0\u8f7d\u5931\u8d25", str(exc))
                return

        self.images_dir_edit.setText(str(images_dir))
        self.labels_dir_edit.setText(str(labels_dir))
        self.config.set("recent_images_dir", str(images_dir))
        self.config.set("recent_labels_dir", str(labels_dir))
        try:
            self._load_manual_dataset(images_dir, labels_dir)
        except (FileNotFoundError, ValueError) as exc:
            QMessageBox.warning(self, "\u52a0\u8f7d\u5931\u8d25", str(exc))
        return
        if not images_text:
            QMessageBox.warning(self, "路径错误", "请输入图片集目录。")
            return
        try:
            dataset_root, images_root, labels_root, split_name = resolve_dataset_roots_from_image_set(Path(images_text))
        except (FileNotFoundError, ValueError) as exc:
            QMessageBox.warning(self, "路径错误", str(exc))
            return
        images_dir = images_root / split_name
        labels_dir = labels_root / split_name
        self.images_dir_edit.setText(str(images_dir))
        self.labels_dir_edit.setText(str(labels_dir))
        self.config.set("recent_images_dir", str(images_dir))
        self.config.set("recent_labels_dir", str(labels_dir))
        try:
            self.load_dataset(dataset_root, images_root, labels_root, split_name)
        except (FileNotFoundError, ValueError) as exc:
            QMessageBox.warning(self, "加载失败", str(exc))

    def load_dataset(self, dataset_root: Path, images_root: Path, labels_root: Path, active_set_name: str) -> None:
        self.manual_path_mode = False
        self.dataset_root = dataset_root
        self.images_root = images_root
        self.labels_root = labels_root
        self.image_sets = {name: (img_dir, lbl_dir) for name, img_dir, lbl_dir in discover_image_sets(images_root, labels_root)}
        if active_set_name not in self.image_sets:
            raise FileNotFoundError(f"未找到图片集：{active_set_name}")
        self._populate_image_set_list(active_set_name)
        self.load_image_set(active_set_name)

    def _populate_image_set_list(self, active_set_name: str) -> None:
        self.image_set_list.blockSignals(True)
        self.image_set_list.clear()
        for set_name in self.image_sets:
            item = QListWidgetItem(set_name)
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
        if set_name not in self.image_sets:
            QMessageBox.warning(self, "图片集错误", f"未找到图片集：{set_name}")
            return
        self.current_set_name = set_name
        images_dir, labels_dir = self.image_sets[set_name]
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.images_dir_edit.setText(str(images_dir))
        self.labels_dir_edit.setText(str(labels_dir))
        self.dataset_annotation_type = self._detect_dataset_annotation_type(labels_dir)
        self.records = load_dataset_records(images_dir, labels_dir)
        self.image_list.blockSignals(True)
        self.image_list.clear()
        for index, record in enumerate(self.records):
            item = QListWidgetItem(record.image_path.name)
            item.setData(Qt.ItemDataRole.UserRole, index)
            pixmap = QPixmap(str(record.image_path))
            if not pixmap.isNull():
                icon = pixmap.scaled(96, 96, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                item.setIcon(QIcon(icon))
            self.image_list.addItem(item)
        self.image_list.blockSignals(False)

        self.images_dir_label.setText(f"图片集目录：{images_dir}")
        self.labels_dir_label.setText(f"标签集目录：{labels_dir}")
        self.validation_issues = []
        self.issue_table.setRowCount(0)
        self.current_row = -1
        self._update_dataset_info()

        if self.records:
            self.image_list.setCurrentRow(0)
            self.open_image_at_row(0)
        else:
            self.canvas.clear_view()
            self.image_meta_label.setText("当前图片：未加载")
        self._sync_tool_with_dataset_type()
        self.log(f"已加载图片集 {set_name}，图片 {len(self.records)} 张。")

    def _update_dataset_info(self) -> None:
        selected_images = len(self.image_list.selectedItems())
        selected_sets = len(self._selected_image_set_names())
        mode_text = "\u624b\u52a8\u76ee\u5f55" if self.manual_path_mode else "\u5f53\u524d\u56fe\u7247\u96c6"
        current_name = self.current_set_name or "\u672a\u52a0\u8f7d"
        self.dataset_info_label.setText(
            f"{mode_text}\uff1a{current_name} | \u56fe\u7247 {len(self.records)} \u5f20 | \u5df2\u9009\u56fe\u7247\u96c6 {selected_sets} \u4e2a | \u5df2\u9009\u56fe\u7247 {selected_images} \u5f20"
        )
        return
        self.dataset_info_label.setText(
            f"当前图片集：{self.current_set_name or '未加载'} | 图片 {len(self.records)} 张 | 已选图片集 {selected_sets} 个 | 已选图片 {selected_images} 张"
        )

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

    def _reload_current_image_set(self) -> None:
        if not self.current_set_name:
            return
        if self.manual_path_mode:
            try:
                self._load_manual_dataset(self.images_dir, self.labels_dir)
            except (FileNotFoundError, ValueError) as exc:
                QMessageBox.warning(self, "\u52a0\u8f7d\u5931\u8d25", str(exc))
            return
        if not self.images_root.exists() or not self.labels_root.exists():
            return
        self.load_dataset(self.dataset_root, self.images_root, self.labels_root, self.current_set_name)

    def open_image_at_row(self, row: int) -> None:
        if row < 0 or row >= len(self.records):
            return
        record = self.records[row]
        raw = cv2.imread(str(record.image_path))
        if raw is None:
            QMessageBox.warning(self, "读取失败", f"无法读取图片：{record.image_path}")
            return
        image_size = (raw.shape[1], raw.shape[0])
        label_path = ensure_label_path(self.images_dir, self.labels_dir, record.image_path)
        ann_type, annotations, issues = parse_yolo_label_file(label_path, image_size, self.class_defs)
        record.label_path = label_path
        record.ann_type = ann_type
        record.annotations = annotations
        record.issues = issues
        self.current_row = row
        self._loading_image = True
        self.canvas.load_image(record.image_path, annotations)
        self.canvas.reset_zoom()
        self._loading_image = False
        ann_name = ann_type.value if ann_type else "未标注"
        self.image_meta_label.setText(
            f"当前图片：{record.image_path.name} | 尺寸：{image_size[0]}x{image_size[1]} | 标注数：{len(annotations)} | 类型：{ann_name}"
        )
        if issues:
            self.log(f"{record.image_path.name} 存在标签问题：{'；'.join(issues)}")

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
        self.log(f"已保存标签：{record.label_path.name}")
        self._update_current_meta()

    def _update_current_meta(self) -> None:
        if self.current_row < 0 or self.current_row >= len(self.records):
            return
        record = self.records[self.current_row]
        self.image_meta_label.setText(
            f"当前图片：{record.image_path.name} | 尺寸：{self.canvas.image_size[0]}x{self.canvas.image_size[1]} | 标注数：{len(record.annotations)}"
        )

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

    def _on_tool_changed(self) -> None:
        if self._updating_tool_combo:
            return
        tool = self.tool_combo.currentData()
        if tool == "select":
            self.canvas.set_tool(tool)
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
        self.config.set_pose_keypoints(value)
        self.canvas.set_pose_keypoint_count(value)
        self.log(f"姿态关键点数量已设置为 {value}")

    def run_validation(self) -> None:
        if not self.images_dir.exists():
            QMessageBox.information(self, "提示", "请先加载数据集。")
            return
        self.validation_issues = validate_dataset(
            self.images_dir,
            self.labels_dir,
            self.class_defs,
            self.config.get_pose_keypoints(),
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

    def locate_issue_row(self, row: int, _column: int) -> None:
        if row < 0 or row >= len(self.validation_issues):
            return
        issue = self.validation_issues[row]
        target = issue.pair_path if issue.pair_path and issue.pair_path.exists() else issue.file_path
        if target.suffix.lower() == ".txt":
            QMessageBox.information(self, "定位结果", f"异常文件：{target}")
            return
        for index, record in enumerate(self.records):
            if record.image_path == target:
                self.image_list.setCurrentRow(index)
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

    def _selected_image_paths(self) -> list[Path]:
        indices = sorted({item.data(Qt.ItemDataRole.UserRole) for item in self.image_list.selectedItems()})
        return [self.records[index].image_path for index in indices if 0 <= index < len(self.records)]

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
            "数据工具页所有操作默认都基于左侧“图片集”列表中选中的图片集进行，标签集会按同名目录自动同步处理。\n\n"
            "1. 一键校验\n"
            "先加载一个符合 dataset/images/<图片集> 与 dataset/labels/<图片集> 结构的数据集。\n"
            "点击“一键校验”后，程序会检查当前图片集中图片与标签是否一一对应，以及标签格式是否合法。\n"
            "结果会显示在下方问题表格中，双击问题项可定位。\n\n"
            "2. 删除异常文件\n"
            "先执行“一键校验”，在问题表格中选中异常项。\n"
            "点击“删除异常文件”后，会同时删除异常文件及其绑定文件，例如删图片时同步删标签，删标签时同步删图片。\n\n"
            "3. 删除所选图片\n"
            "该功能按当前图片列表中的选中图片执行，不按图片集执行。\n"
            "在左下方图片列表中选中若干图片后点击此按钮，会同步删除对应标签文件。\n\n"
            "4. 批量复制\n"
            "先在左侧“图片集”列表中多选要复制的图片集，例如 train、val。\n"
            "点击“批量复制”，再选择目标数据集根目录。\n"
            "程序会把 source/images/<图片集> 复制到 target/images/<图片集>，同时把对应标签集复制到 target/labels/<图片集>。\n"
            "如果目标中已存在同名图片集或标签集，会直接报错。\n\n"
            "5. 批量移动\n"
            "操作流程与批量复制相同，但源数据集中的图片集和标签集会被一起移走。\n"
            "建议移动前先确认目标目录结构正确，并检查是否存在同名图片集。\n\n"
            "6. 批量重命名\n"
            "先在左侧“图片集”列表中多选要重命名的图片集。\n"
            "点击“批量重命名”，输入前缀和起始编号后，程序会把 images/<旧名> 与 labels/<旧名> 同步改名为新的图片集名称。\n"
            "例如前缀为 sample，起始编号为 1，则会变成 sample_0001、sample_0002。\n\n"
            "7. 数据集拆分\n"
            "先在左侧选择一个或多个图片集，点击“数据集拆分”。\n"
            "输入 train/val 比例并选择输出目录后，程序会把选中图片集中的全部图片汇总，再按比例拆分到输出目录的 images/train、images/val、images/test 与对应 labels 子目录中。\n\n"
            "8. 数据集合并\n"
            "先在左侧选择要参与合并的图片集名称，例如 train、val。\n"
            "点击“数据集合并”后，依次选择待合并的数据集根目录，再选择输出目录。\n"
            "程序会从每个源数据集中读取同名图片集，并合并到目标目录的 images/<图片集> 与 labels/<图片集> 中。\n"
            "如果某个源数据集缺少对应图片集或标签集，会直接报错。\n\n"
            "9. 导出当前数据集\n"
            "先在左侧选择一个或多个图片集，点击“导出当前数据集”。\n"
            "程序会把这些图片集及其同名标签集复制到你选择的目标数据集根目录中，不会修改源数据。\n\n"
            "注意事项\n"
            "- 目录结构固定为 dataset/images/<图片集> 与 dataset/labels/<图片集>。\n"
            "- 批量复制、移动、重命名、拆分、合并、导出都以左侧“图片集”选中项为准。\n"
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
