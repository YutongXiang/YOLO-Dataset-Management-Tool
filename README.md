# YOLO 数据集管理与标注工具

纯本地离线运行的 PyQt6 桌面工具，支持 YOLOv8 `detect / segment / pose` 三类数据标注、数据集浏览、合法性校验、批量文件管理与导出。

## 安装

```bash
python -m pip install -r requirements.txt
```

## 运行

```bash
python main.py
```

## 打包 EXE

```bash
python -m pip install pyinstaller
pyinstaller --noconfirm --clean --windowed --name yolo_annotation_tool --collect-all PyQt6 --hidden-import=cv2 main.py
```

打包完成后可执行文件位于 `dist/yolo_annotation_tool/`。

## 常用快捷键

- `Ctrl+O`：加载数据集
- `Ctrl+S`：保存当前标注
- `Ctrl+Z`：撤销
- `Ctrl+Y`：重做
- `Left / Right`：上一张 / 下一张
- `1 / 2 / 3 / 4`：选择 / 检测 / 分割 / 姿态
- `Delete`：删除选中标注或删除左侧选中图片

## 数据集约定

- 图片目录建议使用 `images`
- 标签目录建议使用同级 `labels`
- 标签保存格式为标准 YOLOv8 `.txt`
- 支持图片格式：`jpg / jpeg / png / bmp`
