@echo off
setlocal
python -m pip install pyinstaller
pyinstaller --noconfirm --clean --windowed --name yolo_annotation_tool --collect-all PyQt6 --hidden-import=cv2 main.py
endlocal
