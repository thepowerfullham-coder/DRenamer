@echo off
setlocal
if not exist "%~dp0DrawingRenamer.exe" (
  echo Extract the full preview archive, then put this launcher beside DrawingRenamer.exe.
  exit /b 2
)
if not exist "%~dp0ppocr-official\eslav_PP-OCRv5_rec_mobile.onnx" (
  echo The verified preview models are missing. Extract the full preview archive.
  exit /b 3
)
if not exist "%~dp0ppocr-official\en_PP-OCRv5_rec_mobile.onnx" (
  echo The verified preview models are missing. Extract the full preview archive.
  exit /b 3
)
set "DRENAMER_ADAPTIVE_LEAN_OCR=1"
start "" /D "%~dp0" "%~dp0DrawingRenamer.exe"
