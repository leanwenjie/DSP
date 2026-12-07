@echo off
setlocal
cd /d "%~dp0"
if exist "DSP-app\scripts\app_inference.py" (
  if not exist "DSP-app\reports\backbone_evaluation\frozen_manifest.json" (
    if not exist "DSP-app\reports\backbone_evaluation" mkdir "DSP-app\reports\backbone_evaluation"
    copy /y "reports\backbone_evaluation\frozen_manifest.json" "DSP-app\reports\backbone_evaluation\frozen_manifest.json" >nul
  )
  if not exist "DSP-app\reports\backbone_comparison\ViT-L-14\metrics.json" (
    if not exist "DSP-app\reports\backbone_comparison\ViT-L-14" mkdir "DSP-app\reports\backbone_comparison\ViT-L-14"
    copy /y "reports\backbone_comparison\ViT-L-14\metrics.json" "DSP-app\reports\backbone_comparison\ViT-L-14\metrics.json" >nul
  )
)
if exist "DSP-app\.venv\Scripts\python.exe" (
  set "DSP_PYTHON=DSP-app\.venv\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
  set "DSP_PYTHON=.venv\Scripts\python.exe"
) else (
  echo No project Python environment found. Set up the DSP app package first.
  pause
  exit /b 1
)
echo Keep this window open while using the browser extension. Press Ctrl+C to stop.
%DSP_PYTHON% scripts\extension_api.py
if errorlevel 1 pause

