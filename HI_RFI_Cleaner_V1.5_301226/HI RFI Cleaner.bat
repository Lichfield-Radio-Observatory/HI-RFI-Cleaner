@echo off
rem Starts the HI RFI Cleaner program (no console window).
cd /d "%~dp0"
where pythonw >nul 2>nul
if %errorlevel%==0 (
  start "" pythonw "%~dp0hi_rfi_gui.py"
) else (
  python "%~dp0hi_rfi_gui.py"
  if errorlevel 1 pause
)
