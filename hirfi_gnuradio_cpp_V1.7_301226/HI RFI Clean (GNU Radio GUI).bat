@echo off
rem HI RFI Clean - GNU Radio edition V1.7_301226: start the file-processing GUI with GNU Radio's Python
set "GRPY="
if exist "%ProgramData%\radioconda\python.exe" set "GRPY=%ProgramData%\radioconda\python.exe"
if not defined GRPY if exist "%USERPROFILE%\radioconda\python.exe" set "GRPY=%USERPROFILE%\radioconda\python.exe"
if not defined GRPY set "GRPY=python"
set "GR_PREFIX="
set "PYTHONPATH=%~dp0native\Lib\site-packages;%PYTHONPATH%"
"%GRPY%" "%~dp0hirfi_gr_gui.py" %*
if errorlevel 1 pause
