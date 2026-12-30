@echo off
rem Installs the Python libraries HI RFI Cleaner needs. Run once.
echo Installing numpy, scipy and matplotlib (needed for cleaning and reviewing) ...
python -m pip install --user numpy scipy matplotlib
echo.
set /p T=Also install PyTorch, needed only for training (about 200 MB)? [y/N] 
if /i "%T%"=="y" python -m pip install --user torch
echo.
echo Done. Start the program with "HI RFI Cleaner.bat".
pause
