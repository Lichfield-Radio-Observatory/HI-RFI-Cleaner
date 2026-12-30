@echo off
rem HI RFI Clean V1.7_301226: choose the cleaning engine (C++ / Python / native C++ block), then start radioconda's
rem GNU Radio Companion with the example flowgraphs for that engine. With file names given, opens those files directly.
rem GR_PREFIX / GRC_BLOCKS_PATH are changed for this window only (your Windows settings are not touched).
set "GRDIR="
if exist "%ProgramData%\radioconda\Scripts\gnuradio-companion.exe" set "GRDIR=%ProgramData%\radioconda"
if not defined GRDIR if exist "%USERPROFILE%\radioconda\Scripts\gnuradio-companion.exe" set "GRDIR=%USERPROFILE%\radioconda"
if not defined GRDIR (echo radioconda GNU Radio not found & pause & exit /b 1)
set "GR_PREFIX="
set "PATH=%GRDIR%;%GRDIR%\Library\bin;%GRDIR%\Scripts;%PATH%"
if not "%~1"=="" goto files
rem No files: the chooser (flowgraph_chooser.py) asks for the engine and opens GRC with the matching flowgraphs.
rem The native block is only given to GRC if it is chosen there.
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
start "" "%GRDIR%\pythonw.exe" "%~dp0flowgraph_chooser.py"
exit /b 0
:files
set "GRC_BLOCKS_PATH=%~dp0grc;%~dp0native\share\gnuradio\grc\blocks"
set "PYTHONPATH=%~dp0;%~dp0native\Lib\site-packages;%PYTHONPATH%"
start "" "%GRDIR%\Scripts\gnuradio-companion.exe" %*
