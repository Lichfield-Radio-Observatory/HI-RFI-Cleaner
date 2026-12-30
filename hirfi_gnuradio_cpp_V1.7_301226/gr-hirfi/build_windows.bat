@echo off
rem build_windows.bat V1.2_121226 - build the native gr-hirfi block (MSVC 2022) against radioconda's GNU Radio 3.10.
rem Nothing is installed into radioconda: the result goes to ..\native (inside this package).
rem Needs: Visual Studio 2022 (Build Tools are enough, "Desktop development with C++"), CMake 3.16+, radioconda,
rem and the header files from get_build_deps.py (run automatically if deps\ is missing).
setlocal
set "HERE=%~dp0"
set "GRDIR="
if exist "%ProgramData%\radioconda\python.exe" set "GRDIR=%ProgramData%\radioconda"
if not defined GRDIR if exist "%USERPROFILE%\radioconda\python.exe" set "GRDIR=%USERPROFILE%\radioconda"
if not defined GRDIR (echo radioconda not found & exit /b 1)
set "GR_PREFIX="
set "GRC_BLOCKS_PATH="
if not exist "%HERE%deps\boost\Library\include\boost\any.hpp" "%GRDIR%\python.exe" "%HERE%get_build_deps.py" || exit /b 1

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -version [17.0^,18.0^) -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (echo Visual Studio 2022 with C++ tools not found & exit /b 1)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

set "PATH=%GRDIR%;%GRDIR%\Library\bin;%GRDIR%\Scripts;%PATH%"
set "PREFIX=%HERE%..\native"
set "BUILD=%HERE%build"
cmake -S "%HERE%." -B "%BUILD%" -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_PREFIX_PATH="%GRDIR%\Library" ^
  -DCMAKE_INSTALL_PREFIX="%PREFIX%" ^
  -DBoost_DIR="%HERE%deps\boost\Library\lib\cmake\Boost-1.86.0" ^
  -Dpybind11_DIR="%HERE%deps\pybind11\pybind11\share\cmake\pybind11" ^
  -DPYTHON_EXECUTABLE="%GRDIR%\python.exe" -DPython_EXECUTABLE="%GRDIR%\python.exe" ^
  -DENABLE_DOXYGEN=OFF -DENABLE_TESTING=OFF || exit /b 1
cmake --build "%BUILD%" --config Release --parallel -- /nodeReuse:false || exit /b 1
cmake --install "%BUILD%" --config Release || exit /b 1
"%GRDIR%\python.exe" "%HERE%finish_install.py" "%PREFIX%" || exit /b 1
echo.
echo Built: %PREFIX%
endlocal
