@echo off
setlocal
set "result=1"
pushd "%~dp0" || exit /b 1

set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%vswhere%" goto missing_tools
for /f "usebackq delims=" %%I in (`"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vs_path=%%I"
if not defined vs_path goto missing_tools
call "%vs_path%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
if errorlevel 1 goto failed
where cmake.exe >nul 2>nul || goto missing_tools
where ninja.exe >nul 2>nul || goto missing_tools

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
if errorlevel 1 goto failed
cmake --build build --target NoiseLab
if errorlevel 1 goto failed
if not exist "build\NoiseLab4.exe" goto failed

echo.
echo Built: "%CD%\build\NoiseLab4.exe"
set "result=0"
goto finish

:missing_tools
echo Install Visual Studio with Desktop development with C++ and C++ CMake tools.
goto finish

:failed
echo Build failed. See the messages above.

:finish
popd
if /i not "%~1"=="--no-pause" pause
exit /b %result%
