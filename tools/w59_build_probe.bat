@echo off
setlocal
if "%W59_BUILD%"=="" set "W59_BUILD=D:\ARCMesh\W59-diag-20261212\build-probe"
if not exist "%W59_BUILD%\obj" mkdir "%W59_BUILD%\obj"
if not exist "%W59_BUILD%\tmp" mkdir "%W59_BUILD%\tmp"
set "TEMP=%W59_BUILD%\tmp"
set "TMP=%W59_BUILD%\tmp"
set "W59_SRC=E:\AI\ARCMesh\tools"
cd /d "%W59_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD %W59_SRC%\w59_probe.cpp /Fo"%W59_BUILD%\obj\\" /Fe"%W59_BUILD%\w59_probe.exe"
endlocal
