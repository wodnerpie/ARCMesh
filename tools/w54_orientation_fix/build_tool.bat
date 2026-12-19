@echo off
setlocal
if "%W54_BUILD%"=="" set "W54_BUILD=D:\ARCMesh\W54-orientation-20261212\build"
if not exist "%W54_BUILD%\obj" mkdir "%W54_BUILD%\obj"
if not exist "%W54_BUILD%\tmp" mkdir "%W54_BUILD%\tmp"
set "TEMP=%W54_BUILD%\tmp"
set "TMP=%W54_BUILD%\tmp"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
cd /d "%W54_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W54_SRC% %W54_SRC%\w54_tool.cpp psapi.lib /Fo"%W54_BUILD%\obj\\" /Fe"%W54_BUILD%\w54_tool.exe"
endlocal
