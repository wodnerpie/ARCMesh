@echo off
setlocal
set "W58_BUILD=D:\ARCMesh\W58-diag-20261212\build-jobprobe"
if not exist "%W58_BUILD%\obj" mkdir "%W58_BUILD%\obj"
if not exist "%W58_BUILD%\tmp" mkdir "%W58_BUILD%\tmp"
set "TEMP=%W58_BUILD%\tmp"
set "TMP=%W58_BUILD%\tmp"
cd /d "%W58_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /EHsc /O2 E:\AI\ARCMesh\tools\w58_diag\w58_jobprobe.cpp /Fo"%W58_BUILD%\obj\\" /Fe"%W58_BUILD%\w58_jobprobe.exe"
cl /nologo /EHsc /O2 E:\AI\ARCMesh\tools\w58_diag\w58_sleeper.cpp /Fo"%W58_BUILD%\obj\\" /Fe"%W58_BUILD%\w58_sleeper.exe"
endlocal
