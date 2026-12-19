@echo off
setlocal
rem W62 launcher: UNCHANGED tools\w60_runner.cpp built exactly as
rem tools\w60_build_runner.bat does (W53 overlay TU linked; the launcher
rem itself never extracts). Its field/PLY hashing streams in fixed
rem 64 KiB buffers (w60_bounded.hpp hashHandle) -- verified in-source,
rem measured separately by the evaluator.
if "%W62_LAUNCH_BUILD%"=="" set "W62_LAUNCH_BUILD=D:\ARCMesh\W62-diag-20261212\build-launcher"
if not exist "%W62_LAUNCH_BUILD%\obj" mkdir "%W62_LAUNCH_BUILD%\obj"
if not exist "%W62_LAUNCH_BUILD%\tmp" mkdir "%W62_LAUNCH_BUILD%\tmp"
set "TEMP=%W62_LAUNCH_BUILD%\tmp"
set "TMP=%W62_LAUNCH_BUILD%\tmp"
set "TOOLS=E:\AI\ARCMesh\tools"
set "W56_SRC=E:\AI\ARCMesh\tools\w56_hardening"
set "W53_OVL=E:\AI\ARCMesh\tools\w53_conflict_local\overlay"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
cd /d "%W62_LAUNCH_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %TOOLS% /I %W56_SRC% /I %W53_OVL% /I %W54_SRC% /I E:\AI\ARCMesh\src %TOOLS%\w60_runner.cpp %W53_OVL%\geometry\marching_cubes.cpp E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W62_LAUNCH_BUILD%\obj\\" /Fe"%W62_LAUNCH_BUILD%\w60_runner.exe" /link /STACK:4194304
endlocal
