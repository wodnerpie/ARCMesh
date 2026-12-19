@echo off
setlocal
if "%W60_BUILD%"=="" set "W60_BUILD=D:\ARCMesh\W60-diag-20261212\build-runner"
if not exist "%W60_BUILD%\obj" mkdir "%W60_BUILD%\obj"
if not exist "%W60_BUILD%\tmp" mkdir "%W60_BUILD%\tmp"
set "TEMP=%W60_BUILD%\tmp"
set "TMP=%W60_BUILD%\tmp"
set "W60_SRC=E:\AI\ARCMesh\tools"
set "W56_SRC=E:\AI\ARCMesh\tools\w56_hardening"
set "W53_OVL=E:\AI\ARCMesh\tools\w53_conflict_local\overlay"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
cd /d "%W60_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W60_SRC% /I %W56_SRC% /I %W53_OVL% /I %W54_SRC% /I E:\AI\ARCMesh\src %W60_SRC%\w60_runner.cpp %W53_OVL%\geometry\marching_cubes.cpp E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W60_BUILD%\obj\\" /Fe"%W60_BUILD%\w60_runner.exe" /link /STACK:4194304
endlocal
