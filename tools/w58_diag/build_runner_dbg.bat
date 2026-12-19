@echo off
setlocal
if "%W58_BUILD%"=="" set "W58_BUILD=D:\ARCMesh\W58-diag-20261212\build-runnerdbg"
if not exist "%W58_BUILD%\obj" mkdir "%W58_BUILD%\obj"
if not exist "%W58_BUILD%\tmp" mkdir "%W58_BUILD%\tmp"
set "TEMP=%W58_BUILD%\tmp"
set "TMP=%W58_BUILD%\tmp"
set "W58_SRC=E:\AI\ARCMesh\tools\w58_diag"
set "W57_SRC=E:\AI\ARCMesh\tools\w57_bounded"
set "W56_SRC=E:\AI\ARCMesh\tools\w56_hardening"
set "W53_OVL=E:\AI\ARCMesh\tools\w53_conflict_local\overlay"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
cd /d "%W58_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W58_SRC% /I %W57_SRC% /I %W56_SRC% /I %W53_OVL% /I %W54_SRC% /I E:\AI\ARCMesh\src %W58_SRC%\w58_runner_dbg.cpp %W53_OVL%\geometry\marching_cubes.cpp E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W58_BUILD%\obj\\" /Fe"%W58_BUILD%\w58_runner_dbg.exe" %W58_STACKLINK%
endlocal
