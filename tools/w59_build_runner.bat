@echo off
setlocal
if "%W59_BUILD%"=="" set "W59_BUILD=D:\ARCMesh\W59-diag-20261212\build-runner"
if not exist "%W59_BUILD%\obj" mkdir "%W59_BUILD%\obj"
if not exist "%W59_BUILD%\tmp" mkdir "%W59_BUILD%\tmp"
set "TEMP=%W59_BUILD%\tmp"
set "TMP=%W59_BUILD%\tmp"
set "W59_SRC=E:\AI\ARCMesh\tools"
set "W56_SRC=E:\AI\ARCMesh\tools\w56_hardening"
set "W53_OVL=E:\AI\ARCMesh\tools\w53_conflict_local\overlay"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
cd /d "%W59_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W59_SRC% /I %W56_SRC% /I %W53_OVL% /I %W54_SRC% /I E:\AI\ARCMesh\src %W59_SRC%\w59_runner.cpp %W53_OVL%\geometry\marching_cubes.cpp E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W59_BUILD%\obj\\" /Fe"%W59_BUILD%\w59_runner.exe" /link /STACK:4194304
endlocal
