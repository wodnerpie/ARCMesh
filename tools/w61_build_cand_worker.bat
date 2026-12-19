@echo off
setlocal
rem W61 candidate worker: the PRISTINE W59 runner source (worker mode
rem only; never the W59 launcher) compiled with the W61 low-memory
rem overlay FIRST on the include path and the W61 marching_cubes.cpp
rem as its own TU, instead of the W53 overlay. Sources w59_runner.cpp,
rem w59_bounded.hpp, w56_adapter.hpp and w54_orient.hpp are read-only
rem includes; the only TU that differs from the baseline W59 worker
rem build (tools\w60_build_w59worker.bat) is geometry\marching_cubes.cpp.
rem Invoked under the unchanged W60 launcher (worker mode only).
if "%W61_BUILD%"=="" set "W61_BUILD=D:\ARCMesh\W61-diag-20261212\build-candworker"
if not exist "%W61_BUILD%\obj" mkdir "%W61_BUILD%\obj"
if not exist "%W61_BUILD%\tmp" mkdir "%W61_BUILD%\tmp"
set "TEMP=%W61_BUILD%\tmp"
set "TMP=%W61_BUILD%\tmp"
set "W59_SRC=E:\AI\ARCMesh\tools"
set "W56_SRC=E:\AI\ARCMesh\tools\w56_hardening"
set "W61_OVL=E:\AI\ARCMesh\tools\w61_lowmem\overlay"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
echo W61_CAND_WORKER overlay=%W61_OVL%\geometry\marching_cubes.cpp runner=%W59_SRC%\w59_runner.cpp
cd /d "%W61_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /c /I %W61_OVL% /I E:\AI\ARCMesh\src %W61_OVL%\geometry\marching_cubes.cpp /Fo"%W61_BUILD%\obj\w61_marching_cubes.obj"
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W61_OVL% /I %W59_SRC% /I %W56_SRC% /I %W54_SRC% /I E:\AI\ARCMesh\src %W59_SRC%\w59_runner.cpp "%W61_BUILD%\obj\w61_marching_cubes.obj" E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W61_BUILD%\obj\\" /Fe"%W61_BUILD%\w61_worker_cand.exe" /link /STACK:4194304
endlocal
