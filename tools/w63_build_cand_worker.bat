@echo off
setlocal
rem W63 candidate worker: tools\w63_runner.cpp (W62 streaming-load worker
rem with only the orient stage replaced by w63 compact solver via
rem w63_bounded.hpp) + W61 low-memory overlay marching_cubes.cpp TU.
rem Driven only in "worker" mode by the unchanged W60 launcher.
if "%W63_CAND_BUILD%"=="" set "W63_CAND_BUILD=D:\ARCMesh\W63-diag-20261212\build-candworker"
if not exist "%W63_CAND_BUILD%\obj" mkdir "%W63_CAND_BUILD%\obj"
if not exist "%W63_CAND_BUILD%\tmp" mkdir "%W63_CAND_BUILD%\tmp"
set "TEMP=%W63_CAND_BUILD%\tmp"
set "TMP=%W63_CAND_BUILD%\tmp"
set "TOOLS=E:\AI\ARCMesh\tools"
set "W56_SRC=E:\AI\ARCMesh\tools\w56_hardening"
set "W61_OVL=E:\AI\ARCMesh\tools\w61_lowmem\overlay"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
echo W63_CAND_WORKER overlay=%W61_OVL%\geometry\marching_cubes.cpp runner=%TOOLS%\w63_runner.cpp
cd /d "%W63_CAND_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /c /I %W61_OVL% /I E:\AI\ARCMesh\src %W61_OVL%\geometry\marching_cubes.cpp /Fo"%W63_CAND_BUILD%\obj\w61_marching_cubes.obj"
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W61_OVL% /I %TOOLS% /I %W56_SRC% /I %W54_SRC% /I E:\AI\ARCMesh\src %TOOLS%\w63_runner.cpp "%W63_CAND_BUILD%\obj\w61_marching_cubes.obj" E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W63_CAND_BUILD%\obj\\" /Fe"%W63_CAND_BUILD%\w63_worker_cand.exe" /link /STACK:4194304
if errorlevel 1 exit /b %errorlevel%
endlocal
