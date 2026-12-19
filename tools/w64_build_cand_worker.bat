@echo off
setlocal
rem W64 candidate worker: tools\w63_runner.cpp (unchanged W63
rem candidate runner; NOT copied) linked with the compact audit TU
rem tools\w64_mesh_audit.cpp in place of the baseline audit TU.
rem Only the audit translation unit differs from the W64 baseline
rem worker. Driven only in "worker" mode by the unchanged W60 launcher.
if "%W64_CAND_BUILD%"=="" set "W64_CAND_BUILD=D:\ARCMesh\W64-diag-20261212\build-candworker"
if not exist "%W64_CAND_BUILD%\obj" mkdir "%W64_CAND_BUILD%\obj"
if not exist "%W64_CAND_BUILD%\tmp" mkdir "%W64_CAND_BUILD%\tmp"
set "TEMP=%W64_CAND_BUILD%\tmp"
set "TMP=%W64_CAND_BUILD%\tmp"
set "TOOLS=E:\AI\ARCMesh\tools"
set "W56_SRC=E:\AI\ARCMesh\tools\w56_hardening"
set "W61_OVL=E:\AI\ARCMesh\tools\w61_lowmem\overlay"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
echo W64_CAND_WORKER overlay=%W61_OVL%\geometry\marching_cubes.cpp runner=%TOOLS%\w63_runner.cpp audit=%TOOLS%\w64_mesh_audit.cpp
cd /d "%W64_CAND_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /c /I %W61_OVL% /I E:\AI\ARCMesh\src %W61_OVL%\geometry\marching_cubes.cpp /Fo"%W64_CAND_BUILD%\obj\w61_marching_cubes.obj"
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W61_OVL% /I %TOOLS% /I %W56_SRC% /I %W54_SRC% /I E:\AI\ARCMesh\src %TOOLS%\w63_runner.cpp "%W64_CAND_BUILD%\obj\w61_marching_cubes.obj" %TOOLS%\w64_mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W64_CAND_BUILD%\obj\\" /Fe"%W64_CAND_BUILD%\w64_worker_cand.exe" /link /STACK:4194304
if errorlevel 1 exit /b %errorlevel%
endlocal
