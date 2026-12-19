@echo off
setlocal
rem W61 candidate probe: links the W61 low-memory overlay extractor
rem (tools\w61_lowmem\overlay) INSTEAD of the W53 overlay. The W61
rem marching_cubes.cpp is compiled as its own translation unit first
rem (obj\w61_marching_cubes.obj) so the build log proves the alternative
rem extractor is what gets linked. Build dir via %W61_BUILD%.
if "%W61_BUILD%"=="" set "W61_BUILD=D:\ARCMesh\W61-diag-20261212\build-probe-cand"
if not exist "%W61_BUILD%\obj" mkdir "%W61_BUILD%\obj"
if not exist "%W61_BUILD%\tmp" mkdir "%W61_BUILD%\tmp"
set "TEMP=%W61_BUILD%\tmp"
set "TMP=%W61_BUILD%\tmp"
set "W61_SRC=E:\AI\ARCMesh\tools"
set "W61_OVL=E:\AI\ARCMesh\tools\w61_lowmem\overlay"
echo W61_CAND_PROBE overlay=%W61_OVL%\geometry\marching_cubes.cpp
cd /d "%W61_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /c /I %W61_OVL% /I E:\AI\ARCMesh\src %W61_OVL%\geometry\marching_cubes.cpp /Fo"%W61_BUILD%\obj\w61_marching_cubes.obj"
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W61_OVL% /I E:\AI\ARCMesh\src %W61_SRC%\w61_probe.cpp "%W61_BUILD%\obj\w61_marching_cubes.obj" E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W61_BUILD%\obj\\" /Fe"%W61_BUILD%\w61_probe_cand.exe"
endlocal
