@echo off
setlocal
rem W61 baseline probe: links the PRISTINE W53 overlay extractor
rem (read-only source) with the W61 probe. Build dir via %W61_BUILD%.
if "%W61_BUILD%"=="" set "W61_BUILD=D:\ARCMesh\W61-diag-20261212\build-probe-base"
if not exist "%W61_BUILD%\obj" mkdir "%W61_BUILD%\obj"
if not exist "%W61_BUILD%\tmp" mkdir "%W61_BUILD%\tmp"
set "TEMP=%W61_BUILD%\tmp"
set "TMP=%W61_BUILD%\tmp"
set "W61_SRC=E:\AI\ARCMesh\tools"
set "W53_OVL=E:\AI\ARCMesh\tools\w53_conflict_local\overlay"
echo W61_BASE_PROBE overlay=%W53_OVL%\geometry\marching_cubes.cpp
cd /d "%W61_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W53_OVL% /I E:\AI\ARCMesh\src %W61_SRC%\w61_probe.cpp %W53_OVL%\geometry\marching_cubes.cpp E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W61_BUILD%\obj\\" /Fe"%W61_BUILD%\w61_probe_base.exe"
endlocal
