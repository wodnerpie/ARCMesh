@echo off
setlocal
rem W63 probe: tools\w63_probe.cpp + W61 low-memory overlay extractor TU
rem (own TU first). Field load buffered|stream (W62) over the identical
rem extractor; orient mode runs baseline (w56/W54) or compact (w63)
rem orientation on the same extracted mesh.
if "%W63_PROBE_BUILD%"=="" set "W63_PROBE_BUILD=D:\ARCMesh\W63-diag-20261212\build-probe"
if not exist "%W63_PROBE_BUILD%\obj" mkdir "%W63_PROBE_BUILD%\obj"
if not exist "%W63_PROBE_BUILD%\tmp" mkdir "%W63_PROBE_BUILD%\tmp"
set "TEMP=%W63_PROBE_BUILD%\tmp"
set "TMP=%W63_PROBE_BUILD%\tmp"
set "TOOLS=E:\AI\ARCMesh\tools"
set "W56_SRC=E:\AI\ARCMesh\tools\w56_hardening"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
set "W61_OVL=E:\AI\ARCMesh\tools\w61_lowmem\overlay"
echo W63_PROBE overlay=%W61_OVL%\geometry\marching_cubes.cpp probe=%TOOLS%\w63_probe.cpp
cd /d "%W63_PROBE_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /c /I %W61_OVL% /I E:\AI\ARCMesh\src %W61_OVL%\geometry\marching_cubes.cpp /Fo"%W63_PROBE_BUILD%\obj\w61_marching_cubes.obj"
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W61_OVL% /I %TOOLS% /I %W56_SRC% /I %W54_SRC% /I E:\AI\ARCMesh\src %TOOLS%\w63_probe.cpp "%W63_PROBE_BUILD%\obj\w61_marching_cubes.obj" E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W63_PROBE_BUILD%\obj\\" /Fe"%W63_PROBE_BUILD%\w63_probe.exe"
if errorlevel 1 exit /b %errorlevel%
endlocal
