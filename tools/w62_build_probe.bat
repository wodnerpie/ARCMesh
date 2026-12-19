@echo off
setlocal
rem W62 probe: tools\w62_probe.cpp + W61 low-memory overlay extractor TU
rem (own TU first). One binary; field --load buffered|stream selects the
rem load path over the identical extractor.
if "%W62_PROBE_BUILD%"=="" set "W62_PROBE_BUILD=D:\ARCMesh\W62-diag-20261212\build-probe"
if not exist "%W62_PROBE_BUILD%\obj" mkdir "%W62_PROBE_BUILD%\obj"
if not exist "%W62_PROBE_BUILD%\tmp" mkdir "%W62_PROBE_BUILD%\tmp"
set "TEMP=%W62_PROBE_BUILD%\tmp"
set "TMP=%W62_PROBE_BUILD%\tmp"
set "TOOLS=E:\AI\ARCMesh\tools"
set "W61_OVL=E:\AI\ARCMesh\tools\w61_lowmem\overlay"
echo W62_PROBE overlay=%W61_OVL%\geometry\marching_cubes.cpp probe=%TOOLS%\w62_probe.cpp
cd /d "%W62_PROBE_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /c /I %W61_OVL% /I E:\AI\ARCMesh\src %W61_OVL%\geometry\marching_cubes.cpp /Fo"%W62_PROBE_BUILD%\obj\w61_marching_cubes.obj"
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W61_OVL% /I %TOOLS% /I E:\AI\ARCMesh\src %TOOLS%\w62_probe.cpp "%W62_PROBE_BUILD%\obj\w61_marching_cubes.obj" E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W62_PROBE_BUILD%\obj\\" /Fe"%W62_PROBE_BUILD%\w62_probe.exe"
endlocal
