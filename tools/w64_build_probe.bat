@echo off
setlocal
rem W64 probe: tools\w64_probe.cpp + audit TU selected by W64_AUDIT_TU
rem (default baseline src\geometry\mesh_audit.cpp for stage-1 dev;
rem set to tools\w64_mesh_audit.cpp for the prospective build).
if "%W64_PROBE_BUILD%"=="" set "W64_PROBE_BUILD=D:\ARCMesh\W64-diag-20261212\build-probe"
if "%W64_AUDIT_TU%"=="" set "W64_AUDIT_TU=E:\AI\ARCMesh\src\geometry\mesh_audit.cpp"
if not exist "%W64_PROBE_BUILD%\obj" mkdir "%W64_PROBE_BUILD%\obj"
if not exist "%W64_PROBE_BUILD%\tmp" mkdir "%W64_PROBE_BUILD%\tmp"
set "TEMP=%W64_PROBE_BUILD%\tmp"
set "TMP=%W64_PROBE_BUILD%\tmp"
cd /d "%W64_PROBE_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I E:\AI\ARCMesh\src E:\AI\ARCMesh\tools\w64_probe.cpp "%W64_AUDIT_TU%" E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W64_PROBE_BUILD%\obj\\" /Fe"%W64_PROBE_BUILD%\w64_probe.exe"
if errorlevel 1 exit /b %errorlevel%
endlocal
