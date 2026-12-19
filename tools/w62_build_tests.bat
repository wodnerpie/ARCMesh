@echo off
setlocal
rem W62 native tests: tools\w62_tests.cpp (streaming loader unit tests).
if "%W62_TESTS_BUILD%"=="" set "W62_TESTS_BUILD=D:\ARCMesh\W62-diag-20261212\build-tests"
if not exist "%W62_TESTS_BUILD%\obj" mkdir "%W62_TESTS_BUILD%\obj"
if not exist "%W62_TESTS_BUILD%\tmp" mkdir "%W62_TESTS_BUILD%\tmp"
set "TEMP=%W62_TESTS_BUILD%\tmp"
set "TMP=%W62_TESTS_BUILD%\tmp"
set "TOOLS=E:\AI\ARCMesh\tools"
set "W61_OVL=E:\AI\ARCMesh\tools\w61_lowmem\overlay"
echo W62_TESTS tests=%TOOLS%\w62_tests.cpp overlay=%W61_OVL%\geometry\marching_cubes.cpp
cd /d "%W62_TESTS_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W61_OVL% /I %TOOLS% /I E:\AI\ARCMesh\tools\w56_hardening /I E:\AI\ARCMesh\tools\w54_orientation_fix /I E:\AI\ARCMesh\src %TOOLS%\w62_tests.cpp %W61_OVL%\geometry\marching_cubes.cpp E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W62_TESTS_BUILD%\obj\\" /Fe"%W62_TESTS_BUILD%\w62_tests.exe"
endlocal
