@echo off
setlocal
rem W63 native tests: tools\w63_tests.cpp (compact orient parity suite).
if "%W63_TESTS_BUILD%"=="" set "W63_TESTS_BUILD=D:\ARCMesh\W63-diag-20261212\build-tests"
if not exist "%W63_TESTS_BUILD%\obj" mkdir "%W63_TESTS_BUILD%\obj"
if not exist "%W63_TESTS_BUILD%\tmp" mkdir "%W63_TESTS_BUILD%\tmp"
set "TEMP=%W63_TESTS_BUILD%\tmp"
set "TMP=%W63_TESTS_BUILD%\tmp"
set "TOOLS=E:\AI\ARCMesh\tools"
set "W61_OVL=E:\AI\ARCMesh\tools\w61_lowmem\overlay"
echo W63_TESTS tests=%TOOLS%\w63_tests.cpp overlay=%W61_OVL%\geometry\marching_cubes.cpp
cd /d "%W63_TESTS_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W61_OVL% /I %TOOLS% /I E:\AI\ARCMesh\tools\w56_hardening /I E:\AI\ARCMesh\tools\w54_orientation_fix /I E:\AI\ARCMesh\src %TOOLS%\w63_tests.cpp %W61_OVL%\geometry\marching_cubes.cpp E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W63_TESTS_BUILD%\obj\\" /Fe"%W63_TESTS_BUILD%\w63_tests.exe"
if errorlevel 1 exit /b %errorlevel%
endlocal
