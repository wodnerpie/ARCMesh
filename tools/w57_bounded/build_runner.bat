@echo off
setlocal
if "%W57_BUILD%"=="" set "W57_BUILD=D:\ARCMesh\W57-bounded-20261212\build"
if not exist "%W57_BUILD%\obj" mkdir "%W57_BUILD%\obj"
if not exist "%W57_BUILD%\tmp" mkdir "%W57_BUILD%\tmp"
set "TEMP=%W57_BUILD%\tmp"
set "TMP=%W57_BUILD%\tmp"
set "W57_SRC=E:\AI\ARCMesh\tools\w57_bounded"
set "W56_SRC=E:\AI\ARCMesh\tools\w56_hardening"
set "W53_OVL=E:\AI\ARCMesh\tools\w53_conflict_local\overlay"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
cd /d "%W57_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W57_SRC% /I %W56_SRC% /I %W53_OVL% /I %W54_SRC% /I E:\AI\ARCMesh\src %W57_SRC%\w57_runner.cpp %W53_OVL%\geometry\marching_cubes.cpp E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W57_BUILD%\obj\\" /Fe"%W57_BUILD%\w57_runner.exe"
endlocal
