@echo off
setlocal
if "%W56_BUILD%"=="" set "W56_BUILD=D:\ARCMesh\W56-hardening-20261212\build"
if not exist "%W56_BUILD%\obj" mkdir "%W56_BUILD%\obj"
if not exist "%W56_BUILD%\tmp" mkdir "%W56_BUILD%\tmp"
set "TEMP=%W56_BUILD%\tmp"
set "TMP=%W56_BUILD%\tmp"
set "W56_SRC=E:\AI\ARCMesh\tools\w56_hardening"
set "W53_OVL=E:\AI\ARCMesh\tools\w53_conflict_local\overlay"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
cd /d "%W56_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W56_SRC% /I %W53_OVL% /I %W54_SRC% /I E:\AI\ARCMesh\src %W56_SRC%\w56_prospective.cpp %W53_OVL%\geometry\marching_cubes.cpp E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W56_BUILD%\obj\\" /Fe"%W56_BUILD%\w56_prospective.exe"
endlocal
