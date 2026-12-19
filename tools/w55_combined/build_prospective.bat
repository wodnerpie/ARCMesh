@echo off
setlocal
if "%W55_BUILD%"=="" set "W55_BUILD=D:\ARCMesh\W55-combined-20261212\build"
if not exist "%W55_BUILD%\obj" mkdir "%W55_BUILD%\obj"
if not exist "%W55_BUILD%\tmp" mkdir "%W55_BUILD%\tmp"
set "TEMP=%W55_BUILD%\tmp"
set "TMP=%W55_BUILD%\tmp"
set "W55_SRC=E:\AI\ARCMesh\tools\w55_combined"
set "W53_OVL=E:\AI\ARCMesh\tools\w53_conflict_local\overlay"
set "W54_SRC=E:\AI\ARCMesh\tools\w54_orientation_fix"
cd /d "%W55_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W55_SRC% /I %W53_OVL% /I %W54_SRC% /I E:\AI\ARCMesh\src %W55_SRC%\w55_prospective.cpp %W53_OVL%\geometry\marching_cubes.cpp E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W55_BUILD%\obj\\" /Fe"%W55_BUILD%\w55_prospective.exe"
endlocal
