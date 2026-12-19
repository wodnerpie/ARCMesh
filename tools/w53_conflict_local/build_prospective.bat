@echo off
setlocal
if "%W53_BUILD%"=="" set "W53_BUILD=D:\ARCMesh\W53-conflict-local-20261212\build"
if not exist "%W53_BUILD%\obj" mkdir "%W53_BUILD%\obj"
if not exist "%W53_BUILD%\tmp" mkdir "%W53_BUILD%\tmp"
set "TEMP=%W53_BUILD%\tmp"
set "TMP=%W53_BUILD%\tmp"
set "W53_SRC=E:\AI\ARCMesh\tools\w53_conflict_local"
cd /d "%W53_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I %W53_SRC%\overlay /I E:\AI\ARCMesh\src %W53_SRC%\w53_prospective.cpp %W53_SRC%\overlay\geometry\marching_cubes.cpp E:\AI\ARCMesh\src\geometry\mesh_audit.cpp E:\AI\ARCMesh\src\geometry\ply.cpp E:\AI\ARCMesh\src\geometry\fusion.cpp E:\AI\ARCMesh\src\geometry\camera.cpp E:\AI\ARCMesh\src\geometry\sweep.cpp E:\AI\ARCMesh\src\geometry\se3.cpp E:\AI\ARCMesh\src\geometry\raster.cpp E:\AI\ARCMesh\src\geometry\analytic_field.cpp psapi.lib /Fo"%W53_BUILD%\obj\\" /Fe"%W53_BUILD%\w53_prospective.exe"
endlocal
