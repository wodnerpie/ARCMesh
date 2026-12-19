@echo off
setlocal
rem W64 differential tests: tools\w64_tests.cpp + compact audit TU
rem tools\w64_mesh_audit.cpp (drop-in replacement). The oracle inside
rem w64_tests.cpp is a renamed transcription of the baseline logic.
if "%W64_TESTS_BUILD%"=="" set "W64_TESTS_BUILD=D:\ARCMesh\W64-diag-20261212\build-tests"
if not exist "%W64_TESTS_BUILD%\obj" mkdir "%W64_TESTS_BUILD%\obj"
if not exist "%W64_TESTS_BUILD%\tmp" mkdir "%W64_TESTS_BUILD%\tmp"
set "TEMP=%W64_TESTS_BUILD%\tmp"
set "TMP=%W64_TESTS_BUILD%\tmp"
cd /d "%W64_TESTS_BUILD%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /std:c++20 /EHsc /O2 /MD /I E:\AI\ARCMesh\src E:\AI\ARCMesh\tools\w64_tests.cpp E:\AI\ARCMesh\tools\w64_mesh_audit.cpp psapi.lib /Fo"%W64_TESTS_BUILD%\obj\\" /Fe"%W64_TESTS_BUILD%\w64_tests.exe"
if errorlevel 1 exit /b %errorlevel%
endlocal
