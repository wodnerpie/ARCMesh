@echo off
rem Headless verification of the launch workflow (no window, no GPU work).
rem Writes ONLY to fresh scratch under D:\ARCMesh\workbench-launch-scratch-20261217\
rem (archived repo evidence is never overwritten; see verify_launch.py).
rem Pass --no-pause when scripting.
setlocal
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3 was not found on PATH. Install Python 3 first.
  pause
  exit /b 2
)
%PY% "%~dp0verify_launch.py" %*
set "ARC_RC=%ERRORLEVEL%"
echo.
if "%ARC_RC%"=="0" (echo Verification PASS. Report is in the fresh scratch dir printed above.) else (echo Verification FAILED with code %ARC_RC%. See the scratch verify-report.json printed above.)
if not "%~1"=="--no-pause" pause
exit /b %ARC_RC%
