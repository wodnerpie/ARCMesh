@echo off
rem Headless candidate-preview verification (no window, no GPU work, no
rem reconstruction). Writes ONLY to fresh private scratch under
rem D:\ARCMesh\workbench-launch-scratch-20261217\candidate-verify-*\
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
%PY% "%~dp0verify_candidate.py" %*
set "ARC_RC=%ERRORLEVEL%"
echo.
if "%ARC_RC%"=="0" (echo Candidate verification PASS. Report is in the fresh scratch dir printed above.) else (echo Candidate verification FAILED with code %ARC_RC%. See the scratch verify-report.json printed above.)
if not "%~1"=="--no-pause" pause
exit /b %ARC_RC%
