@echo off
rem Run the qualified arcmesh.exe CLI with the pinned Intel runtime on the
rem child PATH only. Usage examples:
rem   LaunchCLI.cmd --help
rem   LaunchCLI.cmd photos --images DIR --output DIR --device cpu
rem   LaunchCLI.cmd reconstruct --model DIR --images DIR --run DIR --device cpu
setlocal
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3 was not found on PATH. Install Python 3, or run from a
  echo terminal where python works. See tools\workbench_launch\README.md.
  pause
  exit /b 2
)
%PY% "%~dp0arcmesh_launch.py" cli -- %*
exit /b %ERRORLEVEL%
