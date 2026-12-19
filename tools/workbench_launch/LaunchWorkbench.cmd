@echo off
rem Launch the qualified ARC Mesh workbench GUI from a normal desktop.
rem No oneAPI shell needed; nothing is installed and PATH is not modified
rem globally (the launcher only fixes up the child's environment).
rem Extra arguments are forwarded to the workbench, e.g.:
rem   LaunchWorkbench.cmd --demo --no-activate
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
%PY% "%~dp0arcmesh_launch.py" gui -- %*
set "ARC_RC=%ERRORLEVEL%"
if not "%ARC_RC%"=="0" (
  echo.
  echo Workbench launcher exited with code %ARC_RC%.
  echo Diagnostics: run  py -3 arcmesh_launch.py check  in this folder.
  pause
)
exit /b %ARC_RC%
