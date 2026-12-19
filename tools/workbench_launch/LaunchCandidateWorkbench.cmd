@echo off
rem Explicit candidate preview: qualified workbench GUI wired to the
rem corrected integrated CPU candidate CLI (--preset candidate). The qualified default
rem is unchanged (LaunchWorkbench.cmd). Same strict pin/runtime validation.
rem Extra arguments are forwarded to the workbench.
setlocal
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3 was not found on PATH. Install Python 3 first.
  pause
  exit /b 2
)
%PY% "%~dp0arcmesh_launch.py" --preset candidate gui -- %*
set "ARC_RC=%ERRORLEVEL%"
if not "%ARC_RC%"=="0" (
  echo.
  echo Candidate workbench launcher exited with code %ARC_RC%.
  echo Diagnostics: run  py -3 arcmesh_launch.py --preset candidate check
  pause
)
exit /b %ARC_RC%
