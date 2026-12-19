@echo off
rem Run the corrected integrated candidate arcmesh.exe (explicit preview; the
rem qualified default is LaunchCLI.cmd). Forwards all arguments, e.g.:
rem   LaunchCandidateCLI.cmd --help
rem   LaunchCandidateCLI.cmd photos --images DIR --output DIR --device cpu
setlocal
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3 was not found on PATH. Install Python 3 first.
  pause
  exit /b 2
)
%PY% "%~dp0arcmesh_launch.py" --preset candidate cli -- %*
exit /b %ERRORLEVEL%
