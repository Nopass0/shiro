@echo off
setlocal
pushd "%~dp0" || exit /b 2
if not exist "runtime\python.exe" (
  echo Unpack the complete Shiro Windows archive first.
  pause
  popd
  exit /b 2
)
set "OPENBLAS_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
"runtime\python.exe" -X utf8 -B -u -m integrations.office --show --record --typo --delay 300 --seed 576983278
set "SHIRO_RESULT=%ERRORLEVEL%"
pause
popd
exit /b %SHIRO_RESULT%
