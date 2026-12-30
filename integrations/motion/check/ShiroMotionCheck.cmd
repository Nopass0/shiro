@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 2
set "SHIRO_MODS=%~f1"
set "PY="
set "ARG="
if exist "%~dp0..\Shiro\Shiro.exe" if exist "%~dp0..\Shiro\runtime\python312.zip" if exist "%~dp0..\Shiro\runtime\python.exe" set "PY=%~dp0..\Shiro\runtime\python.exe"
if not defined PY if exist "%~dp0..\Shiro.exe" if exist "%~dp0..\runtime\python312.zip" if exist "%~dp0..\runtime\python.exe" set "PY=%~dp0..\runtime\python.exe"
if not defined PY if exist "%SystemRoot%\py.exe" set "PY=%SystemRoot%\py.exe"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Launcher\py.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Launcher\py.exe"
if not defined PY (
  echo Put this folder next to the trusted unpacked Shiro folder.
  echo You can also use Python 3.10 or newer. See START.txt
  pause
  popd
  exit /b 2
)
if /i "%PY:~-7%"=="\py.exe" set "ARG=-3"
if not defined SHIRO_MODS goto interactive
"%PY%" %ARG% -I -S -B -X utf8 "%~dp0ShiroMotionCheck.py" "%SHIRO_MODS%"
goto done
:interactive
"%PY%" %ARG% -I -S -B -X utf8 "%~dp0ShiroMotionCheck.py"
:done
set "RC=%ERRORLEVEL%"
pause
popd
exit /b %RC%
