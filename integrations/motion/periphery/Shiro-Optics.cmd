@echo off
setlocal
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "OPENCV_VIDEOIO_PRIORITY_FFMPEG=0"
set "OPENCV_FFMPEG_CAPTURE_OPTIONS=threads;1"
set "APP=%~dp0..\runtime\python.exe"
if not exist "%APP%" (
 echo Put the Shiro-Optics folder next to Shiro.exe and runtime.
 pause
 exit /b 2
)
if "%~1"=="" (
 "%APP%" -I -B "%~dp0view.py"
) else (
 "%APP%" -I -B "%~dp0view.py" "%~1"
)
if errorlevel 1 pause
