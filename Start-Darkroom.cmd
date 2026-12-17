@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "VIRTUAL_ENV="
set "PIP_TARGET="
set "PIP_USER="
set "PIP_PREFIX="
set "TCL_LIBRARY="
set "TK_LIBRARY="
set "ENV=.darkroom-226"
set "PY=%ENV%\Scripts\python.exe"
set "LOG=Darkroom-startup.log"
set "UV_PYTHON_INSTALL_DIR=%CD%\.darkroom-python"
set "UV_PYTHON_BIN_DIR=%CD%\.darkroom-bin"
set "UV=.darkroom-tools\Scripts\uv.exe"
if not exist OpenFilmDarkroom.py goto wrong
if not exist requirements.txt goto wrong
> "%LOG%" echo OpenFilm Darkroom startup repair 1
if exist "%PY%" if exist "%ENV%\ready-226" goto launch
echo Setting up Darkroom with NumPy 2.2.6. This can take several minutes.
echo Progress and errors are recorded in Darkroom-startup.log.
if exist ".darkroom-env\Scripts\python.exe" ".darkroom-env\Scripts\python.exe" -I -c "import sys,importlib.metadata as m; print('Previous Python:',sys.version,'Previous numpy:',m.version('numpy'))" >>"%LOG%" 2>&1
call :trylocal -3.12
if not errorlevel 1 goto packages
call :trylocal -3.13
if not errorlevel 1 goto packages
echo Downloading a private 64-bit Python 3.12 for Darkroom...
if exist "%UV%" goto managed
if exist ".darkroom-env\Scripts\python.exe" ".darkroom-env\Scripts\python.exe" -I -m venv .darkroom-tools >>"%LOG%" 2>&1
if not exist ".darkroom-tools\Scripts\python.exe" py -3 -I -m venv .darkroom-tools >>"%LOG%" 2>&1
if not exist ".darkroom-tools\Scripts\python.exe" python -I -m venv .darkroom-tools >>"%LOG%" 2>&1
".darkroom-tools\Scripts\python.exe" -I -m pip install --only-binary=:all: uv==0.13.15 >>"%LOG%" 2>&1
if errorlevel 1 goto fail
:managed
"%UV%" venv --no-config --managed-python --python 3.12 --seed --allow-existing "%ENV%" >>"%LOG%" 2>&1
if errorlevel 1 goto fail
:packages
"%PY%" -I -c "import sys,struct,tkinter; print(sys.version); assert sys.version_info[:2] in [(3,12),(3,13)] and struct.calcsize('P')==8" >>"%LOG%" 2>&1
if errorlevel 1 goto fail
echo Installing image processing packages...
"%PY%" -I -m pip install --upgrade pip >>"%LOG%" 2>&1
if errorlevel 1 goto fail
"%PY%" -I -m pip install --only-binary=:all: numpy==2.2.6 -r requirements.txt >>"%LOG%" 2>&1
if errorlevel 1 goto fail
"%PY%" -I -m pip check >>"%LOG%" 2>&1
if errorlevel 1 goto fail
"%PY%" -I -u -c "import sys,tkinter; print(sys.executable,sys.version); print('Checking numpy'); import numpy as np; print(np.__version__,np.arange(3)); assert np.__version__=='2.2.6'; print('Checking image packages'); import PIL.ImageTk,tifffile,imagecodecs; print('Checking ONNX'); import onnxruntime; print('Checking OCR'); import rapidocr" >>"%LOG%" 2>&1
if errorlevel 1 goto fail
echo ready>"%ENV%\ready-226"
:launch
echo Starting OpenFilm Darkroom...
"%PY%" -I -u OpenFilmDarkroom.py >>"%LOG%" 2>&1
if errorlevel 1 goto fail
popd
exit /b 0
:trylocal
py %1 -I -c "import sys,struct,tkinter; assert sys.version_info[:2] in [(3,12),(3,13)] and struct.calcsize('P')==8" >>"%LOG%" 2>&1
if errorlevel 1 exit /b 1
py %1 -I -m venv "%ENV%" >>"%LOG%" 2>&1
exit /b %errorlevel%
:wrong
echo Put this launcher beside OpenFilmDarkroom.py and requirements.txt in the extracted Darkroom folder.
pause
popd
exit /b 1
:fail
echo Darkroom could not start. Please share Darkroom-startup.log from this folder.
type "%LOG%"
pause
popd
exit /b 1
