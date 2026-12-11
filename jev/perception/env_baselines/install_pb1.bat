@echo off
rem PB1 packages for this environment (Windows): mmengine, mmcv 2.1.0 with CUDA ops, mmdet 3.3.0.
rem They are not in uv.lock: mmcv has no wheel for torch 2.9 / Python 3.13 and is built from source.
rem Needs: VS 2022 Build Tools, CUDA toolkit 12.8, and a clone of open-mmlab/mmcv at tag v2.1.0
rem (commit 57c4e25e06e2d4f8a9357c84bcd24089a284dc88) with mmcv-2.1.0-py313.patch applied:
rem   git clone --depth 1 --branch v2.1.0 https://github.com/open-mmlab/mmcv.git ..\..\..\..\jev_external\mmcv-2.1.0
rem   git -C ..\..\..\..\jev_external\mmcv-2.1.0 apply %CD%\mmcv-2.1.0-py313.patch
rem Run from this folder after `uv sync` (a later `uv sync` removes these packages; use `uv sync --inexact`).
set MMCV_SRC=%~dp0..\..\..\..\jev_external\mmcv-2.1.0
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
set CUDA_PATH=%CUDA_HOME%
set PATH=%CUDA_HOME%\bin;%PATH%
set TORCH_CUDA_ARCH_LIST=12.0
set MMCV_WITH_OPS=1
set FORCE_CUDA=1
set MAX_JOBS=16
set DISTUTILS_USE_SDK=1
set VIRTUAL_ENV=
uv pip install --python .venv\Scripts\python.exe "setuptools<81" wheel ninja "mmengine==0.10.7" || exit /b 1
uv pip install --python .venv\Scripts\python.exe --no-build-isolation --no-cache "%MMCV_SRC%" || exit /b 1
uv pip install --python .venv\Scripts\python.exe "mmdet==3.3.0" || exit /b 1
