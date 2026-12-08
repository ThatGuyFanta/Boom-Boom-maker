@echo off
REM ============================================================
REM  BOOM BOOM MAKER - build a standalone Windows .exe
REM  Requires Python 3.10+ on PATH. Run from the project folder.
REM ============================================================
setlocal

echo [1/4] Creating virtual environment...
if not exist .venv (
    python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat || goto :error

echo [2/4] Installing dependencies...
python -m pip install --upgrade pip || goto :error
python -m pip install -r requirements.txt || goto :error

echo [3/4] Building executable with PyInstaller...
set ICON_ARG=
if exist assets\icon.ico set ICON_ARG=--icon assets\icon.ico
python -m PyInstaller --noconfirm --clean --onefile --windowed ^
    --name BoomBoomMaker %ICON_ARG% ^
    --collect-data demucs --hidden-import demucs.api ^
    --exclude-module pandas ^
    --exclude-module matplotlib ^
    --exclude-module lxml ^
    --exclude-module PIL ^
    --exclude-module tkinter ^
    --exclude-module IPython ^
    --exclude-module pytest ^
    --exclude-module setuptools ^
    --exclude-module PySide6.QtWebEngineCore ^
    --exclude-module PySide6.QtWebEngineWidgets ^
    --exclude-module PySide6.QtWebEngineQuick ^
    --exclude-module PySide6.QtWebChannel ^
    --exclude-module PySide6.Qt3DCore ^
    --exclude-module PySide6.Qt3DRender ^
    --exclude-module PySide6.Qt3DInput ^
    --exclude-module PySide6.Qt3DLogic ^
    --exclude-module PySide6.Qt3DAnimation ^
    --exclude-module PySide6.Qt3DExtras ^
    --exclude-module PySide6.QtQuick ^
    --exclude-module PySide6.QtQuick3D ^
    --exclude-module PySide6.QtQuickWidgets ^
    --exclude-module PySide6.QtQml ^
    --exclude-module PySide6.QtMultimedia ^
    --exclude-module PySide6.QtMultimediaWidgets ^
    --exclude-module PySide6.QtCharts ^
    --exclude-module PySide6.QtDataVisualization ^
    --exclude-module PySide6.QtNetworkAuth ^
    --exclude-module PySide6.QtPdf ^
    --exclude-module PySide6.QtPdfWidgets ^
    --exclude-module PySide6.QtBluetooth ^
    --exclude-module PySide6.QtSerialPort ^
    --exclude-module PySide6.QtSql ^
    --exclude-module PySide6.QtTest ^
    --exclude-module PySide6.QtDesigner ^
    main.py || goto :error

echo [4/4] Copying presets next to the executable...
if not exist dist\presets mkdir dist\presets
xcopy /E /I /Y presets dist\presets >nul

echo.
echo Build complete: dist\BoomBoomMaker.exe
goto :end

:error
echo.
echo BUILD FAILED. Check the messages above.
exit /b 1

:end
endlocal
