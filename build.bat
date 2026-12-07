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

echo [2/4] Installing / updating dependencies...
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt || goto :error

echo [3/4] Building executable with PyInstaller...
set ICON_ARG=
if exist assets\icon.ico set ICON_ARG=--icon assets\icon.ico

REM Targeted collection (much faster than --collect-all PySide6)
REM Only QtCore / QtGui / QtWidgets are used.
python -m PyInstaller --noconfirm --onefile --windowed ^
    --name BoomBoomMaker %ICON_ARG% ^
    --log-level WARN ^
    --collect-all PySide6.QtCore ^
    --collect-all PySide6.QtGui ^
    --collect-all PySide6.QtWidgets ^
    --hidden-import sounddevice ^
    --exclude-module tkinter ^
    --exclude-module matplotlib ^
    --exclude-module IPython ^
    --exclude-module jupyter ^
    --exclude-module notebook ^
    --exclude-module pytest ^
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
