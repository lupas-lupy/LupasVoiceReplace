@echo off
setlocal
cd /d "%~dp0"
echo Iniciando descarga de motores, FFmpeg y modelos locales...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0download_assets.ps1" %*
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] La descarga fallo con codigo %ERRORLEVEL%.
    pause
    exit /b %ERRORLEVEL%
)
echo.
pause
