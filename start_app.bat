@echo off
setlocal
cd /d "%~dp0"

if exist "app\dist\win-unpacked\LupasVoiceReplace.exe" (
    start "" "app\dist\win-unpacked\LupasVoiceReplace.exe"
    exit /b 0
)

echo [AVISO] No se encontro el ejecutable compilado.
echo Ejecuta primero download_assets.bat y compila la app, o abre en modo desarrollo.
pause
