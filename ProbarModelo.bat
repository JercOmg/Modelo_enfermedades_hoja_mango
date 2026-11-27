@echo off
rem Doble clic para probar el modelo en el navegador (no necesita internet)
title Probar el modelo - Hojas de mango
cd /d "%~dp0"
set "PY=%USERPROFILE%\venvs\iacastro\Scripts\python.exe"
if not exist "%PY%" goto sinpython
"%PY%" -m src.app
if errorlevel 1 pause
exit /b

:sinpython
echo No encuentro el entorno de Python en %PY%
pause
