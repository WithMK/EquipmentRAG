@echo off
setlocal
chcp 65001 >nul
if not defined EQUIPMENT_RAG_HOME set "EQUIPMENT_RAG_HOME=%~dp0..\.."
for %%I in ("%EQUIPMENT_RAG_HOME%") do set "EQUIPMENT_RAG_HOME=%%~fI"
"%EQUIPMENT_RAG_HOME%\.venv\Scripts\python.exe" -I -X utf8 "%~dp0launcher.py" index %*
set "rc=%errorlevel%"
if /I "%~1"=="--no-browser" exit /b %rc%
if /I "%~2"=="--no-browser" exit /b %rc%
if /I "%~3"=="--no-browser" exit /b %rc%
pause
exit /b %rc%
