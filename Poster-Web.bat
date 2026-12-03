@echo off
cd /d "%~dp0"
title Poster Web
ollama show poster >nul 2>&1
if not errorlevel 1 goto launch
ollama create poster -f Poster.modelfile
if errorlevel 1 goto failed
:launch
where py >nul 2>&1
if errorlevel 1 goto python
py -3 server.py
goto done
:python
python server.py
:done
if not errorlevel 1 exit /b 0
:failed
pause
exit /b 1
