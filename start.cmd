@echo off
rem Starts Caramel-2 and opens its page. "start.cmd --no-browser" starts it without the page.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" server.py %*
if errorlevel 1 pause
exit /b
:missing
echo Not installed yet: follow "Install" in README.md first.
pause
exit /b 1
