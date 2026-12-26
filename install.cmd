@echo off
rem Sets up Caramel-2 in this folder. The work is in install.py; this finds the Python to run it with.
setlocal
title Caramel-2 setup
cd /d "%~dp0"
if not exist "install.py" goto zipped
rem Python's own launcher must not install anything by itself here.
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "PYLAUNCHER_ALLOW_INSTALL="
set "IS312=import sys; sys.exit(sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32)"
py -3.12 -c "%IS312%" >nul 2>nul
if not errorlevel 1 goto launcher
python -c "%IS312%" >nul 2>nul
if not errorlevel 1 goto path
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" goto usual
echo.
echo Python 3.12 (64-bit) isn't on this computer yet. Caramel needs exactly that version;
echo other versions of Python can stay next to it.
echo.
echo To get it, open Terminal from the Start menu, paste this line and press Enter:
echo.
echo     winget install Python.Python.3.12
echo.
echo Or download it from https://www.python.org/downloads/windows/
echo Then double-click install.cmd again.
goto failed
:launcher
py -3.12 install.py
goto after
:path
python install.py
goto after
:usual
"%LocalAppData%\Programs\Python\Python312\python.exe" install.py
:after
if errorlevel 1 goto failed
echo.
pause
exit /b 0
:zipped
echo Windows has opened this file from inside the ZIP. Close this window, right-click the ZIP,
echo choose "Extract All", and double-click install.cmd in the folder that gives.
:failed
echo.
pause
exit /b 1
