@echo off
rem Starts the inspection application on Windows. Settings already set, here or in .env, win.
cd /d "%~dp0"
if not exist ".venv-win\Scripts\python.exe" (
  echo The Windows environment .venv-win is missing. See WINDOWS.md.
  pause
  exit /b 1
)

rem Linux reads and prints UTF-8 everywhere. Windows does so only with this.
set PYTHONUTF8=1

rem The application deletes uploads and records older than RETENTION_DAYS at every start (its own default is 90).
call :default RETENTION_DAYS 3650
rem Only this computer can open the application. Use 0.0.0.0 for the whole network.
call :default AIE_HOST 127.0.0.1
rem Debug mode lets anyone who reaches the page run code, and restarts the application after code changes.
call :default AIE_DEBUG 0
call :default AIE_PORT 5000

echo Open http://localhost:%AIE_PORT% in the browser. Press Ctrl+C here to stop.
".venv-win\Scripts\python.exe" app.py
pause
exit /b

:default
if defined %1 exit /b
if exist .env findstr /b /r /c:"%1=." .env >nul && exit /b
set "%1=%2"
exit /b
