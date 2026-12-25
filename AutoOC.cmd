@echo off
rem Double-click me. Asks for admin rights, then for your power target.
fltmc >nul 2>&1
if errorlevel 1 (
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)
cd /d "%~dp0"
python autooc.py status
echo.
set "W="
set /p "W=Max GPU watts (for example 280): "
if not defined W exit /b
python autooc.py tune %W%
echo.
echo This window stays open so you can run: python autooc.py save-profile 4
cmd /k
