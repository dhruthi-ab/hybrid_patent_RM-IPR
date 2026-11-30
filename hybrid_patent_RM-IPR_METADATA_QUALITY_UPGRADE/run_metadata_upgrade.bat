@echo off
setlocal
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
python upgrade_metadata.py %*
if errorlevel 1 (
  echo.
  echo Metadata upgrade failed. Check the error above.
  pause
  exit /b 1
)
echo.
echo Metadata audit/normalization completed.
pause
