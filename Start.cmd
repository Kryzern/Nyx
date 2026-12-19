@echo off
cd /d "%~dp0"
echo Slipstream - Gemini 4 Live. Typed chat and primary screen go to Google. Mic OFF.
echo P = preview only, E = allow real desktop actions, Q = quit.
choice /c PEQ
if errorlevel 3 exit /b
if errorlevel 2 (
  .venv\Scripts\python.exe nyx\slip.py live --chat --execute
) else (
  .venv\Scripts\python.exe nyx\slip.py live --chat
)
pause
