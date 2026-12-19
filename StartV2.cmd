@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe nyx\v2_agent.py --interactive --arm ordered_jpeg --high-res
pause
