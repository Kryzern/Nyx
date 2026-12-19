@echo off
rem Nyx plays the local 2048 page (isolated Chrome profile) until a 128 tile appears.
rem Hands off the mouse and keyboard while it plays: any input of yours stops it.
rem Usage: scripts\Run2048.cmd [repeats]     (default 1)
cd /d "%~dp0.."
set REPEATS=%1
if "%REPEATS%"=="" set REPEATS=1
.venv\Scripts\python.exe bench\v2_suite.py --only game-2048-128 --repeats %REPEATS% --label run2048
echo.
echo Results are in results\v2_suite.jsonl (label run2048).
pause
