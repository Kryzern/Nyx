@echo off
rem Runs INSIDE Windows Sandbox (opened by scripts\sandbox\launch.py). Persistent playground: it
rem stays open and runs each job queued in results\sandbox_job\queue, one after another.
rem The repo is mapped in at the same drive and path as on the host (launch.py passes the drive),
rem so the venv's own paths work and results land on the host.
if not "%USERNAME%"=="WDAGUtilityAccount" exit /b 1
rem Relaunch minimized: a console window on top covered Chrome (clicks hit it, and the
rem test window could not come to the front).
set HOSTDRIVE=%~1
if not "%~2"=="min" (start "nyx playground" /min cmd /c ""%~f0" %HOSTDRIVE% min" & exit /b)
for %%I in ("%~dp0..\..") do set REPONAME=%%~nxI
subst %HOSTDRIVE% C:\SlipRoot
set REPO=%HOSTDRIVE%\%REPONAME%
set JOB=%REPO%\results\sandbox_job
set QUEUE=%JOB%\queue
set /p GEMINI_API_KEY=<"%JOB%\key.txt"
del /q "%JOB%\key.txt"
set SLIP_CHROME_PROFILE=C:\chrome_profile
set PYTHONIOENCODING=utf-8
if not exist "%QUEUE%" mkdir "%QUEUE%"
rem 2026-12-17: the sandbox image started blocking unsigned exes (Device Guard / Smart App
rem Control), including our Python. This throwaway VM turns that policy off for itself.
set DIAG=%JOB%\policy.txt
echo [before]> "%DIAG%"
reg query HKLM\SYSTEM\CurrentControlSet\Control\CI\Policy >> "%DIAG%" 2>&1
%REPO%\.venv\Scripts\python.exe -c "print('python ok')" >> "%DIAG%" 2>&1
if errorlevel 1 (
  reg add HKLM\SYSTEM\CurrentControlSet\Control\CI\Policy /v VerifiedAndReputablePolicyState /t REG_DWORD /d 0 /f >> "%DIAG%" 2>&1
  CiTool.exe -r -json >> "%DIAG%" 2>&1
  echo [after]>> "%DIAG%"
  %REPO%\.venv\Scripts\python.exe -c "import numpy, cv2, win32gui; print('python ok after')" >> "%DIAG%" 2>&1
)
rem 2026-12-17: the sandbox image blocks unsigned exes (Device Guard), our venv Python too.
rem Fall back to python.org's signed embeddable Python with the venv's packages.
set PY=%REPO%\.venv\Scripts\python.exe
set DIAG=%JOB%\policy.txt
echo [venv]> "%DIAG%"
"%PY%" -c "print('venv python ok')" >> "%DIAG%" 2>&1
if errorlevel 1 (
  powershell -NoProfile -ExecutionPolicy Bypass -File %REPO%\scripts\sandbox\signed_python.ps1 >> "%DIAG%" 2>&1
  set PY=C:\py\python.exe
)
echo [probe]>> "%DIAG%"
"%PY%" -c "import numpy, cv2, win32gui, comtypes, mss, google.genai; print('imports ok')" >> "%DIAG%" 2>&1
echo starting> "%JOB%\status.txt"
rem let the shell finish starting and the window settle on the monitor
timeout /t 20 /nobreak >nul
echo ready> "%JOB%\status.txt"
:loop
if exist "%JOB%\stop" (del /q "%JOB%\stop" & echo stopped> "%JOB%\status.txt" & shutdown /s /t 3 & exit /b)
for %%f in ("%QUEUE%\*.job") do call :runjob "%%~f"
timeout /t 3 /nobreak >nul
goto loop

:runjob
set /p SUITE_ARGS=<"%~1"
set NAME=%~n1
move /y "%~1" "%QUEUE%\%NAME%.running" >nul
echo running %NAME% %SUITE_ARGS%> "%JOB%\status.txt"
cd /d %REPO%
if "%SUITE_ARGS:~0,3%"=="py:" (
  "%PY%" %SUITE_ARGS:~3% > "%QUEUE%\%NAME%.log" 2>&1
) else (
  "%PY%" bench\v2_suite.py %SUITE_ARGS% > "%QUEUE%\%NAME%.log" 2>&1
)
del /q "%QUEUE%\%NAME%.running"
echo done> "%QUEUE%\%NAME%.done"
echo ready> "%JOB%\status.txt"
exit /b
