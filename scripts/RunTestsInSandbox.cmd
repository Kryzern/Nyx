@echo off
rem Nyx test playground: a Windows Sandbox that stays open on your second monitor.
rem Tests run inside it, so you can keep using your PC (just don't click inside its window).
rem   RunTestsInSandbox.cmd                                  default web tests
rem   RunTestsInSandbox.cmd --only mail-two-step --repeats 3
rem   RunTestsInSandbox.cmd --open                           just open the playground
rem   RunTestsInSandbox.cmd --stop                           close it
cd /d "%~dp0.."
.venv\Scripts\python.exe scripts\sandbox\launch.py %*
pause
