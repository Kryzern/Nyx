@echo off
rem Turns Slipstream off: closes the task bar card (overlay.py) and any agent run (v2_stream.py).
rem Nothing in Slipstream starts with Windows; it only comes back when you run SlipstreamBar.cmd.
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'slipstream-hud.exe') -or ($_.Name -like 'python*' -and $_.CommandLine -match 'Slipstream\\(overlay|v2_stream)\.py') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host ('stopped ' + $_.ProcessId) }"
echo Slipstream is off.
timeout /t 3 >nul
