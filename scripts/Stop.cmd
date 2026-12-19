@echo off
rem Turns Nyx off: closes the bar and any agent run it started.
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'nyx.exe') -or ($_.Name -like 'python*' -and $_.CommandLine -match 'nyx\\(overlay|v2_stream)\.py') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host ('stopped ' + $_.ProcessId) }"
echo Nyx is off.
timeout /t 3 >nul
