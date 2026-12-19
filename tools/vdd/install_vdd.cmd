@echo off
rem Installs the Virtual Display Driver (one virtual monitor) for Nyx test runs. Run as admin.
set PKG=%LOCALAPPDATA%\Microsoft\WinGet\Packages\VirtualDrivers.Virtual-Display-Driver_Microsoft.Winget.Source_8wekyb3d8bbwe
if not exist "%PKG%\Dependencies\devcon.exe" (echo VDD package not found in %PKG% & pause & exit /b 1)
mkdir C:\VirtualDisplayDriver 2>nul
copy /Y "%~dp0vdd_settings.xml" C:\VirtualDisplayDriver\vdd_settings.xml
"%PKG%\Dependencies\devcon.exe" install "%PKG%\SignedDrivers\x86\VDD\MttVDD.inf" Root\MttVDD
echo.
echo Done. A new monitor should appear in Settings ^> Display.
pause
