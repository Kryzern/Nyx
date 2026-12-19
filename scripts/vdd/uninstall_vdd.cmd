@echo off
rem Removes the virtual monitor again. Run as admin.
set PKG=%LOCALAPPDATA%\Microsoft\WinGet\Packages\VirtualDrivers.Virtual-Display-Driver_Microsoft.Winget.Source_8wekyb3d8bbwe
"%PKG%\Dependencies\devcon.exe" remove Root\MttVDD
pause
