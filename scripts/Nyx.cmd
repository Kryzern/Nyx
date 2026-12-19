@echo off
rem Starts the Nyx bar from a source checkout. Ctrl+Space opens or hides it; Ctrl+Shift+Space
rem (or the mic button) starts live voice. SLIP_HOTKEY_F8=1 uses F8 / Shift+F8 instead.
start "" "%~dp0..\bar\target\release\nyx.exe"
