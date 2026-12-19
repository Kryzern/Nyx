@echo off
rem Slipstream native Rust GPU HUD (Nocturne liquid-glass orb + Heimdall glass bar).
rem Ctrl+Space opens or hides the bar; Ctrl+Shift+Space (or the mic button) starts live voice. SLIP_HOTKEY_F8=1 uses F8 instead.
start "" "%~dp0slipstream-hud\target\release\slipstream-hud.exe"
