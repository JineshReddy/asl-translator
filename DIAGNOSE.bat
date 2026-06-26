@echo off
setlocal enabledelayedexpansion
title ASL Translator - Network Diagnostics

echo.
echo ================================================================
echo   ASL Translator -- Network Diagnostics
echo ================================================================

:: ── Admin check ──────────────────────────────────────────────────
net session >nul 2>&1
if %errorLevel% neq 0 (
    echo [!] Run as Administrator for firewall commands.
    echo     Right-click > "Run as administrator"
    pause
    exit /b
)

:: ── Force-open firewall ports ─────────────────────────────────────
echo.
echo [1] Opening firewall ports (force)...
netsh advfirewall firewall delete rule name="ISL 8443 IN"  >nul 2>&1
netsh advfirewall firewall delete rule name="ISL 8080 IN"  >nul 2>&1
netsh advfirewall firewall delete rule name="ASL Translator 8443" >nul 2>&1
netsh advfirewall firewall delete rule name="ASL Translator 8080" >nul 2>&1
netsh advfirewall firewall add rule name="ISL 8443 IN" protocol=TCP dir=in localport=8443 action=allow
netsh advfirewall firewall add rule name="ISL 8080 IN" protocol=TCP dir=in localport=8080 action=allow
echo     Done.

:: ── Show ALL IPv4 addresses ───────────────────────────────────────
echo.
echo [2] All IPv4 addresses on this PC:
echo ----------------------------------------------------------------
ipconfig | findstr /i "adapter\|IPv4\|subnet"
echo ----------------------------------------------------------------

:: ── Find hotspot IP ───────────────────────────────────────────────
echo.
echo [3] Likely phone-accessible IPs:
set found=0
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr "192.168"') do (
    set ip=%%a
    set ip=!ip: =!
    echo     http://!ip!:8080    ^(try this on phone first^)
    echo     https://!ip!:8443   ^(use this for camera^)
    set found=1
)
if !found! == 0 (
    echo     No 192.168.x.x IP found.
    echo     Is Mobile Hotspot or Wi-Fi sharing enabled?
)

:: ── Check if server is already running ───────────────────────────
echo.
echo [4] Is server already running?
netstat -an | findstr ":8443" >nul
if %errorLevel% equ 0 (
    echo     YES - Port 8443 is listening
) else (
    netstat -an | findstr ":8080" >nul
    if %errorLevel% equ 0 (
        echo     YES - Port 8080 is listening
    ) else (
        echo     NO  - Server is NOT running. Start it with START_FOR_PHONE.bat
    )
)

:: ── Check Windows Firewall status ────────────────────────────────
echo.
echo [5] Windows Firewall state:
netsh advfirewall show allprofiles state | findstr "State"

echo.
echo ================================================================
echo   INSTRUCTIONS:
echo   1. Run START_FOR_PHONE.bat as Administrator to start server
echo   2. Connect phone to THIS PC's Mobile Hotspot
echo   3. On phone, try http://^<IP^>:8080 FIRST to test connection
echo   4. If that works, use https://^<IP^>:8443 for camera access
echo ================================================================
echo.
pause
