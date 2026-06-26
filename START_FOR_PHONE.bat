@echo off
setlocal enabledelayedexpansion
title ASL Translator - Phone Launcher

echo.
echo ================================================================
echo   ASL Translator -- Phone Launcher
echo ================================================================
echo.

:: ── Admin check ──────────────────────────────────────────────────
net session >nul 2>&1
if %errorLevel% neq 0 (
    echo [!] NOT running as Administrator.
    echo     Close this, right-click START_FOR_PHONE.bat
    echo     and choose "Run as administrator"
    echo.
    pause
    exit /b
)
echo [1/6] Running as Administrator ... OK

:: ── Python check ─────────────────────────────────────────────────
where python >nul 2>&1
if %errorLevel% neq 0 (
    echo [!] Python not found. Install Python and try again.
    pause
    exit /b
)
echo [2/6] Python found .............. OK

:: ── Install cryptography if missing ──────────────────────────────
python -c "import cryptography" >nul 2>&1
if %errorLevel% neq 0 (
    echo [3/6] Installing cryptography...
    python -m pip install cryptography -q
) else (
    echo [3/6] cryptography installed .... OK
)

:: ── ALWAYS regenerate SSL cert so IP stays current ───────────────
echo [4/6] Regenerating SSL cert for current network IP...
python generate_cert.py
echo [4/6] SSL cert done ............. OK

:: ── Force-open firewall ───────────────────────────────────────────
echo [5/6] Opening firewall ports ...
netsh advfirewall firewall delete rule name="ISL 8443 IN" >nul 2>&1
netsh advfirewall firewall delete rule name="ISL 8080 IN" >nul 2>&1
netsh advfirewall firewall add rule name="ISL 8443 IN" protocol=TCP dir=in localport=8443 action=allow >nul
netsh advfirewall firewall add rule name="ISL 8080 IN" protocol=TCP dir=in localport=8080 action=allow >nul
echo [5/6] Firewall ports open ....... OK

:: ── Install backend deps ──────────────────────────────────────────
echo [6/6] Checking backend deps ...
cd backend
python -c "import fastapi, uvicorn, tensorflow" >nul 2>&1
if %errorLevel% neq 0 (
    echo      Installing missing packages (this may take a while)...
    pip install fastapi uvicorn tensorflow numpy scikit-learn cryptography joblib -q
)
echo [6/6] Backend deps .............. OK

:: ── Find PC's IP on the current network ──────────────────────────
echo.
echo ================================================================
echo   YOUR PC'S IP ON THE HOTSPOT NETWORK:
echo   (Your phone must be on the SAME hotspot to connect)
echo ================================================================
set found=0
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /i "IPv4"') do (
    set ip=%%a
    set ip=!ip: =!
    if not "!ip!"=="127.0.0.1" (
        echo.
        echo   http://!ip!:8080   ^<-- test FIRST, paste in phone browser
        echo   https://!ip!:8443  ^<-- use this for camera
        set found=1
    )
)
if !found! == 0 (
    echo.
    echo   [!] No network IP found!
    echo   [!] Make sure your PC is connected to your friend's hotspot.
)
echo.
echo ================================================================
echo   STEPS ON YOUR PHONE (both on friend's hotspot):
echo.
echo   ANDROID:
echo     1. Open Chrome, go to http://^<IP^>:8080  (test connection)
echo     2. If it loads, go to https://^<IP^>:8443
echo     3. Tap "Advanced" then "Proceed to site"
echo     4. Allow camera when asked
echo.
echo   iPHONE:
echo     1. Open Safari, go to https://^<IP^>:8443/cert
echo     2. Tap Allow ^ Install Profile
echo     3. Settings ^ General ^ VPN & Device Management
echo        ^ trust "ASL Translator" cert
echo     4. Open https://^<IP^>:8443
echo ================================================================
echo.
echo   Server starting now... Keep this window OPEN.
echo   Press Ctrl+C to stop.
echo.

:: ── Start the server ─────────────────────────────────────────────
python app.py
echo.
echo [!] Server stopped.
cd ..
pause
