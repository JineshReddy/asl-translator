@echo off
:: Must run as Administrator
net session >nul 2>&1
if %errorLevel% neq 0 (
    echo ERROR: Please right-click this file and choose "Run as administrator"
    pause
    exit /b
)

echo ============================================================
echo   ASL Translator - Phone Access Fix
echo ============================================================
echo.

:: Open both ports in firewall
echo [1/3] Opening firewall ports...
netsh advfirewall firewall delete rule name="ASL Translator 8443" >nul 2>&1
netsh advfirewall firewall delete rule name="ASL Translator 8080" >nul 2>&1
netsh advfirewall firewall add rule name="ASL Translator 8443" protocol=TCP dir=in localport=8443 action=allow >nul
netsh advfirewall firewall add rule name="ASL Translator 8080" protocol=TCP dir=in localport=8080 action=allow >nul
echo    Done - Ports 8443 and 8080 are now open!
echo.

:: Show hotspot IP
echo [2/3] Your PC IP addresses (find your hotspot IP below):
echo ============================================================
ipconfig | findstr /i "IPv4\|Adapter"
echo ============================================================
echo.
echo    ^ Look for "Local Area Connection* 1" or "Local Area Connection* 2"
echo      That IP (usually 192.168.137.1) is what your phone should use
echo.

:: Test if server is running
echo [3/3] Checking if server is running...
netstat -an | findstr ":8443" >nul
if %errorLevel% equ 0 (
    echo    Server IS running on port 8443!
    echo.
    echo ============================================================
    echo   On your phone browser, open:
    for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr "192.168.137"') do (
        set HOTSPOT_IP=%%a
        set HOTSPOT_IP=!HOTSPOT_IP: =!
        echo   https://%%a :8443
    )
    echo   (replace spaces: https://192.168.137.1:8443)
    echo ============================================================
) else (
    netstat -an | findstr ":8080" >nul
    if %errorLevel% equ 0 (
        echo    Server IS running on port 8080 (HTTP mode)
        echo.
        echo ============================================================
        echo   On your phone browser, open:
        echo   http://192.168.137.1:8080
        echo ============================================================
    ) else (
        echo    Server NOT running. Start it first with: python backend/app.py
    )
)

echo.
echo Firewall is fixed. Try your phone now!
pause
