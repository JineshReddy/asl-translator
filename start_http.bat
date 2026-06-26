@echo off
echo ============================================================
echo   ASL Translator - HTTP Mode (port 8080)
echo   Use this if HTTPS/cert is causing issues
echo ============================================================
echo.

REM Find hotspot IP
echo Your PC IP addresses:
ipconfig | findstr /i "IPv4"
echo.
echo ============================================================
echo   On your phone, open:  http://<YOUR_HOTSPOT_IP>:8080
echo   (Usually 192.168.137.1:8080)
echo ============================================================
echo.

REM Open firewall for port 8080
netsh advfirewall firewall delete rule name="ASL Translator 8080" >nul 2>&1
netsh advfirewall firewall add rule name="ASL Translator 8080" protocol=TCP dir=in localport=8080 action=allow
echo Firewall rule added for port 8080.
echo.

REM Temporarily rename certs so app starts in HTTP mode
cd /d e:\downloads\asl_translator_project\backend
if exist cert.pem (
    ren cert.pem cert.pem.ssl_backup
    echo SSL cert hidden - starting in HTTP mode
)
if exist key.pem (
    ren key.pem key.pem.ssl_backup
)

python app.py

REM Restore certs after server stops
if exist cert.pem.ssl_backup ren cert.pem.ssl_backup cert.pem
if exist key.pem.ssl_backup ren key.pem.ssl_backup key.pem
echo SSL certs restored.
pause
