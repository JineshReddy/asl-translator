@echo off
echo Opening firewall port 8443 for ISL Translator (HTTPS)...
netsh advfirewall firewall delete rule name="ISL Translator 8443" >nul 2>&1
netsh advfirewall firewall add rule name="ISL Translator 8443" protocol=TCP dir=in localport=8443 action=allow
echo.
echo Done! Port 8443 is now open.
echo.
echo Now run: cd /d e:\downloads\isl_translator_project\backend ^&^& python app.py
pause
