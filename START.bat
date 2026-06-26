@echo off
title ASL Translator - Universal Launcher
color 0A

echo.
echo ================================================================
echo   ASL Translator -- Universal Launcher
echo   Works on PC, Android, iPhone - ONE link for all!
echo ================================================================
echo.

:: ── Python check ─────────────────────────────────────────────
where python >nul 2>&1
if %errorLevel% neq 0 (
    echo [!] Python not found. Install Python and try again.
    pause
    exit /b
)
echo [1/3] Python found .............. OK

:: ── Install pyngrok if missing ───────────────────────────────
echo [2/3] Checking pyngrok...
python -c "import pyngrok" >nul 2>&1
if %errorLevel% neq 0 (
    echo      Installing pyngrok...
    pip install pyngrok -q
    if %errorLevel% neq 0 (
        echo [!] Failed to install pyngrok.
        pause
        exit /b
    )
)
echo [2/3] pyngrok installed ......... OK

:: ── Run the setup + server via Python (handles token + tunnel) ──
echo [3/3] Starting server with tunnel...
echo.
cd /d "e:\downloads\asl_translator_project\backend"
python app.py --tunnel

echo.
echo ================================================================
echo   Server stopped. Press any key to close.
echo ================================================================
pause
