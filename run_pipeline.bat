@echo off
cd /d e:\downloads\isl_translator_project

echo ============================================================
echo   ISL/ASL Model Pipeline — v4.0
echo ============================================================
echo.
echo   Choose pipeline mode:
echo     1. LSTM  (sequences from videos — recommended)
echo     2. Dense (single-frame landmarks — legacy)
echo.
set /p MODE="Enter choice (1 or 2): "

if "%MODE%"=="2" goto DENSE_PIPELINE

:LSTM_PIPELINE
echo.
echo ============================================================
echo   STEP 1 — Extract landmark sequences from videos + images
echo   Output  : ml\sequences.npz
echo ============================================================
echo.
python ml\extract_sequences.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] extract_sequences.py failed. See message above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   STEP 2 — Train LSTM model on sequences
echo ============================================================
echo.
python ml\train_model.py --mode lstm
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] train_model.py failed. See message above.
    pause
    exit /b 1
)
goto DONE

:DENSE_PIPELINE
echo.
echo ============================================================
echo   STEP 1a — Extract landmarks from letter images
echo ============================================================
echo.
python ml\process_dataset.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] process_dataset.py failed.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   STEP 1b — Extract landmarks from WLASL videos
echo ============================================================
echo.
python ml\process_wlasl_videos.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [WARN] process_wlasl_videos.py failed — continuing with letters only.
)

echo.
echo ============================================================
echo   STEP 2 — Train Dense NN model
echo ============================================================
echo.
python ml\train_model.py --mode dense
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] train_model.py failed.
    pause
    exit /b 1
)

:DONE
echo.
echo ============================================================
echo   ALL DONE! Restart the backend to use the new model:
echo     cd backend
echo     python app.py
echo ============================================================
pause
