@echo off
REM ==========================================================================
REM  SentimentTR insan inceleme araci (K1) - yerel, yalnizca bu bilgisayar
REM  http://localhost:8502 ; etiketler artifacts\evaluation\g19 altinda kalir.
REM ==========================================================================
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title SentimentTR - İnsan İncelemesi
if not exist ".venv\Scripts\python.exe" (
    echo  [HATA] Python sanal ortamı bulunamadı: .venv
    pause
    exit /b 1
)
if not exist "artifacts\evaluation\g11\insan_inceleme_formu.csv" (
    echo  [HATA] G11 inceleme formu bulunamadı: artifacts\evaluation\g11\insan_inceleme_formu.csv
    echo         Önce: .venv\Scripts\python.exe -m sentimenttr.error_analysis
    pause
    exit /b 1
)
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
set "HF_HUB_OFFLINE=1"
if not exist ".tmp" mkdir ".tmp"
echo.
echo  İnsan inceleme aracı başlatılıyor: http://localhost:8502
echo  Durdurmak için bu pencerede Ctrl+C tuşlayın veya pencereyi kapatın.
echo.
if not "%SENTIMENTTR_NO_BROWSER%"=="1" start "" /b cmd /c "timeout /t 5 >nul & start "" http://localhost:8502"
".venv\Scripts\python.exe" -m streamlit run "src\sentimenttr\app\review_main.py" --server.port 8502 --server.address localhost --server.headless true --browser.gatherUsageStats false
endlocal
