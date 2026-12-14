@echo off
REM ==========================================================================
REM  SentimentTR insan inceleme araci (G64 veri odakli etiketleme) - yerel, yalnizca bu bilgisayar
REM  http://localhost:8503 ; etiketler reports\manual_review altinda kalir.
REM ==========================================================================
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title SentimentTR - Veri Odaklı Etiketleme
if not exist ".venv\Scripts\python.exe" (
    echo  [HATA] Python sanal ortamı bulunamadı: .venv
    pause
    exit /b 1
)
if not exist "reports\manual_review\g64_kuyruk_A_temsili.csv" (
    echo  [HATA] G64 kuyruğu bulunamadı: reports\manual_review\g64_kuyruk_A_temsili.csv
    echo         Önce: .venv\Scripts\python.exe scripts\g63_etiket_kalitesi.py
    pause
    exit /b 1
)
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
set "HF_HUB_OFFLINE=1"
if not exist ".tmp" mkdir ".tmp"
echo.
echo  Veri odaklı etiketleme aracı başlatılıyor: http://localhost:8503
echo  Durdurmak için bu pencerede Ctrl+C tuşlayın veya pencereyi kapatın.
echo.
if not "%SENTIMENTTR_NO_BROWSER%"=="1" start "" /b cmd /c "timeout /t 5 >nul & start "" http://localhost:8503"
".venv\Scripts\python.exe" -m streamlit run "src\sentimenttr\app\annotation_main.py" --server.port 8503 --server.address localhost --server.headless true --browser.gatherUsageStats false
endlocal
