@echo off
REM ==========================================================================
REM  SentimentTR yerel baslatici (Windows)
REM  Mevcut sanal ortami kullanir, on kosullari denetler, uygulamayi yalnizca
REM  bu bilgisayarda (http://localhost:8501) baslatir. Hicbir sey indirmez.
REM ==========================================================================
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title SentimentTR

echo.
echo  SentimentTR - Türkçe Müşteri Deneyimi ve Duygu Analitiği
echo  ---------------------------------------------------------

REM --- 1. Sanal ortam ---
if not exist ".venv\Scripts\python.exe" (
    echo  [HATA] Python sanal ortamı bulunamadı: .venv
    echo         Kurulum adımları için README.md dosyasındaki "Kurulum" bölümüne bakın.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -c "import streamlit, sentimenttr" 2>nul
if errorlevel 1 (
    echo  [HATA] Gerekli paketler yüklü değil.
    echo         Çalıştırın: .venv\Scripts\python.exe -m pip install -r requirements.txt -e .
    pause
    exit /b 1
)

REM --- 2. Yerel veri ve model dosyalari ---
if exist "artifacts\models\g092\T02\model\model.safetensors" (
    echo  [OK]    Nihai model bulundu: G092-T02 BERTurk
) else (
    if exist "artifacts\models\g091" (
        echo  [UYARI] Nihai BERTurk modeli bulunamadı. Uygulama, özeti doğrulanan hafif
        echo          klasik modelle G091-010 açılacak.
    ) else (
        echo  [UYARI] Model dosyaları bulunamadı. Tahmin sayfaları devre dışı kalacak.
        echo          docs\model_dosyalari.md belgesine bakın.
    )
)
if exist "data\database\reviews.db" (
    echo  [OK]    SQLite veritabanı bulundu.
) else (
    echo  [UYARI] data\database\reviews.db bulunamadı; veri seti ve ürün sayfaları sınırlı çalışacak.
)

REM --- 3. Gecici dosyalar ve onbellekler proje dizininde; cevrimdisi mod ---
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
set "HF_HOME=%~dp0.cache\huggingface"
set "TORCH_HOME=%~dp0.cache\torch"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
if not exist ".tmp" mkdir ".tmp"

REM --- 4. Port denetimi: ikinci bir sunucu baslatilmaz ---
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue) { exit 1 } else { exit 0 }"
if errorlevel 1 (
    echo  [BİLGİ] Uygulama zaten çalışıyor: http://localhost:8501
    start "" "http://localhost:8501"
    exit /b 0
)

echo.
echo  Uygulama başlatılıyor: http://localhost:8501
echo  İlk açılışta model yüklemesi birkaç saniye sürebilir.
echo  Durdurmak için bu pencerede Ctrl+C tuşlayın veya pencereyi kapatın.
echo.
if not "%SENTIMENTTR_NO_BROWSER%"=="1" start "" /b cmd /c "timeout /t 6 >nul & start "" http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run "src\sentimenttr\app\main.py" --server.port 8501 --server.address localhost --server.headless true --browser.gatherUsageStats false
if errorlevel 1 (
    echo.
    echo  [HATA] Uygulama beklenmedik biçimde sonlandı. Ayrıntılar: .tmp\logs\sentimenttr_app.log
    pause
)
endlocal
