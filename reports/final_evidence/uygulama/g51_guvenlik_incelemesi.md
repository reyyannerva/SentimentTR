# G51 — Orantılı yerel güvenlik incelemesi

Kapsam: yalnızca localhost'ta çalışan Streamlit prototipi. Dış hizmetlere test yapılmadı; dosyalar üçüncü taraf
tarayıcılara yüklenmedi; bilgisayarın güvenlik ayarları değiştirilmedi.

| Alan | İnceleme | Kanıt | Sonuç |
|---|---|---|---|
| Ağ yüzeyi | `--server.address localhost` (başlatıcı + denetim sunucusu) | `start_sentimenttr.bat` | Yalnızca yerel erişim |
| CSV formül enjeksiyonu | `=`, `+`, `-`, `@`, sekme, CR ile başlayan metin hücrelerine `'` eklenir (OWASP) | `services.safe_csv_bytes`; `tests/test_app.py::test_csv_export_neutralizes_spreadsheet_formulas`; G50 `formul_enjeksiyonu` (indirmede tehlikeli hücre 0) | Uygun |
| Yükleme sınırları | 5 MB, 2.000 satır, yalnız `.csv`; ikili/bozuk dosya anlaşılır hata | G50: 6 MB, 2.001 satır, ikili dosya, bozuk tırnak → hata | Uygun |
| Yüklenen dosya saklama | Bellekte işlenir, diske yazılmaz | `views/batch.py`, sayfa metni | Uygun |
| HTML/XSS | Kullanıcı metninden türeyen tüm `unsafe_allow_html` çıktıları `html.escape` ile kaçışlanır (not, kart, kelime vurgusu); yorum metni ve model etiketi dışı alanlar sabit metindir | `ui.py` satır 93–165; yeni test `test_user_text_is_html_escaped_in_word_highlights_and_notes`; G50 `html_icerik` | Uygun |
| Günlük gizliliği | `log_event` metin almaz; 64 karakterden uzun dizeler atılır; çağrı noktaları yalnız sayaç/kimlik geçirir | `.tmp/logs/sentimenttr_app.log` 626 satır, tanılama metinlerinden 0 eşleşme; `tests/test_app.py` (log_event secret testi) | Uygun |
| Veritabanı | Uygulama SQLite'ı `mode=ro` ile açar | `services.connect_readonly` | Uygun |
| Model bütünlüğü | Yıldız modeli hash doğrulamalı yüklenir; kalibrasyon model SHA'sına bağlı | `star_model.py`, `test_shipped_calibration_is_bound_to_model_hash_and_never_tested_on_test` | Uygun |
| Çevrimdışı | `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` başlatıcıda | `start_sentimenttr.bat` | Uygun |
| Bağımlılıklar | `pip check` temiz; yükseltme yapılmadı | temiz ortam testi | Uygun (CVE taraması yapılmadı — dış hizmet gerektirir) |
| Depo sırları | Sırlar/kişisel yol/ham veri izlenmiyor | `g55_yayin_manifesti.md` §1 | Uygun |

Yükleme boyutu iki katmanda sınırlanır: `.streamlit/config.toml` → `maxUploadSize = 5` (Streamlit yükleyicisi 5 MB üstünü
kabul etmez) ve `services.read_uploaded_csv` (5 MB üstü `BatchInputError`; servis düzeyinde G50'de 6 MB ile doğrulandı).
Not: `fileWatcherType = "none"` olduğundan kod değişiklikleri sunucu yeniden başlatılınca etkinleşir.
