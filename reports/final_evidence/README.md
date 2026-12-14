# Final kanıt dizini

Bu klasör, projedeki sayısal iddiaların kanıtlarını ve onları yeniden üreten komutları konu bazında toplar. Tüm sayılar
kayıtlı artefaktlardan veya salt okunur veritabanından üretilmiştir. Bu dosyaları üretirken yeni model eğitilmedi ve
test kümesinde ayar yapılmadı.

## 1. Konuya göre kanıtlar

| Konu | Bu klasörde | Depoda ayrıca |
|---|---|---|
| Literatür | `literatur/g53_literatur_kanit_haritasi.md` | `docs/literatur_incelemesi.md`, `reports/metrics/g31_literatur_karsilastirma.csv` |
| Veri kaynağı, lisans, etik | `veri/g40_veri_kaynagi_lisans_etik.md`, `veri/kaggle_lisans_dogrulamasi.json` | `docs/veri_sozlugu.md`, `docs/veri_kaynagi_ve_dogrulama.md` |
| ETL / Bronze–Silver–Gold / SQL | `sql/S1–S5.md`, `sql/sql_dogrulama.json`, `etl/g41_etl_yeniden_uretim.json`, `etl/diyagramlar/01–04` | `sql/final/*.sql`, `sql/schema.sql`, `docs/veri_mimarisi.md` |
| Temizleme, EDA, ön işleme | `eda_on_isleme/g43_on_isleme_ornekleri.md` (sentetik örnekler) | `reports/figures/eda/`, `reports/metrics/eda_*.csv` |
| Modeller, ablasyon, tohumlar | `degerlendirme/g45_metrik_tablolari.md` | `docs/model_secimi.md`, `docs/k2_kelime_karakter.md` |
| Değerlendirme ve sızıntı denetimi | `degerlendirme/g45_metrik_tablolari.md`, `degerlendirme/g44_sizinti_denetimi.json` | `reports/figures/g10/`, `reports/figures/g11/`, `docs/hata_analizi.md` |
| 224 deneylik envanter | `tum_deneyler_envanteri.csv`, `deney_kronolojisi.md` | `reports/data_centric_research/deney_kaydi.jsonl` |
| Nihai karşılaştırma ve seçim | `nihai_model_karsilastirmasi.csv`, `nihai_sinif_metrikleri.csv`, `nihai_model_secim_karari.md` | `reports/figures/final_g78/` |
| Başarısız yöntemler ve bulgular | `basarisiz_yontemler_ve_nedenleri.md`, `bilimsel_bulgular_ve_sinirlamalar.md` | `docs/g58_g70_veri_odakli_iyilestirme_raporu.md` |
| İnsan doğrulaması (60 kayıt; yalnız toplu sonuçlar) | `g81_insan_dogrulamasi.json`, `g81_uyum_ozeti.csv`, `g81_sinif_metrikleri.csv`, `g81_karisiklik_matrisleri.csv` | `docs/g81_etiketleme_analizi_ve_nihai_kapanis.md`, `reports/figures/final_g81/` |
| Uygulama kabulü ve güvenlik | `uygulama/` (tarayıcı kabulleri, tanılama özeti, güvenlik incelemesi, G83 kabul kaydı) | `reports/figures/uygulama_final/` |
| Korunan dosya özetleri | `g80_korunan_hashler.json`, `korunan_artefakt_hashleri_baslangic.sha256` | `scripts/g70_butunluk.py` |

Satır düzeyinde gerçek yorum içeren kanıtlar (maskeli hata örnekleri, insan etiketleme kuyrukları) depoda yoktur.
Bunlar yerelde tutulur ve aşağıdaki betiklerle yeniden üretilir.

## 2. Sonuçların doğru yorumlanması

| Hatalı ifade | Neden desteklenmiyor | Doğru ifade |
|---|---|---|
| "Model %92 doğrulukla başarılıdır" | Çoğunluk tabanı bile %89,6 doğruluk alır | Macro-F1 0,677 (GA 0,659–0,695); Nötr F1 0,36 |
| "Nötr sınıfı başarıyla tahmin edilir" | Nötr F1 0,36; Nötr yorumların %39'u Olumlu tahmin edilir | Nötr en zayıf sınıftır |
| "Model ironiyi anlar" | Sentetik tanılama örneklerinde ironi yanlış sınıflandı | İroni bilinen bir hata türüdür |
| "Karakter n-gram, kelime n-gram'dan iyidir" | Karşılaştırmada tersi gözlendi (tek bölme, anlamlılık testi yok) | Bu veride iyileşme gözlenmedi |
| "Etiketler müşteri memnuniyetinin gerçek ölçüsüdür" | Yıldızdan türetilmiş vekil etiket. İnsan doğrulamasında (n = 60, tek değerlendirici, yapay zekâ danışmanlı) yıldız ile insan etiketinin uyumu 0,733; 3★'da 0,25 | Yıldız tabanlı vekil etiket; orta yıldızlarda metinle sık çelişir |
| "Model yeni ürünlere genellenir" | Ürün düzeyinde ayrım yok (735 ürünün 703'ü eğitimde ve testte ortak) | Aynı ürün evreninde ölçüldü |
| "Test sonuçlarına göre iyileştirildi" | Test yalnız bir kez, seçimden sonra kullanıldı | Seçim validation ile yapıldı |
| "Kalibre güven testte doğrulandı" | Sıcaklık kalibrasyonu testte değerlendirilmedi | Validation'da seçildi |
| "0,6893 ± 0,0047 bir güven aralığıdır" | Bu değer, 3 tohumun standart sapmasıdır | 3 koşunun ortalaması ± standart sapması |
| "Bu veri setiyle yapılmış hakemli çalışmalardan daha iyiyiz" | Aynı veriyi kullanan hakemli çalışma bulunamadı | Doğrudan kıyas yok |
| "Veri tamamen anonimdir" | Yalnız desenli kişisel bilgiler (e-posta, URL, telefon) maskelendi | Tam anonimlik iddia edilmez |
| Deneysel 1–5 yıldız modelini ana sonuç gibi sunmak | Yalnız validation'da ölçüldü (QWK 0,775); test edilmedi | Deneysel özellik |

## 3. Yeniden üretim komutları

Aşağıdaki betikler eğitim gerektirmez. Kayıtlı model çıktılarından veya salt okunur veritabanından çalışırlar;
yerel veri ve model dosyaları gerekir.

```powershell
.\.venv\Scripts\python.exe scripts\run_final_sql.py            # 5 SQL sorgusu + bağımsız pandas doğrulaması
.\.venv\Scripts\python.exe scripts\etl_reproduction_g41.py     # ETL + bölmenin geçici kökte yeniden üretimi
.\.venv\Scripts\python.exe scripts\build_diagrams_g41.py       # mimari diyagramlar (PNG + SVG)
.\.venv\Scripts\python.exe scripts\preprocessing_examples_g43.py
.\.venv\Scripts\python.exe scripts\leakage_audit_g44.py        # veri sızıntısı denetimleri
.\.venv\Scripts\python.exe scripts\build_metric_tables_g45.py  # metrik, ablasyon ve tohum tabloları
.\.venv\Scripts\python.exe scripts\error_examples_g46.py       # maskeli gerçek test hataları (yerelde kalır)
.\.venv\Scripts\python.exe scripts\diagnostic_reviews_g49.py   # 55 sentetik tanılama örneği
.\.venv\Scripts\python.exe scripts\g63_etiket_kalitesi.py      # Confident Learning + insan inceleme kuyrukları
.\.venv\Scripts\python.exe scripts\g73_g75_meta_deneyler.py    # üst-düzey birleştiriciler + bootstrap/Holm
.\.venv\Scripts\python.exe scripts\g78_nihai_karsilastirma.py  # nihai karşılaştırma ve terfi denetimi
.\.venv\Scripts\python.exe scripts\g79_kanit_paketi.py         # deney envanteri + akademik grafikler
.\.venv\Scripts\python.exe scripts\g81_etiketleme_analizi.py   # insan doğrulaması: κ, P/R/F1
.\.venv\Scripts\python.exe scripts\g70_butunluk.py             # korunan artefakt bütünlüğü (14 denetim)
```
