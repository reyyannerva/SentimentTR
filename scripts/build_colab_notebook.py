"""G35 — `notebooks/05_ileri_model_optimizasyonu_colab.ipynb` defterini üretir (çıktısız).

Defter ince bir orkestrasyon katmanıdır: tüm mantık test edilmiş `sentimenttr.research` modüllerindedir; defter
yalnızca ortamı hazırlar, paketi doğrular, seçilen profili tek hücreden koşturur, sonuçları görselleştirir ve dışa aktarır.
Kullanım: python scripts/build_colab_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "05_ileri_model_optimizasyonu_colab.ipynb"
PACKAGE_MANIFEST = ROOT / "data" / "export" / "sentimenttr_g35_colab_paketi.manifest.json"


def cells(zip_sha: str) -> list:
    md, code = new_markdown_cell, new_code_cell
    return [
        md("""# 05 — İleri model optimizasyonu (Google Colab GPU)

**SentimentTR · G30–G36** · Türkçe ürün yorumlarında memnuniyet tahmini

> Bu defter **Colab GPU** üzerinde çalıştırılmak üzere hazırlanmıştır. Yerel bilgisayarda yalnızca küçük bir duman testi
> yapılmıştır (`reports/metrics/g35_duman_testi.json`); **bu defterle gerçek GPU eğitimi henüz yapılmamıştır.**

## 1. Proje tanıtımı

**Araştırma problemi.** Trendyol ürün yorumlarını yalnızca metne bakarak Olumsuz (1–2★), Nötr (3★) ve Olumlu (4–5★)
sınıflarına ayırmak. Dağıtımdaki model **G092-T02** (BERTurk, sınıf ağırlıklı CE): validation Macro-F1 0,692; özgün
bağımsız test Macro-F1 0,677 (Nötr F1 0,362). Asıl zayıflık **Nötr** sınıfıdır.

**Veri kısıtı (değiştirilemez).** Yalnızca projenin kendi Trendyol veri seti kullanılır. Dış veri, sentetik yorum, LLM
etiketi, etiket değiştirme, zor örnek silme ve doğrulama/test dağılımını dengeleme **yasaktır**. Eşleme sabittir:
1–2★ Olumsuz, 3★ Nötr, 4–5★ Olumlu. Örnekleme ve kayıp değişiklikleri **yalnızca eğitim** sırasında uygulanır.

**Araştırma hipotezleri.**
- H1 — Önsel düzeltmeli kayıplar (Balanced Softmax, Class-Balanced, Focal) Nötr duyarlılığını, Olumlu başarımını
  bozmadan artırabilir.
- H2 — Ilımlı eğitim örneklemesi (α = 0,5) tam dengeden (1:1:1) daha iyi bir kesinlik–duyarlılık dengesi verir.
- H3 — Daha büyük sözlüklü (BERTurk 128k) veya farklı ön eğitimli (ELECTRA) bir Türkçe kodlayıcı sınırı yükseltebilir.
- H4 — Hiyerarşik (önce Olumlu/değil) ve ordinal (CORAL yıldız yardımcısı) yapılar sınıfların sıralı doğasından yararlanır.
- H5 — Gürültüye dayanıklı eğitim (OOF şüpheli ağırlığı) çelişkili kalıp ifadelerin zararını azaltır.

**Deney aileleri.** A referans · B örnekleme · C kayıp · D düzenlileştirme · E kodlayıcı · F hiyerarşik · G ordinal/çok
görevli · H topluluk · I veri merkezli · J kontrollü birleşimler. Ayrıntı: `docs/g33_deney_protokolu.md`.

**Bilimsel değerlendirme kuralları.**
- Kontrol noktası seçimi yalnızca **dev** (train içi grup-ayrık %10) ile yapılır.
- Aday karşılaştırması **validation** ile yapılır; bu küme daha önce görüldüğü için sonuçlar *geliştirme sonucu*dur.
- **Özgün test bölümü pakette yoktur** ve bu defterde hiçbir koşulda kullanılmaz.
- Yükseltme ölçütleri deneylerden önce yazılmıştır: +0,01 Macro-F1, sınıf başına en çok 0,01 düşüş, dengeli doğruluk
  düşmemeli, Holm düzeltmeli grup-bootstrap kanıtı, dev tutarlılığı, kalibrasyon, gecikme ve boyut.
- Hiçbir aday ölçütleri sağlamazsa **G092-T02 korunur**. Defter dağıtımı değiştirmez.

**Beklenen sınırlılıklar.** Aynı metne farklı etiket verilen gruplar, metne bakan her modelin aşamayacağı bir hata tabanı
yaratır (R7/M6 analizi: validation Nötr duyarlılığı en fazla 0,908). Hedefler (Macro-F1 ≥ 0,73 vb.) *özlem* hedefleridir,
garanti değildir. Ücretsiz Colab belirli bir GPU'yu veya kesintisiz süreyi garanti etmez."""),
        md("""## Hızlı kullanım (öğrenci kılavuzu)

1. `Çalışma zamanı → Çalışma zamanı türünü değiştir → Donanım hızlandırıcı: T4 GPU` → Kaydet.
2. Bölüm 3'te `sentimenttr_g35_colab_paketi.zip` dosyasını yükleyin (bilgisayarınızdaki
   `data/export/` klasöründedir).
3. Bölüm 5'te `PROFIL` değerini seçin. İlk kez **`SMOKE_TEST`** ile başlayın (≈5 dk).
4. `Çalışma zamanı → Tümünü çalıştır`. Eğitim Bölüm 8'deki **tek hücrede** koşar.
5. Bağlantı koparsa: oturum hâlâ açıksa Bölüm 8'i tekrar çalıştırın; oturum sıfırlandıysa Drive kalıcılığını açtığınız
   durumda paketi yeniden yükleyip `PROFIL = "RESUME"` ile çalıştırın.
6. Bölüm 14 sonuç ZIP'ini indirir. Yerel projede: `python -m sentimenttr.research.result_import --zip <dosya>.zip`.

Ayrıntılı kılavuz: `docs/colab_calistirma_kilavuzu.md`."""),
        md("## 2. Ortam kurulumu\nGPU yoksa defter **durur**; uzun CPU eğitimine sessizce geçilmez."),
        code("""import os, sys, json, time, platform, subprocess
try:
    import torch
except ImportError:
    raise SystemExit("PyTorch bulunamadı. Colab'ın standart çalışma zamanını kullanın.")
if not torch.cuda.is_available():
    raise SystemExit("GPU bulunamadı! Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU seçip yeniden başlatın.")
props = torch.cuda.get_device_properties(0)
print("GPU          :", props.name, f"| bellek {props.total_memory / 1e9:.1f} GB | hesaplama {props.major}.{props.minor}")
print("CUDA / torch :", torch.version.cuda, "/", torch.__version__)
print("bf16 desteği :", torch.cuda.is_bf16_supported(), "→ karma duyarlılık:", "bf16" if props.major >= 8 else "fp16")
print("Python       :", platform.python_version())
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv"], check=False)"""),
        md("## 3. Güvenli veri aktarımı\nPaket yalnızca train + validation içerir (test yok, `review_id`/ürün adı/ham metin yok). "
           "Drive kullanımı **isteğe bağlıdır** ve sizin açık onayınızla (`DRIVE_KULLAN = True`) etkinleşir."),
        code(f"""import hashlib, zipfile, shutil
from pathlib import Path

DRIVE_KULLAN = False            # True: kontrol noktaları ve sonuçlar Google Drive'da kalıcı olur (yetki ister)
BEKLENEN_PAKET_SHA256 = "{zip_sha}"
PAKET_ZIP = Path("/content/sentimenttr_g35_colab_paketi.zip")
PAKET_DIZINI = Path("/content/sentimenttr_paket")

if DRIVE_KULLAN:
    from google.colab import drive
    drive.mount("/content/drive")
    KALICI = Path("/content/drive/MyDrive/SentimentTR_G35")
    KALICI.mkdir(parents=True, exist_ok=True)
    if (KALICI / PAKET_ZIP.name).exists() and not PAKET_ZIP.exists():
        shutil.copy(KALICI / PAKET_ZIP.name, PAKET_ZIP)
else:
    KALICI = Path("/content/sentimenttr_calisma")

if not PAKET_ZIP.exists():
    from google.colab import files
    print("sentimenttr_g35_colab_paketi.zip dosyasını seçin...")
    yuklenen = files.upload()
    ad = next(iter(yuklenen))
    Path(ad).rename(PAKET_ZIP)

sha = hashlib.sha256(PAKET_ZIP.read_bytes()).hexdigest()
print("Paket SHA-256:", sha)
if sha != BEKLENEN_PAKET_SHA256:
    raise SystemExit("Paket özeti beklenenle eşleşmiyor! Yerelde yeniden oluşturulan paketi ve bu defterin güncel "
                     "sürümünü birlikte kullanın (python scripts/build_colab_notebook.py).")
if DRIVE_KULLAN and not (KALICI / PAKET_ZIP.name).exists():
    shutil.copy(PAKET_ZIP, KALICI / PAKET_ZIP.name)
if PAKET_DIZINI.exists():
    shutil.rmtree(PAKET_DIZINI)
with zipfile.ZipFile(PAKET_ZIP) as z:
    z.extractall(PAKET_DIZINI)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(PAKET_DIZINI / "requirements-colab.txt")], check=True)
sys.path.insert(0, str(PAKET_DIZINI / "src"))
import transformers, sklearn
print("transformers", transformers.__version__, "| scikit-learn", sklearn.__version__)"""),
        md("## 4. Veri seti doğrulaması\nDosya SHA-256'ları, sütunlar, satır sayıları, etiket eşlemesi, sınıf dağılımı, "
           "eksik değer, bölümler arası grup/metin çakışması ve yakın tekrar riski denetlenir. Hata varsa defter durur."),
        code("""from sentimenttr.research import runner
try:
    rapor = runner.validate_package(PAKET_DIZINI)
except runner.DataIntegrityError as hata:
    raise SystemExit(f"Veri bütünlüğü hatası: {hata}")
print(json.dumps(rapor, ensure_ascii=False, indent=1))"""),
        md("""## 5. Merkezî deney yapılandırması
Yalnızca bu hücreyi değiştirmeniz yeterlidir.

| Profil | Amaç | Tahmini süre (T4, ölçümle güncellenir) |
|---|---|---|
| `SMOKE_TEST` (varsayılan) | Boru hattı denetimi; skorlar anlamsız | ≈5–10 dk |
| `QUICK_PILOT` | %35 alt küme, 2 epok, 12 deney — yalnızca kendi aralarında sıralama | ≈1,5–2 sa |
| `PRIORITY_EXPERIMENTS` | Tam veri, 3 epok, çekirdek 10 deney | ≈3–5 sa (birden çok oturum) |
| `FULL_TRAINING` | Aile J birleşimleri (önceki sonuçlardan otomatik) | ≈1 sa |
| `CONFIRMATION` | En iyi aday + A01 için tohum 43/44 | ≈1,5 sa |
| `RESUME` | Son profili kaldığı yerden sürdürür | — |"""),
        code("""from sentimenttr.research import experiments as ex
import pandas as pd

PROFIL = "SMOKE_TEST"          # SMOKE_TEST | QUICK_PILOT | PRIORITY_EXPERIMENTS | FULL_TRAINING | CONFIRMATION | RESUME
BUTCE_DK = None                # None = profil bütçesi; ör. 170 (oturum kapanmadan kontrol noktası alınır)
SADECE = None                  # ör. ["A01", "C05"] — profilden yalnızca bu deneyler
GENEL_DEGISIKLIK = {}          # ör. {"batch_size": 16, "grad_accum": 2} (bellek yetmezse)
CIKTI_KOKU = KALICI / "deneyler"
SEKIL_DIZINI = KALICI / "sekiller"

assert PROFIL in ex.PROFILES, f"Geçersiz profil: {PROFIL}"
print(ex.PROFILES[PROFIL]["description"])
tablo = pd.DataFrame([{"kimlik": c.experiment_id, "aile": c.family, "açıklama": c.description, "model": c.model_id,
                       "kayıp": c.loss, "örnekleme": f"{c.sampling} α={c.sampling_alpha}", "başlık": c.head,
                       "LR": c.learning_rate, "epok": c.max_epochs, "alt küme": c.train_fraction, "tohum": c.seed,
                       "geçerli": not ex.validate(c)} for c in ex.profile_configs(PROFIL if PROFIL != "RESUME" else "SMOKE_TEST",
                                                                                   runner.completed_results(CIKTI_KOKU) if CIKTI_KOKU.exists() else [])])
tablo"""),
        md("""## 6–7. Eğitim uygulaması ve GPU verimliliği

Kod `src/sentimenttr/research/` altındadır ve yerelde birim testleriyle doğrulanmıştır:

- `losses.py` (Aile C): ağırlıklı CE, Focal, Class-Balanced, CB-Focal, Balanced Softmax (≡ logit-ayarlı τ=1),
  logit-ayarlı τ, etiket yumuşatma, ordinal komşu yumuşatma, Generalized CE. Önseller **yalnızca eğitim** sayılarından.
- `sampling.py` (Aile B): q_c ∝ n_c^α hedefiyle ağırlıklı rastgele, çoğaltma, azaltma, hibrit, dinamik örnekleme;
  benzersiz kayıt ve tekrar istatistikleri raporlanır.
- `heads.py` (F, G): yumuşak olasılık birleştirmeli hiyerarşik başlık; CORAL ordinal yıldız başlığı.
- `runner.py`: dinamik dolgu + uzunluk kovalama, karma duyarlılık (Ampere+ GPU'da bf16, T4'te fp16 + GradScaler),
  gradyan biriktirme, gradyan kırpma, katman bazlı LR azaltımı, dondurma, OOM'da bellek boşaltıp gradyan kontrol
  noktalamasıyla tek yeniden deneme.

Aşağıdaki hücre gerçek veriyle **adım süresini ölçer** ve profil sürelerini bu ölçümden tahmin eder."""),
        code("""olcum = runner.benchmark(PAKET_DIZINI, steps=40)
print(json.dumps(olcum, ensure_ascii=False, indent=1))"""),
        md("""## 8–9. Otomatik deney yürütme, kontrol noktası ve devam ettirme

Tek hücre: profili okur → yapılandırmaları doğrular → **tamamlanmış uyumlu deneyleri atlar** → koşturur → hataları kaydedip
bağımsız deneylere devam eder → süre bütçesine uyar → sonuç tablosunu üretir.

**Saklama politikası:** her deneyde `latest/` (devam durumu: ağırlık, optimizer, scheduler, GradScaler, rastgelelik
durumları, epok/parti/adım, geçmiş; atomik yazılır) ve `best/` (yalnızca dev'de en iyi ağırlık). Deney bitince
`latest/` silinir. Uyumluluk imzası (yapılandırma + veri parmak izi) uyuşmazsa devam **reddedilir**."""),
        code("""import logging
CIKTI_KOKU.mkdir(parents=True, exist_ok=True)
gunluk = CIKTI_KOKU / "calisma_gunlugu.txt"
def log(mesaj):
    satir = f"{time.strftime('%H:%M:%S')} {mesaj}"
    print(satir, flush=True)
    with gunluk.open("a", encoding="utf-8") as f:
        f.write(satir + "\\n")

sonuc = runner.run_profile(PROFIL, PAKET_DIZINI, CIKTI_KOKU, budget_minutes=BUTCE_DK, only=SADECE,
                           config_overrides=GENEL_DEGISIKLIK, log=log)
sonuc"""),
        md("## 10. Tüm metrikler\nHer tamamlanmış deney için doğruluk, macro P/R/F1, weighted F1, dengeli doğruluk, sınıf "
           "bazlı P/R/F1/destek, en düşük sınıf F1, karışıklık matrisi, tahmin dağılımı, ECE/Brier/NLL/AURC (ham ve dev'de "
           "uydurulan sıcaklıkla), eğitim süresi, GPU belleği, model boyutu; çok görevlilerde yıldız metrikleri."),
        code("""sonuclar = runner.completed_results(CIKTI_KOKU)
satirlar = []
for r in sonuclar:
    v = r["metrics"]["validation"]
    satirlar.append({"deney": r["experiment_id"], "pilot": r["data"]["pilot_subset"], "doğruluk": v["accuracy"],
                     "macro_P": v["macro_precision"], "macro_R": v["macro_recall"], "macro_F1": v["macro_f1"],
                     "weighted_F1": v["weighted_f1"], "dengeli_doğruluk": v["balanced_accuracy"],
                     **{f"{c}_{m}": v["per_class"][c][m] for c in ["Olumsuz", "Nötr", "Olumlu"] for m in ("precision", "recall", "f1")},
                     "min_sınıf_F1": v["min_class_f1"], "ECE_ham": v["calibration_raw"]["ece_top_label"],
                     "ECE_sıcaklık": v["calibration_temperature"]["ece_top_label"], "Brier": v["calibration_raw"]["brier"],
                     "NLL": v["calibration_raw"]["nll"], "AURC": v["calibration_raw"]["aurc"],
                     "tahmin_dağılımı": v["predicted_distribution"], "eğitim_dk": r["training"]["train_seconds"] / 60,
                     "GPU_GB": r["training"]["gpu_peak_memory_gb"], "boyut_GB": r["model_size_gb"],
                     "QWK_yıldız": r["metrics"].get("stars_validation", {}).get("qwk")})
metrik_tablosu = pd.DataFrame(satirlar).round(4)
metrik_tablosu"""),
        md("## 11. Görselleştirmeler\nTürkçe, 200 dpi; F1 eksenleri 0'dan başlar; sınıf renkleri proje kimliğiyle aynıdır."),
        code("""from sentimenttr.research import figures
from IPython.display import Image, display
yollar = figures.all_figures(CIKTI_KOKU, SEKIL_DIZINI, counts=rapor["class_counts"])
for y in yollar[:12]:
    display(Image(filename=str(y)))"""),
        md("""## 12–13. İstatistiksel değerlendirme ve aday seçimi

- Eşleştirilmiş **grup-bootstrap** (aynı metin grubu birlikte örneklenir) Macro-F1 farkı ve %95 GA.
- Tek yönlü bootstrap p değerleri aday sayısı kadar karşılaştırma için **Holm** ile düzeltilir.
- Sınıf bazlı gerileme denetimi, dev tutarlılığı, kalibrasyon; CPU gecikmesi yerelde ölçülmeden aday uygun sayılmaz.
- Referans: aynı koşucuyla eğitilen **A01** (T02 tarifi). Pilot (alt küme) deneyler tam veri sonuçlarıyla
  karşılaştırılmaz ve seçime girmez.
- Bu hücre **ön** seçimdir; kesin karar yerelde `result_import` ile verilir. Dağıtım otomatik değişmez."""),
        code("""from sentimenttr.research import result_import, selection
frames = runner.load_frames(PAKET_DIZINI)
secim = result_import.compare(result_import.local_verified(CIKTI_KOKU), reps=2000, frames=frames)
print("Önerilen aday:", secim.get("recommended") or "yok — G092-T02 korunur")
for k, d in secim.get("decisions", {}).items():
    print(f"{k:28s} fark {d['bootstrap']['diff']:+.4f}  GA {d['bootstrap']['ci95']}  p_Holm {d['bootstrap']['p_holm']:.3f}  "
          f"uygun={d['eligible']}  red: {d['rejection_reasons']}")
print("Pareto-optimal:", secim.get("pareto_front"))
if secim.get("decisions"):
    figures.ci_forest(secim["decisions"], SEKIL_DIZINI, secim["reference"])"""),
        md("## 14. Sonuçların dışa aktarımı\nMetrikler, geçmiş, yapılandırmalar, dev/validation logitleri (metin yok), şekiller, "
           "ortam bilgisi ve SHA-256 manifesti tek ZIP'te. Ağırlıklar (safetensors) yalnızca seçilen deneyler için eklenir."),
        code("""AGIRLIK_EKLE = []   # ör. ["E01", "C05"] — boş: yalnızca önerilen aday + dev'de en iyi 2 deney
tam = [r for r in runner.completed_results(CIKTI_KOKU) if not r["data"]["pilot_subset"]]
otomatik = sorted(tam, key=lambda r: -r["metrics"]["dev"]["macro_f1"])[:2]
secilen = set(AGIRLIK_EKLE) | {r["experiment_id"] for r in otomatik} | ({secim["recommended"]} if secim.get("recommended") else set())
zip_yolu = KALICI / f"sentimenttr_g35_sonuclar_{time.strftime('%Y%m%d_%H%M')}.zip"
bilgi = runner.export_results(CIKTI_KOKU, zip_yolu, include_weights=sorted(secilen), figures_dir=SEKIL_DIZINI,
                              extra={"profile": PROFIL, "benchmark": olcum, "preliminary_selection": {
                                  k: v for k, v in secim.items() if k in ("recommended", "eligible", "pareto_front", "rejected")}})
print(json.dumps(bilgi, ensure_ascii=False, indent=1))
if not DRIVE_KULLAN:
    from google.colab import files
    files.download(str(zip_yolu))"""),
        md("""## 15. Kullanıcı talimatları

**Açma:** Colab → `Dosya → Not defteri yükle` → bu `.ipynb` dosyası.

**GPU seçme:** `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU`. Bölüm 2 GPU görmezse durur.

**Yüklenecek paket:** yerel projede `data/export/sentimenttr_g35_colab_paketi.zip` (yalnızca train + validation).

**Çalıştırma sırası:** Bölüm 2 → 3 → 4 → 5 (profil seçimi) → 6–7 (hız ölçümü) → 8 (eğitim) → 10 → 11 → 12–13 → 14.

**Önerilen sıra:** `SMOKE_TEST` → `QUICK_PILOT` → `PRIORITY_EXPERIMENTS` (gerekirse `BUTCE_DK = 170` ile birkaç oturumda,
her oturum sonunda Bölüm 14) → `FULL_TRAINING` → `CONFIRMATION`.

**İzleme:** Bölüm 8 her 100 adımda kayıp ve hız, her değerlendirmede dev Macro-F1 ve Nötr F1 yazar; günlük
`calisma_gunlugu.txt` dosyasındadır. Bellek: `!nvidia-smi`.

**Kopma sonrası devam:** Oturum açıksa Bölüm 8'i yeniden çalıştırın (tamamlananlar atlanır, yarım kalan `latest/`
kontrol noktasından sürer). Oturum sıfırlandıysa ve Drive kalıcılığı açıksa: Bölüm 2–5'i çalıştırın, `PROFIL = "RESUME"`
seçip Bölüm 8'i çalıştırın. Drive kapalıysa yerel diskteki kontrol noktaları oturumla birlikte silinir; uzun profillerde
`DRIVE_KULLAN = True` önerilir.

**İndirme:** Bölüm 14 ZIP'i indirir (Drive açıksa Drive'daki `SentimentTR_G35` klasörüne yazar).

**Yerel projeye alma:** ZIP'i bilgisayarınıza kaydedin ve proje klasöründe çalıştırın:
`.venv\\Scripts\\python.exe -m sentimenttr.research.result_import --zip <indirilen_zip_yolu>`.
Bu komut her dosyanın SHA-256'sını ve metrikleri yerel etiketlerle yeniden hesaplayarak doğrular, karşılaştırmayı
`reports/metrics/g36_colab_sonuclari.json` dosyasına yazar. **Dağıtımdaki model otomatik değişmez.**"""),
    ]


def build() -> Path:
    zip_sha = json.loads(PACKAGE_MANIFEST.read_text(encoding="utf-8"))["zip_sha256"]
    nb = new_notebook(cells=cells(zip_sha))
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                   "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}
    nbformat.validate(nb)
    OUT.write_text(nbformat.writes(nb), encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(build())
