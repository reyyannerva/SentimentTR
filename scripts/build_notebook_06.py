"""G37 — `notebooks/06_sentimenttr_advanced_research_colab.ipynb` defterini üretir (çıktısız).

Defter, test edilmiş `sentimenttr.lab` modüllerini (G37 Colab paketiyle gelir) kullanan, görünür bilimsel akışa sahip
bir araştırma defteridir: 40 bölüm, her önemli kod hücresinden önce Türkçe açıklama, LaTeX formüller.
05 defterine dokunulmaz.

Kullanım:  python scripts/build_notebook_06.py
Yerel doğrulama (küçük rastgele model, CPU, gerçek eğitim değildir):  python scripts/run_notebook_06_local.py
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "06_sentimenttr_advanced_research_colab.ipynb"
PACKAGE_MANIFEST = ROOT / "data" / "export" / "sentimenttr_g37_colab_paketi.manifest.json"

md, code = new_markdown_cell, new_code_cell


def cells(zip_sha: str) -> list:
    c: list = []
    add = c.append

    # ------------------------------------------------------------------------------------------------ kapak
    add(md(r"""# 06 — SentimentTR İleri NLP Araştırma Defteri (Google Colab GPU)

**Türkçe ürün yorumlarında memnuniyet tahmini · G37** · Trendyol Product Reviews and Ratings veri seti (yalnızca bu)

> **Durum bildirimi.** Bu defter Colab GPU'da çalıştırılmak üzere hazırlanmıştır. Yerelde yalnızca **küçük, rastgele
> başlatılmış bir model ile CPU duman testi** yapılmıştır (`reports/metrics/g37_duman_testi.json`); o testin skorları
> anlamsızdır. **Bu defterle henüz gerçek GPU eğitimi yapılmamıştır**; aşağıdaki tüm başarım sayıları ya önceki,
> belgelenmiş çalışmalardan (G092-T02) gelir ya da bu defter çalıştırıldığında üretilecektir.

**Hızlı başlangıç**
1. `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU` (varsa L4).
2. Bölüm 8'de `PROFIL` seçin — ilk kez **`SMOKE_TEST`** (≈10–20 dk).
3. `Çalışma zamanı → Tümünü çalıştır`. Bölüm 9 paketi (`sentimenttr_g37_colab_paketi.zip`) yüklemenizi ister.
4. Eğitim Bölüm 28'de koşar; bağlantı koparsa Bölüm 40'taki devam talimatlarını izleyin.
5. Bölüm 39 sonuç ZIP'ini üretir ve indirir. Yerelde: `python -m sentimenttr.lab.importer --zip <dosya>.zip`.

Ayrıntılı kılavuz: `docs/g37_colab_kilavuzu.md`."""))

    # ------------------------------------------------------------------------------------------------ 1–6
    add(md(r"""## 1. Araştırma problemi

Bir Trendyol ürün yorumunun **yalnızca metnine** bakarak müşterinin memnuniyetini üç sınıfta tahmin etmek:

| Yıldız | Sınıf |
|---|---|
| 1–2 ★ | Olumsuz |
| 3 ★ | Nötr |
| 4–5 ★ | Olumlu |

Eşleme sabittir ve değiştirilmez. Yıldız değeri **hiçbir modelde girdi değildir**; yalnızca hedef (ve sıralı yardımcı
görevlerde ikincil hedef) olarak kullanılır.

**Asıl zorluk.** Sınıflar çok dengesizdir (eğitimde Olumsuz %5,6 · Nötr %4,9 · Olumlu %89,6; dengesizlik oranı ≈18,5)
ve Nötr sınıfı dilsel olarak hem Olumlu hem Olumsuz ifadeler içerir. Dağıtımdaki model G092-T02'nin zayıf noktası Nötr'dür
(özgün test Nötr F1 = 0,362).

**Amaç.** Olumlu sınıfın başarımını ve genellemeyi koruyarak **güvenilir biçimde** Macro-F1'i, özellikle Nötr ve Olumsuz
F1'i artırmak. Burada "güvenilir", tek bir şanslı tohum veya validation'a uydurulmuş bir eşik değil; önceden yazılmış
ölçütlerle (Bölüm 6, 36, 39) desteklenen bir iyileşme demektir.

Ana metrik, sınıf frekansından bağımsız olduğu için Macro-F1'dir:

$$\mathrm{F1}_c = \frac{2\,P_c R_c}{P_c + R_c}, \qquad \text{Macro-F1} = \frac{1}{3}\sum_{c\in\{\text{Olumsuz},\,\text{Nötr},\,\text{Olumlu}\}} \mathrm{F1}_c$$"""))

    add(md(r"""## 2. Önceki çalışmaların özeti

Sayılar proje artefaktlarından doğrulanmıştır (G10, G092, G19–G22, G30–G36). Bu defter bunları **yeniden üretmez**;
karşılaştırma için referans olarak kullanır.

| Model / deney | Değerlendirme | Accuracy | Macro-F1 | Olumsuz F1 | Nötr F1 | Olumlu F1 |
|---|---|---|---|---|---|---|
| **G092-T02** (BERTurk, ağırlıklı CE p=0,5) | özgün test (bir kez, G10) | 0,9183 | 0,6773 | 0,7042 | 0,3617 | 0,9659 |
| G092-T02 | validation (geliştirme) | 0,9216 | 0,6922 | 0,7194 | 0,3905 | 0,9667 |
| G092-T02 | dev (train içi, grup-ayrık) | 0,9250 | 0,6939 | 0,7348 | 0,3792 | 0,9678 |
| G21 R43 / R44 (tohum kararlılığı) | validation | — | 0,6918 / 0,6838 | — | — | — |
| G21 çok görevli (5★ yardımcı) | validation | — | 0,695 | — | — | — |

**Önceden denenenler (yeniden önerilmez, ancak kontrollü karşılaştırmada A00 olarak bulunur):** TF-IDF + LR/SVM,
BERTurk sınıf ağırlıklı CE, focal / class-balanced / balanced-softmax (05 defteri tasarımı), post-hoc logit eşik
ayarı, sıcaklık ölçekleme, 5★ yardımcı görev, tohum topluluğu (G21).

**Önemli gözlemler.**
- T02'nin öğrenme eğrisinde en iyi dev Macro-F1 **son adımda** (6276/6279) — model 3 epokta henüz doymamış olabilir (E07).
- T02 *cased* bir kodlayıcıdır ama **küçük harfe çevrilmiş** metinle eğitildi; büyük harf bilgisi kayıtların ≈%57'sinde
  vardır (P01 hipotezi).
- Validation'da güveni ≥0,95 olan 231 hatadan 156'sı gerçek etiketi Nötr olan kayıtlardır (G32).

Ayrıntılı envanter: `docs/g37_deney_envanteri.md`."""))

    add(md(r"""## 3. Literatür bulguları

Doğrulama düzeyi açıkça belirtilir. **Bu çalışmada hiçbir makalenin tam metni okunamamıştır** (ajan/alt ajan kullanımı
yasak ve doğrudan sayfa okuma aracı yoktu); bilgiler arama sonucu özetlerinden, arXiv/yayıncı kayıtlarından ve resmi kod
depolarının açıklamalarından alınmıştır. Hiperparametre önerileri bu yüzden **başlangıç noktası** olarak kullanılır.

| Teknik | Kaynak | Bu defterde |
|---|---|---|
| LDAM + ertelenmiş yeniden ağırlıklandırma | Cao vd., NeurIPS 2019 (arXiv:1906.07413); resmi kod max_m = 0,5, s = 30 | C03, C10 |
| Symmetric CE | Wang vd., ICCV 2019 (arXiv:1908.06112) | C08 |
| Generalized CE | Zhang & Sabuncu, NeurIPS 2018 | C09 |
| Balanced Softmax (logit ayarlı kayıp kodda var, aday değil) | Ren vd. 2020; Menon vd. ICLR 2021 | C02 |
| SupCon | Khosla vd., NeurIPS 2020; ince ayarda CE+SCL: Gunel vd., ICLR 2021 (arXiv:2011.01403) | H01–H04 |
| CORN / CORAL sıralı regresyon | Shi, Cao, Raschka, Pattern Anal. Appl. 2023 (arXiv:2111.08851); Cao vd. 2020 | G01, G05, G06 |
| Etiket dağılımı öğrenmesi | Gao vd., IEEE TIP 26(6) 2017 | G02 |
| Belirsizlik tabanlı görev ağırlığı | Kendall, Gal, Cipolla, CVPR 2018 | G03 |
| R-Drop | Liang vd., NeurIPS 2021 (arXiv:2106.14448) | E04 |
| Multi-sample dropout | Inoue 2019 (arXiv:1905.09788) | E03 |
| İnce ayar kararlılığı (daha uzun eğitim, küçük LR) | Mosbach vd., ICLR 2021 (arXiv:2006.04884) | E07 |
| LLRD | Sun vd. 2019 (How to fine-tune BERT) | E01 |
| Veri haritası | Swayamdipta vd., EMNLP 2020 | I04, I05 |
| Güvenli öğrenme (confident learning) | Northcutt vd., JAIR 2021 | Bölüm 16 |
| TabiBERT (ModernBERT, Türkçe) | arXiv:2512.23065; model kartı Apache-2.0, ≈149M parametre | D03 |
| Yıldız–metin uyumsuzluğu | arXiv:1708.04968 (~%20 tutarsız); daha yeni çalışmalar Nötr'ü en zayıf sınıf olarak bildirir | Bölüm 17 |

Tam tablo ve doğrulama düzeyleri: `docs/g37_literatur_arastirmasi.md`, `reports/metrics/g37_literatur.csv`.
Bu veri setini (alpsencerzdemir/Trendyol) doğrudan kullanan hakemli bir yayın **doğrulanamamıştır**; bu yüzden
literatürle doğrudan sayı karşılaştırması yapılmaz."""))

    add(md(r"""## 4. Araştırma hipotezleri

Her hipotez bir deney ailesiyle sınanır ve **tek faktör** değiştirilerek A00 (T02 tarifi) ile karşılaştırılır.
Tablo, paketle gelen kayıt defterinden (`g37_registry.json`) üretilir — defter ile kod aynı kaynaktan beslenir."""))
    add(code(r"""# Hipotez tablosu, kayıt defterindeki tek kaynaktan (sentimenttr.lab.registry.HYPOTHESES) gelir.
# Bu hücre paket yüklendikten sonra (Bölüm 9) da yeniden çalıştırılabilir; ilk çalıştırmada paket henüz yoksa atlanır.
try:
    from sentimenttr.lab import registry as _r
    import pandas as pd
    display(pd.DataFrame(_r.HYPOTHESES, columns=["kod", "eksen", "hipotez", "dayanak"]))
except ImportError:
    print("Paket henüz yüklenmedi; hipotez tablosu Bölüm 27'de ayrıca gösterilir.")"""))

    add(md(r"""## 5. Veri kısıtları, gizlilik ve etik kurallar

**Zorunlu:** yalnızca projenin Trendyol veri seti. **Yasak:** başka veri seti, harici yorum, TRSAv1 ile eğitim, harici
etiketli veriyle aktarım öğrenmesi, sentetik yorum, geri çeviri ile yeni metin, LLM ile yeniden etiketleme, yıldız veya
etiket eşlemesini değiştirme, zor kayıtları silme, validation/test dağılımını dengeleme, testi eğitimde kullanma.

**İzin verilen (yalnızca eğitim sırasında, veri değişmeden):** örnekleme, sınıf/örnek ağırlıkları, kayıp fonksiyonu,
müfredat, sıralı/çok görevli hedefler, aynı metin grubunun **eğitim içi** ampirik dağılımından yumuşak hedef.

**Gizlilik.** Paketteki metinler e-posta/URL/telefon/@kullanıcı maskeli hâldedir; ürün adları yalnızca 12 haneli SHA-256
anahtarı olarak bulunur. Sonuç ZIP'i **hiçbir yorum metni içermez**. Google Drive yalnızca kullanıcı açıkça izin verirse
ve yalnızca sonuç/kontrol noktası için kullanılır; ham veri Drive'a kopyalanmaz.

**Test bölümü.** Özgün test (15.946 kayıt) G10'da bir kez kullanıldı; **pakette yoktur** ve bu defterde kullanılamaz."""))

    add(md(r"""## 6. Değerlendirme protokolü

| Küme | Kayıt | Kullanım |
|---|---|---|
| fit (train içi) | 66.968 | eğitim |
| dev (train içi, **grup-ayrık** %10) | 7.441 | kontrol noktası seçimi, erken durdurma, karar kuralı/sıcaklık/topluluk ağırlığı uydurma |
| validation | 15.949 | aday karşılaştırması — **daha önce görüldüğü için "geliştirme sonucu"**, bağımsız test değildir |
| özgün test | 15.946 | **kullanılmaz** (pakette yok) |

Kurallar:
1. Aynı metin grubundaki kayıtlar aynı kümede kalır (sızıntı yok); bootstrap da **grup** düzeyinde yapılır.
2. Pilotlar (fit'in sabit %35'i, 2 epok) yalnızca kendi aralarında ve **A00-P** ile karşılaştırılır; tam eğitimler A00 ve
   T02 ile. Farklı protokoller doğrudan karşılaştırılmaz (`delta_row` farklı bölümleri reddeder).
3. Eşik/ağırlık/sıcaklık **yalnızca dev'de** uydurulur, validation'da bir kez ölçülür.
4. Terfi ölçütleri (önceden kayıtlı, G33): validation Macro-F1 ≥ max(0,6922; T02) + 0,01; hiçbir sınıf F1'i 0,01'den
   fazla düşmez; dengeli doğruluk düşmez; grup-bootstrap %95 GA alt sınırı > 0 ve Holm düzeltmeli p < 0,05; dev ile
   tutarlı; ECE (sıcaklık sonrası) ≤ 0,05; CPU gecikmesi ≤ 60 ms; boyut ≤ 1,5 GB. **Ölçülmeyen ölçüt geçmiş sayılmaz.**
5. Hiçbir aday ölçütleri sağlamazsa **T02 korunur**. Defter dağıtımı değiştirmez.

Hedefler (garanti değildir): Accuracy 0,93/0,95 · Macro-F1 0,73/0,80 · BA 0,75/0,80 · Olumsuz F1 0,78/0,85 ·
Nötr F1 0,45–0,50/0,60 · Olumlu F1 ≥0,966/0,97. Bölüm 17'deki indirgenemez hata tabanı bu hedeflerin bir kısmının
metinden **ulaşılamaz** olabileceğini gösterir."""))

    # ------------------------------------------------------------------------------------------------ 7 ortam
    add(md(r"""## 7. Colab ortamı ve GPU denetimi

GPU yoksa eğitim **başlamaz** (eğitici uzun CPU eğitimini reddeder); analiz hücreleri yine çalışabilir. T4 → fp16
(GradScaler ile), L4/A100 → bf16 otomatik seçilir."""))
    add(code(r"""import os, sys, json, time, shutil, platform, subprocess, zipfile, hashlib, glob
from pathlib import Path

YEREL_TEST = os.environ.get("SENTIMENTTR_NB_YEREL_TEST") == "1"   # yalnız yerel kod yolu denetimi (küçük rastgele model)
COLAB = "google.colab" in sys.modules
try:
    import torch
except ImportError:
    raise SystemExit("PyTorch bulunamadı. Colab'ın standart çalışma zamanını kullanın.")

GPU = torch.cuda.is_available()
GPU_ADI, BF16 = None, False
print(f"Python {platform.python_version()} | torch {torch.__version__} | Colab: {COLAB} | yerel test: {YEREL_TEST}")
if GPU:
    p = torch.cuda.get_device_properties(0)
    GPU_ADI, BF16 = p.name, torch.cuda.is_bf16_supported()
    print(f"GPU: {p.name} | bellek {p.total_memory / 1e9:.1f} GB | hesaplama yeteneği {p.major}.{p.minor} | "
          f"BF16: {'var' if BF16 else 'yok → FP16 + GradScaler'}")
    try:
        print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,driver_version",
                              "--format=csv"], capture_output=True, text=True).stdout)
    except FileNotFoundError:
        pass
else:
    print("⚠ GPU bulunamadı. Eğitim hücresi çalışmayı reddedecek. Çalışma zamanı → T4 GPU seçin." if not YEREL_TEST
          else "Yerel test kipi: küçük rastgele model CPU'da (başarım kanıtı DEĞİLDİR).")
print(f"Boş disk (/): {shutil.disk_usage('/').free / 1e9:.1f} GB")"""))

    # ------------------------------------------------------------------------------------------------ 8 yapılandırma
    add(md(r"""## 8. Merkezi yapılandırma ve çalışma profilleri

Tek yapılandırma hücresi. Colab formları (sağdaki alanlar) değerleri değiştirir.

| Profil | İçerik |
|---|---|
| `SMOKE_TEST` | 10 kod yolu × 1 kısa koşu (fit'in %2'si). Boru hattı denetimi; skorlar anlamsız. |
| `QUICK_RESEARCH` | Öncelik 1–2 (24 aday + A00) pilot → en iyi 3 + A00 tam eğitim |
| `STANDARD_RESEARCH` | Öncelik 1–3 (44 aday + A00) pilot → en iyi 6 + A00 tam → 2 kontrollü birleşim |
| `EXTENDED_RESEARCH` | Tüm 53 aday + A00 pilot → en iyi 10 + A00 → 3 birleşim → en iyi aday ve A00 için tohum 43/44 |
| `FULL_CONFIRMATION` | Önceki araştırmanın en iyi adayı ve A00 için tohum 43/44/45 |
| `CUSTOM` | `CUSTOM_DENEYLER` listesi, seçilen aşamada |
| `RESUME` | Son profili, uyumlu kontrol noktaları ve tamamlanmış koşularla sürdürür |

Süre ve disk tahminleri Bölüm 11'de **bu GPU'da ölçülen** adım süresiyle güncellenir. Bütçe dolduğunda o anki koşu
kontrol noktasına yazılır ve durur; `RESUME` ile kaldığı yerden sürer."""))
    add(code(r"""# @title Yapılandırma { display-mode: "form" }
PROFIL = "SMOKE_TEST"  # @param ["SMOKE_TEST", "QUICK_RESEARCH", "STANDARD_RESEARCH", "EXTENDED_RESEARCH", "FULL_CONFIRMATION", "CUSTOM", "RESUME"]
BUTCE_DK = 0  # @param {type:"integer"}
CUSTOM_DENEYLER = "A00,C03,G01"  # @param {type:"string"}
CUSTOM_ASAMA = "pilot"  # @param ["pilot", "full"]
EGITIMI_BASLAT = True  # @param {type:"boolean"}
DRIVE_KULLAN = False  # @param {type:"boolean"}
AGIRLIK_DISA_AKTAR = "en_iyi"  # @param ["hiçbiri", "en_iyi", "tümü"]
DEVAM_NOKTALARINI_DISA_AKTAR = False  # @param {type:"boolean"}
ORNEK_METIN_GOSTER = False  # @param {type:"boolean"}

PAKET_ZIP = "sentimenttr_g37_colab_paketi.zip"
BEKLENEN_SHA256 = "__ZIP_SHA__"
BASE = Path("/content") if COLAB else Path(os.environ.get("SENTIMENTTR_NB_BASE", ".")).resolve()
PAKET_DIR = BASE / "g37_paket"
OUT_ROOT = BASE / "g37_sonuclar"          # Drive açılırsa Bölüm 10'da değişir
FIG = BASE / "g37_figurler"
CUSTOM_LISTE = [s.strip() for s in CUSTOM_DENEYLER.split(",") if s.strip()]
assert PROFIL in {"SMOKE_TEST", "QUICK_RESEARCH", "STANDARD_RESEARCH", "EXTENDED_RESEARCH", "FULL_CONFIRMATION",
                  "CUSTOM", "RESUME"}, PROFIL
print(f"Profil: {PROFIL} | bütçe: {BUTCE_DK or 'profil varsayılanı'} dk | çıktı: {OUT_ROOT}")"""))

    # ------------------------------------------------------------------------------------------------ 9 paket
    add(md(r"""## 9. Eğitim paketinin yüklenmesi ve SHA-256 doğrulaması

Paket bilgisayarınızda `data/export/sentimenttr_g37_colab_paketi.zip` konumundadır. Hücre ZIP'in SHA-256 özetini
beklenen değerle karşılaştırır; uyuşmazsa **durur**. Ardından paket içi manifest (her dosyanın özeti), test bölümünün
yokluğu, etiket eşlemesi, bölüm çakışması ve metin görünümlerinin hizası denetlenir."""))
    add(code(r"""def sha256_dosya(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()

zip_yolu = Path(os.environ.get("SENTIMENTTR_NB_ZIP", BASE / PAKET_ZIP))
if not zip_yolu.exists() and COLAB:
    from google.colab import files
    print(f"Lütfen {PAKET_ZIP} dosyasını seçin…")
    for ad in files.upload():
        shutil.move(ad, BASE / PAKET_ZIP)
    zip_yolu = BASE / PAKET_ZIP
if not zip_yolu.exists():
    raise FileNotFoundError(f"{zip_yolu} bulunamadı.")
ozet = sha256_dosya(zip_yolu)
if ozet != BEKLENEN_SHA256:
    raise RuntimeError(f"SHA-256 uyuşmazlığı: {ozet} ≠ {BEKLENEN_SHA256}. Doğru paketi yükleyin "
                       "(paket yeniden üretildiyse defteri de yeniden üretin).")
print("✔ ZIP SHA-256 doğrulandı:", ozet)
if PAKET_DIR.exists():
    shutil.rmtree(PAKET_DIR)
with zipfile.ZipFile(zip_yolu) as z:
    for ad in z.namelist():
        if ad.startswith(("/", "\\")) or ".." in Path(ad).parts:
            raise RuntimeError(f"Güvensiz yol: {ad}")
    z.extractall(PAKET_DIR)
sys.path.insert(0, str(PAKET_DIR / "src"))

import transformers
from packaging.version import Version
if Version(transformers.__version__) < Version("4.48"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(PAKET_DIR / "requirements-colab.txt")], check=True)
    raise SystemExit("transformers güncellendi → Çalışma zamanı → Oturumu yeniden başlat, sonra tümünü çalıştırın.")

import numpy as np, pandas as pd
import matplotlib
matplotlib.rcParams["figure.max_open_warning"] = 0
from IPython.display import display, Image, Markdown
from sentimenttr.lab import (balancing, data_research, decision, figures, importer, metrics, objectives,
                             registry, textviews, trainer)
from sentimenttr.lab.model import ModelSpec, build_model, log_proba3

frames, paket_raporu, VERI_FP = trainer.load_package(PAKET_DIR)
REF = json.loads((PAKET_DIR / "reference" / "t02_reference.json").read_text(encoding="utf-8"))
print("✔ Paket doğrulandı:", {k: len(v) for k, v in frames.items()}, "| veri parmak izi", VERI_FP[:12])
print("Bölüm çakışmaları:", paket_raporu["overlaps"])
FIG.mkdir(parents=True, exist_ok=True)

def goster(yol, genislik=900):
    display(Image(filename=str(yol), width=genislik))"""))

    # ------------------------------------------------------------------------------------------------ 10 drive
    add(md(r"""## 10. Google Drive kalıcılığı (isteğe bağlı, kullanıcı onayıyla)

`/content` **çalışma zamanı silindiğinde kaybolur** (bağlantı kopması, 12 saat sınırı, boşta kalma). Kontrol noktalarının
oturumlar arası kalması için `DRIVE_KULLAN = True` yapın; Colab sizden Drive erişim izni ister. Drive'a yalnızca sonuç
klasörü (`MyDrive/sentimenttr_g37/sonuclar`) yazılır: metrikler, logitler, kontrol noktaları, en iyi ağırlıklar.
**Paket ve yorum metinleri Drive'a kopyalanmaz.** Drive'da yer: SMOKE ≈1,5 GB, QUICK ≈4 GB, STANDARD ≈7 GB,
EXTENDED ≈12 GB (pilot ağırlıkları silinir; tam eğitimlerin en iyi ağırlığı ≈0,45 GB)."""))
    add(code(r"""if DRIVE_KULLAN:
    if not COLAB:
        raise RuntimeError("Drive yalnız Colab'da bağlanabilir.")
    from google.colab import drive
    drive.mount("/content/drive")
    OUT_ROOT = Path("/content/drive/MyDrive/sentimenttr_g37/sonuclar")
    FIG = Path("/content/drive/MyDrive/sentimenttr_g37/figurler")
    FIG.mkdir(parents=True, exist_ok=True)
    print("Sonuçlar Drive'a yazılacak:", OUT_ROOT)
else:
    print("Drive kapalı. Sonuçlar", OUT_ROOT, "altında; çalışma zamanı silinirse kaybolur → Bölüm 39'da ZIP'i indirin.")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
onceki = [r["experiment_id"] for r in trainer.load_records(OUT_ROOT)]
print(f"Bu klasörde önceden tamamlanmış/başarısız {len(onceki)} koşu var:", onceki[:20])"""))

    # ------------------------------------------------------------------------------------------------ 11 benchmark
    add(md(r"""## 11. GPU hız ölçümü ve bütçe tahmini

Önce ölçülür, sonra planlanır: A00 mimarisiyle (BERTurk, parti 32, max_len 72, karışık duyarlık) 25 gerçek eğitim adımı
ve bir değerlendirme geçişi zamanlanır. Profil süreleri bu ölçüme göre yeniden hesaplanır. Ölçüm yoksa 0,09 sn/adım
varsayımı kullanılır (**ölçülmemiş** varsayım, T4 için tahmindir)."""))
    add(code(r"""SN_ADIM = 0.09   # varsayılan (ölçülmemiş)
olcum = None
if GPU and not YEREL_TEST:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(registry.BERTURK, revision=registry.BERTURK_REV)
    spec = ModelSpec(model_id=registry.BERTURK, model_revision=registry.BERTURK_REV)
    model, _ = build_model(spec)
    model.cuda().train()
    prec = trainer.resolve_precision("auto", torch.device("cuda"))
    amp = torch.bfloat16 if prec == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=prec == "fp16")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    metin = frames["fit"]["text"].sample(32 * 30, random_state=0).tolist()
    enc = tok(metin, truncation=True, max_length=72)["input_ids"]
    sureler = []
    for i in range(30):
        ids, mask = trainer._pad(enc[i * 32:(i + 1) * 32], tok.pad_token_id)
        torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast("cuda", dtype=amp):
            out = model(ids.cuda(), mask.cuda())
            loss = out["out3"][0].float().logsumexp(-1).mean()
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); sureler.append(time.time() - t0)
    SN_ADIM = float(np.median(sureler[5:]))
    model.eval(); t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=amp):
        for i in range(0, len(enc), 256):
            ids, mask = trainer._pad(enc[i:i + 256], tok.pad_token_id); model(ids.cuda(), mask.cuda())
    torch.cuda.synchronize()
    olcum = {"gpu": GPU_ADI, "duyarlik": prec, "sn_adim": round(SN_ADIM, 4),
             "tepe_bellek_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
             "degerlendirme_metin_sn": round(len(enc) / (time.time() - t0))}
    del model, opt; trainer.free_gpu()
    (OUT_ROOT / "gpu_olcumu.json").write_text(json.dumps(olcum, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Ölçüm:", olcum)
else:
    print("GPU ölçümü yapılmadı (GPU yok veya yerel test); 0,09 sn/adım VARSAYIMI kullanılıyor.")
tablo = pd.DataFrame(registry.profile_table(sec_per_step=SN_ADIM))
display(tablo)
print("Tam eğitim (3 epok = 6279 adım) tahmini:", round(6279 * SN_ADIM / 60, 1), "dk + değerlendirme")"""))

    # ------------------------------------------------------------------------------------------------ 12–18 veri
    add(md(r"""## 12. Veri setine genel bakış ve sınıf dağılımı

Sınıf ve yıldız dağılımı her bölüm için ayrı gösterilir. Dengesizlik oranı $\rho = n_{\max}/n_{\min}$; normalize
entropi $H(p)/\log 3$ (1 = tam denge)."""))
    add(code(r"""tablolar = data_research.distribution_tables(frames)
display(tablolar["sinif"]); display(tablolar["yildiz"])
print("Dengesizlik (fit):", data_research.imbalance_summary(frames["fit"]["label_id"].to_numpy()))
goster(figures.class_distribution(tablolar["sinif"], FIG))
goster(figures.star_distribution(tablolar["yildiz"], FIG))
urun = data_research.product_summary(pd.concat([frames["fit"], frames["dev"]]))
print("Ürün özeti (fit+dev, anonim anahtar):", urun)"""))

    add(md(r"""## 13. Metin uzunluğu ve token analizi

Kelime ve BERTurk token uzunlukları. `max_len = 72` ile kesilen kayıt oranı ölçülür (T02: %0,66 fit; 128'de %0).
E05 deneyi 128 tokeni sınar. Uzunluk sınıfa göre farklıysa kesme Nötr'ü (daha uzun, karışık yorumlar) orantısız
etkileyebilir."""))
    add(code(r"""from transformers import AutoTokenizer
TOKENIZER_KAYNAK = registry.BERTURK if not YEREL_TEST else os.environ["SENTIMENTTR_NB_TOKENIZER"]
tok = AutoTokenizer.from_pretrained(TOKENIZER_KAYNAK, **({"revision": registry.BERTURK_REV} if not YEREL_TEST else {}))
uzunluk = {}
for gorunum in ("clean_lower", "cased_masked"):
    n = np.array([len(x) for x in tok(frames["fit"][gorunum].tolist(), add_special_tokens=True)["input_ids"]])
    uzunluk[gorunum] = n
    print(f"{gorunum:12s} medyan {np.median(n):.0f} | p95 {np.percentile(n, 95):.0f} | p99 {np.percentile(n, 99):.0f} | "
          f"maks {n.max()} | >72: %{100 * (n > 72).mean():.2f} | >128: %{100 * (n > 128).mean():.3f}")
display(data_research.length_table(frames["fit"], token_lengths=uzunluk["clean_lower"]))
goster(figures.length_by_class(frames["fit"], uzunluk["clean_lower"], FIG))"""))

    add(md(r"""## 14. Tekrar eden ve çelişkili metinler

Aynı temizlenmiş metin (metin grubu) birden çok yıldızla etiketlenmiş olabilir ("güzel", "teşekkürler" gibi kalıplar).
Grup içi etiket entropisi
$$H_g = -\sum_{c} \hat p_{g,c} \log_2 \hat p_{g,c}$$
sıfırdan büyükse grup **çelişkilidir**. Gruplar bölümler arasında ayrıktır (sızıntı yok)."""))
    add(code(r"""for ad in ("fit", "val"):
    print(ad, json.dumps(data_research.conflict_summary(frames[ad]), ensure_ascii=False)[:900])
gruplar = data_research.group_label_table(frames["fit"])
display(gruplar.sort_values("n", ascending=False).head(10).drop(columns=[c for c in ("text",) if c in gruplar]))
goster(figures.conflict_entropy(gruplar, FIG))"""))

    add(md(r"""## 15. Nötr sınıfın dilsel örüntüleri

Düzenli ifade tabanlı **sezgisel** işaretler (insan etiketi değildir): zıtlık bağlacı (*ama, fakat, ancak*), olumsuzlama
(*değil, -ma/-me*), kararsızlık (*idare eder, fena değil, eh işte*), beklenti karşılaştırması, kargo/hizmet, ürün
özelliği, emoji, harf uzatma, ironi işareti. Her örüntü için sınıf payı (Wilson %95 GA) ve Nötr kaldıracı
$$\text{lift}_{\text{Nötr}} = \frac{P(\text{Nötr}\mid \text{örüntü})}{P(\text{Nötr})}.$$"""))
    add(code(r"""yaygin = data_research.pattern_prevalence(frames["fit"])
display(yaygin)
goster(figures.pattern_lift(yaygin, FIG))"""))

    add(md(r"""## 16. Etiket gürültüsü analizi (sınıf-dışı OOF ve güvenli öğrenme)

Paket, fit kümesi için **5 katlı grup-ayrık** klasik modelin (TF-IDF + dengeli LR) sınıf-dışı (OOF) olasılıklarını içerir.
Güvenli öğrenme (Northcutt vd. 2021) sınıf başına eşik $t_c = \mathbb{E}[\hat p_c \mid y=c]$ ile ortak sayım matrisini
$C_{\tilde y, y^*}$ tahmin eder. İşaretlenen kayıtlar **silinmez**; yalnızca I02/I03 deneylerinde ağırlık veya hedef
yumuşatma için sinyal olur ve etkisi sınıf bazında raporlanır (Nötr'ü bastırmamalıdır)."""))
    add(code(r"""fit = frames["fit"]
oof = fit[["oof_p0", "oof_p1", "oof_p2"]].to_numpy()
cl = data_research.confident_learning(fit["label_id"].to_numpy(), oof)
print("Sınıf eşikleri t_c:", np.round(cl["thresholds"], 4).tolist())
print("Ortak sayım matrisi (satır: verilen etiket, sütun: tahmini gerçek):")
display(pd.DataFrame(np.asarray(cl["joint"]), index=metrics.CLASSES, columns=metrics.CLASSES))
print("İşaretlenen oran (sınıf bazında):", cl["flag_rate_by_class"], "| toplam işaretli:", int(cl["flagged"].sum()))
print("OOF klasik model fit Macro-F1:", round(decision.macro_f1(fit["label_id"], oof.argmax(1)), 4))"""))

    add(md(r"""## 17. Yıldız–metin uyumsuzluğu ve indirgenemez hata tabanı

Aynı metne farklı etiketler verilmişse metne bakan **hiçbir** model hepsini doğru bilemez. Her grup için en iyi tahmin
çoğunluk etiketidir; buradan sınıf başına **ulaşılabilir en yüksek duyarlılık** (kâhin üst sınırı) hesaplanır. Ayrıca
sezgisel uyumsuzluk göstergeleri: yalnız olumlu ipucu taşıyan 1–2★ yorumlar, yalnız olumsuz ipucu taşıyan 4–5★ yorumlar."""))
    add(code(r"""for ad in ("fit", "val"):
    print(ad, data_research.irreducible_error_floor(frames[ad]))
print("Uyumsuzluk göstergeleri (fit):", data_research.star_text_mismatch(frames["fit"]))
st = data_research.empirical_soft_targets(frames["fit"])
print("Yumuşak hedefi değişen fit kaydı (I01):", int((st.max(1) < 1).sum()))"""))

    add(md(r"""## 18. Ön işleme görünümleri ve ablasyon tasarımı

T02 küçük harfe çevrilmiş `clean_text` ile eğitildi; BERTurk ise *cased* bir modeldir. Dört görünüm (hepsi aynı
gizlilik maskeleriyle) karşılaştırılır:

| Görünüm | Açıklama | Deney |
|---|---|---|
| `clean_lower` | T02 girdisi (NFC + Türkçe küçük harf + maskeler) | A00 |
| `cased_masked` | Büyük/küçük harf korunur, aynı maskeler | P01 |
| `classic_aggressive` | Noktalama/emoji/maske belirteçleri silinir (klasik model girdisi) | P02 |
| `normalized_repeats` | Cased + 3+ tekrar eden karakter 2'ye indirilir ("çoook" → "çook") | P03 |

Denetim: tüm kayıtlarda `turkish_lower(cased_masked) == clean_lower` (paket üretiminde doğrulandı)."""))
    add(code(r"""ozet = textviews.view_change_summary({g: frames["fit"][g].tolist() for g in textviews.VIEWS})
display(pd.DataFrame(ozet).T)
esit = (frames["fit"]["cased_masked"].map(textviews.turkish_lower) == frames["fit"]["clean_lower"]).mean()
print(f"turkish_lower(cased) == clean_lower oranı: {esit:.4f}")"""))

    # ------------------------------------------------------------------------------------------------ 19–26 yöntemler
    add(md(r"""## 19. Dengeleme stratejileri (yalnızca eğitim)

Hedef dağılım $q$ ya açıkça verilir (70/15/15, 60/20/20, 50/25/25, eşit) ya da güç kuralıyla
$q_c \propto n_c^{\alpha}$ ($\alpha=1$ özgün, $\alpha=0$ eşit). Yöntemler: hibrit (epok boyu sabit, azınlık tekrarlanır,
çoğunluk alt örneklenir), aşırı örnekleme, alt örnekleme, ağırlıklı rastgele örnekleme ($w_i = q_{y_i}/n_{y_i}$),
sınıf-farkında partiler (her partide kota) ve **ertelenmiş** örnekleme (DRS: ilk epok özgün dağılım).
Raporlanan: etkin dağılım, epok başına kayıt, benzersiz görülen kayıt, en yüksek tekrar. Örnekleme yapan deneylerde sınıf
ağırlığı kapatılır (çift düzeltme kayıt defterinde reddedilir)."""))
    add(code(r"""hedefler = balancing.describe_targets(np.bincount(frames["fit"]["label_id"], minlength=3))
display(pd.DataFrame(hedefler))
goster(figures.target_distributions(hedefler, FIG))
y_fit = frames["fit"]["label_id"].to_numpy()
satirlar = []
for yontem, hedef in [("hybrid", [0.2, 0.2, 0.6]), ("undersample", [0.2, 0.2, 0.6]), ("oversample", [0.2, 0.2, 0.6]),
                      ("weighted_random", [0.2, 0.2, 0.6]), ("class_aware", [0.2, 0.2, 0.6]), ("hybrid", None)]:
    s = balancing.plan_epoch(y_fit, balancing.BalanceSpec(yontem, hedef, alpha=0.5), 32, seed=42, epoch=0).stats
    satirlar.append({"yöntem": yontem, "hedef": s["target"], "etkin": s["effective_distribution"],
                     "epok_kaydı": s["epoch_records"], "benzersiz_pay": s["unique_share"],
                     "Nötr_maks_tekrar": s["per_class"]["1"]["max_repetition"],
                     "parti_başı_min": s["min_per_batch_by_class"]})
display(pd.DataFrame(satirlar))"""))

    add(md(r"""## 20. Kayıp fonksiyonları: formüller, kaynaklar ve gradyan denetimi

$z$ logit, $p=\mathrm{softmax}(z)$, $y$ gerçek sınıf, $n_c$ sınıf sayısı, $\pi_c = n_c/N$.

| Kayıp | Formül | Kaynak | Risk |
|---|---|---|---|
| Ağırlıklı CE (A00) | $\ell = -w_y \log p_y$, $w_c \propto n_c^{-0.5}$ | — (T02) | Olumlu kesinliği |
| Focal | $-(1-p_y)^{\gamma}\log p_y$ | Lin vd. 2017 | kalibrasyon |
| Class-balanced | $w_c = \frac{1-\beta}{1-\beta^{n_c}}$ | Cui vd. 2019 | aşırı ağırlık |
| Balanced Softmax | $-\log \frac{\pi_y e^{z_y}}{\sum_k \pi_k e^{z_k}}$ | Ren vd. 2020 | — |
| Logit ayarlı | $-\log \frac{e^{z_y + \tau\log\pi_y}}{\sum_k e^{z_k+\tau\log\pi_k}}$ | Menon vd. 2021 | τ seçimi |
| LDAM | $-\log \frac{e^{s(\cos\theta_y - \Delta_y)}}{e^{s(\cos\theta_y-\Delta_y)} + \sum_{k\ne y} e^{s\cos\theta_k}}$, $\Delta_c \propto n_c^{-1/4}$ | Cao vd. 2019 | kosinüs başlık gerekir |
| GCE | $\frac{1-p_y^{q}}{q}$ | Zhang & Sabuncu 2018 | yavaş öğrenme |
| SCE | $\alpha\,\mathrm{CE} + \beta\,(-A)(1-p_y)$ | Wang vd. 2019 | α/β veri setine özgü |
| Yumuşak hedef | $-\sum_c t_c \log p_c$, $t = (1-\lambda)e_y + \lambda \hat d_{g}$ | proje önerisi (eğitim içi grup dağılımı) | Nötr'ü sulandırma |
| Etiket yumuşatma | $t = (1-\epsilon)e_y + \epsilon/K$ | Szegedy vd. 2016; Müller vd. 2019 | — |

DRW (ertelenmiş yeniden ağırlıklandırma): ağırlıklar eğitimin son %33'ünde açılır. Aşağıdaki hücre her kaybın analitik
gradyanını **merkezi sonlu farkla** (float64) karşılaştırır ve kaybı doğru sınıf olasılığının fonksiyonu olarak çizer."""))
    add(code(r"""import matplotlib.pyplot as plt
counts = np.bincount(frames["fit"]["label_id"], minlength=3)
prior = objectives.prior_tensor(counts).double()
marj = torch.tensor(objectives.ldam_margins(counts), dtype=torch.float64)
g = torch.Generator().manual_seed(0)
z = torch.randn(32, 3, generator=g, dtype=torch.float64) * 2
y = torch.randint(0, 3, (32,), generator=g)
yumusak = torch.softmax(torch.randn(32, 3, generator=g, dtype=torch.float64), -1)
satir = []
for ad in ["ce", "focal", "balanced_softmax", "logit_adjusted", "ldam", "label_smoothing", "gce", "sce", "soft_target"]:
    sp = objectives.LossSpec(ad)
    f = lambda x, sp=sp: objectives.per_sample_loss(sp, x, y, prior=prior, margins=marj, soft_targets=yumusak).mean()
    satir.append({"kayıp": ad, "değer": round(f(z).item(), 4),
                  "göreli_gradyan_hatası": f"{objectives.numerical_gradient_check(f, z):.1e}"})
display(pd.DataFrame(satir))
print("LDAM marjları (Olumsuz, Nötr, Olumlu):", np.round(objectives.ldam_margins(counts), 3),
      "| log-önsel:", np.round(np.log(counts / counts.sum()), 3))
p = np.linspace(0.02, 0.98, 60)
zz = torch.tensor(np.stack([np.log(p), np.log((1 - p) / 2), np.log((1 - p) / 2)], 1))
yy = torch.zeros(len(p), dtype=torch.long)
fig, ax = plt.subplots(figsize=(7, 4))
for ad, renk in zip(["ce", "focal", "gce", "sce", "label_smoothing"], figures.OKABE_ITO):
    ax.plot(p, objectives.per_sample_loss(objectives.LossSpec(ad), zz, yy).numpy(), label=ad, color=renk)
ax.set_xlabel("doğru sınıf olasılığı $p_y$"); ax.set_ylabel("kayıp"); ax.set_title("Kayıp – güven ilişkisi")
ax.legend(); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(FIG / "20_kayip_egrileri.png", dpi=150); plt.show()"""))

    add(md(r"""## 21. Kodlayıcı seçenekleri

En az bir **gerçekten farklı** kodlayıcı pilotu zorunludur. Öncelik: TabiBERT (ModernBERT mimarisi, Türkçe, 8k bağlam;
D03 öncelik 1). Sentiment için ince ayarlanmış dış modeller ana aday değildir (dış etiketli veri yasağı). Lisans ve boyut
model kartlarından alınmıştır; CPU gecikmesi içe aktarmada yerelde ölçülür."""))
    add(code(r"""display(pd.DataFrame(registry.ENCODER_CARDS))
display(pd.DataFrame([{"deney": e["config"].experiment_id, "model": e["config"].model_id, "lr": e["config"].learning_rate,
                       "havuzlama": e["config"].pooling, "öncelik": e["priority"], "açıklama": e["config"].description}
                      for e in registry.REGISTRY if e["config"].family == "D"]))"""))

    add(md(r"""## 22. İnce ayar stratejileri

AdamW, ısınma %6, doğrusal azalma, ağırlık azaltımı 0,01, gradyan kırpma 1,0 (A00). Katman bazlı LR azaltımı (LLRD):
$$\eta_\ell = \eta_{\text{üst}} \cdot \xi^{\,L-\ell}, \quad \xi = 0{,}9$$
EMA: $\bar\theta_t = d\,\bar\theta_{t-1} + (1-d)\,\theta_t$ (değerlendirmede takas). R-Drop: iki dropout geçişi arasında
$\alpha\,\mathrm{KL}_{\text{sim}}$. LP-FT: önce yalnız başlık (300 adım), sonra tüm ağ. Bellek yetmezse mikro-parti
yarıya iner, **etkin parti aynı kalır** (gradyan biriktirme)."""))
    add(code(r"""display(pd.DataFrame([{"deney": e["config"].experiment_id, "öncelik": e["priority"], "açıklama": e["config"].description,
                       "fark (A00'a göre)": registry.delta(e["config"])}
                      for e in registry.REGISTRY if e["config"].family == "E"]))"""))

    add(md(r"""## 23. Hiyerarşik sınıflandırma

**F01** (Olumlu-önce): $P(\text{Olumlu}) = \sigma(a)$, $P(\text{Olumsuz}) = (1-\sigma(a))\,\sigma(b)$,
$P(\text{Nötr}) = (1-\sigma(a))(1-\sigma(b))$. **F02** (Nötr-önce, Nötr uzmanı). **F03** bire-karşı-hepsi, normalize
edilmiş. Olasılıklar her zaman geçerli bir dağılımdır (yumuşak yönlendirme; sert yönlendirme hataları biriktirir).
Bu başlıklar kendi **ağırlıksız** ikili kayıplarını kullanır (kayıt defteri ağırlık/gürültü ayarını reddeder)."""))
    add(code(r"""from sentimenttr.research.heads import hierarchical_log_proba
ornek = torch.randn(4, 2)
for h in ("pos_first", "neu_first"):
    print(h, hierarchical_log_proba(ornek, h).exp().sum(1).numpy().round(6))
print("OvR:", objectives.ovr_proba_np(np.random.randn(4, 3)).sum(1).round(6))"""))

    add(md(r"""## 24. Sıralı ve çok görevli öğrenme

Ortak kodlayıcı + 3 sınıf başlığı + 5★ başlığı. Yıldız **girdi değil hedeftir**.
- **CORN** (G01, G06): $P(r>k) = \prod_{j\le k}\sigma(l_j)$; görev $k$ yalnız $r>k-1$ alt kümesinde eğitilir → sıra tutarlı.
- **CORAL** (G05): paylaşılan ağırlık, ayrı eşikler.
- **Dağılım öğrenmesi** (G02): $t_j \propto \exp\!\big(-(j-y)^2/2\sigma^2\big)$, $\sigma=0{,}75$.
- **Tutarlılık** (G03): $\mathrm{KL}_{\text{sim}}\big(p_3 \,\|\, \Pi(p_5)\big)$, $\Pi$: $P(\text{Olumsuz})=P_1+P_2$, $P(\text{Nötr})=P_3$,
  $P(\text{Olumlu})=P_4+P_5$.
- **Belirsizlik ağırlığı** (Kendall vd. 2018): $L=\sum_t e^{-s_t}L_t + \tfrac12 s_t$.

G04/G06 yalnız yıldız başlığıyla eğitilir; 3 sınıf olasılığı $\Pi(p_5)$ bileşimiyle elde edilir ve doğrudan 3 sınıf
başlığıyla karşılaştırılır. Yıldız metrikleri: accuracy, Macro-F1, yıldız başına F1, MAE, QWK (grup bootstrap GA),
komşu doğruluk."""))
    add(code(r"""l = torch.randn(5, 4)
p5 = objectives.corn_proba(l)
print("CORN satır toplamları:", p5.sum(1).numpy().round(6))
print("5→3 bileşim:", objectives.stars_to_three(p5)[0].numpy().round(4))
print("LDL hedefi (3★):", objectives.gaussian_star_targets(torch.tensor([3]))[0].numpy().round(3))"""))

    add(md(r"""## 25. Denetimli karşıtsal öğrenme (SupCon)

$$\mathcal{L}_{\text{SCL}} = \sum_i \frac{-1}{|P(i)|}\sum_{p\in P(i)}\log\frac{\exp(z_i\cdot z_p/\tau)}{\sum_{a\in A(i)} w_{ia}\exp(z_i\cdot z_a/\tau)}, \qquad \mathcal{L} = (1-\lambda)\mathcal{L}_{\text{CE}} + \lambda\,\mathcal{L}_{\text{SCL}}$$

$\tau = 0{,}1$, $\lambda = 0{,}1$, 128 boyutlu izdüşüm. **Aynı metin grubundaki** kayıtlar ne pozitif ne negatiftir: aynı
metnin farklı yıldızlı kopyası "zor negatif" yapılmaz. H02 sınıf-farkında partiler (her partide pozitif bulunur), H03
Olumsuz↔Olumlu negatiflerine 2× ağırlık (proje önerisi), H04 önce yalnız SCL (1 epok) sonra CE. Gömme analizi Bölüm 38'de;
2B izdüşüm **kanıt değildir**, sayısal ayrışma ölçütleriyle birlikte yorumlanır."""))
    add(code(r"""f = torch.randn(6, 8); yy = torch.tensor([0, 0, 1, 1, 2, 2])
print("ayrı gruplar:", round(objectives.supcon_loss(f, yy, torch.arange(6)).item(), 4),
      "| 0 ve 1 aynı metin:", round(objectives.supcon_loss(f, yy, torch.tensor([0, 0, 1, 2, 3, 4])).item(), 4))"""))

    add(md(r"""## 26. Gürültüye dayanıklı eğitim ve veri haritası

- **I01** grup-içi ampirik yumuşak hedef (yalnız fit grupları; 2.850 kayıt etkilenir).
- **I02** OOF şüpheli kayıtlara 0,5 ağırlık · **I03** OOF olasılığıyla hafif yumuşatma (λ=0,2).
- **I04** veri haritası (Swayamdipta vd. 2020): A00'ın eğitim dinamiklerinden güven $\mu_i$ ve değişkenlik $\sigma_i$;
  sınıf içi çeyreklere göre "zor" bölgeye 0,5 ağırlık. Kaynak A00 koşusu aynı aşamada tamamlanmış olmalıdır.
- **I05** müfredat: zor örneklerin ağırlığı eğitimin ilk yarısında 0,3 → 1.

Hiçbir kayıt silinmez; sınıf bazında etki raporlanır."""))
    add(code(r"""display(pd.DataFrame([{"deney": e["config"].experiment_id, "mod": e["config"].noise_mode, "açıklama": e["config"].description}
                      for e in registry.REGISTRY if e["config"].family == "I"]))"""))

    # ------------------------------------------------------------------------------------------------ 27 kayıt defteri
    add(md(r"""## 27. Deney kayıt defteri, öncelik tablosu ve reddedilen yaklaşımlar

Öncelik sırası: veri/ön işleme → dengeleme → kayıp → gürültü → kodlayıcı → sıralı/MTL → SupCon → hiyerarşik → birleşim →
topluluk. Her deney A00'dan **tek faktör** farkıyla tanımlıdır (`fark` sütunu). Pilotlar aynı alt küme, aynı tohum ve
karşılaştırılabilir adım sayısıyla koşar."""))
    add(code(r"""kd = pd.DataFrame([{"deney": e["config"].experiment_id, "aile": e["config"].family, "öncelik": e["priority"],
                    "hipotez": e["config"].hypothesis, "açıklama": e["config"].description, "fark": registry.delta(e["config"])}
                   for e in registry.REGISTRY])
display(kd)
print("Önceden denenenler:"); display(pd.DataFrame(registry.PREVIOUS))
print("Bilinçli olarak reddedilenler:"); display(pd.DataFrame(registry.REJECTED))
plan = registry.plan(PROFIL if PROFIL != "RESUME" else registry.DEFAULT_PROFILE, trainer.load_records(OUT_ROOT),
                     CUSTOM_LISTE, CUSTOM_ASAMA)
print(f"{PROFIL}: şu anki plan {len(plan)} koşu (sonraki aşamalar pilot sonuçlarına göre eklenir):",
      [c.experiment_id for c in plan][:60])"""))

    # ------------------------------------------------------------------------------------------------ 28 eğitim
    add(md(r"""## 28. Eğitimin çalıştırılması (canlı ilerleme)

Tek hücre tüm profili yürütür. Canlı tabloda: deney, model, kayıp, örnekleme, tohum, epok, adım/toplam, eğitim kaybı,
dev kaybı, dev Macro-F1 ve sınıf F1, LR, geçen süre, tahmini kalan süre, GPU belleği, en iyi kontrol noktası.

- Tamamlanmış ve **aynı imzalı** koşular yeniden kullanılır; imzası farklı bir klasör **sessizce kullanılmaz**, hata verir.
- Başarısız koşu `failure.json` ile kaydedilir, sonraki koşular sürer. Bellek yetmezse mikro-parti yarıya iner (2 kez).
- Kontrol noktası 15 dakikada bir ve bütçe dolduğunda **atomik** olarak yazılır (model, optimizer, zamanlayıcı, AMP ölçekleyici,
  RNG durumları, örnekleyici konumu, adım, yapılandırma, veri parmak izi, metrik geçmişi).
- Boş disk 3 GB'ın altına düşerse güvenli biçimde durur."""))
    add(code(r"""gunluk = OUT_ROOT / "calisma_gunlugu.txt"
def kaydet(m):
    satir = f"{time.strftime('%H:%M:%S')} {m}"
    print(satir, flush=True)
    with open(gunluk, "a", encoding="utf-8") as f:
        f.write(satir + "\n")

YEREL_AYAR = ({"model_id": trainer.TINY_MODEL, "model_revision": None, "eval_batch_size": 512, "log_every": 20}
              if YEREL_TEST else None)
if EGITIMI_BASLAT:
    if not GPU and not YEREL_TEST:
        raise RuntimeError("GPU bulunamadı. Uzun CPU eğitimi başlatılmaz: Çalışma zamanı → T4 GPU seçin.")
    sonuc = trainer.run_profile(PROFIL, frames, OUT_ROOT, data_fp=VERI_FP, budget_minutes=BUTCE_DK or None,
                                custom_ids=CUSTOM_LISTE, custom_stage=CUSTOM_ASAMA, allow_cpu=YEREL_TEST,
                                tokenizer_path=os.environ.get("SENTIMENTTR_NB_TOKENIZER") if YEREL_TEST else None,
                                overrides=YEREL_AYAR, progress=trainer.Progress(log=kaydet))
else:
    print("EGITIMI_BASLAT = False → yalnızca mevcut sonuçlar analiz edilir.")"""))

    # ------------------------------------------------------------------------------------------------ 29 sonuç tablosu
    add(md(r"""## 29. Merkezi sonuç tablosu

Her koşu için tek satır: aile, mimari, başlık, ön işleme, örnekleme, hedef dağılım, kayıp, sınıf ağırlığı, gürültü,
LR, tohum, eğitim kaydı, benzersiz görülen kayıt, adım, en iyi epok, erken durma, süre, GPU belleği, çıkarım hızı, boyut,
parametre, genelleme açığı, sıcaklık; dev ve validation için accuracy, Macro-F1, weighted-F1, BA, makro P/R, en düşük
sınıf F1, makro PR-AUC, ECE, Brier, NLL, sınıf P/R/F1; ECE (sıcaklık sonrası), QWK/MAE (yıldız başlığı varsa) ve
**aynı aşamanın referansına** (A00, A00-P, A00-SMOKE) göre farklar (Δ). Analiz aşaması: tam eğitim varsa `full`, yoksa
`pilot`, o da yoksa `smoke`."""))
    add(code(r"""tablo = trainer.results_table(OUT_ROOT)
def kayitlar():
    return [r for r in trainer.load_records(OUT_ROOT) if r.get("status") == "completed"]
def analiz_asamasi(recs):
    asamalar = {r["config"]["stage"] for r in recs}
    return next((a for a in ("full", "pilot", "smoke", "custom") if a in asamalar), None)
KAYIT = kayitlar()
ASAMA = analiz_asamasi(KAYIT)
REF_ID = {"full": "A00", "pilot": "A00-P", "smoke": "A00-SMOKE"}.get(ASAMA)
if not len(tablo) or ASAMA is None:
    print("Henüz tamamlanmış koşu yok. Bölüm 28'i çalıştırın.")
else:
    a = tablo[tablo["aşama"] == ASAMA].sort_values("dev_macro_f1", ascending=False)
    sutun = [c for c in ["deney", "açıklama", "dev_macro_f1", "val_macro_f1", "val_f1_Olumsuz", "val_f1_Nötr",
                         "val_f1_Olumlu", "val_balanced_accuracy", "val_accuracy", "val_ece_ts", "genelleme_açığı",
                         "Δdev_macro_f1", "Δval_macro_f1", "Δval_f1_Nötr", "eğitim_dk", "gpu_gb"] if c in a]
    print(f"Analiz aşaması: {ASAMA} | referans: {REF_ID} | tamamlanan {len(a)} koşu | başarısız:",
          tablo[tablo["durum"] != "completed"]["deney"].tolist())
    display(a[sutun])
    goster(figures.metric_comparison(a, "val_macro_f1", FIG, reference=REF_ID, label="validation Macro-F1"))
    goster(figures.class_prf(a.head(12), FIG))
    if ASAMA in ("pilot", "smoke"):
        print("Not: pilot/duman sonuçları tam eğitimle veya T02 ile doğrudan karşılaştırılmaz.")"""))

    # ------------------------------------------------------------------------------------------------ 30 öğrenme eğrileri
    add(md(r"""## 30. Öğrenme eğrileri ve aşırı öğrenme analizi

Eğitim izleme örneklemi (fit'ten sabit 5.000 kayıt, eğitim modunda değil değerlendirme modunda ölçülür) ile dev arasındaki
açık $\Delta_{\text{gen}} = \mathrm{F1}_{\text{izleme}} - \mathrm{F1}_{\text{dev}}$ izlenir. En iyi adım son adımsa model
doymamış olabilir (daha uzun eğitim, E07). T02 referans eğrisi paketten çizilir."""))
    add(code(r"""goster(figures.learning_curves(pd.DataFrame(REF["learning_curve"]), "T02 (referans)", FIG))
if KAYIT:
    secilen = [r["experiment_id"] for r in sorted([r for r in KAYIT if r["config"]["stage"] == ASAMA],
                                                  key=lambda r: -r["metrics"]["dev"]["macro_f1"])][:4]
    for rid in dict.fromkeys(([REF_ID] if REF_ID else []) + secilen):
        h = OUT_ROOT / rid / "history.csv"
        if h.exists():
            goster(figures.learning_curves(pd.read_csv(h), rid, FIG))
    asiri = pd.DataFrame([{"deney": r["experiment_id"], "genelleme_açığı": r["generalization_gap"],
                           "en_iyi_epok": r["best_epoch"], "adım": r["training"]["steps"],
                           "son_adımda_en_iyi": r["best_step"] >= r["training"]["steps"] - 1,
                           "erken_durdu": r["training"]["stopped_early"]} for r in KAYIT if r["config"]["stage"] == ASAMA])
    display(asiri.sort_values("genelleme_açığı", ascending=False))
    # Veri haritası (referans koşunun eğitim dinamikleri; I04/I05 bu bölgeleri kullanır)
    kh = OUT_ROOT / REF_ID / "cartography.npz" if REF_ID else None
    if kh is not None and kh.exists():
        z_ = np.load(kh)
        etiket = pd.DataFrame({"sample_index": z_["sample_index"]}).merge(
            frames["fit"][["sample_index", "label_id"]], on="sample_index", how="left")["label_id"].to_numpy()
        bolge = data_research.cartography_regions(z_["confidence"], z_["variability"], etiket, z_["seen"])
        display(pd.crosstab(bolge["label_id"].map(dict(enumerate(metrics.CLASSES))), bolge["region"], normalize="index").round(3))
        goster(figures.cartography_map(bolge, FIG, f"30_veri_haritasi_{REF_ID}"))"""))

    # ------------------------------------------------------------------------------------------------ 31 hata analizi
    add(md(r"""## 31. Sınıf bazlı hata analizi

Referans ve dev'de en iyi aday için validation karışıklık matrisleri (ham ve satır normalize). Hatalar; Nötr örüntüleri,
uzunluk dilimleri ve çelişkili metin grupları üzerinden **toplu** olarak incelenir. Yorum metinleri varsayılan olarak
gösterilmez (`ORNEK_METIN_GOSTER`)."""))
    add(code(r"""y_dev = frames["dev"]["label_id"].to_numpy(); y_val = frames["val"]["label_id"].to_numpy()
g_val = frames["val"]["group"].to_numpy()
def yukle(rid, bolum="val"):
    return np.load(OUT_ROOT / rid / f"logp3_{bolum}.npy")
def en_iyi(asama=None):
    rs = [r for r in KAYIT if r["config"]["stage"] == (asama or ASAMA) and r["experiment_id"] != REF_ID]
    return max(rs, key=lambda r: r["metrics"]["dev"]["macro_f1"])["experiment_id"] if rs else None
EN_IYI = en_iyi() if KAYIT else None
if EN_IYI:
    oruntu = data_research.pattern_flags(frames["val"]["text"])
    uz = frames["val"]["text"].str.split().str.len()
    dilim = pd.cut(uz, [0, 3, 8, 20, 50, 10_000], labels=["1–3", "4–8", "9–20", "21–50", "50+"])
    catisma = frames["val"].groupby("group")["label_id"].transform("nunique") > 1
    for rid in [REF_ID, EN_IYI]:
        pred = yukle(rid).argmax(1)
        rap = metrics.classification_report(y_val, metrics.to_proba(yukle(rid)))
        goster(figures.confusion(np.array(rap["confusion_matrix"]), f"{rid} — validation", FIG, f"31_karisiklik_{rid}"), 700)
        notr = y_val == 1
        satir = {o: round(float((pred[notr & oruntu[o].to_numpy()] == 1).mean()), 3)
                 for o in oruntu.columns if (notr & oruntu[o].to_numpy()).sum() >= 20}
        print(f"{rid}: Nötr duyarlılığı örüntüye göre:", satir)
        print(f"{rid}: uzunluk dilimine göre Macro-F1:",
              {str(d): round(decision.macro_f1(y_val[dilim == d], pred[dilim == d]), 3) for d in dilim.cat.categories
               if (dilim == d).sum() > 50})
        print(f"{rid}: çelişkili gruplarda doğruluk {np.mean(pred[catisma] == y_val[catisma]):.3f} | "
              f"diğerlerinde {np.mean(pred[~catisma] == y_val[~catisma]):.3f}")
    if ORNEK_METIN_GOSTER:
        pred = yukle(EN_IYI).argmax(1)
        display(frames["val"].loc[(y_val == 1) & (pred != 1), ["text", "rating"]].sample(10, random_state=0))"""))

    # ------------------------------------------------------------------------------------------------ 32 kalibrasyon
    add(md(r"""## 32. Kalibrasyon ve seçici tahmin

$\mathrm{ECE} = \sum_b \frac{|B_b|}{n}\,\big|\mathrm{acc}(B_b) - \mathrm{conf}(B_b)\big|$; sıcaklık $T$ **dev'de** NLL
en küçüklenerek uydurulur, validation'da ölçülür. Risk–kapsam eğrisi seçici tahmini gösterir; ana metriklerden **ayrıdır**
(ana metrikler her zaman tüm örneklerde hesaplanır)."""))
    add(code(r"""if EN_IYI:
    olas, egriler = {}, {}
    for rid in [REF_ID, EN_IYI]:
        t = decision.fit_temperature(yukle(rid, "dev"), y_dev)
        olas[f"{rid} (T={t:.2f})"] = decision.temperature_scale(yukle(rid), t)
        egriler[rid] = decision.risk_coverage(olas[f"{rid} (T={t:.2f})"], y_val)
        print(rid, "ECE önce", round(metrics.ece(metrics.to_proba(yukle(rid)), y_val), 4), "| sonra",
              round(metrics.ece(olas[f"{rid} (T={t:.2f})"], y_val), 4), "| AURC", round(egriler[rid]["aurc"], 4))
    goster(figures.reliability(y_val, olas, FIG))
    goster(figures.pr_curves(y_val, olas, FIG))
    goster(figures.risk_coverage(egriler, FIG))"""))

    # ------------------------------------------------------------------------------------------------ 33 karar
    add(md(r"""## 33. Karar kuralları (yalnızca dev'de uydurulur)

Sınıf ofsetleri $\hat y = \arg\max_c \big(\log p_c + b_c\big)$, $b_{\text{Olumlu}}=0$; dev'de grup-bootstrap ortalamasıyla
seçilir (tek bir dev bölüntüsüne aşırı uyumu azaltır). Yıldız başlıklı modeller için sıralı medyan kararı. Nötr uzmanı
füzyonu (F02/F03 varsa) $\tilde p_{\text{Nötr}} = (1-\lambda)p_{\text{Nötr}} + \lambda s$, λ dev'de. Önceki çalışmada
post-hoc logit ayarı denendiği için bu bölüm **ek kanıt üretmedikçe** terfi gerekçesi sayılmaz."""))
    add(code(r"""if EN_IYI:
    g_dev = frames["dev"]["group"].to_numpy()
    satir = []
    for rid in [REF_ID, EN_IYI]:
        pd_, pv = metrics.to_proba(yukle(rid, "dev")), metrics.to_proba(yukle(rid))
        uyum = decision.fit_offsets(pd_, y_dev, g_dev, boots=20)
        pred = decision.apply_offsets(pv, np.array(uyum["offsets"]))
        satir.append({"deney": rid, "kural": "argmax", "val_macro_f1": round(decision.macro_f1(y_val, pv.argmax(1)), 4)})
        satir.append({"deney": rid, "kural": f"ofset {uyum['offsets'][:2]}", "dev_skoru": uyum["dev_score"],
                      "val_macro_f1": round(decision.macro_f1(y_val, pred), 4)})
        satir.append({"deney": rid, "kural": "sıralı medyan", "val_macro_f1": round(decision.macro_f1(y_val, decision.ordinal_median(pv)), 4)})
    uzman = [r["experiment_id"] for r in KAYIT if r["config"]["stage"] == ASAMA and r["config"].get("hierarchy") == "neu_first"
             and r["config"]["head"] == "hierarchical"]
    if uzman:
        s_dev, s_val = metrics.to_proba(yukle(uzman[0], "dev"))[:, 1], metrics.to_proba(yukle(uzman[0]))[:, 1]
        bd, bv = metrics.to_proba(yukle(EN_IYI, "dev")), metrics.to_proba(yukle(EN_IYI))
        lam, sk = decision.fit_lambda(lambda l: decision.neutral_specialist_fusion(bd, s_dev, l), y_dev)
        satir.append({"deney": f"{EN_IYI}+{uzman[0]}", "kural": f"Nötr uzmanı λ={lam}", "dev_skoru": round(sk, 4),
                      "val_macro_f1": round(decision.macro_f1(y_val, decision.neutral_specialist_fusion(bv, s_val, lam).argmax(1)), 4)})
    display(pd.DataFrame(satir))"""))

    # ------------------------------------------------------------------------------------------------ 34 topluluk
    add(md(r"""## 34. Topluluklar

Dev'de en iyi en çok 4 farklı koşu: eşit olasılık ortalaması, dev'de simpleks ızgarasıyla ağırlıklı ortalama ve dev'de
eğitilen LR üst-öğrenici (dev kontrol noktası seçiminde de kullanıldığından **iyimser** olabilir). Çeşitlilik: hata
örtüşmesi ve anlaşmazlık oranı. Çıkarım maliyeti üye sayısıyla doğrusal artar (CPU gecikmesi ×k)."""))
    add(code(r"""if EN_IYI:
    adaylar = [r["experiment_id"] for r in sorted([r for r in KAYIT if r["config"]["stage"] == ASAMA],
                                                  key=lambda r: -r["metrics"]["dev"]["macro_f1"])][:4]
    if len(adaylar) >= 2:
        dv = [metrics.to_proba(yukle(r, "dev")) for r in adaylar]; vv = [metrics.to_proba(yukle(r)) for r in adaylar]
        esit = decision.ensemble_equal(vv)
        w = decision.fit_ensemble_weights(dv, y_dev)
        agirlikli = np.tensordot(np.array(w["weights"]), np.stack(vv), 1)
        yig = decision.stack_on_dev(dv, y_dev, {"val": vv})["val"]
        display(pd.DataFrame([
            {"yöntem": "en iyi tek model", "üyeler": adaylar[0], "val_macro_f1": round(decision.macro_f1(y_val, vv[0].argmax(1)), 4)},
            {"yöntem": "eşit ortalama", "üyeler": adaylar, "val_macro_f1": round(decision.macro_f1(y_val, esit.argmax(1)), 4)},
            {"yöntem": f"dev ağırlıklı {w['weights']}", "üyeler": adaylar, "val_macro_f1": round(decision.macro_f1(y_val, agirlikli.argmax(1)), 4)},
            {"yöntem": "dev üst-öğrenici (iyimser)", "üyeler": adaylar, "val_macro_f1": round(decision.macro_f1(y_val, yig.argmax(1)), 4)}]))
        print("Çeşitlilik (ilk iki üye):", decision.diversity(vv[0].argmax(1), vv[1].argmax(1), y_val))
    else:
        print("Topluluk için en az iki tamamlanmış koşu gerekir.")"""))

    # ------------------------------------------------------------------------------------------------ 35 ablasyon
    add(md(r"""## 35. Ablasyon ve kontrollü birleşimler

Her tek faktörün etkisi aynı aşamanın A00'ına göre Δ dev Macro-F1 olarak gösterilir. Birleşimler (L01…) yalnız **tam
eğitimde** dev'de ≥+0,005 kazandıran ve hiçbir sınıfı >0,02 düşürmeyen farklı eksenlerden artımlı kurulur
(L01 = A00 + en iyi iki eksen; L02 = L01 + sonraki eksen)."""))
    add(code(r"""if KAYIT and REF_ID:
    ref = next((r for r in KAYIT if r["experiment_id"] == REF_ID), None)
    if ref:
        satir = [{"ad": r["experiment_id"], "delta": r["metrics"]["dev"]["macro_f1"] - ref["metrics"]["dev"]["macro_f1"]}
                 for r in KAYIT if r["config"]["stage"] == ASAMA and r["experiment_id"] != REF_ID]
        if satir:
            goster(figures.ablation(sorted(satir, key=lambda x: x["delta"]), FIG))
    kazananlar = registry.factor_winners(KAYIT)
    print("Tam eğitimde faktör kazananları:", kazananlar)
    print("Önerilen birleşimler:", [(c.experiment_id, c.description) for c in registry.build_combos(kazananlar, 3)])"""))

    # ------------------------------------------------------------------------------------------------ 36 istatistik
    add(md(r"""## 36. Tohum kararlılığı ve istatistiksel testler

- **Eşleştirilmiş grup bootstrap** (2.000 tekrar; birim = metin grubu): $\Delta\text{Macro-F1}$, %95 yüzdelik GA, tek
  yönlü $p = P(\Delta \le 0)$.
- **Holm** düzeltmesi aday sayısı kadar karşılaştırmada.
- **McNemar** (kesin binom) yalnızca **doğruluk** farkını sınar; Macro-F1 testi olarak kullanılmaz.
- Tohum ortalaması ± standart sapma (FULL_CONFIRMATION / EXTENDED).
Tam eğitimler hem A00 hem T02 referans logitleriyle karşılaştırılır; pilotlar yalnızca A00-P ile."""))
    add(code(r"""IST = {}
if EN_IYI:
    t02_val = np.load(PAKET_DIR / "reference" / "t02_logp3_val.npy")
    karsilastir = {REF_ID: yukle(REF_ID).argmax(1)}
    if ASAMA == "full":
        karsilastir["T02"] = t02_val.argmax(1)
    satirlar, pler = [], {}
    for ref_ad, ref_pred in karsilastir.items():
        for r in KAYIT:
            rid = r["experiment_id"]
            if r["config"]["stage"] != ASAMA or rid == ref_ad:
                continue
            b = metrics.paired_bootstrap(y_val, yukle(rid).argmax(1), ref_pred, g_val, reps=2000 if not YEREL_TEST else 100)
            m = metrics.mcnemar(y_val, yukle(rid).argmax(1), ref_pred)
            satirlar.append({"aday": rid, "referans": ref_ad, "id": f"{rid} vs {ref_ad}", "diff": b["diff"], "ci95": b["ci95"],
                             "p_tek_yönlü": b["p_one_sided"], "Nötr_farkı": b["class_diff"]["Nötr"],
                             "mcnemar_p (doğruluk)": m["p_value"]})
            pler[f"{rid} vs {ref_ad}"] = b["p_one_sided"]
    holm = metrics.holm(pler) if pler else {}
    for s in satirlar:
        s["p_holm"] = holm[s["id"]]["p_holm"]
    IST = {"karsilastirmalar": satirlar}
    display(pd.DataFrame(satirlar).drop(columns=["id"]).sort_values("diff", ascending=False))
    goster(figures.ci_forest([s for s in satirlar if s["referans"] == REF_ID], FIG, REF_ID))
tohumlar = {}
for r in kayitlar():
    if r["config"]["stage"] == "seed" or (r["config"]["stage"] == "full" and r["config"]["seed"] == 42):
        tohumlar.setdefault(r["experiment_id"].split("-S")[0], []).append(r["metrics"]["validation"]["macro_f1"])
tohumlar = {k: v for k, v in tohumlar.items() if len(v) > 1}
if tohumlar:
    display(pd.DataFrame(metrics.seed_summary(tohumlar)).T)
    goster(figures.seed_variability(tohumlar, FIG))
else:
    print("Çok tohumlu sonuç yok (FULL_CONFIRMATION veya EXTENDED_RESEARCH ile üretilir).")"""))

    # ------------------------------------------------------------------------------------------------ 37 beş yıldız
    add(md(r"""## 37. Beş yıldız ve sıralı metrikler

Yıldız başlıklı koşular için: accuracy, Macro-F1, yıldız başına F1, MAE, **QWK** (grup bootstrap %95 GA), komşu doğruluk.
Ayrıca 5→3 bileşimin doğrudan 3 sınıf başlığıyla anlaşması. Referans: G21 beş yıldız QWK 0,775 (farklı protokol)."""))
    add(code(r"""yildizli = [r for r in KAYIT if r["config"]["stage"] == ASAMA and (OUT_ROOT / r["experiment_id"] / "p5_val.npy").exists()]
if yildizli:
    st_val = frames["val"]["rating"].to_numpy()
    satir = []
    for r in yildizli:
        p5 = np.load(OUT_ROOT / r["experiment_id"] / "p5_val.npy")
        s = r["metrics"]["stars_validation"]
        q = metrics.qwk_bootstrap(st_val, p5.argmax(1) + 1, g_val, reps=1000 if not YEREL_TEST else 50)
        satir.append({"deney": r["experiment_id"], "başlık": r["config"]["star_head"], "acc": round(s["accuracy"], 4),
                      "macro_f1": round(s["macro_f1"], 4), "MAE": round(s["mae_most_likely"], 4),
                      "QWK": round(q["qwk"], 4), "QWK_GA": np.round(q["ci95"], 4).tolist(),
                      "5→3 Macro-F1": round(r["metrics"].get("star3_validation", {}).get("macro_f1", float("nan")), 4)})
    display(pd.DataFrame(satir))
else:
    print("Yıldız başlıklı tamamlanmış koşu yok.")"""))

    # ------------------------------------------------------------------------------------------------ 38 gömme
    add(md(r"""## 38. Temsil analizi (gömme uzayı)

Validation'dan sabit 3.000 kaydın havuzlanmış gömmeleri: sınıf merkezleri arası kosinüs uzaklığı, sınıf içi dağılım ve
ayrışma oranı (inter/intra). t-SNE izdüşümü görsel yardımdır; **2B görüntü kanıt değildir**."""))
    add(code(r"""gommeli = [r["experiment_id"] for r in KAYIT if r["config"]["stage"] == ASAMA and (OUT_ROOT / r["experiment_id"] / "emb_val.npy").exists()]
secim = list(dict.fromkeys([x for x in [REF_ID, EN_IYI] + [g for g in gommeli if g.startswith("H")][:1] if x in gommeli]))
for rid in secim:
    e = np.load(OUT_ROOT / rid / "emb_val.npy").astype(np.float32)
    satirlar_ = np.load(OUT_ROOT / rid / "emb_val_rows.npy")
    print(rid, objectives.representation_stats(e, y_val[satirlar_]))
    goster(figures.embedding_2d(e, y_val[satirlar_], f"{rid} — t-SNE (validation örneklemi)", FIG, f"38_gomme_{rid}"), 650)"""))

    # ------------------------------------------------------------------------------------------------ 39 seçim + dışa aktarma
    add(md(r"""## 39. Çok hedefli model seçimi, sonuç yorumu ve dışa aktarma

Pareto önü: Macro-F1, en düşük sınıf F1, sınıf F1'leri, accuracy, BA (büyük iyi) ve ECE (sıcaklık sonrası), genelleme
açığı, boyut (küçük iyi). Ölçülmemiş değer avantaj sağlamaz. **Terfi kararı Colab'da verilmez**: CPU gecikmesi ve
yerel yeniden hesap içe aktarmada yapılır. Hiçbir aday ölçütleri sağlamazsa öneri **T02'yi korumaktır**.

Sonuç ZIP'i: metrikler, dev/validation/izleme **logitleri** (metin değil), öğrenme eğrileri, figürler, yapılandırmalar,
ortam bilgisi, veri parmak izi, SHA-256 manifesti; seçime göre en iyi ağırlık + tokenizer ve devam noktaları.
**Yorum metni ve test verisi içermez.**"""))
    add(code(r"""ozet = {"profil": PROFIL, "asama": ASAMA, "referans": REF_ID, "gpu": GPU_ADI, "olcum": olcum,
        "paket_sha256": BEKLENEN_SHA256, "veri_parmak_izi": VERI_FP, "yerel_test": YEREL_TEST,
        "test_bolumu_kullanildi": False, "istatistik": IST}
if KAYIT:
    satir = []
    for r in KAYIT:
        if r["config"]["stage"] != ASAMA:
            continue
        v = r["metrics"]["validation"]
        satir.append({"id": r["experiment_id"], **{k: v[k] for k in metrics.OBJECTIVES_MAX},
                      "ece_ts": v.get("ece_ts"), "generalization_gap": abs(r["generalization_gap"]), "size_mb": r.get("model_size_mb")})
    on = metrics.pareto_front(satir, minimize=("ece_ts", "generalization_gap", "size_mb"))
    ozet["pareto"] = on
    ozet["dev_en_iyi"] = EN_IYI
    print("Pareto önü:", on, "| dev'de en iyi:", EN_IYI)
    if ASAMA == "full" and IST:
        t02 = [s for s in IST["karsilastirmalar"] if s["referans"] == "T02"]
        aday = [s for s in t02 if s["ci95"][0] > 0 and s["p_holm"] < 0.05 and s["diff"] >= 0.01]
        ozet["on_degerlendirme"] = ("Aday(lar) T02'ye karşı istatistiksel ölçütleri geçiyor; kesin karar yerel içe aktarmada: "
                                    + ", ".join(s["aday"] for s in aday)) if aday else "Hiçbir aday T02'yi güvenilir biçimde geçmedi → T02 korunur."
        print(ozet["on_degerlendirme"])
    tablo2 = trainer.results_table(OUT_ROOT)
    if len(tablo2) and "boyut_mb" in tablo2:
        goster(figures.cost_tradeoff(tablo2[tablo2["aşama"] == ASAMA].dropna(subset=["val_macro_f1"]), "eğitim_dk", FIG, on,
                                     "eğitim süresi (dk)"))
(OUT_ROOT / "analiz_ozeti.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

agirlik = {"hiçbiri": [], "en_iyi": [x for x in [EN_IYI, REF_ID] if x], "tümü": [r["experiment_id"] for r in KAYIT]}[AGIRLIK_DISA_AKTAR]
damga = time.strftime("%Y%m%d_%H%M")
paket = importer.export_results(OUT_ROOT, BASE / f"g37_sonuclar_{PROFIL}_{damga}.zip", include_weights=agirlik,
                                include_resume=DEVAM_NOKTALARINI_DISA_AKTAR, figures_dir=FIG,
                                extra={"profile": PROFIL, "local_test": YEREL_TEST, "package_sha256": BEKLENEN_SHA256})
print("Sonuç paketi:", paket)
if COLAB:
    from google.colab import files
    files.download(paket["zip"])"""))

    # ------------------------------------------------------------------------------------------------ 40 devam
    add(md(r"""## 40. Kontrol noktası ve devam (resume) talimatları

**Aynı oturum açıkken kesinti** (hücre durdu, bütçe doldu): Bölüm 28'i yeniden çalıştırın. Tamamlanmış koşular imza
eşleşmesiyle atlanır; yarım koşu `latest/` kontrol noktasından **aynı adımdan** sürer (model, optimizer, zamanlayıcı,
AMP ölçekleyici, RNG, örnekleyici konumu). Yerel testte kesintili ve kesintisiz koşunun logitleri bit düzeyinde aynıdır.

**Çalışma zamanı silindiyse:**
1. `DRIVE_KULLAN = True` ile çalışıyorduysanız: paketi yeniden yükleyin, `PROFIL = "RESUME"`, `DRIVE_KULLAN = True`,
   tümünü çalıştırın. RESUME son profili `last_profile.json`'dan okur.
2. Drive kapalıysa `/content` kaybolmuştur; yalnızca indirdiğiniz sonuç ZIP'i kalır. `DEVAM_NOKTALARINI_DISA_AKTAR = True`
   ile alınmış bir ZIP'i `/content/g37_sonuclar` altına açıp RESUME ile sürdürebilirsiniz.

**Güvenlik:** kontrol noktasının imzası (yapılandırma + veri parmak izi) uyuşmazsa devam **reddedilir**; uyumsuz sonuç
sessizce kullanılmaz. Kontrol noktaları önce `latest.tmp` olarak yazılıp tamamlanınca adlandırılır (atomik).

Aşağıdaki hücre mevcut durumu gösterir."""))
    add(code(r"""durum = []
for d in sorted(p for p in OUT_ROOT.iterdir() if p.is_dir() and p.name not in ("figures",)):
    st_ = "tamamlandı" if (d / "metrics.json").exists() else ("başarısız" if (d / "failure.json").exists() else
          ("devam edebilir" if (d / "latest" / "COMPLETE").exists() else "başlamadı/boş"))
    adim = json.loads((d / "latest" / "trainer_state.json").read_text(encoding="utf-8"))["step"] if st_ == "devam edebilir" else None
    durum.append({"koşu": d.name, "durum": st_, "kontrol_noktası_adımı": adim})
display(pd.DataFrame(durum))
lp = OUT_ROOT / "last_profile.json"
print("Son profil:", lp.read_text(encoding="utf-8") if lp.exists() else "—")
print("Boş disk:", round(trainer.disk_free_gb(OUT_ROOT), 1), "GB")"""))
    return c


def build() -> Path:
    manifest = json.loads(PACKAGE_MANIFEST.read_text(encoding="utf-8"))
    sha = manifest["zip_sha256"]
    nb = new_notebook()
    nb.cells = cells(sha)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.source = cell.source.replace("__ZIP_SHA__", sha)
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True,
                  "name": "06_sentimenttr_advanced_research_colab.ipynb"},
    }
    nbformat.validate(nb)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUT)
    return OUT


if __name__ == "__main__":
    p = build()
    print(p.relative_to(ROOT).as_posix(), "yazıldı;", len(nbformat.read(p, as_version=4).cells), "hücre")
