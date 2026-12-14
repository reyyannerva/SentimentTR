"""G57 — `notebooks/07_sentimenttr_final_transfer_learning_colab.ipynb` defterini üretir (çıktısız).

Defter, test edilmiş `sentimenttr.transfer` modülünü (G57 Colab paketiyle gelir) çağırır. 06 defterine ve G37
paketine dokunulmaz. Paket yeniden üretilirse defter de yeniden üretilmelidir (beklenen SHA-256 gömülüdür).

Kullanım:  python scripts/build_notebook_07.py
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "07_sentimenttr_final_transfer_learning_colab.ipynb"
PACKAGE_MANIFEST = ROOT / "data" / "export" / "sentimenttr_g57_colab_paketi.manifest.json"

md, code = new_markdown_cell, new_code_cell


def cells(zip_sha: str) -> list:
    c: list = []
    add = c.append

    add(md(r"""# 07 — SentimentTR Son Transfer Öğrenme ve PEFT Araştırması (Google Colab GPU)

**Türkçe ürün yorumlarında memnuniyet tahmini · G57** · Trendyol Product Reviews and Ratings veri seti (yalnızca bu)

> **Durum bildirimi.** Bu defter **henüz GPU'da çalıştırılmamıştır.** Yerelde yalnız küçük rastgele modellerle CPU
> duman testi ve birim testleri yapılmıştır (`reports/metrics/g57_duman_testi.json`); bu testlerin skorları anlamsızdır.
> Aşağıdaki önceki sonuçlar G092-T02 ve **G37 defter çıktısından kurtarılan** kayıtlardan gelir. Yeni sayılar yalnız
> bu defter çalıştırıldığında üretilir. Hiçbir başarı garanti edilmez.

**Hızlı başlangıç (≈180 dk, T4)**
1. `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU` (varsa L4/A100: bf16 kullanılır, daha hızlıdır).
2. Bölüm 8'de `PROFIL` seçin: ilk kez emin olmak için **`SMOKE_TEST`** (≈5 dk), ardından **`FINAL_RESEARCH`** (180 dk) veya
   **`FAST_RESEARCH`** (90 dk).
3. `Çalışma zamanı → Tümünü çalıştır`. Bölüm 9 `sentimenttr_g57_colab_paketi.zip` dosyasını yüklemenizi ister.
4. Her aday bittiğinde **ara paket** (`g57_ara_<koşu>_*.zip`: metrikler + tahminler + ağırlıklar) otomatik indirilir.
   Tarayıcı "birden çok dosya indirme" izni sorarsa **izin verin**. Drive'ı açarsanız kopyası Drive'a da yazılır.
5. Bağlantı koparsa: aynı klasörle (Drive) `PROFIL = "RESUME"` → tamamlanan adaylar yeniden eğitilmez, bütçe kaldığı
   yerden sayılır.
6. Yerelde içe aktarma: `python -m sentimenttr.transfer.importer --zip <dosya>.zip` (metrikler yerel etiketlerle yeniden
   hesaplanır, dağıtımdaki model değişmez).

Ayrıntılı kılavuz: `docs/g57_colab_kilavuzu.md` · Teknik rapor: `docs/g57_transfer_teknik_rapor.md`."""))

    add(md(r"""## 1. Önceki başarısızlıkların analizi (neden yeni bir yol?)

**G37 (EXTENDED_RESEARCH, T4, ≈4,8 saat GPU) — sonuç ZIP'i kayboldu, defter çıktısından kurtarıldı.** 54 pilot + 11 tam +
4 tohum koşusu; dev/val özetleri, öğrenme eğrileri, istatistiksel testler kurtarıldı (`reports/g37_kurtarma/`). Ağırlıklar
ve koşu başına ham tahminler **kurtarılamadı**; bu defter onları kullanmaz.

| Bulgu (kurtarılan) | Değer |
|---|---|
| 11 tam koşu, val Macro-F1 aralığı | 0,6757 – 0,6911 (T02: 0,6922) |
| En iyi tam koşu (E03 çoklu örnek dropout) – T02 | −0,0011, GA [−0,011; +0,008] |
| Holm düzeltmeli p (21 karşılaştırma) | hepsi 1,0 |
| 6 farklı ~110M kodlayıcı (BERTurk 32k/128k, ELECTRA, TabiBERT, Cosmos, XLM-R base) | hepsi gürültü bandında |
| Kayıp/örnekleme aileleri (focal, LDAM, CB, SCE, GCE, Balanced Softmax, 50/25/25 … tam denge) | kazanç yok |
| 4 modelli dev-ağırlıklı topluluk | val 0,6879; üyeler arası hata korelasyonu 0,80 |
| Tohum oynaklığı (A00, 3 tohum) | 0,6861 ± 0,0021 |

**G56 kök neden analizi (ölçülmüş):** eğitim kodunda başarımı düşüren hata yok; fit Macro-F1 0,835'e karşı dev 0,694
(aşırı öğrenme, yetersiz öğrenme değil); Nötr temsili val'de ayrışmıyor (siluet −0,20, en yakın komşuların %53'ü Olumlu);
eşik doymuş (kehanet eşiğiyle bile +0,004). **Sonuç:** kalan kaldıraçlar (i) farklı ve daha büyük ön eğitim bilgisi,
(ii) alan/görev uyarlaması ve (iii) T02'den farklı hata yapan modellerle füzyondur. Bu defter yalnız bunları sınar."""))

    add(md(r"""## 2. Transfer öğrenme, ince ayar, LoRA ve QLoRA

**Transfer öğrenme:** büyük, etiketsiz metinle ön eğitilmiş bir modelin dil bilgisi, küçük etiketli görevimize aktarılır;
sıfırdan model eğitilmez. **Tam ince ayar** tüm ağırlıkları günceller: $\theta \leftarrow \theta - \eta\nabla_\theta\mathcal L$.
**Katman bazlı LR azaltımı** alt katmanların genel bilgisini korur: katman $i$ için $\eta_i = \eta\,\gamma^{L-1-i}$, $\gamma = 0{,}9$.

**LoRA** (Hu vd., 2021): donmuş ağırlık $W_0 \in \mathbb R^{d\times k}$ yerine
$$W = W_0 + \tfrac{\alpha}{r} B A,\qquad B \in \mathbb R^{d\times r},\ A \in \mathbb R^{r\times k},\ r \ll \min(d,k)$$
yalnız $A, B$ (ve sınıflandırma başlığı) eğitilir; $B = 0$ başlatıldığından eğitim başında model ön eğitimli modelle
aynıdır. Burada LoRA'nın amacı bellek tasarrufu değil, **1,7 milyar parametreli bir modeli T4'te eğitilebilir kılmaktır**
(tam ince ayar Adam durumlarıyla ≈27 GB ister). **QLoRA** (Dettmers vd., 2023) temel ağırlıkları 4-bit NF4'te tutar;
T4'te yavaşlattığı için yalnız bellek yetmezse (OOM) yedek olarak kullanılır.

**Kod çözücüyle sınıflandırma:** metin üretilmez. Son *gerçek* belirtecin gizli durumu → dropout → doğrusal katman (3 sınıf).
Karakaş & Şimşek (2026) Türkçe 3 sınıflı e-ticaret yorumlarında **istemle** kullanılan LLM'lerin Nötr'ü kutuplara ittiğini ve
ince ayarlı BERTurk'ün gerisinde kaldığını raporlar; bu yüzden serbest metin üretimi reddedilmiştir."""))

    add(md(r"""## 3. Seçilen mimariler (en çok üç birincil aday) ve reddedilen yaklaşımlar

| Sıra | Aday | Model (lisans) | Eğitilen parametreler | Neden |
|---|---|---|---|---|
| 1 | **K1** | Qwen3-1.7B-Base (Apache-2.0), yedek Qwen3-0.6B-Base | LoRA r=16 (q,k,v,o,gate,up,down) + başlık | Tek gerçekten denenmemiş bilgi kaynağı: 36T belirteç, 119 dil |
| 2 | **K2** | BERTurk cased (MIT) + yalnız-fit TAPT | tüm ağırlıklar | T02 tarifini korur → temiz ablasyon; [UNK] emoji belirteçleri |
| 3 | **K3** | XLM-RoBERTa large (MIT) | tüm ağırlıklar, LR azaltımı 0,9 | En güçlü doğrulanmış çok dilli kodlayıcı; füzyon çeşitliliği |
| koşullu | doğrulama | en iyi adayın 2. tohumu | — | yalnız devam ölçütü sağlanırsa |

**İlk eğitilecek model K1'dir**: en yüksek potansiyel ve en yüksek belirsizlik ondadır; uygunsuzsa (fp16 kararsızlığı,
yetersiz verim) birkaç dakikada elenir ve bütçe K2/K3'e kalır. Reddedilenlerin tam listesi ve gerekçeleri aşağıdaki
hücrede (kayıt defterinden) yazdırılır."""))

    add(md(r"""## 4. Kayıp fonksiyonu ve azınlık sınıfı mekanizması

Tüm adaylarda **aynı** (kontrollü) amaç: T02 sınıf ağırlıklı CE + çoklu örnek dropout başlığı
$$\mathcal L = \frac{1}{\sum_i w_{y_i}}\sum_i w_{y_i}\,\frac{1}{k}\sum_{j=1}^{k} \mathrm{CE}\big(h(\mathrm{drop}_j(z_i)),\,y_i\big),\qquad
w_c = \Big(\frac{n}{3\,n_c}\Big)^{0{,}5} = [2{,}450;\ 2{,}621;\ 0{,}610]$$
($n_c$ yalnız fit sayımları; $k = 5$, başlık dropout 0,3 — G37-E03 tam eğitimde en yüksek val Macro-F1 ve Nötr F1
kazancını veren, maliyeti yalnız başlıkta olan yöntem). Gradyan birikiminde normalizasyon **adımdaki tüm mikro-partilerin**
ağırlık toplamıyla yapılır; eksik son grup dahil, tek partideki ağırlıklı CE ile birebir aynıdır (birim testi).

**Azınlık sınıfı mekanizması (seçilen):** (i) ağırlıklı CE (agresif çoğaltma değil; G56: Nötr bilgisini artırmaz),
(ii) **çapraz uydurulmuş ofsetli dev skoruyla** kontrol noktası seçimi — ham argmax, eşiği kaymış ama temsili iyi
modelleri haksız eler (G56 §14.0), (iii) dev'de uydurulan karar ofsetleri ve (iv) T02 ile füzyon. SupCon, prototip ve
güvenilirlik ağırlıklandırması G37/G56'da sınanıp başarısız olduğundan yeniden önerilmez."""))

    add(md(r"""## 5. Aşırı öğrenmeyi önleme

G56: fit 0,835 ↔ dev 0,694. Önlemler: LoRA'da düşük rank (sınırlı kapasite artışı); kodlayıcılarda katman bazlı LR
azaltımı; çoklu örnek dropout; ısınma + doğrusal azalma; **süre ve epok sınırlı plan** (K1 ≤ 2, K3 ≤ 2, K2 = 3 epok);
koşu başına 6 dev değerlendirmesi ve 3 değerlendirmelik sabır. İzlenen: eğitim kaybı, dev NLL, sınıf F1'leri, Nötr
kesinlik/duyarlılık, sabit 3.000'lik fit alt kümesinde eğitim F1'i ve **eğitim–dev açığı**, gradyan normu, LR,
göreli güncelleme büyüklüğü. Açığın küçülmesi tek başına başarı sayılmaz; görülmemiş veride skor da artmalıdır.
SAM / R3F / SMART ≈2× hesap ister; G37-E04 (R-Drop) +0,003 ile sınırlı kaldığı için bütçe dışı bırakıldı."""))

    add(md(r"""## 6. Deney protokolü, model seçimi ve bütçe

* **Veri:** G37/G56 ile bayt bayt aynı paket. fit 66.968 (eğitim, TAPT dahil) · dev 7.441 (grup-ayrık; seçim, ofset,
  füzyon) · validation 15.949 (**daha önce defalarca incelendi — bağımsız test değildir**). Test pakette yoktur.
* **Seçim ölçütü:** dev'de çapraz uydurulmuş ofsetli Macro-F1; ayrıca en düşük sınıf F1, Nötr kesinlik/duyarlılık,
  dengeli doğruluk, kalibrasyon (ECE), çıkarım maliyeti raporlanır. Yalnız doğrulukla seçim yapılmaz.
* **Karşılaştırma:** T02 ile aynı karar prosedürü (dev'de uydurulan ofset) altında, validation'da eşleştirilmiş **metin
  grubu** bootstrap'i (2.000 tekrar) + tüm adaylar ve füzyon üzerinde **Holm** düzeltmesi.
* **Terfi (önceden sabit):** GA alt sınırı > 0 ve Holm p < 0,05; hiçbir sınıf F1'i −0,01'den fazla düşmez; Nötr
  kesinliği −0,03'ten fazla düşmez; dev skoru da T02'den yüksektir. Uygunluk otomatik dağıtım **değildir**; test, tüm
  prosedür kilitlendikten sonra yalnız proje sahibinin açık onayıyla ölçülebilir.
* **Bütçe:** FINAL 180 dk / FAST 90 dk; bütünlük testleri, indirme/yükleme, TAPT, ölçüm, eğitim, değerlendirme ve dışa
  aktarma dahil. Dışa aktarma için 8 dk rezerv. Her aday için üst sınır = min(aday sınırı, kalan − sonraki adaylara
  10'ar dk). Eğitim adım sayısı **ölçülen** hızdan planlanır; süre dolarsa döngü güvenle durur. Ek 60 dk yalnız
  `EK_SURE_ONAY = True` ile.
* **Devam ölçütü (doğrulama koşusu):** en iyi adayın dev skoru T02'den ≥ +0,010 (G56 eşleştirilmiş SH ≈0,007'nin
  ≈1,5 katı) veya T02 ile füzyonu ≥ +0,010 kazandırıyorsa ve bütçe yetiyorsa."""))

    add(md(r"""## 7. Colab ortamı ve GPU denetimi"""))
    add(code(r"""import os, sys, json, time, shutil, hashlib, zipfile, subprocess, platform
from pathlib import Path

COLAB = "google.colab" in sys.modules or os.path.exists("/content")
BASE = Path("/content") if COLAB else Path.cwd()
import torch
print(f"Python {platform.python_version()} | torch {torch.__version__} | Colab: {COLAB}")
if torch.cuda.is_available():
    ad = torch.cuda.get_device_name(0)
    yet = torch.cuda.get_device_capability(0)
    bellek = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {ad} | bellek {bellek:.1f} GB | hesaplama yeteneği {yet[0]}.{yet[1]} | "
          f"duyarlık: {'bf16 (yerel)' if yet[0] >= 8 else 'fp16 + GradScaler (T4)'}")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,driver_version", "--format=csv"])
else:
    print("⚠ GPU yok. Yalnız SMOKE_TEST çalışır; gerçek profiller GPU olmadan başlamaz.")
print(f"Boş disk: {shutil.disk_usage(str(BASE)).free / 1e9:.1f} GB")"""))

    add(md(r"""## 8. Yapılandırma ve çalışma profili

| Profil | Bütçe | İçerik |
|---|---|---|
| `SMOKE_TEST` | 15 dk (≈5 dk sürer) | Küçük rastgele modellerle tüm boru hattı (skorlar anlamsız) |
| `FAST_RESEARCH` | 90 dk | K1 (≤40 dk) + K2 (≤20 dk: TAPT 6 dk + ince ayar) + füzyon |
| `FINAL_RESEARCH` | **180 dk (varsayılan)** | K1 + K2 + K3 + koşullu doğrulama + füzyon |
| `RESUME` | kalan onaylı bütçe | Önceki klasörden devam (Drive gerekir) |

`EK_SURE_DK` (≤ 60) yalnız `EK_SURE_ONAY = True` ile eklenir. `AGIRLIK_ARA_PAKETTE`: ara paketlere en iyi ağırlıklar
(fp16; K1 ≈ 35 MB bağdaştırıcı, K2 ≈ 0,22 GB, K3 ≈ 1,1 GB) eklensin mi?"""))
    add(code(r"""PROFIL = os.environ.get("SENTIMENTTR_NB_PROFIL", "FINAL_RESEARCH")   # SMOKE_TEST | FAST_RESEARCH | FINAL_RESEARCH | RESUME
EK_SURE_DK = 0                      # OPTIONAL_EXTENSION: en çok 60
EK_SURE_ONAY = False                # ek süre için açık onay
DRIVE_KULLAN = False                # True: sonuçlar + kontrol noktaları Drive'a yazılır (RESUME için gerekli)
OTOMATIK_INDIR = True               # her ara paket ve son paket tarayıcıya indirilir
AGIRLIK_ARA_PAKETTE = {"K1": True, "K2": True, "K3": True}
SON_PAKETE_AGIRLIK = False          # son paket hafif kalsın (ağırlıklar ara paketlerde)

PAKET_ZIP = "sentimenttr_g57_colab_paketi.zip"
BEKLENEN_SHA256 = "__ZIP_SHA__"
PAKET_DIR = BASE / "g57_paket"
OUT_ROOT = BASE / "g57_sonuclar"
assert PROFIL in ("SMOKE_TEST", "FAST_RESEARCH", "FINAL_RESEARCH", "RESUME"), PROFIL
print("Profil:", PROFIL, "| çıktı:", OUT_ROOT)""".replace("__ZIP_SHA__", zip_sha)))

    add(md(r"""## 9. Eğitim paketinin yüklenmesi, SHA-256 doğrulaması ve bağımlılıklar

Paket bilgisayarınızda `data/export/sentimenttr_g57_colab_paketi.zip` konumundadır. ZIP özeti beklenenle uyuşmazsa hücre
**durur**. Ardından paket içi manifest (her dosyanın SHA-256'sı), test bölümünün yokluğu ve etiket eşlemesi denetlenir.
transformers zorla düşürülmez (Colab'daki sürüm kullanılır); yalnız eksikse `peft`/`accelerate` kurulur. API
uyumluluğu Bölüm 12'deki **GPU bütünlük testinde** eğitimden önce sınanır."""))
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
ozet = sha256_dosya(zip_yolu)
if ozet != BEKLENEN_SHA256:
    raise RuntimeError(f"SHA-256 uyuşmazlığı: {ozet} ≠ {BEKLENEN_SHA256}")
print("✔ ZIP SHA-256 doğrulandı:", ozet)
if PAKET_DIR.exists():
    shutil.rmtree(PAKET_DIR)
with zipfile.ZipFile(zip_yolu) as z:
    for ad in z.namelist():
        if ad.startswith(("/", "\\")) or ".." in Path(ad).parts:
            raise RuntimeError(f"Güvensiz yol: {ad}")
    z.extractall(PAKET_DIR)
sys.path.insert(0, str(PAKET_DIR / "src"))

import importlib.util
from packaging.version import Version
import transformers
gerekli = []
if Version(transformers.__version__) < Version("4.51"):
    gerekli.append("transformers>=4.51")
for paket, alt in (("peft", "0.15"), ("accelerate", "1.0")):
    if importlib.util.find_spec(paket) is None or Version(__import__(paket).__version__) < Version(alt):
        gerekli.append(f"{paket}>={alt}")
if gerekli:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *gerekli], check=True)
    if any(g.startswith("transformers") for g in gerekli):
        raise SystemExit("transformers güncellendi → Çalışma zamanı → Oturumu yeniden başlat, sonra tümünü çalıştırın.")
import peft
print(f"transformers {transformers.__version__} | peft {peft.__version__}"
      + ("  (⚠ 5.x yerelde doğrulanmadı; bütünlük testi sınayacak)" if Version(transformers.__version__) >= Version("5") else ""))

import numpy as np, pandas as pd
from IPython.display import display, Image, Markdown
from sentimenttr.transfer import candidates as C, data as D, evaluation as E, pipeline, persist
frames, manifest, VERI_FP = D.load_frames(PAKET_DIR)
print("✔ Paket doğrulandı:", {k: len(v) for k, v in frames.items()}, "| veri parmak izi", VERI_FP[:12],
      "| fit sınıfları", np.bincount(frames["fit"]["label_id"]).tolist())
print("Sınıf ağırlıkları (yalnız fit):", np.round(D.class_weights(frames["fit"]["label_id"].to_numpy()), 6).tolist())"""))

    add(md(r"""## 10. Kalıcılık: Google Drive (isteğe bağlı, kullanıcı onayıyla) ve ara paketler

`/content` çalışma zamanı sıfırlanınca **silinir** (G37 sonuç ZIP'i böyle kayboldu). İki bağımsız güvence:
1. **Ara paket (varsayılan açık):** her aday bittiği anda `g57_ara_<koşu>_<zaman>.zip` (metrikler, geçmiş, yapılandırma,
   dev/val log-olasılıkları, belirteçleyici, seçilirse fp16 ağırlık / LoRA bağdaştırıcısı; SHA-256 manifestli) üretilir
   ve tarayıcıya indirilir.
2. **Drive (`DRIVE_KULLAN = True`):** tüm çıktı klasörü (kontrol noktaları dahil) `MyDrive/sentimenttr_g57/` altına yazılır;
   `RESUME` yalnız bununla mümkündür. Paket ve yorum metinleri Drive'a kopyalanmaz. Drive'ı bağlamak sizin kararınızdır."""))
    add(code(r"""DRIVE_DIR = None
if DRIVE_KULLAN:
    if not COLAB:
        raise RuntimeError("Drive yalnız Colab'da bağlanabilir.")
    from google.colab import drive
    drive.mount("/content/drive")
    OUT_ROOT = Path("/content/drive/MyDrive/sentimenttr_g57/sonuclar")
    DRIVE_DIR = Path("/content/drive/MyDrive/sentimenttr_g57/paketler")
    print("Çıktılar Drive'a yazılacak:", OUT_ROOT)
else:
    print("Drive kapalı → ara paketler her adaydan sonra indirilecek. RESUME bu modda mümkün değildir.")
if PROFIL == "RESUME" and not (OUT_ROOT / "butce.json").exists():
    raise RuntimeError("RESUME için önceki oturumun butce.json'u bulunamadı (Drive'ı açın ve aynı klasörü kullanın).")
OUT_ROOT.mkdir(parents=True, exist_ok=True)"""))

    add(md(r"""## 11. Önceki çalışmalar: kurtarılan G37 sonuçları ve T02 referansı

T02 dağıtımdaki modeldir (test: Accuracy 0,9183 · Macro-F1 0,6773 · Olumsuz F1 0,7042 · Nötr F1 0,3617 · Olumlu F1
0,9659 — G10'da bir kez ölçüldü). Aşağıda T02'nin dev/val log-olasılıklarıyla **bu defterin karar prosedürü** altında
yeniden değerlendirmesi ve G37'den kurtarılan koşu tablosu gösterilir. Bu sayılar yeni adayların ölçüleceği çıtadır."""))
    add(code(r"""REF = json.loads((PAKET_DIR / "reference" / "t02_reference.json").read_text(encoding="utf-8"))
print("T02 özgün test özeti (yalnız bilgi):", {k: REF["original_test_summary_only"][k] for k in
      ("accuracy", "macro_f1", "f1_Olumsuz", "f1_Nötr", "f1_Olumlu")})
folds = D.dev_folds(frames["dev"]["group"].to_numpy())
t02 = pipeline.reference_t02(PAKET_DIR, frames, folds)["eval"]
display(pd.DataFrame({"dev ham": t02["dev_raw"], "dev çapraz ofset": t02["dev_crossfit"],
                      "val ham": t02["val_raw"], "val dev-ofsetli": t02["val_offset"]}).T)
g37 = pd.read_csv(PAKET_DIR / "reference" / "g37_kurtarilan_kosular.csv")
print("G37 kurtarılan koşular:", g37.groupby("asama").size().to_dict(), "| toplam eğitim süresi",
      round(g37["sure_dk"].sum()), "dk")
display(g37[g37["asama"] != "pilot"].sort_values("val_macro_f1", ascending=False)
        [["kosu", "aciklama", "dev_macro_f1", "val_macro_f1", "val_f1_Notr", "val_f1_Olumsuz", "sure_dk"]])
print("\nReddedilen yaklaşımlar (gerekçeli):")
for ad, neden in C.REJECTED:
    print(f" • {ad}: {neden}")
for k, v in C.RATIONALE.items():
    display(Markdown(f"**{k}** — {v}"))"""))

    add(md(r"""## 12. Eğitim (canlı ilerleme): bütünlük → uygunluk → adaylar → doğrulama → füzyon → dışa aktarma

Bu tek hücre tüm araştırmayı bütçe içinde yürütür:
1. **GPU bütünlük testi** (kayıp referansı + gradyan denetimi, kısmi birikim, zorlanmış fp16 taşmasında zamanlayıcı
   senkronu, ısınma eğrisi, devam eşdeğerliği, LoRA gradyan akışı ve kaydet/yükle). Biri başarısızsa **eğitim başlamaz**.
2. Her aday için: model kartı (lisans + commit SHA sabitleme) → (K2) TAPT → **uygunluk ölçümü** (bellek, sn/adım,
   değerlendirme hızı, belirteç verimliliği/kesilme, sonluluk, gradyan akışı, eğitilebilir parametre) → plan → eğitim →
   en iyi ağırlıkla dev/val tahmini → **ara paket + indirme**. Uygunsuz model eğitilmez (K1 → 0.6B yedeği).
3. Devam ölçütü sağlanırsa doğrulama (2. tohum). 4. T02 + adaylar füzyonu, bootstrap + Holm. 5. Hafif son paket.

Canlı tablo: aşama, model, epok, geçen süre, kalan bütçe, eğitilebilir parametre, GPU belleği, başarılı/atlanan
güncelleme, Accuracy, Macro-F1 (ham | çapraz ofset), en düşük sınıf F1, sınıf F1'leri, Nötr kesinlik/duyarlılık,
eğitim–dev açığı, en iyi nokta. Uyarılar gizlenmez."""))
    add(code(r"""ayar = pipeline.Settings(
    profile=PROFIL if PROFIL != "RESUME" else "FINAL_RESEARCH", resume=(PROFIL == "RESUME"),
    package_dir=PAKET_DIR, out_root=OUT_ROOT, drive_dir=DRIVE_DIR, download=OTOMATIK_INDIR and COLAB,
    include_weights=AGIRLIK_ARA_PAKETTE, final_weights=SON_PAKETE_AGIRLIK,
    extension_min=EK_SURE_DK, extension_approved=EK_SURE_ONAY, live=True)
if PROFIL != "SMOKE_TEST" and not torch.cuda.is_available():
    raise RuntimeError("GPU yok: gerçek profiller başlatılmaz (uzun CPU eğitimi yasak).")
OZET = pipeline.run(ayar)"""))

    add(md(r"""## 13. Sonuçlar: merkezi tablo, öğrenme eğrileri, istatistik

Tablo validation'da **dev'de uydurulan** karar kuralıyla hesaplanır (ham argmax ayrıca `val_ham_macro_f1`). Δ ve GA
T02'ye göredir (aynı prosedür); `p_holm` tüm adaylar + füzyon üzerinde düzeltilmiştir; `terfi_uygun` önceden sabit
ölçütlerin tamamını gerektirir."""))
    add(code(r"""tablo_yolu = OUT_ROOT / "sonuc_tablosu.csv"
if tablo_yolu.exists():
    tablo = pd.read_csv(tablo_yolu)
    display(tablo)
    for p in sorted((OUT_ROOT / "figures").glob("*.png")):
        display(Image(filename=str(p), width=1000))
    print("Uygunluk ölçümleri:")
    for b in sorted((OUT_ROOT / "runs").glob("*/benchmark.json")):
        j = json.loads(b.read_text(encoding="utf-8"))
        print(f" {j['run_id']}: {j['precision']} | {j['sec_per_step']} sn/adım | bellek {j['gpu_peak_gb']} GB | "
              f"eğitilebilir {j['params']['params_trainable']:,}/{j['params']['params_total']:,} | max_len {j['max_len']} "
              f"(kesilme %{100 * j['length_stats']['truncated_share_at_chosen']:.1f}) | plan {j['plan']['planned_epochs']} epok")
    print("Sonuçlar (atlanan/uygunsuz dahil):", json.dumps(OZET["outcomes"], ensure_ascii=False, default=str)[:1500])
    print("Doğrulama kararı:", OZET["confirmation"])
else:
    print("Tamamlanan aday yok; günlüğe bakın:", OUT_ROOT / "calisma_gunlugu.txt")"""))

    add(md(r"""## 14. Gerçek sonuçların yorumu

Aşağıdaki hücre yorumu **ölçülen** sayılardan kurala dayalı olarak üretir (önceden yazılmış bir başarı anlatısı yoktur).
Yorum yapılırken: (i) validation daha önce incelenmiş geliştirme verisidir, (ii) GA'sı 0'ı içeren fark "iyileşme"
değildir, (iii) Nötr F1 artışı Nötr kesinliğinin çöküşüyle gelmişse kabul edilmez."""))
    add(code(r"""if tablo_yolu.exists():
    oz = json.loads((OUT_ROOT / "g57_ozet.json").read_text(encoding="utf-8"))
    ref = tablo[tablo["model"] == "T02"].iloc[0]
    for _, r in tablo[tablo["model"] != "T02"].iterrows():
        b = oz["bootstrap"].get(r["model"], {})
        lo, hi = b.get("ci95", [float("nan"), float("nan")])
        uygun = oz["promotion"].get(r["model"], {}).get("eligible", False)
        d = r["val_macro_f1"] - ref["val_macro_f1"]
        if uygun:
            durum = "güvenilir iyileşme (önceden sabit terfi ölçütlerinin tamamı sağlandı)"
        elif lo <= 0 <= hi:
            durum = "T02'den istatistiksel olarak ayırt edilemez"
        elif hi < 0:
            durum = "T02'den güvenilir biçimde kötü"
        else:
            durum = "GA sıfırın üstünde ama diğer terfi ölçütleri (Holm/sınıf/Nötr kesinliği/dev) sağlanmadı"
        print(f"{r['model']:>8}: Macro-F1 {r['val_macro_f1']:.4f} (Δ {d:+.4f}, GA [{lo:+.4f}, {hi:+.4f}], "
              f"p_holm {b.get('p_holm', float('nan')):.3f}) | Nötr F1 {r['val_f1_Nötr']:.3f} "
              f"(P {r['val_precision_Nötr']:.3f} / R {r['val_recall_Nötr']:.3f}) | en düşük sınıf F1 "
              f"{r['val_min_class_f1']:.3f} → {durum}")
    print("\nHedefler (≥0,85 Macro-F1, ≥0,80 Nötr F1) iddialı araştırma hedefleridir; ulaşılamaması ölçülmüş bir sonuçtur.")"""))

    add(md(r"""## 15. Sınırlılıklar

* Validation 15.949 kayıt G17–G56 boyunca defalarca incelendi; buradaki karşılaştırma **geliştirme** kanıtıdır.
* Dev 7.441 kayıt (361 Nötr): eşleştirilmiş Macro-F1 SH ≈0,007; küçük farklar gürültüdür.
* G56: 2★/3★/4★ metinleri temsil uzayında örtüşür (etiket belirsizliği); Nötr F1 ≥0,80 hedefi bu veriyle **ölçülmüş**
  bir tavana çarpabilir. Bu bir mazeret değil, raporlanması gereken bir bulgudur.
* Her aday tek tohumla eğitilir (doğrulama koşusu koşullu); tohum oynaklığı ≈0,002–0,005.
* K1/K3 adayları 180 dk içinde 1–2 epok görür; daha uzun eğitimin etkisi ölçülmemiştir.
* G37 ağırlıkları ve koşu başına tahminleri kayıp olduğundan G37 modelleri füzyona katılamaz.
* GPU'ya özgü davranışlar (gerçek fp16 taşma sıklığı, Qwen3/XLM-R bellek ve hız, Colab transformers sürümüyle uyum)
  yalnız bu defter çalıştığında doğrulanır."""))

    add(md(r"""## 16. Devam (RESUME), yeniden indirme ve içe aktarma

* **Bağlantı koptuysa:** Drive açıksa `PROFIL = "RESUME"` → tümünü çalıştır. Tamamlanan adaylar (imza eşleşirse)
  yeniden eğitilmez; yarım kalan aday son değerlendirme kontrol noktasından (ağırlık + optimizer + zamanlayıcı + ölçekleyici
  + RNG) sürer; bütçe `butce.json`'daki harcanan süreden devam eder. Drive kapalıysa indirilen ara paketler korunur;
  kalan adaylar `FAST_RESEARCH`/`FINAL_RESEARCH` ile yeni klasörde çalıştırılabilir (tamamlananlar tekrarlanmamalıdır).
* **Yerelde:** `python -m sentimenttr.transfer.importer --zip g57_sonuclar_*.zip --zip g57_ara_K1_*.zip …`"""))
    add(code(r"""for z in sorted((OUT_ROOT / "paketler").glob("*.zip")):
    print(f"{z.name}  {z.stat().st_size / 1e6:.1f} MB  SHA-256 {sha256_dosya(z)}")
# Yeniden indirmek için:  from google.colab import files; files.download(str(<yol>))"""))
    return c


def build() -> Path:
    manifest = json.loads(PACKAGE_MANIFEST.read_text(encoding="utf-8"))
    nb = new_notebook(cells=cells(manifest["zip_sha256"]))
    nb.metadata.update({"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                        "kernelspec": {"name": "python3", "display_name": "Python 3"},
                        "language_info": {"name": "python"}})
    nbformat.validate(nb)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUT)
    return OUT


if __name__ == "__main__":
    p = build()
    print(p.relative_to(ROOT).as_posix(), "yazıldı;", len(nbformat.read(p, as_version=4).cells), "hücre")
