"""G13: Kayıtlı sonuçlardan Türkçe bilimsel defterleri üretir (çıktısız kaydedilir).

Defterler model eğitmez, test bölümünü yüklemez; yalnızca reports/metrics altındaki toplu sonuçları okur.
Kullanım:  python scripts/build_notebooks.py [--execute]   (--execute: çalıştırıp doğrular, çıktıları kaydetmez)
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = """from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"
pd.set_option("display.precision", 4)

def oku(ad):
    return json.loads((METRICS / ad).read_text(encoding="utf-8"))"""


def modelling_notebook():
    cells = [
        new_markdown_cell("""# 02 — Modelleme deneyleri ve nihai model seçimi

Bu defter SentimentTR projesinde denenen model ailelerini **yalnızca validation sonuçlarıyla** karşılaştırır ve nihai
modelin nasıl seçildiğini belgeler. Hiçbir model yeniden eğitilmez; tüm değerler `reports/metrics/` altındaki kayıtlı
çıktılardan okunur.

**Sınıf tanımı:** 1–2★ Olumsuz, 3★ Nötr, 4–5★ Olumlu. Model girdisi yalnızca `clean_text` alanıdır; puan, ürün adı ve
yorum kimliği tahmin özelliği olarak kullanılmaz.

**Bölme:** Metin grubu ayrık, sınıf tabakalı 74.409 / 15.949 / 15.946 (train / validation / test).
Test bölümü model seçimi dondurulana kadar hiç açılmamıştır."""),
        new_code_cell(SETUP),
        new_markdown_cell("""## 1. Veri hazırlama ve Türkçe ön işleme
Ham CSV değiştirilmeden SQLite Bronze katmanına alınır; Silver katmanında Unicode normalizasyonu, Türkçe'ye duyarlı
küçük harf dönüşümü, boşluk düzenleme ve e-posta/URL/telefon/kullanıcı adı maskeleme uygulanır; tam tekrarlar çıkarılır.
Gold katmanı yalnızca `clean_text` girdisini ve yıldızdan türetilmiş hedefi içerir. (Ayrıntılı keşif: `01_veri_analizi.ipynb`.)"""),
        new_code_cell("""etl = oku("etl_summary.json")
on = oku("preprocessing_summary.json")
muhasebe = pd.Series({
    "Ham kayıt (Bronze)": etl["bronze_silver_gold"]["bronze_record_count"],
    "Çıkarılan tam tekrar": etl["exact_duplicate_rows_removed"],
    "Model girdisi (Gold)": etl["bronze_silver_gold"]["gold_model_ready_record_count"],
    "Ön işleme sonrası boş metin": on["empty_after_preprocessing_rows"],
}, name="kayıt")
display(muhasebe.to_frame())
assert muhasebe["Ham kayıt (Bronze)"] - muhasebe["Çıkarılan tam tekrar"] == muhasebe["Model girdisi (Gold)"]
display(pd.DataFrame({"son sayı": on["final_class_counts"], "pay (%)": on["final_class_percentages"],
                      "korunma oranı (%)": on["class_retention_rates_percent"]}))"""),
        new_markdown_cell("""## 2. Grup-ayrık veri bölmesi
Aynı temizlenmiş metin (metin grubu) yalnızca tek bir bölümde yer alır; bölme StratifiedGroupKFold ile üretilip
SHA-256 parmak iziyle dondurulmuştur. Parmak izi, tüm deneylerin aynı bölmeyi kullandığını kanıtlar."""),
        new_code_cell("""split = oku("split_summary.json")
print("Parmak izi:", split["assignment_fingerprint"])
print("Algoritma:", split["algorithm"])
display(pd.DataFrame({b: {"kayıt": v["record_count"], **v["class_counts"]} for b, v in split["partitions"].items()}).T)
display(pd.Series(split["leakage_checks"], name="sızıntı denetimi").to_frame())"""),
        new_markdown_cell("""## 3. Tüm adayların validation karşılaştırması
Birincil ölçüt **Macro-F1**'dir: veri yaklaşık %90 olumlu olduğundan doğruluk (accuracy) tek başına yanıltıcıdır.
`genelleme_açığı` = eğitim örneklemi Macro-F1 − validation Macro-F1."""),
        new_code_cell("""karsilastirma = pd.read_csv(METRICS / "transformer_comparison.csv")
karsilastirma.sort_values("macro_f1", ascending=False)[
    ["grup", "aday", "açıklama", "accuracy", "macro_f1", "f1_Olumsuz", "f1_Nötr", "f1_Olumlu", "genelleme_açığı"]]"""),
        new_code_cell("""display(Image(filename=FIGURES / "rapor" / "model_karsilastirma_validation.png", width=820))
display(Image(filename=FIGURES / "rapor" / "sinif_bazinda_f1_validation.png", width=820))"""),
        new_markdown_cell("""**Yorum:** Klasik TF-IDF modelleri, sıralı/hiyerarşik formülasyonlar ve dondurulmuş e5 gömmeleri validation
Macro-F1 ≈ 0,65–0,66 civarında birbirine yakın sonuçlar verdi. Bu gözlenen bir plato'dur; matematiksel bir üst sınır
olarak yorumlanmamalıdır. Sınıf ağırlıklı BERTurk ince ayarı (T02) özellikle Nötr ve Olumsuz sınıflarda kazanım sağladı."""),
        new_markdown_cell("""## 4. BERTurk ince ayar deneyleri (T01, T02)
Eğitim Google Colab T4 GPU üzerinde yapıldı; erken durdurma ve kontrol noktası seçimi eğitim bölümünden ayrılmış
grup-ayrık bir geliştirme (dev) parçasıyla yapıldı. Validation, kontrol noktası seçiminde kullanılmadı."""),
        new_code_cell("""egriler = pd.read_csv(METRICS / "berturk_learning_curves.csv")
display(egriler[["experiment", "epoch", "train_monitor_loss", "dev_loss", "dev_macro_f1", "best"]])
display(Image(filename=FIGURES / "rapor" / "berturk_ogrenme_egrileri.png", width=900))"""),
        new_markdown_cell("""**Aşırı öğrenme değerlendirmesi:** T02'de eğitim kaybı düşmeye devam ederken dev kaybı 2. epoktan sonra
yükselmeye başlamıştır (0,217 → 0,227). Dev Macro-F1 ise 3. epokta en yüksektir; bu nedenle aşırı öğrenme
**başlangıç aşamasındadır**. T02'nin genelleme açığı (0,149) T01'den (0,043) büyüktür, ancak klasik modellerle
benzer düzeydedir."""),
        new_code_cell("""display(Image(filename=FIGURES / "rapor" / "genelleme_acigi.png", width=820))"""),
        new_markdown_cell("""## 5. İstatistiksel karşılaştırma ve seçim
Farklar, metin grubu düzeyinde eşleştirilmiş bootstrap (2.000 tekrar, tohum 42) ile değerlendirildi.
Seçim politikası: en yüksek validation Macro-F1; 0,005 içindeki adaylar eşit kabul edilir, ardından azınlık
(Nötr + Olumsuz) F1 toplamı, genelleme açığı ve çıkarım maliyeti."""),
        new_code_cell("""secim = oku("final_model_selection.json")
farklar = pd.DataFrame(secim["bootstrap"]["differences"]).T
display(farklar)
print(secim["decision"]["rationale"])"""),
        new_code_cell("""kayit = oku("final_model_registry.json")
print("Seçilen model:", kayit["selected_model_id"], "| test seçimden önce açıldı mı:", kayit.get("test_partition_accessed_before_freeze"))
display(Image(filename=FIGURES / "rapor" / "t02_validation_karisiklik_matrisi.png", width=520))"""),
        new_markdown_cell("""## 6. Sonuç
- Nihai model **G092-T02** (sınıf ağırlıklı BERTurk ince ayarı), validation Macro-F1 **0,692**.
- T04 füzyonu (0,693) ile fark bootstrap aralığı içinde sıfırı kapsadığından daha basit tek model tercih edildi.
- Hafif alternatif: G091-010 (TF-IDF LR+SVC topluluğu), validation Macro-F1 0,657.
- Bağımsız test değerlendirmesi için `04_nihai_degerlendirme_ve_hata_analizi.ipynb` defterine bakınız."""),
    ]
    return cells


def evaluation_notebook():
    cells = [
        new_markdown_cell("""# 04 — Bağımsız test değerlendirmesi ve hata analizi

Bu defter, model seçimi dondurulduktan **sonra** yalnızca bir kez yapılan bağımsız test değerlendirmesinin
sonuçlarını ve hata analizini sunar. Test sonuçlarına göre hiçbir ayar, eşik veya kalibrasyon değiştirilmemiştir.
Satır düzeyindeki test tahminleri ve yorum metinleri gizlilik gereği depoda tutulmaz; burada yalnızca toplu sonuçlar
okunur."""),
        new_code_cell(SETUP),
        new_markdown_cell("## 1. Test protokolü"),
        new_code_cell("""test = oku("final_test_evaluation.json")
print(json.dumps(test["protocol"], ensure_ascii=False, indent=2)[:1500])"""),
        new_markdown_cell("## 2. Genel ve sınıf bazında test başarımı (%95 grup bootstrap güven aralıkları)"),
        new_code_cell("""f = test["final_model"]
ozet = {k: f[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}
display(pd.Series(ozet, name="G092-T02 test").to_frame())
display(pd.DataFrame(f["per_class"]).T)
display(pd.read_csv(METRICS / "final_test_comparison.csv"))"""),
        new_code_cell("""for ad in ["test_karisiklik_matrisi", "validation_test_karsilastirma", "test_model_karsilastirma"]:
    display(Image(filename=FIGURES / "g10" / f"{ad}.png", width=760))"""),
        new_markdown_cell("""**Yorum:** Test Macro-F1 (0,677) validation değerinin (0,692) biraz altındadır; fark güven aralıkları ile
uyumludur ve seçim aşamasında hafif iyimserlik beklenen bir durumdur. Nötr sınıfı (F1 0,362) en zor sınıf olmaya
devam etmektedir."""),
        new_markdown_cell("""## 3. Güvenilirlik (kalibrasyon)
Ham softmax olasılıkları sınıf olasılığı olarak sunulmaz; uygulamadaki "tahmini güvenilirlik" yalnızca dev parçası
üzerinde öğrenilmiş izotonik bir eşlemedir."""),
        new_code_cell("""display(pd.json_normalize(f["reliability"], sep=".").T)
display(Image(filename=FIGURES / "g10" / "test_guvenilirlik_diyagrami.png", width=620))"""),
        new_markdown_cell("## 4. Hata analizi: hata akışları, alt gruplar ve yıldız bazında doğruluk"),
        new_code_cell("""hata = oku("error_analysis.json")
display(pd.json_normalize(hata["errors"], sep=".").T.head(40))
alt = pd.read_csv(METRICS / "error_analysis_subsets.csv")
display(alt[["group", "subset", "n", "accuracy", "macro_f1", "macro_f1_g091_010"]])"""),
        new_code_cell("""for ad in ["hata_akislari", "alt_grup_performansi", "yildiza_gore_dogruluk"]:
    display(Image(filename=FIGURES / "g11" / f"{ad}.png", width=760))"""),
        new_markdown_cell("""## 5. Açıklanabilirlik
İki tamamlayıcı yöntem kullanıldı: BERTurk için **kelime çıkarma duyarlılığı** (occlusion) ve klasik model için
**doğrusal katsayılar**. Her iki ölçüt de nedensel açıklama değildir; modelin hangi ifadelere duyarlı olduğunu
gösteren tanısal göstergelerdir. Dikkat (attention) ağırlıkları tek başına açıklama olarak kullanılmamıştır."""),
        new_code_cell("""for ad in ["berturk_kelime_duyarliligi", "sozcuksel_katsayilar"]:
    display(Image(filename=FIGURES / "g11" / f"{ad}.png", width=760))"""),
        new_markdown_cell("""## 6. Sınırlılıklar
- Etiketler yıldız puanından türetilmiştir; puan ile metin çelişebilir (ör. 3★ ama olumlu metin). İnsan etiketlemesi
  **yapılmamıştır**; 60 satırlık inceleme formu yalnızca yerel olarak hazırlanmıştır.
- Veri tek bir platform ve sınırlı ürün kategorilerinden gelir; başka alanlara genellenebilirlik doğrulanmamıştır.
- Nötr sınıfı az örnekli ve anlamsal olarak belirsizdir; F1 değeri düşüktür.
- Test sonuçları tek bir bölme üzerindedir; güven aralıkları grup bootstrap ile verilmiştir."""),
    ]
    return cells


def build(execute: bool = False) -> list[Path]:
    written = []
    for name, cells in (("02_modelleme_ve_model_secimi.ipynb", modelling_notebook()),
                        ("04_nihai_degerlendirme_ve_hata_analizi.ipynb", evaluation_notebook())):
        nb = new_notebook(cells=cells, metadata={"language_info": {"name": "python"},
                                                  "kernelspec": {"name": "python3", "display_name": "Python 3"}})
        path = NB_DIR / name
        if execute:
            from nbclient import NotebookClient

            run = nbformat.from_dict(nb)
            NotebookClient(run, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
            print("çalıştırıldı (hatasız):", name)
        nbformat.write(nb, path)  # çıktısız kaydedilir
        written.append(path)
    return written


if __name__ == "__main__":
    for p in build(execute="--execute" in sys.argv):
        print("yazıldı:", p.relative_to(ROOT))
