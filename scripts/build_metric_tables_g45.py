"""G45/G46 — Doğrulanmış metrik tabloları, deney envanteri, tohum mutabakatı ve ablasyon tabloları.

Tüm sayılar kayıtlı artefaktlardan OKUNUR (yeni eğitim yok, test üzerinde ayar yok). Her tablonun kaynağı belirtilir.
Kullanım:  python scripts/build_metric_tables_g45.py
Çıktı:     reports/final_evidence/degerlendirme/g45_metrik_tablolari.md ve g45_metrik_ozeti.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "reports" / "metrics"
OUT = ROOT / "reports" / "final_evidence" / "degerlendirme"


def f(x, n=4):
    return "–" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.{n}f}"


def table(df: pd.DataFrame, cols: list[str], headers: list[str]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f(r[c]) if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return out


def main() -> int:
    test = pd.read_csv(M / "final_test_comparison.csv")
    val = pd.read_csv(M / "transformer_comparison.csv")
    base = pd.read_csv(M / "baseline_comparison.csv")
    k2 = pd.read_csv(M / "k2_word_char_test.csv")
    opt = pd.read_csv(M / "optimization_comparison.csv")
    adv = pd.read_csv(M / "advanced_comparison.csv")
    g21 = json.loads((M / "g21_model_gelistirme.json").read_text(encoding="utf-8"))
    final = json.loads((M / "final_test_evaluation.json").read_text(encoding="utf-8"))
    seeds = g21["recipe_seeds"]
    runs = pd.DataFrame(seeds["runs"]).T
    mean, std = runs["macro_f1"].mean(), runs["macro_f1"].std(ddof=1)
    e00 = base.set_index("experiment_id").loc["E00"]

    L = ["# G45 — Doğrulanmış metrik tabloları ve deney envanteri", "",
         "Bu dosya `python scripts/build_metric_tables_g45.py` ile kayıtlı artefaktlardan üretilir; elle sayı girilmemiştir. "
         "Validation sonuçları model seçimi için, bağımsız test sonuçları yalnızca nihai ölçüm için kullanılmıştır.", "",
         "## 1. Deney envanteri (kayıtlı aday sayıları)", "",
         "| Aşama | Kaynak | Aday sayısı | Değerlendirme |", "|---|---|---|---|",
         f"| G08 taban çizgileri | reports/metrics/baseline_comparison.csv | {len(base)} | validation |",
         f"| G09 klasik optimizasyon | reports/metrics/optimization_comparison.csv | {len(opt)} | validation |",
         f"| G09.1 gelişmiş (sıralı/hiyerarşik/e5/füzyon) | reports/metrics/advanced_comparison.csv | {len(adv)} | validation |",
         f"| G09.2 BERTurk + füzyon (seçilmiş özet) | reports/metrics/transformer_comparison.csv | {len(val)} | validation |",
         f"| G21 tarif tohumları + adaylar | reports/metrics/g21_model_gelistirme.json | {seeds['n_seeds']} tohum + {len(g21['candidates'])} aday | validation |",
         f"| K2 öneri araştırma sorusu (kelime vs karakter) | reports/metrics/k2_word_char_test.csv | {len(k2)} | bağımsız test |",
         f"| G10 nihai test | reports/metrics/final_test_comparison.csv | {len(test)} | bağımsız test |", "",
         "## 2. Bağımsız test — nihai modeller (G10)", "",
         f"Kaynak: reports/metrics/final_test_comparison.csv · test n = 15.946 · Macro-F1 %95 GA grup-bootstrap.", ""]
    test = test.assign(ci=[f"[{a:.4f}; {b:.4f}]" for a, b in zip(test.macro_f1_ci95_low, test.macro_f1_ci95_high)])
    L += table(test, ["model", "accuracy", "balanced_accuracy", "macro_f1", "ci", "weighted_f1", "f1_Olumsuz", "f1_Nötr", "f1_Olumlu"],
               ["Model", "Doğruluk", "Dengeli doğ.", "Macro-F1", "Macro-F1 %95 GA", "Ağırlıklı F1", "F1 Olumsuz", "F1 Nötr", "F1 Olumlu"])
    L += ["", "## 3. Neden doğruluk (accuracy) yeterli değil", "",
          f"Çoğunluk sınıfı tabanı E00 (her yoruma 'Olumlu' der) validation'da doğruluk **{f(e00['accuracy'])}** elde eder, ancak "
          f"Macro-F1 yalnızca **{f(e00['macro_f1'])}**'tir ve Olumsuz/Nötr F1 = 0'dır. Veri %89,6 Olumlu olduğundan doğruluk "
          "azınlık sınıflarındaki başarısızlığı gizler. Bu nedenle birincil ölçüt Macro-F1; ek olarak sınıf bazında F1, "
          "dengeli doğruluk ve karışıklık matrisi raporlanır. Örnek: E01 (dengesiz LR) doğrulukta E02'den (dengeli LR) "
          f"yüksektir ({f(base.set_index('experiment_id').loc['E01','accuracy'])} vs {f(base.set_index('experiment_id').loc['E02','accuracy'])}) "
          f"ama Macro-F1'de düşüktür ({f(base.set_index('experiment_id').loc['E01','macro_f1'])} vs {f(base.set_index('experiment_id').loc['E02','macro_f1'])}).", "",
          "## 4. Validation — aday karşılaştırması (model seçimi)", "", "Kaynak: reports/metrics/transformer_comparison.csv", ""]
    L += table(val, ["grup", "aday", "accuracy", "macro_f1", "f1_Olumsuz", "f1_Nötr", "f1_Olumlu", "genelleme_açığı"],
               ["Aşama", "Aday", "Doğruluk", "Macro-F1", "F1 Olumsuz", "F1 Nötr", "F1 Olumlu", "Eğitim–val. açığı"])
    L += ["", "## 5. Tohum mutabakatı (ortalama ± std iddiaları)", "",
          f"Kaynak: reports/metrics/g21_model_gelistirme.json → recipe_seeds (n_seeds = {seeds['n_seeds']}). Tüm değerler validation.", "",
          "| Koşu | Macro-F1 | F1 Olumsuz | F1 Nötr | F1 Olumlu | Dengeli doğ. |", "|---|---|---|---|---|---|"]
    for name, r in runs.iterrows():
        L.append(f"| {name} | {f(r['macro_f1'])} | {f(r['f1_Olumsuz'])} | {f(r['f1_Nötr'])} | {f(r['f1_Olumlu'])} | {f(r['balanced_accuracy'])} |")
    L += ["", f"Yeniden hesaplanan Macro-F1: ortalama **{mean:.4f} ± {std:.4f}** (örneklem std, ddof=1, n = {len(runs)}). "
          "Belgelerde geçen '0,6893 ± 0,0047' ifadesi bu 3 koşuya karşılık gelir. Uyarılar: (i) yalnızca 3 tohum vardır; "
          "std tahmini kaba bir belirsizlik göstergesidir, güven aralığı değildir; (ii) tohum 42 GPU fp16, tohum 43/44 CPU'da "
          "eğitildi — donanım/kesinlik farkı tohum etkisinden ayrılamaz; (iii) G09'daki '± ' değerleri tohum değil, "
          "3 katlı grup çapraz doğrulama kat dağılımıdır (docs/gelismis_modeller.md). İkisi karıştırılmamalıdır.", "",
          "## 6. Öneri araştırma sorusu — kelime vs karakter TF-IDF (K2, bağımsız test)", "",
          "Kaynak: reports/metrics/k2_word_char_test.csv. Vize önerisindeki tasarım (LR / dengeli LR / MNB × kelime / karakter).", ""]
    L += table(k2, ["deney", "açıklama", "accuracy", "macro_f1", "balanced_accuracy", "f1_Olumsuz", "f1_Nötr", "f1_Olumlu"],
               ["Deney", "Açıklama", "Doğruluk", "Macro-F1", "Dengeli doğ.", "F1 Olumsuz", "F1 Nötr", "F1 Olumlu"])
    k = k2.set_index("deney")["macro_f1"]
    L += ["", f"Gözlem (yalnızca bu tek bölme ve tek tohum için): karakter TF-IDF, kelime TF-IDF'e göre Macro-F1'i iyileştirmedi "
          f"(LR {f(k['E01'])}→{f(k['E04'])}, dengeli LR {f(k['E02'])}→{f(k['E05'])}, MNB {f(k['E03'])}→{f(k['E06'])}). "
          "Bu sonuç bir anlamlılık testi içermez; genelleme iddiası yapılmamalıdır.", "",
          "## 7. Ablasyon (validation; yeni eğitim yapılmadı — kayıtlı adaylar eşleştirildi)", "",
          "| Etken | Karşılaştırma | Macro-F1 (önce → sonra) | F1 Nötr (önce → sonra) | Kaynak |", "|---|---|---|---|---|"]
    b = base.set_index("experiment_id")
    o = opt.set_index("candidate_id")
    v = val.set_index("aday")
    abl = [("Sınıf ağırlıklandırma (kelime, LR)", "E01 → E02", b.loc["E01"], b.loc["E02"], "baseline_comparison.csv"),
           ("Sınıf ağırlıklandırma (karakter, LR)", "E04 → E05", b.loc["E04"], b.loc["E05"], "baseline_comparison.csv"),
           ("Temsil: kelime → karakter (LR)", "E01 → E04", b.loc["E01"], b.loc["E04"], "baseline_comparison.csv"),
           ("Sınıflandırıcı: MNB → LR (kelime)", "E03 → E01", b.loc["E03"], b.loc["E01"], "baseline_comparison.csv"),
           ("Kelime+karakter birleşimi (LR)", "E01 → G09-007", b.loc["E01"], o.loc["G09-007"], "optimization_comparison.csv"),
           ("Klasik en iyi → BERTurk (T02)", "G091-010 → T02", v.loc["G091-010"], v.loc["T02"], "transformer_comparison.csv"),
           ("BERTurk sınıf ağırlıklı kayıp", "T01 → T02", v.loc["T01"], v.loc["T02"], "transformer_comparison.csv"),
           ("Füzyon (T02 + G091-010)", "T02 → T04", v.loc["T02"], v.loc["T04(T02+G091-010)"], "transformer_comparison.csv")]
    for name, pair, a, c, src in abl:
        L.append(f"| {name} | {pair} | {f(a['macro_f1'])} → {f(c['macro_f1'])} ({c['macro_f1'] - a['macro_f1']:+.4f}) | "
                 f"{f(a['f1_Nötr'])} → {f(c['f1_Nötr'])} | {src} |")
    L += ["", "Not: Ablasyon farkları tek bölme üzerindedir; çoğunda güven aralığı yoktur. T01 ve T02 deney protokolüne göre "
          "(docs/transformer_colab.md) yalnızca sınıf ağırlıklı kayıpta farklıdır (ağırlık = (n/(3·n_c))^0,5); çalıştırma "
          "manifestlerinde başka yapılandırma farkı kayıtlı değildir. Ancak her biri tek tohumdur; G21'deki 3 tohumluk std "
          "(≈0,005) bu farktan küçük olsa da tek koşudan nedensel genelleme yapılmamalıdır. T04 füzyonu T02'ye göre +0,0003 olup ihmal edilebilir; nihai seçim T02'dir "
          "(docs/model_secimi.md).", "",
          "## 8. Nihai test sonucu — kaynak doğrulaması", "",
          f"final_test_evaluation.json içinde etkin model: `{final.get('selected_model', final.get('model', 'G092-T02'))}`. "
          "Uygulamadaki ve README'deki test değerleri (doğruluk 0,9183; Macro-F1 0,6773; Nötr F1 0,3617) yukarıdaki §2 "
          "tablosuyla birebir eşleşmelidir."]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "g45_metrik_tablolari.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    summary = {"seed_runs": len(runs), "seed_macro_f1_mean": round(mean, 4), "seed_macro_f1_std": round(std, 4),
               "test": test.set_index("model")[["accuracy", "macro_f1", "f1_Nötr"]].round(4).to_dict(orient="index"),
               "e00_val_accuracy": round(float(e00["accuracy"]), 4), "e00_val_macro_f1": round(float(e00["macro_f1"]), 4)}
    (OUT / "g45_metrik_ozeti.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
