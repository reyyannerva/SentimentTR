"""G11: Dondurulmuş nihai modelin hata analizi ve açıklanabilirlik çıktıları.

* Yalnızca G10'da üretilmiş test tahminleri analiz edilir; model yeniden eğitilmez veya ayarlanmaz.
* Alt grup tanımları sezgisel düzenli ifadelerdir (ör. olumsuzluk, zıtlık bağlacı); dil bilimsel olarak
  kesin sınıflandırma değildir. Sonuçlar ilişkiseldir, nedensel değildir.
* Ham yorum metni içeren insan inceleme formu yalnızca Git dışı ``artifacts/evaluation/g11`` altına yazılır.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentimenttr import config
from sentimenttr.evaluation import CLASS_ORDER
from sentimenttr.final_evaluation import LOCAL_DIR as G10_DIR
from sentimenttr.final_selection import fast_f1, load_registry, verify_frozen_artifacts

OUTPUT_JSON = config.METRICS_DIR / "error_analysis.json"
SUBSET_CSV = config.METRICS_DIR / "error_analysis_subsets.csv"
LOCAL_DIR = config.ARTIFACTS_DIR / "evaluation" / "g11"
FIGURE_DIR = config.FIGURES_DIR / "g11"
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
NEGATION = re.compile(r"\b(?:değil|yok|hiç|asla)\b|\b\w+(?:m[ıiuü]yor|ma[dz]\w*|me[dz]\w*|mad[ıi]\w*|med[ıi]\w*)\b")
CONTRAST = re.compile(r"\b(?:ama|fakat|ancak|lakin|yalnız|sadece|ne var ki)\b")
REPEATED = re.compile(r"(\w)\1{2,}")
TURKISH_CHARS = re.compile("[ıİğĞşŞçÇöÖüÜ]")
SYNTHETIC_EXAMPLES = [
    "Ürün çok kaliteli, paketleme özenliydi ve kargo hızlı geldi.",
    "Kumaşı berbat, ilk yıkamada çekti. Kesinlikle tavsiye etmiyorum.",
    "Fiyatına göre idare eder ama beklediğim kadar iyi değil.",
    "Rengi güzel ama bedeni küçük geldi, iade edeceğim.",
]


def load_analysis_data() -> pd.DataFrame:
    registry = load_registry()
    verify_frozen_artifacts(registry)
    pred_path = G10_DIR / "test_predictions.parquet"
    if not pred_path.exists():
        pred_path = G10_DIR / "test_predictions.csv"
        preds = pd.read_csv(pred_path)
    else:
        preds = pd.read_parquet(pred_path)
    with sqlite3.connect(config.DB_PATH) as connection:
        meta = pd.read_sql_query(
            "SELECT review_id, clean_text, review_rating, has_sentiment_conflict, text_group_id FROM gold_model_ready "
            "WHERE split = ? ORDER BY review_id", connection, params=["test"])
    frame = meta.merge(preds, on="review_id", how="inner", validate="one_to_one")
    if len(frame) != registry["split"]["test"]:
        raise RuntimeError("Test tahminleri ile veritabanı hizalanamadı.")
    return frame


def add_traits(frame: pd.DataFrame) -> pd.DataFrame:
    text = frame["clean_text"]
    words = text.str.split().str.len()
    frame = frame.assign(
        word_count=words,
        length_bucket=pd.cut(words, [0, 3, 8, 20, 10_000], labels=["1–3 kelime", "4–8 kelime", "9–20 kelime", "21+ kelime"]),
        has_negation=text.str.contains(NEGATION),
        has_contrast=text.str.contains(CONTRAST),
        has_emoji=text.str.contains(EMOJI),
        # Geri başvuru (\1) için yakalama grubu gerekli; pandas uyarısını önlemek için doğrudan re ile aranır.
        has_repeated_chars=text.map(lambda t: bool(REPEATED.search(t))),
        ascii_only_turkish=(~text.str.contains(TURKISH_CHARS)) & (words >= 4),
        conflict_group=frame["has_sentiment_conflict"].astype(bool),
        correct=frame["true"].eq(frame["pred_final"]),
        correct_g091=frame["true"].eq(frame["pred_g091_010"]),
    )
    level = np.where(frame["reliability"] >= 0.85, "Yüksek", np.where(frame["reliability"] >= 0.65, "Orta", "Düşük"))
    frame["confidence_level"] = level
    return frame


def subset_metrics(frame: pd.DataFrame, mask: pd.Series, name: str, group: str) -> dict[str, Any]:
    part = frame[mask.to_numpy()]
    y = part["true"].to_numpy()
    f = fast_f1(y, part["pred_final"].to_numpy())
    g = fast_f1(y, part["pred_g091_010"].to_numpy())
    present = [k for k in range(3) if (y == k).any()]
    if len(present) < 2:  # Tek sınıflı alt grupta precision anlamsızdır; yalnızca doğruluk (= recall) raporlanır.
        present = []
    return {
        "group": group, "subset": name, "n": int(len(part)), "share": round(len(part) / len(frame), 4),
        **{f"n_{c}": int((y == k).sum()) for k, c in enumerate(CLASS_ORDER)},
        "accuracy": round(float(part["correct"].mean()), 4) if len(part) else None,
        "macro_f1": round(float(f[present].mean()), 4) if present else None,
        **{f"f1_{c}": round(float(f[k]), 4) if present and (y == k).any() else None for k, c in enumerate(CLASS_ORDER)},
        "accuracy_g091_010": round(float(part["correct_g091"].mean()), 4) if len(part) else None,
        "macro_f1_g091_010": round(float(g[present].mean()), 4) if present else None,
        "macro_f1_defined_over": len(present),
    }


def build_subsets(frame: pd.DataFrame) -> pd.DataFrame:
    rows = [subset_metrics(frame, pd.Series(True, index=frame.index), "Tüm test", "Genel")]
    for bucket in frame["length_bucket"].cat.categories:
        rows.append(subset_metrics(frame, frame["length_bucket"].eq(bucket), bucket, "Uzunluk"))
    for col, label in (("has_negation", "Olumsuzluk ifadesi"), ("has_contrast", "Zıtlık bağlacı (ama, fakat…)"),
                       ("has_emoji", "Emoji"), ("has_repeated_chars", "Tekrarlı harf (çoook)"),
                       ("ascii_only_turkish", "Türkçe karaktersiz yazım"), ("conflict_group", "Çelişkili etiket grubu")):
        rows.append(subset_metrics(frame, frame[col], f"{label}: var", label))
        rows.append(subset_metrics(frame, ~frame[col], f"{label}: yok", label))
    for star in range(1, 6):
        rows.append(subset_metrics(frame, frame["review_rating"].eq(star), f"{star} yıldız", "Yıldız"))
    for lvl in ("Yüksek", "Orta", "Düşük"):
        rows.append(subset_metrics(frame, frame["confidence_level"].eq(lvl), f"Güven: {lvl}", "Güven düzeyi"))
    return pd.DataFrame(rows)


def error_categories(frame: pd.DataFrame) -> dict[str, Any]:
    errors = frame[~frame["correct"]]
    flows = {}
    for t, p in ((0, 2), (2, 0), (1, 0), (1, 2), (0, 1), (2, 1)):
        part = errors[errors["true"].eq(t) & errors["pred_final"].eq(p)]
        flows[f"{CLASS_ORDER[t]}→{CLASS_ORDER[p]}"] = {
            "n": int(len(part)), "share_of_errors": round(len(part) / len(errors), 4),
            "high_confidence_share": round(float((part["confidence_level"] == "Yüksek").mean()), 4) if len(part) else None,
            "conflict_group_share": round(float(part["conflict_group"].mean()), 4) if len(part) else None,
            "rating_counts": {int(k): int(v) for k, v in part["review_rating"].value_counts().sort_index().items()},
        }
    category = np.select(
        [errors["conflict_group"], errors["confidence_level"].eq("Yüksek"), errors["confidence_level"].eq("Düşük")],
        ["Çelişkili etiket grubu (zayıf etiket şüphesi)", "Yüksek güvenli uyuşmazlık (etiket veya model; insan incelemesi gerekir)",
         "Düşük güvenli belirsiz tahmin"],
        default="Orta güvenli hata (olası model hatası)")
    counts = pd.Series(category).value_counts()
    return {
        "total_errors": int(len(errors)), "error_rate": round(len(errors) / len(frame), 4), "flows": flows,
        "categories": {k: {"n": int(v), "share": round(v / len(errors), 4)} for k, v in counts.items()},
        "note": ("Kategoriler otomatik ve sezgiseldir. 'Doğrulanmış model hatası' ancak insan etiketlemesiyle "
                 "belirlenebilir; bu projede insan etiketlemesi yapılmamıştır."),
        "_category": category, "_index": errors.index,
    }


def review_worksheet(frame: pd.DataFrame, categories: dict[str, Any], per_category: int = 15) -> Path:
    """İnsan incelemesi için küçük, tabakalı, yerel çalışma formu (Git dışı)."""
    errors = frame.loc[categories["_index"]].assign(kategori=categories["_category"])
    sample = (errors.groupby("kategori", group_keys=False)
              .apply(lambda g: g.sample(min(len(g), per_category), random_state=config.RANDOM_SEED)))
    sheet = pd.DataFrame({
        "kayit_no": range(1, len(sample) + 1),
        "metin": sample["clean_text"].to_numpy(),
        "yildiz": sample["review_rating"].to_numpy(),
        "yildiz_etiketi": [CLASS_ORDER[i] for i in sample["true"]],
        "model_tahmini": [CLASS_ORDER[i] for i in sample["pred_final"]],
        "guvenilirlik": sample["reliability"].round(3).to_numpy(),
        "otomatik_kategori": sample["kategori"].to_numpy(),
        "insan_etiketi (Olumsuz/Nötr/Olumlu/Belirsiz)": "",
        "not": "",
    })
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    path = LOCAL_DIR / "insan_inceleme_formu.csv"
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def transformer_occlusion_summary(frame: pd.DataFrame, per_class: int = 120, min_docs: int = 8) -> dict[str, Any]:
    """Tahmin edilen sınıf başına örneklemde kelime çıkarma duyarlılığının toplu özeti."""
    from sentimenttr.explain import occlusion_importance
    from sentimenttr.transformer_integration import TransformerSentimentModel, mask_mentions

    bundle = verify_frozen_artifacts(load_registry())
    model = TransformerSentimentModel(bundle)
    rng = np.random.default_rng(config.RANDOM_SEED)
    summary, examples = {}, []
    for k, c in enumerate(CLASS_ORDER):
        pool = frame.index[frame["pred_final"].eq(k) & frame["word_count"].between(3, 25)]
        chosen = rng.choice(pool, size=min(per_class, len(pool)), replace=False)
        scores: dict[str, list[float]] = {}
        for idx in chosen:
            result = occlusion_importance(model, mask_mentions(frame.at[idx, "clean_text"]), target=k)
            for item in result["words"]:
                scores.setdefault(item["word"].lower().strip(".,!?;:"), []).append(item["importance"])
        ranked = [(w, float(np.mean(v)), len(v)) for w, v in scores.items() if len(v) >= min_docs and len(w) >= 2]
        ranked.sort(key=lambda t: -t[1])
        summary[c] = [{"word": w, "mean_importance": round(m, 4), "documents": n} for w, m, n in ranked[:12]]
    for text in SYNTHETIC_EXAMPLES:
        examples.append({"text": text, **occlusion_importance(model, mask_mentions(text))})
    del model
    return {"method": "Kelime çıkarma (occlusion) duyarlılığı", "sample_per_predicted_class": per_class,
            "min_documents_per_word": min_docs, "top_words": summary, "synthetic_examples": examples,
            "caveat": "Duyarlılık ölçüsüdür; nedensellik veya modelin 'gerekçesi' olarak yorumlanmamalıdır."}


def lexical_feature_summary(top: int = 12) -> dict[str, Any]:
    import joblib

    from sentimenttr.explain import lexical_word_weights
    from sentimenttr.final_selection import G091_MODEL_PATH

    weights = lexical_word_weights(joblib.load(G091_MODEL_PATH))
    vocab, coef = weights["vocab"], weights["coef"]
    out = {}
    for k, c in enumerate(CLASS_ORDER):
        order = np.argsort(-coef[k])
        picked = [(vocab[i], float(coef[k, i])) for i in order if len(vocab[i]) >= 3 and vocab[i].replace(" ", "").isalpha()][:top]
        out[c] = [{"feature": f, "weight": round(w, 4)} for f, w in picked]
    return {"model": "G091-010 (LR üyesi, kelime bloğu ×0,5)", "top_positive_weights": out,
            "caveat": "Doğrusal katsayılar sınıf skoruna katkıdır; korelasyonu yansıtır."}


def run_error_analysis(progress=print) -> dict[str, Any]:
    frame = add_traits(load_analysis_data())
    subsets = build_subsets(frame)
    subsets.to_csv(SUBSET_CSV, index=False, encoding="utf-8", lineterminator="\n")
    categories = error_categories(frame)
    worksheet = review_worksheet(frame, categories)
    progress("Kelime çıkarma duyarlılığı (örneklem)…")
    occlusion = transformer_occlusion_summary(frame)
    lexical = lexical_feature_summary()
    report = {
        "stage": "G11 hata analizi ve açıklanabilirlik",
        "model": load_registry()["selected_model_id"],
        "partition": "bağımsız test (G10 tahminleri; model değiştirilmedi)",
        "subset_definitions": {
            "Olumsuzluk ifadesi": "değil/yok/hiç/asla veya -mıyor/-maz/-madı türü ekler (sezgisel düzenli ifade)",
            "Zıtlık bağlacı": "ama, fakat, ancak, lakin, yalnız, sadece, ne var ki",
            "Emoji": "Unicode emoji blokları",
            "Tekrarlı harf": "aynı harfin 3+ kez art arda yazılması",
            "Türkçe karaktersiz yazım": "4+ kelimelik metinde hiç ı/ğ/ş/ç/ö/ü bulunmaması (gayriresmî yazım vekili)",
            "Çelişkili etiket grubu": "Aynı temizlenmiş metnin farklı duygu etiketleriyle geçtiği gruplar (G04 bayrağı)",
        },
        "subsets": subsets.to_dict(orient="records"),
        "errors": {k: v for k, v in categories.items() if not k.startswith("_")},
        "explainability": {"transformer": occlusion, "lexical": lexical},
        "human_review_worksheet": {"path": worksheet.relative_to(config.PROJECT_ROOT).as_posix(), "rows": int(pd.read_csv(worksheet).shape[0]),
                                   "status": "Hazırlandı; insan etiketlemesi henüz yapılmadı.", "in_git": False},
    }
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figures(report)
    return report


def make_figures(report: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sentimenttr.visual_style import BRAND, SENTIMENT_COLORS, apply_matplotlib_style, fmt_tr, save_figure, tr_ticks

    apply_matplotlib_style()
    subsets = pd.DataFrame(report["subsets"])

    # 1) Alt gruplarda Macro-F1 (nihai model ve G091-010)
    groups = ["Uzunluk", "Olumsuzluk ifadesi", "Zıtlık bağlacı (ama, fakat…)", "Emoji", "Tekrarlı harf (çoook)",
              "Türkçe karaktersiz yazım", "Çelişkili etiket grubu"]
    part = subsets[subsets["group"].isin(groups)].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 8.2))
    y = np.arange(len(part))
    ax.barh(y + 0.2, part["macro_f1"], 0.38, color=BRAND["accent"], label="G092-T02 (nihai)")
    ax.barh(y - 0.2, part["macro_f1_g091_010"], 0.38, color=BRAND["muted"], label="G091-010 (klasik)")
    for i, r in part.iterrows():
        right = max(r["macro_f1"], r["macro_f1_g091_010"])
        ax.text(right + 0.01, i, f"{fmt_tr(r['macro_f1'])}  ·  n = {_thousands(r['n'])}", va="center", fontsize=8.5)
    overall = subsets.iloc[0]["macro_f1"]
    ax.set_yticks(y, part["subset"])
    ax.set_xlim(0, 1.15)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("Macro-F1 (alt gruptaki sınıflar üzerinden)")
    ax.set_title(f"Alt gruplara göre bağımsız test performansı (tüm test: {fmt_tr(overall)})")
    ax.legend(loc="upper right")
    ax.grid(axis="y", visible=False)
    tr_ticks(ax, "x")
    save_figure(fig, FIGURE_DIR / "alt_grup_performansi")

    # 2) Yıldız puanına göre doğruluk ve tahmin dağılımı
    stars = subsets[subsets["group"].eq("Yıldız")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [SENTIMENT_COLORS["Olumsuz"]] * 2 + [SENTIMENT_COLORS["Nötr"]] + [SENTIMENT_COLORS["Olumlu"]] * 2
    ax.bar(stars["subset"], stars["accuracy"], color=colors, width=0.6, edgecolor="white")
    for i, r in stars.iterrows():
        ax.text(i, r["accuracy"] + 0.015, f"{fmt_tr(r['accuracy'])}\nn = {_thousands(r['n'])}", ha="center", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Doğruluk (yıldızdan türetilmiş etikete göre)")
    ax.set_title("Yıldız puanına göre doğruluk — 1–2: Olumsuz, 3: Nötr, 4–5: Olumlu")
    ax.grid(axis="x", visible=False)
    tr_ticks(ax, "y")
    save_figure(fig, FIGURE_DIR / "yildiza_gore_dogruluk")

    # 3) Hata akışları
    flows = report["errors"]["flows"]
    names = list(flows)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    vals = [flows[n]["n"] for n in names]
    ax.barh(range(len(names))[::-1], vals, color=BRAND["accent"], height=0.55)
    for i, (n, v) in enumerate(zip(names, vals)):
        hc = flows[n]["high_confidence_share"]
        ax.text(v + 8, len(names) - 1 - i, f"{v}  (yüksek güvenli %{fmt_tr(hc * 100, 0)})", va="center", fontsize=8.5)
    ax.set_yticks(range(len(names))[::-1], [n.replace("→", " → ") for n in names])
    ax.set_xlim(0, max(vals) * 1.45)
    ax.set_xlabel("Hata sayısı (test)")
    ax.set_title(f"Hata akışları — toplam {report['errors']['total_errors']:,} hata".replace(",", "."))
    ax.grid(axis="y", visible=False)
    save_figure(fig, FIGURE_DIR / "hata_akislari")

    # 4) Sözcüksel model: sınıf başına en yüksek katsayılı kelimeler
    lex = report["explainability"]["lexical"]["top_positive_weights"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    for ax, c in zip(axes, CLASS_ORDER):
        items = lex[c][:10][::-1]
        ax.barh([i["feature"] for i in items], [i["weight"] for i in items], color=SENTIMENT_COLORS[c], height=0.6)
        ax.set_title(c)
        ax.grid(axis="y", visible=False)
        tr_ticks(ax, "x")
    fig.suptitle("G091-010 doğrusal model: sınıf skorunu en çok artıran kelimeler (LR katsayısı)",
                 x=0.01, ha="left", fontsize=12.5, fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "sozcuksel_katsayilar")

    # 5) Transformer: sentetik örneklerde kelime çıkarma duyarlılığı
    examples = report["explainability"]["transformer"]["synthetic_examples"]
    fig = plt.figure(figsize=(11, 1.1 * len(examples) + 0.7))
    height = 0.86 / len(examples)
    axes = [fig.add_axes([0.02, 0.88 - (k + 1) * height, 0.96, height]) for k in range(len(examples))]
    for ax, ex in zip(axes, examples):
        ax.axis("off")
        words = ex["words"]
        vmax = max(0.05, max(abs(w["importance"]) for w in words))
        xpos = 0.0
        ax.text(0, 0.85, f"Tahmin: {ex['target']} (olasılık {fmt_tr(ex['base_probability'], 2)})", fontsize=9,
                color=BRAND["ink_secondary"], transform=ax.transAxes)
        renderer = fig.canvas.get_renderer()
        for w in words:
            strength = min(1.0, abs(w["importance"]) / vmax)
            base = SENTIMENT_COLORS[ex["target"]] if w["importance"] > 0 else "#9aa3ad"
            rgba = matplotlib.colors.to_rgba(base, alpha=0.12 + 0.6 * strength)
            t = ax.text(xpos, 0.3, w["word"], fontsize=11, transform=ax.transAxes,
                        bbox=dict(boxstyle="round,pad=0.25", facecolor=rgba, edgecolor="none"))
            bb = t.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted())
            xpos = bb.x1 + 0.012
    fig.suptitle("BERTurk kelime çıkarma duyarlılığı (sentetik örnekler) — koyu renk: çıkarıldığında tahmin olasılığı en çok düşen kelime",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    save_figure(fig, FIGURE_DIR / "berturk_kelime_duyarliligi")


def _thousands(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def main() -> int:
    from sentimenttr import storage_boot

    storage_boot.apply()
    report = run_error_analysis()
    s = pd.DataFrame(report["subsets"])
    print(s[["group", "subset", "n", "accuracy", "macro_f1", "f1_Olumsuz", "f1_Nötr", "f1_Olumlu", "macro_f1_g091_010"]].to_string(index=False))
    print(json.dumps(report["errors"], ensure_ascii=False, indent=1)[:3000])
    print(json.dumps(report["explainability"]["transformer"]["top_words"], ensure_ascii=False)[:2500])
    print(json.dumps(report["explainability"]["lexical"]["top_positive_weights"], ensure_ascii=False)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
