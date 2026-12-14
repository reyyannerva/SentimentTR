"""G37 akademik grafikler — Türkçe etiketler, renk körlüğüne uygun Okabe–Ito paleti, 200 dpi PNG.

Her işlev kaydettiği dosyanın yolunu döndürür. Grafikler yalnız gerçek çalıştırma çıktılarından üretilir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CLASSES = ["Olumsuz", "Nötr", "Olumlu"]
# Okabe & Ito (2008) renk körlüğü güvenli palet
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
CLASS_COLORS = {"Olumsuz": "#D55E00", "Nötr": "#E69F00", "Olumlu": "#0072B2"}
DPI = 200


def _plt():
    import matplotlib.pyplot as plt
    from cycler import cycler

    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": DPI, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                         "axes.prop_cycle": cycler(color=OKABE_ITO)})
    return plt


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    _plt().close(fig)              # defterde aynı figürün ikinci kez otomatik gösterilmesini ve bellek birikimini önler
    return path


def class_distribution(counts: pd.DataFrame, out_dir: Path, name: str = "01_sinif_dagilimi", title: str = "Sınıf dağılımı") -> Path:
    """``counts``: satırlar sınıf, sütunlar bölüm (fit/dev/val)."""
    plt = _plt()
    share = counts / counts.sum()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(share.columns))
    bottom = np.zeros(len(x))
    for c in CLASSES:
        v = share.loc[c].to_numpy()
        ax.bar(x, v, bottom=bottom, color=CLASS_COLORS[c], label=c)
        for i, (b, h) in enumerate(zip(bottom, v)):
            ax.text(i, b + h / 2, f"%{100 * h:.1f}\n(n={int(counts.loc[c].iloc[i]):,})".replace(",", "."), ha="center",
                    va="center", fontsize=8, color="white" if h > 0.15 else "black")
        bottom += v
    ax.set_xticks(x, share.columns)
    ax.set_ylabel("Pay")
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return _save(fig, out_dir, name)


def target_distributions(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    plt = _plt()
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(df))
    w = 0.27
    for i, c in enumerate(CLASSES):
        ax.bar(x + (i - 1) * w, df[c], w, color=CLASS_COLORS[c], label=c)
    ax.set_xticks(x, df["aday"], rotation=15)
    ax.set_ylabel("Eğitimde görülen pay (yalnız fit)")
    ax.set_title("Eğitim-only dengeleme adayları (dev/validation değişmez)")
    ax.legend()
    return _save(fig, out_dir, "02_dengeleme_adaylari")


def star_distribution(stars: pd.DataFrame, out_dir: Path) -> Path:
    plt = _plt()
    share = stars / stars.sum()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(5)
    w = 0.8 / len(share.columns)
    for j, col in enumerate(share.columns):
        ax.bar(x + (j - (len(share.columns) - 1) / 2) * w, share[col], w, label=col, color=OKABE_ITO[j])
    ax.set_xticks(x, [f"{k} yıldız" for k in range(1, 6)])
    ax.set_yscale("log")
    ax.set_ylabel("Pay (log)")
    ax.set_title("Yıldız dağılımı")
    ax.legend()
    return _save(fig, out_dir, "03_yildiz_dagilimi")


def length_by_class(frame: pd.DataFrame, token_lengths: np.ndarray | None, out_dir: Path) -> Path:
    plt = _plt()
    n = 2 if token_lengths is not None else 1
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 3.4))
    axes = np.atleast_1d(axes)
    words = frame["text"].str.split().str.len().to_numpy()
    y = frame["label_id"].to_numpy()
    axes[0].boxplot([words[y == c] for c in range(3)], tick_labels=CLASSES, showfliers=False)
    axes[0].set_ylabel("Kelime sayısı")
    axes[0].set_title("Sınıf bazlı metin uzunluğu")
    if token_lengths is not None:
        for c, name in enumerate(CLASSES):
            axes[1].hist(token_lengths[y == c], bins=np.arange(0, 130, 4), density=True, histtype="step", lw=1.6,
                         color=CLASS_COLORS[name], label=name)
        axes[1].axvline(72, ls="--", color="black", lw=0.8)
        axes[1].text(73, axes[1].get_ylim()[1] * 0.85, "72 token", fontsize=8)
        axes[1].set_xlabel("Alt sözcük sayısı")
        axes[1].set_title("Token uzunluğu (yoğunluk)")
        axes[1].legend()
    return _save(fig, out_dir, "04_uzunluklar")


def conflict_entropy(groups: pd.DataFrame, out_dir: Path) -> Path:
    plt = _plt()
    multi = groups[groups["n"] > 1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].hist(multi["entropy_bits"], bins=30, color=OKABE_ITO[0])
    axes[0].set_xlabel("Grup duygu entropisi (bit)")
    axes[0].set_ylabel("Grup sayısı")
    axes[0].set_title("Çok kayıtlı metin gruplarında etiket entropisi")
    conf = multi[multi["sentiment_conflict"]]
    types = conf[["c0", "c1", "c2"]].gt(0).apply(lambda r: "–".join(c for c, f in zip(CLASSES, r) if f), axis=1)
    vc = types.value_counts()
    axes[1].barh(vc.index, vc.values, color=OKABE_ITO[3])
    axes[1].set_xlabel("Grup sayısı")
    axes[1].set_title("Çelişki türleri (aynı metin, farklı duygu)")
    return _save(fig, out_dir, "05_celiski_entropi")


def pattern_lift(prev: pd.DataFrame, out_dir: Path) -> Path:
    plt = _plt()
    d = prev.sort_values("notr_lift")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(d["oruntu"], d["notr_lift"], color=[OKABE_ITO[1] if v > 1 else OKABE_ITO[5] for v in d["notr_lift"]])
    ax.axvline(1, color="black", lw=0.8)
    ax.set_xlabel("Nötr kaldıracı: P(Nötr | örüntü) / P(Nötr)")
    ax.set_title("Türkçe metin örüntüleri ve Nötr sınıfı (sezgisel bayraklar)")
    return _save(fig, out_dir, "06_oruntu_notr_kaldirac")


def learning_curves(history: pd.DataFrame, run_id: str, out_dir: Path) -> Path:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    e = history["epoch"]
    axes[0].plot(e, history["train_monitor_loss"], marker="o", label="eğitim (izleme örneklemi)")
    axes[0].plot(e, history["dev_loss"], marker="s", label="dev")
    axes[0].set_title("Kayıp (NLL)")
    axes[1].plot(e, history["train_monitor_macro_f1"], marker="o", label="eğitim (izleme örneklemi)")
    axes[1].plot(e, history["dev_macro_f1"], marker="s", label="dev")
    axes[1].set_title("Macro-F1")
    for c in CLASSES:
        axes[2].plot(e, history[f"dev_f1_{c}"], marker=".", color=CLASS_COLORS[c], label=f"dev {c}")
    axes[2].set_title("Sınıf bazlı dev F1")
    for ax in axes:
        ax.set_xlabel("Epok")
        ax.legend(fontsize=8)
    fig.suptitle(f"{run_id} öğrenme eğrileri (eğitim metriği {len(history)} noktada, 5.000 kayıtlık izleme örnekleminden)")
    return _save(fig, out_dir, f"egri_{run_id}")


def metric_comparison(table: pd.DataFrame, metric: str, out_dir: Path, reference: str | None = None, label: str = "") -> Path:
    plt = _plt()
    d = table.dropna(subset=[metric]).sort_values(metric)
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.28 * len(d))))
    colors = [OKABE_ITO[3] if r == reference else OKABE_ITO[0] for r in d["deney"]]
    ax.barh(d["deney"], d[metric], color=colors)
    if reference is not None and reference in set(d["deney"]):
        ax.axvline(float(d.loc[d["deney"] == reference, metric].iloc[0]), color=OKABE_ITO[3], ls="--", lw=0.9)
    lo = d[metric].min()
    ax.set_xlim(max(0, lo - 0.03), min(1, d[metric].max() + 0.01))
    ax.set_xlabel(label or metric)
    ax.set_title(f"{label or metric} karşılaştırması" + (f" (kırmızı: {reference})" if reference else ""))
    return _save(fig, out_dir, f"karsilastirma_{metric}")


def class_prf(table: pd.DataFrame, out_dir: Path, prefix: str = "val") -> Path:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(14, max(3, 0.28 * len(table))), sharey=True)
    y = np.arange(len(table))
    for ax, c in zip(axes, CLASSES):
        for j, k in enumerate(("precision", "recall", "f1")):
            ax.barh(y + (j - 1) * 0.27, table[f"{prefix}_{k}_{c}"], 0.27, label=k, color=OKABE_ITO[j])
        ax.set_title(c)
        ax.set_yticks(y, table["deney"])
    axes[0].legend(fontsize=8)
    fig.suptitle("Sınıf bazlı Precision / Recall / F1 (validation)")
    return _save(fig, out_dir, "sinif_prf")


def confusion(cm: np.ndarray, title: str, out_dir: Path, name: str, labels=CLASSES) -> Path:
    plt = _plt()
    cm = np.asarray(cm, float)
    norm = cm / cm.sum(1, keepdims=True).clip(1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, mat, t, fmt in ((axes[0], cm, "Sayılar", "{:.0f}"), (axes[1], norm, "Satır normalize", "{:.2f}")):
        ax.imshow(mat, cmap="cividis")
        ax.grid(False)
        ax.set_xticks(range(len(labels)), labels, rotation=30)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ax.set_title(t)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center",
                        color="white" if mat[i, j] < mat.max() / 2 else "black", fontsize=8)
    fig.suptitle(title)
    return _save(fig, out_dir, name)


def pr_curves(y: np.ndarray, probas: dict[str, np.ndarray], out_dir: Path) -> Path:
    from sklearn.metrics import precision_recall_curve

    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (c, name) in zip(axes, enumerate(CLASSES)):
        for k, (run, p) in enumerate(probas.items()):
            pr, rc, _ = precision_recall_curve(y == c, p[:, c])
            ax.plot(rc, pr, label=run, color=OKABE_ITO[k % 8], lw=1.3)
        ax.set_title(f"{name} (taban oran {np.mean(y == c):.3f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
    axes[0].legend(fontsize=7)
    return _save(fig, out_dir, "pr_egrileri")


def reliability(y: np.ndarray, probas: dict[str, np.ndarray], out_dir: Path, bins: int = 10) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    edges = np.linspace(0, 1, bins + 1)
    for k, (run, p) in enumerate(probas.items()):
        conf, corr = p.max(1), (p.argmax(1) == y)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 20:
                xs.append(conf[m].mean())
                ys.append(corr[m].mean())
        ax.plot(xs, ys, marker="o", label=run, color=OKABE_ITO[k % 8])
    ax.set_xlabel("Ortalama güven")
    ax.set_ylabel("Doğruluk")
    ax.set_title("Güvenilirlik diyagramı (validation)")
    ax.legend(fontsize=7)
    return _save(fig, out_dir, "guvenilirlik")


def risk_coverage(curves: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, (run, c) in enumerate(curves.items()):
        ax.plot(c["coverage"], c["risk"], label=f"{run} (AURC {c['aurc']:.4f})", color=OKABE_ITO[k % 8])
    ax.set_xlabel("Kapsam")
    ax.set_ylabel("Hata oranı (risk)")
    ax.set_title("Risk–kapsam (seçici tahmin; ana metriklerden ayrı)")
    ax.legend(fontsize=7)
    return _save(fig, out_dir, "risk_kapsam")


def seed_variability(values: dict[str, list[float]], out_dir: Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for k, (name, v) in enumerate(values.items()):
        ax.scatter([k] * len(v), v, color=OKABE_ITO[k % 8], zorder=3)
        ax.errorbar(k + 0.15, np.mean(v), yerr=np.std(v, ddof=1) if len(v) > 1 else 0, fmt="D", color="black")
    ax.set_xticks(range(len(values)), list(values))
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("Tohum değişkenliği (nokta: tohum, elmas: ortalama ± std)")
    return _save(fig, out_dir, "tohum_degiskenligi")


def ci_forest(rows: list[dict[str, Any]], out_dir: Path, reference: str) -> Path:
    plt = _plt()
    rows = sorted(rows, key=lambda r: r["diff"])
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(rows))))
    for i, r in enumerate(rows):
        ax.plot(r["ci95"], [i, i], color=OKABE_ITO[0])
        ax.plot(r["diff"], i, "o", color=OKABE_ITO[3] if r["ci95"][0] > 0 else OKABE_ITO[0])
    ax.axvline(0, color="black", lw=0.8)
    ax.axvline(0.01, color=OKABE_ITO[2], ls="--", lw=0.8)
    ax.set_yticks(range(len(rows)), [r["id"] for r in rows])
    ax.set_xlabel(f"Macro-F1 farkı − {reference} (%95 grup-bootstrap GA)")
    ax.set_title("Eşleştirilmiş karşılaştırma (yeşil kesik: +0,01 terfi eşiği)")
    return _save(fig, out_dir, "ga_orman")


def ablation(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(rows))))
    names = [r["ad"] for r in rows]
    vals = [r["delta"] for r in rows]
    ax.barh(names, vals, color=[OKABE_ITO[2] if v > 0 else OKABE_ITO[3] for v in vals])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Δ dev Macro-F1 (A00'a göre)")
    ax.set_title("Ablasyon: bileşenlerin tekil ve birleşik etkisi")
    return _save(fig, out_dir, "ablasyon")


def cost_tradeoff(table: pd.DataFrame, x: str, out_dir: Path, pareto: list[str] | None = None, xlabel: str = "") -> Path:
    plt = _plt()
    d = table.dropna(subset=[x, "val_macro_f1"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    on = d["deney"].isin(pareto or [])
    ax.scatter(d.loc[~on, x], d.loc[~on, "val_macro_f1"], color=OKABE_ITO[5], label="aday")
    ax.scatter(d.loc[on, x], d.loc[on, "val_macro_f1"], color=OKABE_ITO[3], marker="D", label="Pareto")
    for _, r in d.iterrows():
        ax.annotate(r["deney"], (r[x], r["val_macro_f1"]), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title(f"Başarı – {xlabel or x}")
    ax.legend(fontsize=8)
    return _save(fig, out_dir, f"maliyet_{x}")


def embedding_2d(emb: np.ndarray, labels: np.ndarray, title: str, out_dir: Path, name: str, seed: int = 42) -> Path:
    from sklearn.manifold import TSNE

    plt = _plt()
    xy = TSNE(n_components=2, init="pca", random_state=seed, perplexity=30).fit_transform(np.asarray(emb, float))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for c, n in enumerate(CLASSES):
        m = labels == c
        ax.scatter(xy[m, 0], xy[m, 1], s=4 if n == "Olumlu" else 8, alpha=0.5 if n == "Olumlu" else 0.8,
                   color=CLASS_COLORS[n], label=n)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title + "\n(t-SNE; iki boyutlu görüntü tek başına başarı kanıtı değildir)")
    ax.legend(markerscale=3)
    return _save(fig, out_dir, name)


def cartography_map(df: pd.DataFrame, out_dir: Path, name: str = "veri_haritasi") -> Path:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (c, n) in zip(axes, enumerate(CLASSES)):
        d = df[(df["label_id"] == c) & (df["region"] != "görülmedi")]
        d = d.sample(min(len(d), 6000), random_state=0)
        ax.scatter(d["variability"], d["confidence"], s=3, alpha=0.4, color=CLASS_COLORS[n])
        ax.set_title(f"{n} (n={len(d)})")
        ax.set_xlabel("Değişkenlik")
    axes[0].set_ylabel("Doğru sınıf güveni (ortalama)")
    fig.suptitle("Veri haritası (eğitim dinamikleri; Swayamdipta vd. 2020)")
    return _save(fig, out_dir, name)
