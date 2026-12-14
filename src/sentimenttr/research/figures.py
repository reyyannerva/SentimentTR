"""G35 — deney sonuçları için Türkçe, yayın kalitesinde şekiller (matplotlib, 200 dpi).

Renk kuralları proje kimliğinden gelir (``visual_style``): sınıflar Olumsuz/Nötr/Olumlu ıraksak eşlemiyle, deneyler
tek tonlu lacivert vurgu + gri karşılaştırma ile çizilir; sınıf kimliği hiçbir zaman yalnızca renge bırakılmaz
(doğrudan etiketler). F1 eksenleri 0'dan başlar (abartı yok); fark grafikleri 0 çizgisini gösterir.
Tüm işlevler yalnızca ``metrics.json`` / ``history.csv`` / logit dosyalarını okur; metin okumaz.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentimenttr.visual_style import BRAND, SENTIMENT_COLORS, apply_matplotlib_style

CLASSES = ["Olumsuz", "Nötr", "Olumlu"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_matplotlib_style()
    return plt


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=200)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def load_results(results_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results_dir).glob("*/metrics.json"))]


def class_distribution(counts: dict[str, dict[str, int]], out_dir: Path) -> Path:
    plt = _plt()
    parts = list(counts)
    fig, axes = plt.subplots(1, len(parts), figsize=(3.3 * len(parts), 3.0), sharey=True)
    for ax, part in zip(np.atleast_1d(axes), parts):
        total = sum(counts[part].values())
        shares = [100 * counts[part][c] / total for c in CLASSES]
        bars = ax.bar(CLASSES, shares, color=[SENTIMENT_COLORS[c] for c in CLASSES], width=0.6)
        for bar, s, c in zip(bars, shares, CLASSES):
            ax.text(bar.get_x() + bar.get_width() / 2, s + 1.5, f"%{s:.1f}\n({counts[part][c]:,})".replace(",", "."),
                    ha="center", va="bottom", fontsize=8.5)
        ax.set_title(part)
        ax.set_ylim(0, 110)
    np.atleast_1d(axes)[0].set_ylabel("Pay (%)")
    fig.suptitle("Sınıf dağılımı (özgün, değiştirilmemiş)", x=0.01, ha="left", fontsize=12.5, fontweight="semibold")
    return _save(fig, out_dir, "sinif_dagilimi")


def learning_curves(results_dir: Path, out_dir: Path) -> list[Path]:
    plt = _plt()
    paths = []
    for hist_path in sorted(Path(results_dir).glob("*/history.csv")):
        h = pd.read_csv(hist_path)
        name = hist_path.parent.name
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
        a1.plot(h["epoch"], h["train_monitor_loss"], color=BRAND["muted"], lw=2, marker="o", ms=4, label="Eğitim izleme")
        a1.plot(h["epoch"], h["dev_loss"], color=BRAND["accent"], lw=2, marker="o", ms=4, label="Dev")
        a1.set_title("Kayıp (log-loss)")
        a1.set_xlabel("Epok")
        a1.legend()
        a2.plot(h["epoch"], h["train_monitor_macro_f1"], color=BRAND["muted"], lw=2, marker="o", ms=4, label="Eğitim izleme")
        a2.plot(h["epoch"], h["dev_macro_f1"], color=BRAND["accent"], lw=2, marker="o", ms=4, label="Dev")
        a2.plot(h["epoch"], h["dev_f1_Nötr"], color=SENTIMENT_COLORS["Nötr"], lw=1.5, ls="--", label="Dev Nötr F1")
        a2.set_ylim(0, 1)
        a2.set_title("Macro-F1")
        a2.set_xlabel("Epok")
        a2.legend()
        fig.suptitle(f"Öğrenme eğrileri — {name}", x=0.01, ha="left", fontsize=12.5, fontweight="semibold")
        paths.append(_save(fig, out_dir, f"ogrenme_egrisi_{name}"))
    return paths


def class_f1_comparison(rows: list[dict[str, Any]], out_dir: Path, reference: str | None = None) -> Path:
    plt = _plt()
    rows = sorted(rows, key=lambda r: r["metrics"]["validation"]["macro_f1"])
    names = [r["experiment_id"] for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(13, 0.38 * len(rows) + 1.4), sharey=True)
    metrics = ["Macro-F1"] + [f"{c} F1" for c in CLASSES]
    for ax, label in zip(axes, metrics):
        if label == "Macro-F1":
            vals = [r["metrics"]["validation"]["macro_f1"] for r in rows]
            color = BRAND["accent"]
        else:
            c = label.split()[0]
            vals = [r["metrics"]["validation"]["per_class"][c]["f1"] for r in rows]
            color = SENTIMENT_COLORS[c]
        colors = [color if n != reference else BRAND["ink"] for n in names]
        ax.barh(names, vals, color=colors, height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.3f}".replace(".", ","), va="center", fontsize=8)
        ax.set_xlim(0, 1.1)
        ax.set_title(label)
    fig.suptitle("Validation sınıf bazlı F1 (geliştirme sonucu; bağımsız test değildir)", x=0.01, ha="left",
                 fontsize=12.5, fontweight="semibold")
    return _save(fig, out_dir, "sinif_f1_karsilastirma")


def precision_recall(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, c in zip(axes, CLASSES):
        for r in rows:
            pc = r["metrics"]["validation"]["per_class"][c]
            ax.scatter(pc["recall"], pc["precision"], s=40, color=SENTIMENT_COLORS[c], edgecolor="white", lw=1.5)
            ax.annotate(r["experiment_id"], (pc["recall"], pc["precision"]), fontsize=7, xytext=(3, 3),
                        textcoords="offset points")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Duyarlılık (recall)")
        ax.set_ylabel("Kesinlik (precision)")
        ax.set_title(c)
    fig.suptitle("Kesinlik–duyarlılık dengesi (validation)", x=0.01, ha="left", fontsize=12.5, fontweight="semibold")
    return _save(fig, out_dir, "kesinlik_duyarlilik")


def confusion_matrices(rows: list[dict[str, Any]], out_dir: Path, key: str = "validation", labels=None,
                       name: str = "karisiklik_matrisleri") -> Path:
    plt = _plt()
    labels = labels or CLASSES
    n = len(rows)
    cols = min(4, n)
    rws = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(3.2 * cols, 3.0 * rws), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax, r in zip(axes.ravel(), rows):
        cm = np.array(r["metrics"][key]["confusion_matrix"], dtype=float)
        norm = cm / cm.sum(1, keepdims=True).clip(min=1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{int(cm[i, j])}\n%{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.6 else BRAND["ink"])
        ax.set_xticks(range(len(labels)), labels, fontsize=7.5)
        ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ax.grid(False)
        ax.set_title(r["experiment_id"], fontsize=10)
    fig.suptitle("Karışıklık matrisleri (satır normalize)", x=0.01, ha="left", fontsize=12.5, fontweight="semibold")
    return _save(fig, out_dir, name)


def seed_variability(groups: dict[str, list[float]], out_dir: Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(groups) + 1.2))
    for i, (name, vals) in enumerate(groups.items()):
        ax.scatter(vals, [i] * len(vals), color=BRAND["accent"], s=36, zorder=3)
        ax.plot([np.mean(vals)] * 2, [i - 0.25, i + 0.25], color=BRAND["ink"], lw=2)
        ax.text(max(vals) + 0.002, i, f"ort. {np.mean(vals):.4f} ± {np.std(vals, ddof=1) if len(vals) > 1 else 0:.4f}",
                va="center", fontsize=8)
    ax.set_yticks(range(len(groups)), list(groups))
    ax.set_xlabel("Validation Macro-F1")
    ax.set_title("Tohum değişkenliği (nokta = tohum, çizgi = ortalama)")
    return _save(fig, out_dir, "tohum_degiskenligi")


def ci_forest(decisions: dict[str, dict[str, Any]], out_dir: Path, reference: str) -> Path:
    plt = _plt()
    names = list(decisions)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 1.4))
    for i, n in enumerate(names):
        b = decisions[n]["bootstrap"]
        lo, hi = b["ci95"]
        color = BRAND["accent"] if lo > 0 else BRAND["muted"]
        ax.plot([lo, hi], [i, i], color=color, lw=2.5)
        ax.scatter([b["diff"]], [i], color=color, s=30, zorder=3)
    ax.axvline(0, color=BRAND["ink"], lw=1)
    ax.axvline(0.01, color=BRAND["ink_secondary"], lw=1, ls="--")
    ax.text(0.0102, len(names) - 0.4, "+0,01 eşiği", fontsize=8, color=BRAND["ink_secondary"])
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel(f"Macro-F1 farkı ({reference} referans), %95 grup-bootstrap GA")
    ax.set_title("Referansa göre fark ve güven aralıkları")
    return _save(fig, out_dir, "guven_araliklari")


def reliability(scores: dict[str, np.ndarray], y: np.ndarray, out_dir: Path, bins: int = 10) -> Path:
    from sentimenttr.calibration import softmax

    plt = _plt()
    n = len(scores)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.4), squeeze=False)
    edges = np.linspace(0, 1, bins + 1)
    for ax, (name, s) in zip(axes[0], scores.items()):
        p = softmax(s)
        conf, correct = p.max(1), (p.argmax(1) == y)
        xs, ys, ns = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 20:
                xs.append(conf[m].mean())
                ys.append(correct[m].mean())
                ns.append(m.sum())
        ax.plot([0, 1], [0, 1], color=BRAND["muted"], lw=1, ls="--")
        ax.plot(xs, ys, color=BRAND["accent"], marker="o", ms=4, lw=2)
        ax.set_xlim(0.3, 1)
        ax.set_ylim(0.3, 1)
        ax.set_xlabel("Ortalama güven")
        ax.set_ylabel("Gerçek doğruluk")
        ax.set_title(name, fontsize=10)
    fig.suptitle("Güvenilirlik diyagramları (≥20 örnekli dilimler)", x=0.01, ha="left", fontsize=12.5, fontweight="semibold")
    return _save(fig, out_dir, "guvenilirlik_diyagramlari")


def overfitting(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for r in rows:
        x = r["metrics"]["validation"]["macro_f1"]
        y = r["generalization_gap_macro_f1"]
        ax.scatter(x, y, color=BRAND["accent"], s=36)
        ax.annotate(r["experiment_id"], (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Validation Macro-F1")
    ax.set_ylabel("Eğitim izleme − validation Macro-F1")
    ax.set_title("Genelleme açığı (eğitim izleme örneklemi)")
    return _save(fig, out_dir, "genelleme_acigi")


def cost_tradeoff(rows: list[dict[str, Any]], out_dir: Path, pareto: list[str] | None = None) -> Path:
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    pareto = set(pareto or [])
    for r in rows:
        f1 = r["metrics"]["validation"]["macro_f1"]
        color = BRAND["accent"] if r["experiment_id"] in pareto else BRAND["muted"]
        a1.scatter(r["training"]["train_seconds"] / 60, f1, color=color, s=40)
        a1.annotate(r["experiment_id"], (r["training"]["train_seconds"] / 60, f1), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
        thr = r["training"].get("eval_throughput_texts_per_s") or np.nan
        a2.scatter(1000.0 / thr if thr else np.nan, f1, color=color, s=40)
        a2.annotate(r["experiment_id"], (1000.0 / thr if thr else np.nan, f1), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    a1.set_xlabel("Eğitim süresi (dk, GPU)")
    a2.set_xlabel("GPU çıkarım süresi (ms / 1000 metin)")
    for a in (a1, a2):
        a.set_ylabel("Validation Macro-F1")
    fig.suptitle("Başarım–maliyet dengesi (lacivert: Pareto-optimal)", x=0.01, ha="left", fontsize=12.5,
                 fontweight="semibold")
    return _save(fig, out_dir, "basarim_maliyet")


def star_confusions(rows: list[dict[str, Any]], out_dir: Path) -> Path | None:
    star_rows = [r for r in rows if "stars_validation" in r["metrics"]]
    if not star_rows:
        return None
    shim = [{"experiment_id": r["experiment_id"], "metrics": {"validation": r["metrics"]["stars_validation"]}}
            for r in star_rows]
    return confusion_matrices(shim, out_dir, labels=["1 yıldız", "2 yıldız", "3 yıldız", "4 yıldız", "5 yıldız"], name="yildiz_karisiklik_matrisleri")


def all_figures(results_dir: Path, out_dir: Path, counts: dict[str, dict[str, int]] | None = None) -> list[Path]:
    rows = [r for r in load_results(results_dir)]
    paths: list[Path] = []
    if counts:
        paths.append(class_distribution(counts, out_dir))
    if not rows:
        return paths
    paths += learning_curves(results_dir, out_dir)
    paths += [class_f1_comparison(rows, out_dir), precision_recall(rows, out_dir), confusion_matrices(rows, out_dir),
              overfitting(rows, out_dir), cost_tradeoff(rows, out_dir)]
    star = star_confusions(rows, out_dir)
    if star:
        paths.append(star)
    return paths
