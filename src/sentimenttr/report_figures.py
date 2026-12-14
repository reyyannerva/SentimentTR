"""G13: Rapor ve sunum için yayın kalitesinde şekiller (yalnızca kayıtlı sonuçlardan).

Çalıştırma: python -m sentimenttr.report_figures
Hiçbir model eğitilmez; test bölümü yeniden değerlendirilmez.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from sentimenttr import config
from sentimenttr.evaluation import CLASS_ORDER

OUT = config.FIGURES_DIR


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from sentimenttr.visual_style import apply_matplotlib_style

    apply_matplotlib_style()
    return plt


def _box(ax, x, y, w, h, title, lines, face, edge, title_color="#1f2937"):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018", linewidth=1.2,
                                facecolor=face, edgecolor=edge))
    ax.text(x + 0.012, y + h - 0.03, title, fontsize=10.5, fontweight="semibold", va="top", color=title_color)
    for i, line in enumerate(lines):
        ax.text(x + 0.012, y + h - 0.075 - i * 0.04, line, fontsize=8.6, va="top", color="#4b5563")


def _arrow(ax, x1, y1, x2, y2, color="#6b7280"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                                                  shrinkA=2, shrinkB=2, mutation_scale=12))


def architecture_diagram() -> list[Path]:
    from sentimenttr.visual_style import BRAND, save_figure

    plt = _plt()
    fig = plt.figure(figsize=(13, 6.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.grid(False)
    data_face, data_edge = "#eef4fb", "#9dc8f7"
    model_face, model_edge = "#e7f4f2", "#7cc4bb"
    app_face, app_edge = "#f5f6f8", "#b8bec6"
    ax.text(0.02, 0.965, "SentimentTR uçtan uca mimarisi", fontsize=14, fontweight="semibold", va="top")
    ax.text(0.02, 0.925, "Veri mühendisliği → sızıntısız modelleme → dondurulmuş model kaydı → yerel çıkarım ve analitik",
            fontsize=9.5, color=BRAND["ink_secondary"], va="top")
    # Veri katmanı
    ax.text(0.02, 0.86, "VERİ KATMANI (SQLite)", fontsize=8.5, fontweight="bold", color="#2370cd")
    _box(ax, 0.02, 0.62, 0.17, 0.21, "Kaynak", ["Trendyol yorumları (CSV)", "110.180 kayıt · 735 ürün", "SHA-256 doğrulama"], data_face, data_edge)
    _box(ax, 0.22, 0.62, 0.17, 0.21, "Bronze", ["Değiştirilmemiş ham kopya", "Kaynak satır izlenebilirliği"], data_face, data_edge)
    _box(ax, 0.42, 0.62, 0.17, 0.21, "Silver", ["Türkçe ön işleme, maskeleme", "3.876 tam tekrar çıkarıldı", "Çelişki bayrakları"], data_face, data_edge)
    _box(ax, 0.62, 0.62, 0.17, 0.21, "Gold", ["106.304 model girdisi", "Yalnızca clean_text girdi", "Analiz görünümleri"], data_face, data_edge)
    _box(ax, 0.82, 0.62, 0.16, 0.21, "Grup-ayrık bölme", ["74.409 / 15.949 / 15.946", "Metin grubu sızıntısı: 0", "Parmak izi ile dondurma"], data_face, data_edge)
    for x in (0.19, 0.39, 0.59, 0.79):
        _arrow(ax, x, 0.725, x + 0.03, 0.725)
    # Model katmanı
    ax.text(0.02, 0.53, "MODELLEME VE DEĞERLENDİRME", fontsize=8.5, fontweight="bold", color=BRAND["accent"])
    _box(ax, 0.02, 0.29, 0.22, 0.21, "Klasik ve ileri modeller (CPU)", ["TF-IDF + LR / SVC / NB / NB-SVM", "Sıralı, hiyerarşik, beş yıldız",
                                                                   "e5 gömmeleri ve füzyon"], model_face, model_edge)
    _box(ax, 0.27, 0.29, 0.22, 0.21, "BERTurk ince ayarı (GPU)", ["Colab T4 · yalnızca train+validation", "Sınıf ağırlıklı kayıp (T02)",
                                                               "Grup-ayrık dev ile erken durdurma"], model_face, model_edge)
    _box(ax, 0.52, 0.29, 0.22, 0.21, "Seçim ve dondurma", ["Validation Macro-F1 + bootstrap", "Model kaydı + SHA-256 özetleri",
                                                       "Dev'de güvenilirlik kalibrasyonu"], model_face, model_edge)
    _box(ax, 0.77, 0.29, 0.21, 0.21, "Bağımsız test (bir kez)", ["15.946 yorum · Macro-F1 0,677", "Grup bootstrap %95 GA",
                                                             "Hata analizi ve açıklama"], model_face, model_edge)
    # Bölmeden model ailelerine yatay dağıtım hattı
    ax.plot([0.90, 0.90], [0.62, 0.56], color=BRAND["accent"], lw=1.4)
    ax.plot([0.21, 0.90], [0.56, 0.56], color=BRAND["accent"], lw=1.4)
    for x in (0.21, 0.38, 0.875):
        _arrow(ax, x, 0.56, x, 0.50, BRAND["accent"])
    for x in (0.24, 0.49, 0.74):
        _arrow(ax, x, 0.395, x + 0.03, 0.395, BRAND["accent"])
    # Uygulama katmanı
    ax.text(0.02, 0.20, "ÜRÜN KATMANI (yerel, çevrimdışı)", fontsize=8.5, fontweight="bold", color="#4b5563")
    _box(ax, 0.02, 0.03, 0.30, 0.15, "Çıkarım servisi", ["Özet doğrulamalı model yükleme · CPU", "Ortak ön işleme · güven düzeyi"], app_face, app_edge)
    _box(ax, 0.35, 0.03, 0.63, 0.15, "SentimentTR Streamlit uygulaması",
         ["Genel bakış · Akıllı yorum analizi · Toplu CSV analizi", "Ürün analitiği · Model laboratuvarı · Sistem ve güvenilirlik"], app_face, app_edge)
    # Dondurulmuş model → çıkarım servisi (dik açılı hat)
    ax.plot([0.63, 0.63], [0.29, 0.245], color="#6b7280", lw=1.4)
    ax.plot([0.26, 0.63], [0.245, 0.245], color="#6b7280", lw=1.4)
    _arrow(ax, 0.26, 0.245, 0.26, 0.18, "#6b7280")
    ax.text(0.445, 0.252, "dondurulmuş model", fontsize=8, color="#6b7280", ha="center")
    _arrow(ax, 0.32, 0.105, 0.35, 0.105, "#6b7280")
    # Gold → uygulama (ürün sorguları), kutuların arasındaki boşluktan
    ax.plot([0.755, 0.755], [0.62, 0.20], color="#9aa3ad", lw=1.2, linestyle=(0, (4, 3)))
    _arrow(ax, 0.755, 0.20, 0.755, 0.18, "#9aa3ad")
    ax.text(0.76, 0.215, "ürün sorguları (salt okunur SQL)", fontsize=8, color="#6b7280")
    return save_figure(fig, OUT / "sistem" / "sistem_mimarisi")


# ---------------------------------------------------------------------------
# G13 rapor şekilleri (validation sonuçları; test yalnızca G10 şekillerinde)
# ---------------------------------------------------------------------------
METRICS = config.PROJECT_ROOT / "reports" / "metrics"
KEY_MODELS = {"E00": "Çoğunluk tabanı", "E02": "TF-IDF + LR", "G09-049": "Kelime+karakter\nLR+SVC", "G091-010": "Seçilen klasik\n(G091-010)",
              "G091-012": "e5 gömme + LR", "G091-019": "Sözcüksel + e5\nfüzyon", "T01": "BERTurk\n(T01)", "T02": "BERTurk sınıf\nağırlıklı (T02)",
              "T04(T02+G091-010)": "Füzyon\n(T04)"}


def _comparison() -> pd.DataFrame:
    frame = pd.read_csv(METRICS / "transformer_comparison.csv")
    frame = frame[frame["aday"].isin(KEY_MODELS)].copy()
    frame["etiket"] = frame["aday"].map(KEY_MODELS)
    return frame


def model_comparison() -> list[Path]:
    from sentimenttr.visual_style import BRAND, fmt_tr, save_figure, tr_ticks

    plt = _plt()
    frame = _comparison().sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    colors = [BRAND["accent"] if a == "T02" else BRAND["muted"] for a in frame["aday"]]
    ax.barh(frame["etiket"], frame["macro_f1"], color=colors, height=0.62)
    for y, v in enumerate(frame["macro_f1"]):
        ax.text(v + 0.006, y, fmt_tr(v, 3), va="center", fontsize=9, color=BRAND["ink"])
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Validation Macro-F1 (15.949 yorum)")
    ax.set_title("Model ailelerinin validation karşılaştırması", loc="left", fontweight="semibold")
    tr_ticks(ax, "x", 1)
    ax.grid(axis="y", visible=False)
    fig.text(0.01, 0.01, "Vurgulu çubuk: nihai model (G092-T02). T04 ile fark istatistiksel olarak ayırt edilemedi; daha basit model seçildi.",
             fontsize=8, color=BRAND["ink_secondary"])
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save_figure(fig, OUT / "rapor" / "model_karsilastirma_validation")


def per_class_f1() -> list[Path]:
    from sentimenttr.visual_style import BRAND, SENTIMENT_COLORS, fmt_tr, save_figure, tr_ticks

    plt = _plt()
    frame = _comparison().set_index("aday").loc[["E02", "G091-010", "T01", "T02"]]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    width = 0.26
    x = np.arange(len(frame))
    for i, cls in enumerate(CLASS_ORDER):
        vals = frame[f"f1_{cls}"].to_numpy()
        bars = ax.bar(x + (i - 1) * width, vals, width * 0.92, color=SENTIMENT_COLORS[cls], label=cls)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, fmt_tr(v, 2), ha="center", fontsize=8, color=BRAND["ink"])
    ax.set_xticks(x, [KEY_MODELS[a].replace("\n", " ") for a in frame.index])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Validation F1")
    tr_ticks(ax, "y", 1)
    ax.set_title("Sınıf bazında F1: kazanım azınlık sınıflarından geliyor", loc="left", fontweight="semibold")
    ax.legend(ncol=3, loc="upper left", frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save_figure(fig, OUT / "rapor" / "sinif_bazinda_f1_validation")


def learning_curves() -> list[Path]:
    from sentimenttr.visual_style import BRAND, save_figure, tr_ticks

    plt = _plt()
    curves = pd.read_csv(METRICS / "berturk_learning_curves.csv")
    palette = {"T01": BRAND["muted_dark"] if "muted_dark" in BRAND else "#6b7280", "T02": BRAND["accent"]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for exp, grp in curves.groupby("experiment"):
        axes[0].plot(grp["epoch"], grp["dev_macro_f1"], marker="o", ms=5, lw=2, color=palette[exp], label=exp)
        axes[1].plot(grp["epoch"], grp["dev_loss"], marker="o", ms=5, lw=2, color=palette[exp], label=f"{exp} dev kaybı")
        axes[1].plot(grp["epoch"], grp["train_monitor_loss"], lw=1.5, ls="--", color=palette[exp], label=f"{exp} eğitim kaybı")
        best = grp[grp["best"] == True].tail(1)  # noqa: E712 — yalnızca nihai seçilen kontrol noktası
        axes[0].scatter(best["epoch"], best["dev_macro_f1"], s=110, facecolors="none", edgecolors=palette[exp], lw=1.8, zorder=5)
    axes[0].set_title("Grup-ayrık dev Macro-F1 (halka: seçilen kontrol noktası)", loc="left", fontsize=10.5, fontweight="semibold")
    axes[1].set_title("Kayıp eğrileri: T02'de dev kaybı 2. epoktan sonra yükseliyor", loc="left", fontsize=10.5, fontweight="semibold")
    for ax, ylabel in zip(axes, ("Macro-F1", "Kayıp")):
        ax.set_xlabel("Epok")
        ax.set_ylabel(ylabel)
        tr_ticks(ax, "x", 1)
        tr_ticks(ax, "y", 2)
        ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    return save_figure(fig, OUT / "rapor" / "berturk_ogrenme_egrileri")


def generalization_gap() -> list[Path]:
    from sentimenttr.visual_style import BRAND, fmt_tr, save_figure, tr_ticks

    plt = _plt()
    frame = _comparison().dropna(subset=["genelleme_açığı"]).sort_values("genelleme_açığı")
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    colors = [BRAND["accent"] if a == "T02" else BRAND["muted"] for a in frame["aday"]]
    ax.barh(frame["etiket"], frame["genelleme_açığı"], color=colors, height=0.6)
    for y, v in enumerate(frame["genelleme_açığı"]):
        ax.text(v + 0.006, y, fmt_tr(v, 3), va="center", fontsize=9)
    ax.set_xlim(0, max(frame["genelleme_açığı"]) * 1.15)
    ax.set_xlabel("Eğitim örneklemi Macro-F1 − validation Macro-F1")
    from matplotlib.ticker import MultipleLocator

    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    tr_ticks(ax, "x", 2)
    ax.grid(axis="y", visible=False)
    ax.set_title("Genelleme açığı (küçük = eğitim ve validation başarısı birbirine yakın)", loc="left", fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, OUT / "rapor" / "genelleme_acigi")


def validation_confusion() -> list[Path]:
    from sentimenttr.visual_style import BRAND, fmt_tr, save_figure

    plt = _plt()
    sel = json.loads((METRICS / "final_model_selection.json").read_text(encoding="utf-8"))
    cm = np.array(sel["validation_metrics"]["T02"]["confusion_matrix"]["values"], dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"%{fmt_tr(norm[i, j] * 100, 1)}\n({int(cm[i, j]):,})".replace(f"({int(cm[i, j]):,})", "(" + f"{int(cm[i, j]):,}".replace(",", ".") + ")"), ha="center", va="center",
                    fontsize=9.5, color="white" if norm[i, j] > 0.55 else BRAND["ink"])
    ax.set_xticks(range(3), CLASS_ORDER)
    ax.set_yticks(range(3), CLASS_ORDER)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf (yıldızdan türetilmiş)")
    ax.grid(False)
    ax.set_title("T02 validation karışıklık matrisi (satır yüzdesi)", loc="left", fontsize=10.5, fontweight="semibold")
    fig.tight_layout()
    return save_figure(fig, OUT / "rapor" / "t02_validation_karisiklik_matrisi")


def build_all() -> list[Path]:
    paths = []
    for fn in (architecture_diagram, model_comparison, per_class_f1, learning_curves, generalization_gap, validation_confusion):
        paths.extend(fn())
    return paths


if __name__ == "__main__":
    for path in build_all():
        print(path)
