"""SentimentTR görsel kimliği: rapor, sunum ve uygulamada ortak renkler ve matplotlib stili.

Duygu renkleri ıraksak (diverging) bir eşlemdir: Olumsuz (kırmızı kutup) – Nötr (gri orta nokta) –
Olumlu (yeşil kutup). Sınıf kimliği hiçbir grafikte yalnızca renge bırakılmaz; doğrudan etiket kullanılır.
"""

from __future__ import annotations

from pathlib import Path

SENTIMENT_COLORS = {"Olumsuz": "#d9483b", "Nötr": "#8b919a", "Olumlu": "#0f8a5f"}
# Doğrulama (dataviz validate_palette, açık tema, tüm çiftler): CVD ΔE ≥ 8,5, normal görüş ΔE ≥ 15,3, kontrast ≥ 3:1.
# Gri orta noktanın düşük kroması ıraksak ölçek için bilinçli tercihtir; sınıf adları her zaman metinle de yazılır.
BRAND = {
    "ink": "#1f2937",
    "ink_secondary": "#6b7280",
    "surface": "#ffffff",
    "panel": "#f5f6f8",
    "border": "#e3e6ea",
    "grid": "#e9ecef",
    "accent": "#1e3a8a",      # SentimentTR kurumsal vurgu (lacivert; duygu renkleriyle karışmaz)
    "accent_soft": "#e0e7f5",
    "muted": "#b8bec6",       # vurgulanmayan karşılaştırma çubukları
}
SEQUENTIAL_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
FONT_FAMILY = ["Segoe UI", "DejaVu Sans", "Arial"]


def apply_matplotlib_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10.5,
        "axes.labelcolor": BRAND["ink_secondary"],
        "axes.edgecolor": BRAND["border"],
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": BRAND["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": BRAND["ink_secondary"],
        "ytick.color": BRAND["ink_secondary"],
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "text.color": BRAND["ink"],
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "figure.facecolor": BRAND["surface"],
        "axes.facecolor": BRAND["surface"],
        "savefig.facecolor": BRAND["surface"],
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
        "lines.linewidth": 2.0,
        "svg.fonttype": "none",
    })


def save_figure(fig, path_without_suffix: Path, *, svg: bool = True) -> list[Path]:
    """PNG (200 dpi) ve isteğe bağlı SVG kaydeder."""
    import matplotlib.pyplot as plt

    path_without_suffix = Path(path_without_suffix)
    path_without_suffix.parent.mkdir(parents=True, exist_ok=True)
    written = [path_without_suffix.with_suffix(".png")]
    fig.savefig(written[0])
    if svg:
        written.append(path_without_suffix.with_suffix(".svg"))
        fig.savefig(written[1])
    plt.close(fig)
    return written


def fmt_tr(value: float, digits: int = 3) -> str:
    """Türkçe ondalık biçimi (virgül)."""
    return f"{value:.{digits}f}".replace(".", ",")


def tr_ticks(ax, axis: str = "both", digits: int = 1) -> None:
    """Eksen sayılarını Türkçe ondalık virgülle gösterir."""
    from matplotlib.ticker import FuncFormatter

    formatter = FuncFormatter(lambda v, _: f"{v:.{digits}f}".replace(".", ","))
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(formatter)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(formatter)
