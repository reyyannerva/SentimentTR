"""Altair tabanlı yeniden kullanılabilir grafikler (Türkçe etiketler, tutarlı duygu renkleri, ipuçları)."""

from __future__ import annotations

import altair as alt
import pandas as pd

from sentimenttr.evaluation import CLASS_ORDER
from sentimenttr.visual_style import BRAND, SENTIMENT_COLORS

TR_LOCALE = {"number": {"decimal": ",", "thousands": ".", "grouping": [3], "currency": ["", " TL"]}}

SENTIMENT_SCALE = alt.Scale(domain=list(CLASS_ORDER), range=[SENTIMENT_COLORS[c] for c in CLASS_ORDER])
STAR_COLORS = [SENTIMENT_COLORS["Olumsuz"], SENTIMENT_COLORS["Olumsuz"], SENTIMENT_COLORS["Nötr"],
               SENTIMENT_COLORS["Olumlu"], SENTIMENT_COLORS["Olumlu"]]


def _base(chart: alt.Chart, height) -> alt.Chart:
    return (chart.properties(height=height)
            .configure(locale=TR_LOCALE)
            .configure_axis(labelColor=BRAND["ink_secondary"], titleColor=BRAND["ink_secondary"], gridColor=BRAND["grid"],
                            domainColor=BRAND["border"], labelFontSize=12, titleFontSize=12)
            .configure_view(strokeWidth=0)
            .configure_legend(labelFontSize=12, titleFontSize=12, orient="top"))


def sentiment_bars(frame: pd.DataFrame, category: str, value: str, value_title: str, height: int = 240,
                   percent: bool = True) -> alt.Chart:
    data = frame.copy()
    total = data[value].sum()
    data["pay"] = data[value] / total if total else 0
    bars = alt.Chart(data).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=26).encode(
        y=alt.Y(f"{category}:N", sort=list(CLASS_ORDER), title=None),
        x=alt.X(f"{value}:Q", title=value_title, axis=alt.Axis(format=",d", tickMinStep=1),
                  # Çubuk ucundaki yüzde etiketi kırpılmasın diye eksen en büyük değerin %15 ötesine uzatılır.
                  scale=alt.Scale(domain=[0, float(data[value].max() or 1) * 1.22], nice=False)),
        color=alt.Color(f"{category}:N", scale=SENTIMENT_SCALE, legend=None),
        tooltip=[alt.Tooltip(f"{category}:N", title="Sınıf"), alt.Tooltip(f"{value}:Q", title=value_title, format=",d"),
                 alt.Tooltip("pay:Q", title="Pay", format=".1%")],
    )
    text = bars.mark_text(align="left", dx=6, color=BRAND["ink"], fontSize=12).encode(
        text=alt.Text("pay:Q" if percent else f"{value}:Q", format=".1%" if percent else ",d"))
    return _base(alt.layer(bars, text), height)


def star_bars(frame: pd.DataFrame, height: int = 240) -> alt.Chart:
    data = frame.copy()
    data["yildiz_ad"] = data["yildiz"].astype(int).astype(str) + " yıldız"
    total = data["yorum"].sum()
    data["pay"] = data["yorum"] / total
    order = [f"{i} yıldız" for i in range(1, 6)]
    bars = alt.Chart(data).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width=38).encode(
        x=alt.X("yildiz_ad:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("yorum:Q", title="Yorum sayısı", axis=alt.Axis(format=",d")),
        color=alt.Color("yildiz_ad:N", scale=alt.Scale(domain=order, range=STAR_COLORS), legend=None),
        tooltip=[alt.Tooltip("yildiz_ad:N", title="Puan"), alt.Tooltip("yorum:Q", title="Yorum", format=",d"),
                 alt.Tooltip("pay:Q", title="Pay", format=".1%")],
    )
    text = bars.mark_text(dy=-8, color=BRAND["ink"], fontSize=11).encode(text=alt.Text("pay:Q", format=".1%"))
    return _base(alt.layer(bars, text), height)


def probability_bars(probabilities: dict[str, float], height: int = 140,
                     title: str = "Model olasılığı (softmax)") -> alt.Chart:
    data = pd.DataFrame({"sinif": list(probabilities), "olasilik": list(probabilities.values())})
    bars = alt.Chart(data).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=20).encode(
        y=alt.Y("sinif:N", sort=list(CLASS_ORDER), title=None),
        x=alt.X("olasilik:Q", title=title, scale=alt.Scale(domain=[0, 1.14]),
                axis=alt.Axis(format=".0%", values=[0, 0.25, 0.5, 0.75, 1])),  # sağ pay: etiket kesilmez
        color=alt.Color("sinif:N", scale=SENTIMENT_SCALE, legend=None),
        tooltip=[alt.Tooltip("sinif:N", title="Sınıf"), alt.Tooltip("olasilik:Q", title="Olasılık", format=".1%")],
    )
    text = bars.mark_text(align="left", dx=6, color=BRAND["ink"], fontSize=12).encode(text=alt.Text("olasilik:Q", format=".1%"))
    return _base(alt.layer(bars, text), height)


def star_probability_bars(probabilities: dict[int, float], height: int = 210,
              title: str = "Yıldız olasılığı (deneysel, kalibre değil)") -> alt.Chart:
    """Deneysel 1–5 yıldız başlığının olasılıkları; tek seri olduğu için tek renk ve doğrudan etiket kullanılır."""
    data = pd.DataFrame({"yildiz": [f"{s}★" for s in probabilities], "olasilik": list(probabilities.values())})
    order = [f"{s}★" for s in range(1, 6)]
    bars = alt.Chart(data).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=18, color="#7aa2e3").encode(
        y=alt.Y("yildiz:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False)),
        x=alt.X("olasilik:Q", title=title, scale=alt.Scale(domain=[0, 1.14]),
                axis=alt.Axis(format=".0%", values=[0, 0.25, 0.5, 0.75, 1])),  # sağ pay: etiket kesilmez
        tooltip=[alt.Tooltip("yildiz:N", title="Yıldız"), alt.Tooltip("olasilik:Q", title="Olasılık", format=".1%")],
    )
    text = bars.mark_text(align="left", dx=6, color=BRAND["ink"], fontSize=12).encode(text=alt.Text("olasilik:Q", format=".1%"))
    return _base(alt.layer(bars, text), height)


def grouped_metric_bars(frame: pd.DataFrame, x: str, y: str, color: str, highlight: str | None = None,
                        y_title: str = "", height: int = 320, domain: tuple[float, float] = (0, 1)) -> alt.Chart:
    data = frame.copy()
    if highlight is not None:
        data["vurgu"] = data[color].eq(highlight).map({True: "Nihai model", False: "Diğer"})
    bars = alt.Chart(data).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X(f"{x}:N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset(f"{color}:N"),
        y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(domain=list(domain))),
        color=alt.Color(f"{color}:N", title=None,
                        scale=alt.Scale(range=["#b8bec6", "#6b7280", "#b7791f", "#7aa2e3", BRAND["accent"], "#7c3aed"])),
        tooltip=[alt.Tooltip(f"{color}:N", title="Model"), alt.Tooltip(f"{x}:N", title="Metrik"),
                 alt.Tooltip(f"{y}:Q", title="Değer", format=".4f")],
    )
    return _base(bars, height)


def ranked_bars(frame: pd.DataFrame, label: str, value: str, highlight: str, value_title: str, height: int = 360,
                domain: tuple[float, float] = (0, 0.8)) -> alt.Chart:
    data = frame.copy()
    data["vurgu"] = data[label].eq(highlight)
    bars = alt.Chart(data).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=18).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None),
        x=alt.X(f"{value}:Q", title=value_title, scale=alt.Scale(domain=list(domain))),
        color=alt.condition("datum.vurgu", alt.value(BRAND["accent"]), alt.value(BRAND["muted"])),
        tooltip=[alt.Tooltip(f"{label}:N", title="Model"), alt.Tooltip(f"{value}:Q", title=value_title, format=".4f")],
    )
    text = bars.mark_text(align="left", dx=5, color=BRAND["ink"], fontSize=11).encode(text=alt.Text(f"{value}:Q", format=".3f"))
    return _base(alt.layer(bars, text), height)


def confusion_heatmap(matrix: list[list[float]], normalized: list[list[float]], height: int = 260) -> alt.Chart:
    rows = []
    for i, t in enumerate(CLASS_ORDER):
        for j, p in enumerate(CLASS_ORDER):
            rows.append({"gercek": t, "tahmin": p, "sayi": matrix[i][j], "oran": normalized[i][j]})
    data = pd.DataFrame(rows)
    base = alt.Chart(data).encode(
        x=alt.X("tahmin:N", sort=list(CLASS_ORDER), title="Tahmin edilen sınıf", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("gercek:N", sort=list(CLASS_ORDER), title="Gerçek sınıf"))
    rect = base.mark_rect(cornerRadius=3).encode(
        color=alt.Color("oran:Q", scale=alt.Scale(domain=[0, 1], range=["#ffffff", "#1757ac"]), legend=None),
        tooltip=[alt.Tooltip("gercek:N", title="Gerçek"), alt.Tooltip("tahmin:N", title="Tahmin"),
                 alt.Tooltip("sayi:Q", title="Sayı", format=",d"), alt.Tooltip("oran:Q", title="Satır oranı", format=".1%")])
    text = base.mark_text(fontSize=13).encode(
        text=alt.Text("oran:Q", format=".1%"),
        color=alt.condition("datum.oran > 0.55", alt.value("#ffffff"), alt.value(BRAND["ink"])))
    return _base(alt.layer(rect, text), height)


def learning_curves(frame: pd.DataFrame, y_fields: dict[str, str], y_title: str, height: int = 280,
                    domain: tuple[float, float] | None = None, x_title: str = "Epok", x_format: str = ".1f") -> alt.Chart:
    data = frame.melt(id_vars=["epoch"], value_vars=list(y_fields), var_name="seri", value_name="deger")
    data["seri"] = data["seri"].map(y_fields)
    scale = alt.Scale(domain=list(domain)) if domain else alt.Scale(zero=False)
    line = alt.Chart(data).mark_line(point=alt.OverlayMarkDef(size=60, filled=True)).encode(
        x=alt.X("epoch:Q", title=x_title, axis=alt.Axis(format=x_format)),
        y=alt.Y("deger:Q", title=y_title, scale=scale),
        color=alt.Color("seri:N", title=None, scale=alt.Scale(range=[BRAND["muted"], BRAND["accent"], "#2370cd", "#b7791f"])),
        tooltip=[alt.Tooltip("seri:N", title="Seri"), alt.Tooltip("epoch:Q", title=x_title, format=x_format),
                 alt.Tooltip("deger:Q", title="Değer", format=".4f")],
    )
    return _base(line, height)


def stacked_share(frame: pd.DataFrame, label: str, height: int = 220) -> alt.Chart:
    """Ürün başına yıldızdan türetilmiş duygu payları (yüzde yığılmış çubuk)."""
    data = frame.melt(id_vars=[label], value_vars=list(CLASS_ORDER), var_name="sinif", value_name="yorum")
    bars = alt.Chart(data).mark_bar(height=22, stroke="#ffffff", strokeWidth=2).encode(
        y=alt.Y(f"{label}:N", title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("yorum:Q", stack="normalize", title="Pay (yıldızdan türetilmiş etiket)", axis=alt.Axis(format=".0%")),
        color=alt.Color("sinif:N", scale=SENTIMENT_SCALE, title=None, sort=list(CLASS_ORDER)),
        order=alt.Order("sira:Q"),
        tooltip=[alt.Tooltip(f"{label}:N", title="Ürün"), alt.Tooltip("sinif:N", title="Sınıf"),
                 alt.Tooltip("yorum:Q", title="Yorum", format=",d")],
    ).transform_calculate(sira="indexof(['Olumsuz','Nötr','Olumlu'], datum.sinif)")
    # Her ürün kendi satırında: yükseklik satır adımıyla belirlenir (sabit piksel yüksekliği satırları üst üste bindiriyordu).
    return _base(bars, alt.Step(40))
