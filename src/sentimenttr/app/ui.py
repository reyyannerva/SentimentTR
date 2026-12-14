"""SentimentTR arayüz bileşenleri: tema CSS'i, başlık, KPI kartları, rozetler ve bilgi kutuları."""

from __future__ import annotations

import html

import streamlit as st

from sentimenttr.visual_style import BRAND, SENTIMENT_COLORS

PRODUCT_NAME = "SentimentTR"
SUBTITLE = "Türkçe Müşteri Deneyimi ve Duygu Analitiği"

CSS = f"""
<style>
:root {{
  --st-ink: {BRAND['ink']};
  --st-ink-2: {BRAND['ink_secondary']};
  --st-panel: {BRAND['panel']};
  --st-border: {BRAND['border']};
  --st-accent: {BRAND['accent']};
  --st-accent-soft: {BRAND['accent_soft']};
  --st-neg: {SENTIMENT_COLORS['Olumsuz']};
  --st-neu: {SENTIMENT_COLORS['Nötr']};
  --st-pos: {SENTIMENT_COLORS['Olumlu']};
}}
html, body, [class*="css"] {{ font-family: "Segoe UI", "Source Sans Pro", system-ui, sans-serif; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1240px; }}
h1, h2, h3 {{ color: var(--st-ink); letter-spacing: -0.01em; }}
[data-testid="stSidebar"] {{ background: var(--st-panel); border-right: 1px solid var(--st-border); }}
.str-brand {{ display:flex; flex-direction:column; gap:2px; padding: 4px 0 14px 0; }}
.str-brand .name {{ font-size: 1.35rem; font-weight: 700; color: var(--st-ink); }}
.str-brand .name span {{ color: var(--st-accent); }}
.str-brand .sub {{ font-size: .82rem; color: var(--st-ink-2); line-height: 1.25; }}
.str-status {{ display:inline-flex; align-items:center; gap:6px; font-size:.78rem; color: var(--st-ink-2); }}
.str-status .dot {{ width:8px; height:8px; border-radius:50%; background: var(--st-pos); display:inline-block; }}
.str-status .dot.off {{ background: var(--st-neg); }}
.str-header {{ border-bottom: 1px solid var(--st-border); padding-bottom: .9rem; margin-bottom: 1.3rem; }}
.str-header .eyebrow {{ font-size: .76rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: var(--st-accent); }}
.str-header h1 {{ font-size: 1.8rem; margin: .15rem 0 .3rem 0; padding: 0; font-weight: 700; }}
.str-header p {{ color: var(--st-ink-2); margin: 0; font-size: .97rem; max-width: 900px; line-height: 1.55; }}
.str-card {{ background: #fff; border: 1px solid var(--st-border); border-radius: 12px; padding: 16px 18px; height: 100%;
            box-shadow: 0 1px 2px rgba(16,24,40,.04); }}
.str-kpi {{ border-top: 3px solid var(--st-border); min-height: 124px; }}
.str-kpi.accent {{ border-top-color: var(--st-accent); }}
.str-kpi.pos {{ border-top-color: var(--st-pos); }}
.str-kpi.neg {{ border-top-color: var(--st-neg); }}
.str-kpi.neu {{ border-top-color: var(--st-neu); }}
.str-kpi .label {{ font-size: .8rem; color: var(--st-ink-2); font-weight: 600; }}
.str-kpi .value {{ font-size: 1.7rem; font-weight: 700; color: var(--st-ink); line-height: 1.2; margin-top: 4px;
                   font-variant-numeric: tabular-nums; }}
.str-kpi .hint {{ font-size: .78rem; color: var(--st-ink-2); margin-top: 4px; line-height: 1.35; }}
.str-badge {{ display:inline-block; padding: 6px 16px; border-radius: 999px; font-weight: 700; font-size: 1.05rem; color: #fff; }}
.str-chip {{ display:inline-block; padding: 2px 9px; border-radius: 999px; font-size: .78rem; font-weight: 600;
            border: 1px solid var(--st-border); color: var(--st-ink-2); background: #fff; margin: 0 6px 6px 0; }}
.str-note {{ border-left: 3px solid var(--st-accent); background: var(--st-panel); padding: 10px 14px; border-radius: 6px;
            color: var(--st-ink); font-size: .9rem; margin: .4rem 0 1rem 0; line-height: 1.5; }}
.str-note.warn {{ border-left-color: #b7791f; background: #fff8eb; }}
.str-note.error {{ border-left-color: var(--st-neg); background: #fdf1ef; }}
.str-note.ok {{ border-left-color: var(--st-pos); background: #eef8f3; }}
.str-empty {{ border: 1px dashed var(--st-border); border-radius: 12px; padding: 26px 22px; text-align: center; background: #fff; }}
.str-empty .title {{ font-weight: 700; color: var(--st-ink); font-size: 1rem; margin-bottom: 4px; }}
.str-empty .text {{ color: var(--st-ink-2); font-size: .9rem; }}
.str-feature {{ min-height: 150px; margin-bottom: 6px; }}
.str-feature .title {{ font-weight: 700; color: var(--st-ink); margin-bottom: 4px; }}
.str-feature .text {{ color: var(--st-ink-2); font-size: .9rem; line-height: 1.5; }}
.str-words span {{ display:inline-block; margin: 3px 4px 3px 0; padding: 3px 8px; border-radius: 6px; font-size: .98rem; color: var(--st-ink); }}
.str-scale {{ font-size: .8rem; color: var(--st-ink-2); line-height: 1.5; }}
.str-section {{ font-size: 1.05rem; font-weight: 700; color: var(--st-ink); margin: 1.3rem 0 .5rem 0; }}
.str-muted {{ color: var(--st-ink-2); font-size: .86rem; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 8px; font-weight: 600; }}
[data-testid="stMetricValue"] {{ font-size: 1.6rem; }}
footer {{ visibility: hidden; }}
/* Çok sekmeli sayfalarda (Model Laboratuvarı) sekmeler satıra sığmazsa alt satıra kayar; gizli sekme kalmaz. */
.stTabs [data-baseweb="tab-list"] {{ flex-wrap: wrap; column-gap: 1.1rem; row-gap: .15rem; }}
.stTabs [data-baseweb="tab-highlight"] {{ display: none; }}
.stTabs button[role="tab"] {{ border-bottom: 2px solid transparent; }}
.stTabs button[role="tab"][aria-selected="true"] {{ border-bottom-color: var(--st-accent); color: var(--st-accent); }}
/* Dosya yükleyicinin İngilizce sabit metinleri Türkçe gösterilir (Streamlit bu metinleri yerelleştirmez). */
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child {{ font-size: 0; }}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child::after {{ content: "Dosyayı buraya sürükleyip bırakın"; font-size: .95rem; }}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child {{ font-size: 0; }}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child::after {{ content: "En fazla 5 MB · yalnızca CSV"; font-size: .8rem; }}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {{ font-size: 0; }}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::after {{ content: "Dosya seç"; font-size: .95rem; }}
</style>
"""

# main.py tarafından doldurulur: sayfa anahtarı → st.Page (sayfalar arası bağlantılar için).
PAGES: dict = {}


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    st.sidebar.markdown(
        f'<div class="str-brand"><div class="name">Sentiment<span>TR</span></div>'
        f'<div class="sub">{SUBTITLE}</div></div>', unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="str-header"><div class="eyebrow">{html.escape(eyebrow)}</div><h1>{html.escape(title)}</h1>'
        f'<p>{html.escape(description)}</p></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, hint: str = "", tone: str = "") -> None:
    """KPI kartı; tone: accent | pos | neg | neu (üst kenar rengi, anlamı metin etiketi taşır)."""
    st.markdown(
        f'<div class="str-card str-kpi {tone}"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div><div class="hint">{html.escape(hint)}</div></div>',
        unsafe_allow_html=True)


def note(text: str, kind: str = "info") -> None:
    css = {"info": "", "warn": " warn", "error": " error", "ok": " ok"}[kind]
    st.markdown(f'<div class="str-note{css}">{html.escape(text)}</div>', unsafe_allow_html=True)


def empty_state(title: str, text: str) -> None:
    st.markdown(f'<div class="str-empty"><div class="title">{html.escape(title)}</div>'
                f'<div class="text">{html.escape(text)}</div></div>', unsafe_allow_html=True)


def feature(title: str, text: str) -> None:
    st.markdown(f'<div class="str-card str-feature"><div class="title">{html.escape(title)}</div>'
                f'<div class="text">{html.escape(text)}</div></div>', unsafe_allow_html=True)


def page_link(key: str, label: str, icon: str | None = None) -> None:
    page = PAGES.get(key)
    if page is not None:
        st.page_link(page, label=label, icon=icon)


def status(text: str, online: bool = True) -> str:
    return f'<span class="str-status"><span class="dot{"" if online else " off"}"></span>{html.escape(text)}</span>'


def fmt_seconds(seconds: float) -> str:
    """Süreyi uygun birimle Türkçe biçimlendirir (ms / sn)."""
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.1f}".replace(".", ",") + " sn"


def section(title: str) -> None:
    st.markdown(f'<div class="str-section">{html.escape(title)}</div>', unsafe_allow_html=True)


def sentiment_badge(label: str) -> str:
    color = SENTIMENT_COLORS.get(label, BRAND["ink_secondary"])
    return f'<span class="str-badge" style="background:{color}">{html.escape(label)}</span>'


def chip(text: str) -> str:
    return f'<span class="str-chip">{html.escape(text)}</span>'


def word_highlights(words: list[dict], target: str, key: str = "importance") -> str:
    """Kelime etkilerini arka plan yoğunluğuyla gösterir (pozitif: tahmini destekler)."""
    if not words:
        return ""
    vmax = max(0.02, max(abs(w[key]) for w in words))
    color = SENTIMENT_COLORS.get(target, BRAND["accent"])
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    spans = []
    for w in words:
        strength = min(1.0, abs(w[key]) / vmax)
        if w[key] >= 0:
            bg = f"rgba({r},{g},{b},{0.08 + 0.55 * strength:.2f})"
        else:
            bg = f"rgba(140,145,154,{0.08 + 0.35 * strength:.2f})"
        spans.append(f'<span style="background:{bg}" title="etki {w[key]:+.3f}">{html.escape(w["word"])}</span>')
    return '<div class="str-words">' + "".join(spans) + "</div>"


def fmt_int(n: int | float) -> str:
    return f"{int(n):,}".replace(",", ".")


def fmt_num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def fmt_pct(x: float, digits: int = 1) -> str:
    return "%" + f"{x * 100:.{digits}f}".replace(".", ",")


def metric_table(frame, digits: int = 3, signed: tuple[str, ...] = ()) -> None:
    """Metrik tablosunu Türkçe ondalık virgülüyle, eksik değerleri "—" ile ve tüm satırları görünür biçimde gösterir."""
    import pandas as pd

    view = pd.DataFrame(frame).copy()
    for col in view.columns:
        values = pd.to_numeric(view[col], errors="coerce")
        is_float_col = view[col].map(lambda v: v is None or isinstance(v, float)).all() and values.notna().any()
        if not is_float_col:
            continue
        view[col] = [("—" if pd.isna(v) else (f"{v:+.{digits}f}" if col in signed else f"{v:.{digits}f}")
                      .replace(".", ",").replace("-", "−")) for v in values]
    st.dataframe(view, hide_index=True, width="stretch", height=min(38 + 35 * len(view), 640))
