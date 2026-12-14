"""Sayfa 4 — Ürün ve Müşteri Memnuniyeti Analitiği."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from sentimenttr.app import charts, services, state, ui
from sentimenttr.evaluation import CLASS_ORDER

SMALL_SAMPLE = 50


def render() -> None:
    ui.page_header(
        "Ürün analitiği", "Ürün ve müşteri memnuniyeti",
        "Ürün bazında yorum sayısı, puan dağılımı ve yıldızdan türetilmiş duygu payları (yorum düzeyinde). Bu sayfadaki dağılımlar geçmiş "
        "müşteri puanlarından gelir; model tahmini değildir. Veri setinde tarih, satış veya müşteri kimliği bulunmaz.")
    try:
        state.database()
    except FileNotFoundError as error:
        ui.note(str(error), "error")
        return

    f1, f2 = st.columns([1, 2])
    min_reviews = f1.slider("En az yorum sayısı", 10, 500, 50, step=10,
                            help="Az yorumlu ürünlerde oranlar birkaç yorumla büyük ölçüde değişir; varsayılan eşik 50'dir.")
    query = f2.text_input("Ürün ara", placeholder="Örneğin: elbise, tayt, deodorant")
    table = state.product_table(min_reviews).copy()
    if query.strip():
        table = table[table["urun"].str.contains(query.strip(), case=False, regex=False)]
    if table.empty:
        ui.empty_state("Filtreye uyan ürün yok", "Arama terimini değiştirin ya da en az yorum sayısı eşiğini düşürün.")
        return
    table["olumsuz_pay"] = table["olumsuz"] / table["yorum"]
    table["notr_pay"] = table["notr"] / table["yorum"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("Ürün", ui.fmt_int(len(table)), "Filtreye uyan")
    with c2:
        ui.kpi("Yorum", ui.fmt_int(table["yorum"].sum()), "Filtreye uyan ürünlerde")
    with c3:
        avg = (table["ort_yildiz"] * table["yorum"]).sum() / table["yorum"].sum()
        ui.kpi("Ağırlıklı ortalama puan", ui.fmt_num(avg, 2) + " ★", "Yorum sayısıyla ağırlıklı")
    with c4:
        ui.kpi("Olumsuz pay (medyan ürün)", ui.fmt_pct(table["olumsuz_pay"].median()), "Yıldızdan türetilmiş")

    ui.section("Ürün tablosu")
    view = table.assign(ort_yildiz=table["ort_yildiz"].map(lambda v: f"{v:.2f}".replace(".", ",") + " ★")).rename(columns={"urun": "Ürün", "yorum": "Yorum", "ort_yildiz": "Ort. puan", "olumlu": "Olumlu",
                                 "notr": "Nötr", "olumsuz": "Olumsuz", "olumsuz_pay": "Olumsuz payı", "notr_pay": "Nötr payı"})
    st.dataframe(view, hide_index=True, width="stretch", height=300,
                 column_config={"Olumsuz payı": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                "Nötr payı": st.column_config.NumberColumn(format="percent")})

    ui.section("Ürün karşılaştırması")
    default = table["urun"].head(2).tolist()
    selected = st.multiselect(f"Karşılaştırılacak ürünler (en fazla {services.MAX_COMPARE_PRODUCTS})", table["urun"].tolist(),
                              default=default, max_selections=services.MAX_COMPARE_PRODUCTS)
    if not selected:
        return
    chosen = table[table["urun"].isin(selected)].copy()
    small = chosen[chosen["yorum"] < SMALL_SAMPLE]
    if not small.empty:
        ui.note(f"{len(small)} ürünün {SMALL_SAMPLE}'den az yorumu var; bu ürünlerin oranları istatistiksel olarak kararsızdır ve "
                "kesin bir iş sonucu olarak yorumlanmamalıdır.", "warn")
    chosen["kisa"] = chosen["urun"].str.slice(0, 48) + chosen["urun"].str.len().gt(48).map({True: "…", False: ""})
    shares = chosen.rename(columns={"olumsuz": "Olumsuz", "notr": "Nötr", "olumlu": "Olumlu"})[["kisa", *CLASS_ORDER]]
    st.altair_chart(charts.stacked_share(shares, "kisa"), width="stretch")
    rows = []
    for _, row in chosen.iterrows():
        lo, hi = services.wilson_interval(int(row["olumsuz"]), int(row["yorum"]))
        rows.append({"Ürün": row["kisa"], "Yorum": int(row["yorum"]), "Ort. puan": round(float(row["ort_yildiz"]), 2),
                     "1–2★ oranı": row["olumsuz"] / row["yorum"], "%95 GA alt": lo, "%95 GA üst": hi})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="percent") for c in ("1–2★ oranı", "%95 GA alt", "%95 GA üst")})
    st.caption("1–2★ oranları yorum düzeyindedir (müşteri düzeyinde değildir). Wilson %95 güven aralıkları örtüşen ürünler "
               "arasındaki farklar bu veriyle kesin olarak ayırt edilemez.")
    ratings = state.product_ratings(tuple(selected))
    cols = st.columns(min(len(selected), 2))
    for i, product in enumerate(selected):
        part = ratings[ratings["urun"].eq(product)][["yildiz", "yorum"]]
        part = part.set_index("yildiz").reindex(range(1, 6), fill_value=0).reset_index()
        with cols[i % len(cols)]:
            row = chosen[chosen["urun"].eq(product)].iloc[0]
            st.markdown(f"**{row['kisa']}**  \n{ui.fmt_int(row['yorum'])} yorum · ortalama {ui.fmt_num(row['ort_yildiz'], 2)} ★")
            st.altair_chart(charts.star_bars(part, height=190), width="stretch")

    ui.section("Konu keşfi (doğrulanmamış anahtar kelime sezgisi)")
    ui.note("Bu bölüm sabit bir anahtar kelime listesine dayanır; denetimli ve doğrulanmış bir yön tabanlı duygu (ABSA) modeli "
            "değildir. Olumsuzluk ve bağlam dikkate alınmaz (ör. 'kargo hızlıydı' da 'Kargo' konusuna sayılır). Sonuçlar keşif "
            "amaçlıdır.", "info")
    topic_product = st.selectbox("Konu keşfi için ürün", selected, key="topic_product")
    texts = services.product_texts_by_group(state.database(), topic_product)
    low = texts[texts["review_rating"] <= 2]["clean_text"].tolist()
    high = texts[texts["review_rating"] >= 4]["clean_text"].tolist()
    low_counts, high_counts = services.topic_mentions(low), services.topic_mentions(high)
    topic_rows = [{"Konu": t, "1–2★ yorumlarda": low_counts[t] / len(low) if low else None,
                   "4–5★ yorumlarda": high_counts[t] / len(high) if high else None,
                   "1–2★ yorum sayısı": low_counts[t]} for t in services.TOPIC_KEYWORDS]
    st.dataframe(pd.DataFrame(topic_rows).sort_values("1–2★ yorum sayısı", ascending=False), hide_index=True,
                 width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="percent") for c in ("1–2★ yorumlarda", "4–5★ yorumlarda")})
    st.caption(f"{ui.fmt_int(len(low))} adet 1–2★ ve {ui.fmt_int(len(high))} adet 4–5★ yorum. Bir konunun 1–2★ yorumlarda "
               "4–5★ yorumlara göre belirgin biçimde sık geçmesi, inceleme için bir ipucudur; neden–sonuç kanıtı değildir.")
    if len(low) < SMALL_SAMPLE:
        ui.note("Bu ürünün 1–2★ yorum sayısı az; konu oranları kararsızdır.", "warn")

    ui.section("Puan–metin uyumu (model ile)")
    st.markdown('<p class="str-muted">Seçilen bir ürünün, modelin eğitimde görmediği (validation ve test) yorumlarından en fazla '
                f'{services.AGREEMENT_SAMPLE} tanesi modelle sınıflandırılır ve yıldızdan türetilmiş etiketle karşılaştırılır. '
                'Uyuşmazlıklar, puanı ile metni çelişen yorumları gösterebilir.</p>', unsafe_allow_html=True)
    target = st.selectbox("Ürün", selected)
    active = state.active_model()
    if active is None or not st.button("Uyumu hesapla"):
        return
    sample = services.product_unseen_texts(state.database(), target)
    if sample.empty:
        ui.note("Bu ürün için eğitimde görülmemiş yorum yok.", "warn")
        return
    with st.spinner(f"{len(sample)} yorum analiz ediliyor…"):
        results, seconds = services.predict(active, sample["clean_text"].tolist())
    pred = [r["label"] if r["valid"] else "Geçersiz" for r in results]
    cross = pd.crosstab(pd.Series(sample["sentiment_label"].to_numpy(), name="Yıldızdan türetilmiş"),
                        pd.Series(pred, name="Model tahmini")).reindex(index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0)
    agreement = (sample["sentiment_label"].to_numpy() == pd.Series(pred).to_numpy()).mean()
    a, b = st.columns([1, 2])
    with a:
        ui.kpi("Puan–metin uyumu", ui.fmt_pct(agreement), f"{ui.fmt_int(len(sample))} yorum · {ui.fmt_seconds(seconds)}",
               tone="accent")
    with b:
        st.markdown("**Satır: yıldızdan türetilmiş etiket · Sütun: model tahmini**")
        st.dataframe(cross, width="stretch")
    if len(sample) < SMALL_SAMPLE:
        ui.note("Örneklem küçük; uyum oranı yalnızca gösterge niteliğindedir.", "warn")
