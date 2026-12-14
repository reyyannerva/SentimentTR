"""SentimentTR İnsan İnceleme Aracı (K1) — müşteri analitiği uygulamasından ayrı, yerel Streamlit uygulaması.

Çalıştırma: ``start_insan_inceleme.bat`` veya
``python -m streamlit run src/sentimenttr/app/review_main.py --server.address localhost --server.port 8502``
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from sentimenttr import human_review as hr

st.set_page_config(page_title="SentimentTR — İnsan İncelemesi", layout="centered", initial_sidebar_state="auto")

st.title("İnsan incelemesi: yıldız–metin uyumu")
st.caption("Yerel araç · etiketler yalnızca bu bilgisayarda, `artifacts/evaluation/g19/` altında saklanır · "
           "etiketler modele otomatik eklenmez")

try:
    queue = hr.load_queue()
except FileNotFoundError:
    queue = hr.build_queue()

with st.sidebar:
    annotator = st.text_input("İnceleyen kısa adı", value=st.session_state.get("annotator", "inceleyen1"),
                              help="Harf, rakam, _ veya -. İkinci bir inceleyen kendi adıyla ayrı dosyaya kaydeder.")
    st.session_state["annotator"] = annotator
    with st.expander("Yönerge", expanded=False):
        st.markdown(
            "- Yalnızca **metne** bakarak yorumun genel duygusunu seçin.\n"
            "- **Olumsuz**: memnuniyetsizlik baskın · **Olumlu**: memnuniyet baskın · **Nötr**: ne olumlu ne olumsuz, "
            "çekinceli ya da dengeli · **Belirsiz**: metinden karar verilemiyor.\n"
            "- Hem olumlu hem olumsuz görüş varsa ayrıca **karışık duygu** kutusunu işaretleyin.\n"
            "- Yıldız ve model tahmini bu aşamada bilerek gizlidir.")

try:
    path = hr.annotation_path(annotator)
    labels = hr.load_annotations(path)
except hr.ReviewError as error:
    st.error(str(error))
    st.stop()

done_ids = set(labels["kayit_no"].astype(int))
total = len(queue)
st.progress(len(done_ids) / total, text=f"{len(done_ids)} / {total} kayıt etiketlendi")

stage = st.radio("Aşama", ["1. Kör etiketleme", "2. Karşılaştırma"], horizontal=True,
                 help="Karşılaştırma aşaması tüm kayıtlar etiketlendikten sonra açılır.")

if stage.startswith("1"):
    blind = hr.blind_view(queue)
    pending = [int(n) for n in blind["sira"] if int(blind.loc[blind["sira"] == n, "kayit_no"].iloc[0]) not in done_ids]
    default_pos = (pending[0] if pending else 1)
    if "pos" not in st.session_state:
        st.session_state["pos"] = default_pos
    pos = int(st.session_state["pos"])
    row = blind.loc[blind["sira"] == pos].iloc[0]
    no = int(row["kayit_no"])
    existing = labels.loc[labels["kayit_no"].astype(int) == no]

    st.subheader(f"Kayıt {pos} / {total}" + ("  ·  etiketlendi" if no in done_ids else ""))
    st.markdown(f"> {row['metin']}")
    if int(row["eslesen_ozdes_kayit"]) > 1:
        st.caption(f"Bu metin test bölümünde {int(row['eslesen_ozdes_kayit'])} özdeş kayıtla temsil ediliyor.")
    current = existing["insan_etiketi"].iloc[0] if not existing.empty else None
    with st.form(f"form_{no}", clear_on_submit=False):
        label = st.radio("Metnin genel duygusu", hr.HUMAN_LABELS, horizontal=True,
                         index=hr.HUMAN_LABELS.index(current) if current in hr.HUMAN_LABELS else None)
        mixed = st.checkbox("Karışık duygu (hem olumlu hem olumsuz görüş var)",
                            value=bool(int(existing["karisik_duygu"].iloc[0])) if not existing.empty else False)
        note = st.text_input("Not (isteğe bağlı)", value=existing["not"].iloc[0] if not existing.empty else "")
        saved = st.form_submit_button("Kaydet ve sonrakine geç", type="primary")
    if saved:
        if label is None:
            st.warning("Kaydetmeden önce bir etiket seçin.")
        else:
            hr.save_annotation(path, queue, no, label, mixed, note, annotator)
            remaining = [p for p in range(pos + 1, total + 1)] + list(range(1, pos))
            labels_now = hr.load_annotations(path)
            done_now = set(labels_now["kayit_no"].astype(int))
            nxt = next((p for p in remaining if int(blind.loc[blind["sira"] == p, "kayit_no"].iloc[0]) not in done_now), pos)
            st.session_state["pos"] = nxt
            st.rerun()
    left, mid, right = st.columns([1, 2, 1])
    if left.button("← Önceki", disabled=pos <= 1):
        st.session_state["pos"] = pos - 1
        st.rerun()
    if right.button("Sonraki →", disabled=pos >= total):
        st.session_state["pos"] = pos + 1
        st.rerun()
    jump = mid.number_input("Kayda git (düzeltme için)", min_value=1, max_value=total, value=pos, step=1)
    if int(jump) != pos:
        st.session_state["pos"] = int(jump)
        st.rerun()
else:
    if len(done_ids) < total:
        st.info(f"Karşılaştırma, tüm {total} kayıt etiketlendikten sonra açılır (kalan: {total - len(done_ids)}). "
                "Böylece yıldız ve model tahmini etiketlemeyi etkilemez.")
        st.stop()
    report = hr.write_summary()
    st.success(f"Analiz `{hr.SUMMARY_JSON.relative_to(hr.config.PROJECT_ROOT)}` dosyasına yazıldı (metin içermez).")
    hs, hm = report["human_vs_star_label"], report["human_vs_model"]
    c1, c2 = st.columns(2)
    c1.metric("İnsan ↔ yıldız etiketi uyumu", f"{hs['agreement_excluding_ambiguous']:.1%}".replace(".", ","),
              help="Belirsiz etiketler hariç.")
    c2.metric("İnsan ↔ model uyumu", f"{hm['agreement_excluding_ambiguous']:.1%}".replace(".", ","), help="Belirsiz hariç.")
    st.markdown("**Satır: insan etiketi · Sütun: yıldızdan türetilen etiket**")
    st.dataframe(pd.DataFrame(hs["crosstab_rows_human_cols_star"]).T, width="stretch")
    st.markdown("**Satır: insan etiketi · Sütun: model tahmini**")
    st.dataframe(pd.DataFrame(hm["crosstab_rows_human_cols_model"]).T, width="stretch")
    st.markdown("**Otomatik kategoriye göre sonuç**")
    st.dataframe(pd.DataFrame(report["outcome_by_automatic_category"]).fillna(0).astype(int), width="stretch")
    st.warning(" ".join(report["limitations"]))
