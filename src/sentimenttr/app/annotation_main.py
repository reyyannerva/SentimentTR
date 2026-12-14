"""SentimentTR G64 veri odaklı etiketleme aracı — ana uygulamadan ve G11/K1 inceleme aracından AYRI.

Çalıştırma: ``start_veri_odakli_etiketleme.bat`` veya
``python -m streamlit run src/sentimenttr/app/annotation_main.py --server.address localhost --server.port 8503``
"""

from __future__ import annotations

import streamlit as st

from sentimenttr.datacentric import insan as H

st.set_page_config(page_title="SentimentTR — Veri Odaklı Etiketleme", layout="centered")
st.title("Veri odaklı insan doğrulaması (G64)")
st.caption("Yerel araç · etiketler `reports/manual_review/` altında kalır · modele veya özgün veriye otomatik eklenmez")

with st.sidebar:
    queue_name = st.radio("Kuyruk", ["A60_oncelikli", "A_temsili", "B_hedefli"],
                          help="A60: önce bunu bitirin — A'nın yıldız başına 12 kayıtlık öncelikli alt kümesi (≈35 dk). A: uyum ve genel oran tahmini için temsilî örnek. B: yalnız iyileştirme fırsatı arama "
                               "(genel hata oranı tahmininde kullanılmaz).")
    annotator = st.text_input("Etiketleyen kısa adı", value=st.session_state.get("annotator", "inceleyen1"))
    st.session_state["annotator"] = annotator
    with st.expander("Yönerge", expanded=False):
        st.markdown(
            "- **Dilsel duygu**: yalnız metnin dili ne söylüyor? (Olumsuz / Nötr / Olumlu)\n"
            "- **Algılanan memnuniyet**: yazar üründen ne kadar memnun görünüyor (1–5)? Dilsel duygudan farklı olabilir.\n"
            "- **Karışık duygu**: hem olumlu hem olumsuz görüş var.\n"
            "- **Belirsiz**: birden çok makul yorum mümkün.\n"
            "- **Yetersiz bilgi**: metin karar vermeye yetmiyor (ör. tek sözcük).\n"
            "- **İroni**: söylenen ile kastedilen zıt.\n"
            "- **Güven**: 1 (tahmin) – 5 (kesin). **Gerekçe**: kısa, bir cümle.\n"
            "- Yıldız, özgün etiket ve model tahmini kuyruk bitene kadar **gizlidir**.")

try:
    queue = H.load_queue(queue_name)
    path = H.annotation_path(annotator, queue_name)
except FileNotFoundError:
    st.error("Kuyruk bulunamadı. Önce: `python scripts/g63_etiket_kalitesi.py`")
    st.stop()
except H.AnnotationError as err:
    st.error(str(err))
    st.stop()

ann = H.load_annotations(path)
done = set(ann["review_id"].astype(str))
st.progress(len(done) / len(queue), text=f"{len(done)} / {len(queue)} kayıt etiketlendi")
view = H.blind(queue)
ids = view["review_id"].astype(str).tolist()
key = f"pos_{queue_name}"
if key not in st.session_state:
    pending = [i for i, r in enumerate(ids) if r not in done]
    st.session_state[key] = pending[0] if pending else 0
pos = st.session_state[key]
row = view.iloc[pos]
rid = str(row["review_id"])
prev = ann[ann["review_id"].astype(str) == rid]
pv = prev.iloc[0] if len(prev) else None

st.subheader(f"Kayıt {pos + 1} / {len(view)}" + ("  ·  etiketlendi" if rid in done else ""))
st.caption(f"Ürün: {row['urun_adi']}")
st.markdown(f"> {row['yorum_metni']}")
with st.form(f"f_{queue_name}_{rid}"):
    s = st.radio("Dilsel duygu", H.SENTIMENT, horizontal=True,
                 index=H.SENTIMENT.index(pv["dilsel_duygu"]) if pv is not None else None)
    m = st.radio("Algılanan memnuniyet", H.SATISFACTION, horizontal=True,
                 index=H.SATISFACTION.index(pv["algilanan_memnuniyet"]) if pv is not None else None)
    c1, c2, c3, c4 = st.columns(4)
    mixed = c1.checkbox("Karışık duygu", value=bool(int(pv["karisik_duygu"])) if pv is not None else False)
    amb = c2.checkbox("Belirsiz", value=bool(int(pv["belirsiz"])) if pv is not None else False)
    insuff = c3.checkbox("Yetersiz bilgi", value=bool(int(pv["yetersiz_bilgi"])) if pv is not None else False)
    irony = c4.checkbox("İroni", value=bool(int(pv["ironi"])) if pv is not None else False)
    conf = st.slider("Güven", 1, 5, int(pv["guven"]) if pv is not None else 3)
    why = st.text_input("Kısa gerekçe", value=pv["gerekce"] if pv is not None else "")
    ok = st.form_submit_button("Kaydet ve sonrakine geç", type="primary")
if ok:
    if s is None or m is None:
        st.warning("Dilsel duygu ve memnuniyet seçilmelidir.")
    else:
        H.save_annotation(path, queue, {"kuyruk": queue_name, "review_id": rid, "etiketleyen": annotator,
                                        "dilsel_duygu": s, "algilanan_memnuniyet": m, "karisik_duygu": mixed,
                                        "belirsiz": amb, "yetersiz_bilgi": insuff, "ironi": irony, "guven": conf,
                                        "gerekce": why})
        st.session_state[key] = (pos + 1) % len(view)
        st.rerun()
b1, b2 = st.columns(2)
if b1.button("← Önceki"):
    st.session_state[key] = (pos - 1) % len(view)
    st.rerun()
if b2.button("Sonraki →"):
    st.session_state[key] = (pos + 1) % len(view)
    st.rerun()

st.divider()
if H.reveal_allowed(queue, ann):
    st.subheader("Karşılaştırma (kuyruk tamamlandı)")
    st.json(H.star_vs_human(queue, ann))
else:
    st.info("Yıldız, özgün etiket ve model tahmini kuyruk tamamlanınca burada açılır.")
st.caption("Çaba tahmini")
st.dataframe(H.effort_table(), hide_index=True)
