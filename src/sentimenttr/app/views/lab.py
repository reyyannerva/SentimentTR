"""Sayfa 5 — Model Laboratuvarı (yalnızca kayıtlı deney sonuçları; test üzerinde etkileşimli ayar yoktur)."""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from sentimenttr.app import charts, services, state, ui
from sentimenttr.evaluation import CLASS_ORDER

FAMILY = {
    "E00": "Taban", "E02": "Klasik", "G09-049": "Klasik", "G09-050": "Klasik", "G091-002": "Hiyerarşik",
    "G091-003": "Beş yıldız", "G091-010": "Klasik", "G091-012": "Anlamsal (e5)", "G091-019": "Füzyon (TF-IDF+e5)",
    "T01": "BERTurk", "T02": "BERTurk", "T04(T02+G091-010)": "Füzyon (BERTurk+TF-IDF)",
}


def _label(row) -> str:
    return "T04" if str(row["aday"]).startswith("T04") else str(row["aday"])


def render() -> None:
    ui.page_header(
        "Model laboratuvarı", "Deneyler, karşılaştırmalar ve nihai seçim",
        "Tüm değerler kayıtlı deney çıktılarından okunur. Validation sonuçları model seçimi için, bağımsız test sonuçları "
        "yalnızca nihai ölçüm için kullanıldı; bu sayfada test üzerinde hiçbir ayar yapılamaz.")
    comparison = state.report_csv("transformer_comparison.csv")
    selection = state.report_json("final_model_selection.json")
    test = state.report_json("final_test_evaluation.json")
    if comparison is None or selection is None:
        ui.note("Deney raporları bulunamadı (reports/metrics).", "error")
        return
    with st.expander("Değerlendirme protokolleri — hangi sayı neyi ölçer?"):
        st.markdown(
            "- **Eğitim örneklemi:** Modelin eğitildiği verinin bir örneklemi; yalnızca genelleme açığını hesaplamak için.\n"
            "- **Çapraz doğrulama (OOF):** Klasik deneylerde eğitim bölümü içinde grup-ayrık katlar; ofset ve eşik gibi "
            "yardımcı parametreler yalnızca bu tahminlerle öğrenildi.\n"
            "- **Dev ayrımı (7.441 yorum):** BERTurk için eğitim bölümünden grup-ayrık ayrıldı; erken durdurma, kontrol noktası "
            "seçimi ve güvenilirlik kalibrasyonu burada yapıldı.\n"
            "- **Validation (15.949 yorum):** Tüm model aileleri bu bölümde karşılaştırıldı ve nihai model burada seçildi.\n"
            "- **Bağımsız test (15.946 yorum):** Seçim dondurulduktan sonra yalnızca bir kez kullanıldı; hiçbir karar test "
            "sonucuna göre değiştirilmedi.\n\n"
            "Farklı protokollerdeki sayılar birbirinin yerine kullanılmamalıdır; karşılaştırma tablosundaki tüm değerler validation "
            "bölümündendir.\n\n"
            "**Karar kuralı türleri (aynı model, farklı sayı):**\n"
            "- **Ham (argmax):** En olası sınıf doğrudan seçilir. G10 seçimi ve 'Karşılaştırma' sekmesi bu kuralı kullanır "
            "(T02 validation Macro-F1 0,692).\n"
            "- **Dev ofsetli:** Sınıf olasılıklarına dev ayrımında uydurulan sabit ofsetler eklenir; validation'da hiçbir şey "
            "uydurulmaz. G37–G82 araştırması bu kuralı kullanır (T02 validation Macro-F1 0,694).\n"
            "- **Kalibre edilmiş:** Sıcaklık ölçekleme yalnız güven değerini düzeltir; sınıf kararını değiştirmez.\n\n"
            "Validation ile test değerleri hiçbir tabloda aynı sütunda karşılaştırılmaz.")
    comparison = comparison.copy()
    comparison["Model"] = comparison.apply(_label, axis=1)
    comparison["Aile"] = comparison["aday"].map(FAMILY).fillna("Diğer")

    tabs = st.tabs(["Karşılaştırma", "Sınıf bazında F1", "Karışıklık matrisleri", "Eğitim eğrileri", "Genelleme",
                    "Nihai seçim", "Bağımsız test", "Araştırma haritası ve envanter", "İnsan doğrulaması (G81)",
                    "Geliştirme bulguları (G17–G23)", "Araştırma (G37–G82)"])
    with tabs[7]:
        _render_research_map()
    with tabs[8]:
        _render_human_validation()
    with tabs[9]:
        _render_improvement_findings()
    with tabs[10]:
        _render_research_g82()
        st.divider()
        _render_research_g80()
        st.divider()
        _render_research_g70()
    with tabs[0]:
        st.markdown("**Validation Macro-F1 (15.949 yorum)** — vurgulu çubuk nihai modeldir.")
        st.altair_chart(charts.ranked_bars(comparison, "Model", "macro_f1", "T02", "Validation Macro-F1",
                                           height=34 * len(comparison)), width="stretch")
        table = comparison[["grup", "Model", "Aile", "açıklama", "accuracy", "macro_f1", "weighted_f1", "genelleme_açığı"]]
        ui.metric_table(table.rename(columns={"grup": "Aşama", "açıklama": "Açıklama", "accuracy": "Accuracy",
                                              "macro_f1": "Macro-F1", "weighted_f1": "Weighted-F1",
                                              "genelleme_açığı": "Genelleme açığı"}))
        ui.note("Sıralı (ordinal), hiyerarşik ve beş yıldız modelleri ile dondurulmuş e5 gömmeleri klasik en iyi modeli "
                "geçemedi. Sınıf ağırlıklı BERTurk ince ayarı (T02) validation'da en yüksek tek model oldu (+0,035 Macro-F1, "
                "%95 GA 0,023–0,049).")
    with tabs[1]:
        keep = comparison[comparison["Model"].isin(["E02", "G091-010", "G091-019", "T01", "T02", "T04"])]
        long = keep.melt(id_vars=["Model"], value_vars=[f"f1_{c}" for c in CLASS_ORDER], var_name="Sınıf", value_name="F1")
        long["Sınıf"] = long["Sınıf"].str.replace("f1_", "", regex=False)
        st.altair_chart(charts.grouped_metric_bars(long, "Sınıf", "F1", "Model", y_title="Validation F1"),
                        width="stretch")
        st.caption("Nötr sınıfı tüm modeller için en zor sınıftır; BERTurk T02 bu sınıfta en büyük iyileşmeyi sağladı.")
    with tabs[2]:
        vm = selection["validation_metrics"]
        cols = st.columns(2)
        for col, key, title in ((cols[0], "G091-010", "G091-010 (klasik) — validation"), (cols[1], "T02", "T02 (nihai) — validation")):
            cm = vm[key]["confusion_matrix"]["values"]
            norm = [[v / sum(row) for v in row] for row in cm]
            with col:
                st.markdown(f"**{title}**")
                st.altair_chart(charts.confusion_heatmap(cm, norm), width="stretch")
        st.caption("Hücre değerleri satıra göre oranlardır (recall); üzerine gelindiğinde sayılar görünür.")
    with tabs[3]:
        curves = state.report_csv("berturk_learning_curves.csv")
        if curves is not None:
            exp = st.radio("Deney", ["T02", "T01"], horizontal=True)
            h = curves[curves["experiment"].eq(exp)].drop_duplicates("epoch")
            a, b = st.columns(2)
            with a:
                st.markdown("**Kayıp**")
                st.altair_chart(charts.learning_curves(h, {"train_monitor_loss": "Eğitim örneklemi", "dev_loss": "Dev ayrımı"},
                                                       "Çapraz entropi kaybı"), width="stretch")
            with b:
                st.markdown("**Macro-F1**")
                st.altair_chart(charts.learning_curves(h, {"train_monitor_macro_f1": "Eğitim örneklemi",
                                                           "dev_macro_f1": "Dev ayrımı"}, "Macro-F1", domain=(0.5, 0.9)),
                                width="stretch")
            if exp == "T02":
                ui.note("T02'de dev kaybı 2. epokta en düşük değerine ulaşıp sonra yükseldi, eğitim kaybı ise düşmeye devam etti: "
                        "aşırı öğrenmenin başlangıcı. Dev Macro-F1 2.–3. epok arasında düzleşti (0,691 → 0,694).")
            else:
                ui.note("T01 1,5 epokta erken durdu; ağırlıksız kayıp Nötr sınıfını yeterince öğrenmedi (eğitim örnekleminde "
                        "bile Nötr F1 ≈ 0,36). Küçük genelleme açığı bu durumda eksik öğrenmeyi yansıtır.")
        adv = state.report_json("advanced_experiments.json")
        if adv:
            lex = next((c for c in adv["learning_curves"] if c["candidate"] == "LEX"), None)
            if lex:
                st.markdown("**Klasik model veri miktarı öğrenme eğrisi (grup-ayrık)**")
                points = pd.DataFrame(lex["points"]).rename(columns={"fraction": "epoch"})
                st.altair_chart(charts.learning_curves(points, {"train_macro_f1": "Eğitim", "held_out_macro_f1": "Ayrılmış"},
                                                       "Macro-F1", domain=(0.5, 1.0), x_title="Kullanılan eğitim verisi oranı",
                                                       x_format=".0%").properties(height=240),
                                width="stretch")
                st.caption("Yatay eksen: kullanılan eğitim verisi oranı. Daha fazla veriyle ayrılmış performans artıyor ve açık daralıyor.")
    with tabs[4]:
        gap = comparison.dropna(subset=["genelleme_açığı"])
        st.altair_chart(charts.ranked_bars(gap, "Model", "genelleme_açığı", "T02", "Eğitim − değerlendirme Macro-F1 açığı",
                                           height=34 * len(gap), domain=(0, 0.25)), width="stretch")
        ui.note("Küçük açık tek başına iyi model anlamına gelmez: e5+LR (0,023) ve T01 (0,043) düşük açığa sahip ama azınlık "
                "sınıflarında eksik öğreniyor. T02'nin açığı (0,149) klasik en iyi modelden (0,165) biraz küçük, validation "
                "performansı belirgin biçimde yüksek. 0,05 hedefine ulaşılamadı.")
    with tabs[5]:
        d = selection["decision"]
        boot = selection["bootstrap"]["differences"]
        st.markdown(f"**Seçilen model:** G092-{d['selected']} — sınıf ağırlıklı BERTurk ince ayarı")
        st.markdown(re.sub(r"(?<=\d)\.(?=\d)", ",", d["rationale"]))  # kayıtlı metindeki ondalıklar Türkçe gösterilir
        rows = [{"Karşılaştırma": k.replace("-", " − ", 1), "Macro-F1 farkı": v["macro_f1_mean"],
                 "%95 GA": f"{v['macro_f1_ci95'][0]:+.4f} … {v['macro_f1_ci95'][1]:+.4f}".replace(".", ",").replace("-", "−"),
                 "T02'nin üstün olduğu bootstrap payı": v["share_reference_better"]} for k, v in boot.items()]
        ui.metric_table(pd.DataFrame(rows), digits=4, signed=("Macro-F1 farkı",))
        registry = state.report_json("final_model_registry.json") or {}
        runtime = registry.get("cpu_runtime", {})
        if runtime:
            ui.section("Çıkarım maliyeti (ölçülmüş, yerel CPU)")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                ui.kpi("Model boyutu", f"{ui.fmt_int(registry['artifact_bytes'] / 1e6)} MB", "safetensors ağırlıkları")
            with c2:
                ui.kpi("Tek yorum gecikmesi", f"{ui.fmt_num(runtime['single_prediction_ms_median'], 1)} ms", "ortanca, ısınmış model")
            with c3:
                ui.kpi("Toplu hız", f"{ui.fmt_num(runtime['batch_texts_per_second'], 1)} yorum/sn", "32'lik yığın")
            with c4:
                ui.kpi("Bellek", f"{ui.fmt_int(runtime['model_rss_mb'])} MB", f"model · süreç toplamı {ui.fmt_int(runtime['process_rss_after_inference_mb'])} MB")
            st.caption("Hafif alternatif G091-010 (TF-IDF LR+SVC) çok daha hızlıdır ancak test Macro-F1 değeri daha düşüktür "
                       "(0,652); yalnızca nihai model dosyaları bulunamazsa, özeti doğrulanarak kullanılır.")
        _render_selection_rationale()
        parity = selection["cpu_parity_full_validation"]
        st.caption(f"CPU–GPU tahmin eşitliği: {ui.fmt_int(parity['records'])} validation yorumunda etiket uyumu "
                   f"{ui.fmt_pct(parity['argmax_agreement'], 3)} ({parity['label_disagreements']} farklı tahmin).")
    with tabs[6]:
        if not test:
            ui.note("Bağımsız test sonuçları bulunamadı.", "warn")
            return
        f = test["final_model"]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            ui.kpi("Test Macro-F1", ui.fmt_num(f["macro_f1"]), "%95 GA " + "–".join(ui.fmt_num(v) for v in f["bootstrap_ci95"]["macro_f1"]))
        with c2:
            ui.kpi("Test accuracy", ui.fmt_num(f["accuracy"]), "Balanced: " + ui.fmt_num(f["balanced_accuracy"]))
        with c3:
            ui.kpi("Olumsuz F1", ui.fmt_num(f["per_class"]["Olumsuz"]["f1"]), "Validation: 0,719")
        with c4:
            ui.kpi("Nötr F1", ui.fmt_num(f["per_class"]["Nötr"]["f1"]), "Validation: 0,391")
        a, b = st.columns([1, 1])
        with a:
            st.markdown("**Karışıklık matrisi (test)**")
            st.altair_chart(charts.confusion_heatmap(f["confusion_matrix"]["values"], f["normalized_confusion_matrix"]),
                            width="stretch")
        with b:
            vt = test["validation_vs_test"]
            names = {"accuracy": "Doğruluk", "macro_f1": "Macro-F1", "weighted_f1": "Ağırlıklı F1", "macro_precision": "Macro kesinlik",
                     "macro_recall": "Macro duyarlılık", "balanced_accuracy": "Dengeli doğruluk", "f1_Olumsuz": "F1 Olumsuz",
                     "f1_Nötr": "F1 Nötr", "f1_Olumlu": "F1 Olumlu"}
            rows = [{"Metrik": names.get(k, k), "Validation": v["validation"], "Test": v["test"]} for k, v in vt.items()]
            st.markdown("**Validation ve test**")
            ui.metric_table(pd.DataFrame(rows))
            refs = test["secondary_references"]
            st.caption(f"İkincil referanslar (seçimi etkilemez): G091-010 test Macro-F1 {ui.fmt_num(refs['G091-010']['macro_f1'])}, "
                       f"çoğunluk tabanı {ui.fmt_num(refs['E00']['macro_f1'])}.")
        st.markdown("**Sınıf bazında kesinlik, duyarlılık ve F1 (validation → test)**")
        vpc = selection["validation_metrics"]["T02"]["per_class"]
        tpc = f["per_class"]
        rows = [{"Sınıf": c, "Kesinlik (val)": vpc[c]["precision"], "Kesinlik (test)": tpc[c]["precision"],
                 "Duyarlılık (val)": vpc[c]["recall"], "Duyarlılık (test)": tpc[c]["recall"],
                 "F1 (val)": vpc[c]["f1"], "F1 (test)": tpc[c]["f1"], "Test desteği": f"{tpc[c]['support']:,}".replace(",", ".")}
                for c in CLASS_ORDER]
        ui.metric_table(pd.DataFrame(rows))
        ui.note("Test Macro-F1 validation'dan 0,015 düşüktür; bu, validation'ın çok sayıda yapılandırmada kullanılmasından "
                "beklenen iyimserlikle tutarlıdır. Macro-F1 ≥ 0,70 ve Nötr F1 ≥ 0,40 hedeflerine ulaşılamadı.")


def _render_improvement_findings() -> None:
    """G17–G23 kayıtlı çıktıları. Her bölüm hangi veri bölümünden geldiğini açıkça belirtir."""
    st.markdown("Bu sekmedeki sonuçlar G17 sonrası iyileştirme çalışmasından gelir. **Yeni adaylar yalnızca validation "
                "üzerinde değerlendirildi**; test bölümü yalnızca önceden planlanmış K2 karşılaştırması için, raporlama "
                "amacıyla bir kez daha okundu.")
    k2 = state.report_json("k2_word_char_test.json")
    if k2:
        ui.section("K2 — kelime ve karakter TF-IDF (test, bir kez, yalnızca raporlama)")
        rows = [{"Model": f"{key} · {m['description']}", "Accuracy": m["accuracy"], "Macro-F1": m["macro_f1"],
                 "Dengeli doğruluk": m.get("balanced_accuracy"), "F1 Nötr": m["per_class"]["Nötr"]["f1"]}
                for key, m in k2["models"].items()]
        ui.metric_table(pd.DataFrame(rows))
        comp_rows = []
        for c in k2["comparisons"]:
            boot = c["bootstrap_word_minus_char"]["macro_f1"]
            comp_rows.append({"Karşılaştırma": f"{c['word']} − {c['char']}", "ΔMacro-F1": boot["mean"],
                              "%95 GA": f"{ui.fmt_num(boot['ci95'][0], 4)} – {ui.fmt_num(boot['ci95'][1], 4)}",
                              "McNemar p (Holm)": f"{c['mcnemar']['p_holm']:.2g}".replace(".", ",")})
        st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")
        st.caption("Test bölümü G10'da açıldıktan sonra kullanıldığı için bu karşılaştırma ‘dokunulmamış test’ değildir; hiçbir "
                   "model kararı bu sonuca dayanmaz. Karakter n-gram'ın kelime TF-IDF'den üstün olduğuna dair kanıt yoktur.")
    cal = state.report_json("g23_kalibrasyon.json")
    if cal:
        ui.section("Kalibrasyon (fit: dev ayrımı · seçim: validation)")
        names = {"none": "Kalibrasyonsuz", "temperature": "Sıcaklık ölçekleme", "vector": "Vektör ölçekleme"}
        rows = [{"Yöntem": names[k], "ECE": v["validation"]["ece_top_label"], "Brier": v["validation"]["brier"],
                 "NLL": v["validation"]["nll"], "AURC": v["validation"]["aurc"]}
                for k, v in cal["methods"].items() if k in names]
        ui.metric_table(pd.DataFrame(rows))
        levels = cal["validation_levels"]
        st.caption("Seçilen: sıcaklık ölçekleme (sınıf kararlarını değiştirmez). Vektör ölçekleme daha düşük ECE verdi ancak "
                   "validation kararlarının bir kısmını değiştirdiği için reddedildi. Validation düzey doğrulukları: "
                   + ", ".join(f"{k} {ui.fmt_pct(v['accuracy'], 1)} (pay {ui.fmt_pct(v['share'], 1)})" for k, v in levels.items())
                   + ". 0,6–0,8 güven aralığında model hâlâ aşırı güvenlidir.")
    labels = state.report_json("g19_etiket_kalitesi.json")
    if labels:
        ui.section("Etiket kalitesi (yalnızca train, çapraz doğrulama + Confident Learning)")
        rows = [{"Sınıf": c, "Kayıt": v["records"], "Şüpheli payı": v["flagged_share"],
                 "En sık önerilen sınıf": max(v["flagged_as"], key=v["flagged_as"].get)}
                for c, v in labels["per_class"].items()]
        ui.metric_table(pd.DataFrame(rows))
        st.caption("Şüpheli kayıtlar, sınıflandırıcının etiketle güçlü biçimde çeliştiği yorumlardır; hatalı oldukları "
                   "kanıtlanmamıştır ve etiketler otomatik olarak değiştirilmedi. İnsan incelemesi ayrı araçla yapılır.")
    dev = state.report_json("g21_model_gelistirme.json")
    if dev:
        ui.section("Model geliştirme adayları (validation)")
        rows = []
        for name, cand in dev["candidates"].items():
            boot = cand.get("bootstrap_vs_T02_seed42", {})
            ci = boot.get("macro_f1_diff_ci95")
            rows.append({"Aday": name, "Macro-F1": cand["validation"]["macro_f1"],
                         "F1 Nötr": cand["validation"]["f1_Nötr"],
                         "Δ T02'ye göre (%95 GA)": f"{ui.fmt_num(ci[0], 4)} – {ui.fmt_num(ci[1], 4)}" if ci else "—",
                         "Terfi": "Evet" if cand.get("promotion", {}).get("promote") else "Hayır"})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"Karar: {dev['decision']['action']} (kural: {dev['decision']['rule']}). Tohum sayısı: "
                   f"{dev['recipe_seeds']['n_seeds']}.")
        seeds = dev["recipe_seeds"]
        seed_rows = [{"Koşu": name, "Macro-F1": m["macro_f1"], "F1 Olumsuz": m["f1_Olumsuz"], "F1 Nötr": m["f1_Nötr"],
                      "F1 Olumlu": m["f1_Olumlu"], "Dengeli doğruluk": m["balanced_accuracy"]}
                     for name, m in seeds["runs"].items()]
        if seed_rows:
            ui.section("Tohum kararlılığı (aynı tarif, validation)")
            st.dataframe(pd.DataFrame(seed_rows), hide_index=True, width="stretch")
            st.caption(f"Ortalama Macro-F1 {ui.fmt_num(seeds['mean']['macro_f1'], 4)} ± "
                       f"{ui.fmt_num(seeds['std']['macro_f1'], 4)} (standart sapma, {seeds['n_seeds']} tohum).")
        five = dev.get("five_star") or {}
        if five:
            ui.section("1–5 yıldız tahmini (validation)")
            star_rows = []
            for name, m in five.items():
                if not isinstance(m, dict) or "qwk" not in m:
                    continue
                per = m.get("per_star", {})
                star_rows.append({"Model": name, "QWK": round(m["qwk"], 4), "Macro-F1": round(m["macro_f1"], 4),
                                  "Doğruluk": round(m["accuracy"], 4),
                                  "±1 doğruluk": round(m["adjacent_accuracy"], 4) if "adjacent_accuracy" in m else None,
                                  "F1 1★": round(per["1"]["f1"], 3) if "1" in per else None,
                                  "F1 5★": round(per["5"]["f1"], 3) if "5" in per else None})
            st.dataframe(pd.DataFrame(star_rows), hide_index=True, width="stretch")
            st.caption("Gösterim ölçütü (protokol §6): QWK ≥ 0,60, 1★ ve 5★ F1 ≥ 0,50. G21-MT ölçütü karşıladığı için "
                       "'Akıllı yorum analizi' sayfasında isteğe bağlı deneysel özellik olarak sunulur.")


def _render_research_g70() -> None:
    """G37–G70 araştırma sonuçları (yalnız validation; test kullanılmadı; dağıtım değişmedi)."""
    data = state.report_json("g58_g70_ozet.json")
    if not data:
        ui.note("G58–G70 özeti bulunamadı (reports/metrics/g58_g70_ozet.json).", "warn")
        return
    st.markdown("Bu sekme G37 (Colab), G57 (transfer öğrenme/PEFT) ve G58–G70 (veri odaklı araştırma) sonuçlarını gösterir. "
                "**Tüm değerler validation bölümündendir** ve karar kuralı dev'de uydurulmuştur; validation daha önce model "
                "seçiminde kullanıldığı için bağımsız test değildir. **Dağıtımdaki model T02 olarak kalır.**")
    best = data["en_iyi_ölçülen"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("T02 validation Macro-F1", ui.fmt_num(data["t02_val_offset"]["macro_f1"], 4), "dev ofsetli")
    with c2:
        ui.kpi("En iyi ölçülen", ui.fmt_num(best["val_macro_f1"], 4), f"Δ {best['Δ_T02']:+.4f}".replace(".", ","))
    with c3:
        ui.kpi("En iyi Nötr F1", ui.fmt_num(best["val_f1_Nötr"], 4), "hedef 0,60")
    with c4:
        ui.kpi("Hedef (0,85)", "Ulaşılamadı", "Holm p = " + str(best["p_holm"]).replace(".", ","))
    table = pd.DataFrame(data["karşılaştırma"])[["model", "val_macro_f1", "val_f1_Olumsuz", "val_f1_Nötr", "val_f1_Olumlu",
                                                 "val_accuracy", "Δ_T02", "p_holm"]]
    ui.metric_table(table.rename(columns={"model": "Model", "val_macro_f1": "Macro-F1", "val_f1_Olumsuz": "F1 Olumsuz",
                                          "val_f1_Nötr": "F1 Nötr", "val_f1_Olumlu": "F1 Olumlu", "val_accuracy": "Accuracy",
                                          "Δ_T02": "Δ T02", "p_holm": "p (Holm)"}), digits=4, signed=("Δ T02",))
    from sentimenttr import config as _cfg

    figdir = _cfg.PROJECT_ROOT / "reports" / "data_centric_research" / "grafikler"
    for name, cap in (("g70_aday_karsilastirma.png", "Adaylar (hata çubuğu: T02'ye fark, %95 grup bootstrap GA)"),
                      ("g70_secici_tahmin.png", "Seçici tahmin: genel güven eşiği önce Nötr kayıtlarını reddeder")):
        if (figdir / name).exists():
            st.image(str(figdir / name), caption=cap, width=1100 if "karsilastirma" in name else 640)
    ui.section("Karar matrisi")
    st.dataframe(pd.DataFrame(data["karar_matrisi"]).rename(columns={"yön": "Yön", "kanıt": "Kanıt", "karar": "Karar"}),
                 hide_index=True, width="stretch")
    ui.note("Ölçülen darboğaz yıldızdan türetilmiş etiket tanımıdır: 3★ yorumların %33,5'i karşıtlık bağlacı içerir "
            "(karışık duygu), tekrar eden kısa Nötr metinlerinde metin-yalnız en iyi karar Nötr'ün yalnız %21,6'sını "
            "bulur ve 11 farklı model/birleşimin hiçbiri Nötr F1'i 0,41'in üstüne çıkaramadı. Ayrıntı: "
            "docs/g58_g70_veri_odakli_iyilestirme_raporu.md")


def _render_research_g80() -> None:
    """G71–G80 son optimizasyon: adaylar validation'da; T02 test değeri ayrı gösterilir; dağıtım değişmedi."""
    data = state.report_json("g71_g80_ozet.json")
    if not data:
        ui.note("G71–G80 özeti bulunamadı (reports/metrics/g71_g80_ozet.json).", "warn")
        return
    ui.section("G71–G80 · Son optimizasyon ve model seçimi")
    st.markdown("Aday modellerin değerleri **validation** bölümündendir. Karar ofsetleri dev'de uyduruldu ve test "
                "kullanılmadı. T02'nin **bağımsız test** değeri ayrı kutuda verilmiştir ve validation değerleriyle "
                "doğrudan karşılaştırılmamalıdır. **Dağıtımdaki model T02 olarak kalır.**")
    best = data["en_iyi_validation"]
    vs = best.get("vs_T02") or {}
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("T02 · bağımsız test", ui.fmt_num(data["t02_test"]["macro_f1"], 4), "Macro-F1 (G10, bir kez)")
    with c2:
        ui.kpi("En iyi aday · validation", ui.fmt_num(best["macro_f1"], 4),
               f"Δ T02 {vs.get('diff', 0):+.4f} · p(Holm) {vs.get('p_holm', '-')}".replace(".", ","))
    with c3:
        ui.kpi("En iyi aday Nötr F1", ui.fmt_num(best["f1_Nötr"], 4),
               f"P {best['precision_Nötr']:.3f} · R {best['recall_Nötr']:.3f}".replace(".", ","))
    with c4:
        ui.kpi("Hiçbir modelin bilemediği Nötr", ui.fmt_pct(data["nötr_hiçbir_modelin_bilemediği_pay_val"]),
               "9 farklı model · validation")
    table = pd.DataFrame(data["karşılaştırma_validation"])[
        ["model", "macro_f1", "macro_f1_ci95", "accuracy", "macro_recall", "f1_Olumsuz", "f1_Nötr", "f1_Olumlu",
         "precision_Nötr", "recall_Nötr", "ece", "göreli_maliyet"]]
    table["macro_f1_ci95"] = table["macro_f1_ci95"].astype(str).str.replace(".", ",", regex=False)
    table["göreli_maliyet"] = table["göreli_maliyet"].astype(float)
    ui.metric_table(table.rename(columns={
        "model": "Model (validation)", "macro_f1": "Macro-F1", "macro_f1_ci95": "%95 GA", "accuracy": "Accuracy",
        "macro_recall": "Macro Recall", "f1_Olumsuz": "F1 Olumsuz", "f1_Nötr": "F1 Nötr", "f1_Olumlu": "F1 Olumlu",
        "precision_Nötr": "Nötr P", "recall_Nötr": "Nötr R", "ece": "ECE",
        "göreli_maliyet": "Göreli çıkarım maliyeti (tahmin)"}), digits=4)
    from sentimenttr import config as _cfg

    figs = ((_cfg.PROJECT_ROOT / "reports" / "figures" / "final_g78" / "nihai_secim_gerekcesi.png",
             "Terfi kararı: T02'ye göre fark ve %95 grup bootstrap aralığı — tüm aralıklar sıfırı içeriyor", 900),
            (_cfg.PROJECT_ROOT / "reports" / "data_centric_research" / "grafikler" / "g72_hata_korelasyonu.png",
             "Modellerin hata göstergeleri yüksek korelasyonlu (validation, teşhis)", 640),
            (_cfg.PROJECT_ROOT / "reports" / "data_centric_research" / "grafikler" / "g74_notr_pr_egrisi.png",
             "Nötr eşiği: Precision–Recall ödünleşimi (yalnız dev)", 1000))
    for path, cap, width in figs:
        if path.exists():
            st.image(str(path), caption=cap, width=width)
    ui.note("Karar: " + data["karar"] + ". " + data["taban_oranı"] + " Ayrıntı: "
            "docs/g71_g80_final_optimizasyon_ve_teknik_kapanis.md")


# ================================================================================================ G83 entegrasyonu


def _render_selection_rationale() -> None:
    """G80–G82 sonrası: M9 validation'da daha yüksek olduğu hâlde T02 neden korunuyor (yalnız kayıtlı değerler)."""
    data = state.report_json("g71_g80_ozet.json")
    comp = state.evidence_csv("nihai_model_karsilastirmasi.csv")
    if not data or comp is None:
        return
    ui.section("Son araştırmadan sonra: neden hâlâ T02?")
    val = comp[comp["bölüm"].eq("validation")].set_index("model")
    if not {"T02", "M9_olceksiz_yigin+belirsizlik"} <= set(val.index):
        return
    t02, m9 = val.loc["T02"], val.loc["M9_olceksiz_yigin+belirsizlik"]
    vs = data["en_iyi_validation"]["vs_T02"]
    rows = [{"Ölçüt": "Validation Macro-F1 (dev ofsetli)", "T02": ui.fmt_num(t02["macro_f1"], 4),
             "M9 (9 model + yığın)": ui.fmt_num(m9["macro_f1"], 4)},
            {"Ölçüt": "%95 GA", "T02": str(t02["macro_f1_ci95"]).replace(".", ","),
             "M9 (9 model + yığın)": str(m9["macro_f1_ci95"]).replace(".", ",")},
            {"Ölçüt": "Validation Nötr F1", "T02": "0,405", "M9 (9 model + yığın)": ui.fmt_num(data["en_iyi_validation"]["f1_Nötr"], 3)},
            {"Ölçüt": "Gereken model sayısı", "T02": "1", "M9 (9 model + yığın)": "9 + meta model"},
            {"Ölçüt": "Disk boyutu (GB)", "T02": ui.fmt_num(t02["boyut_gb"], 2), "M9 (9 model + yığın)": ui.fmt_num(m9["boyut_gb"], 2)},
            {"Ölçüt": "Göreli çıkarım maliyeti (tahmin)", "T02": "1×",
             "M9 (9 model + yığın)": ui.fmt_num(m9["göreli_çıkarım_maliyeti_BERTbase"], 1) + "×"},
            {"Ölçüt": "Bağımsız test", "T02": "0,6773 (G10, bir kez)", "M9 (9 model + yığın)": "ölçülmedi (seçilmediği için)"}]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    diff = f"{vs['diff']:+.4f}".replace(".", ",")
    ci = f"{vs['ci95'][0]:+.3f} … {vs['ci95'][1]:+.3f}".replace(".", ",").replace("-", "−")
    st.markdown(
        f"- **Fark anlamlı değil:** M9 − T02 = {diff} (%95 grup bootstrap GA {ci}; Holm düzeltmeli p = "
        f"{ui.fmt_num(vs['p_holm'], 2)}). Aralık sıfırı içeriyor.\n"
        "- **Önceden kayıtlı terfi ölçütü (G33) karşılanmadı:** en az +0,01 Macro-F1, bootstrap alt sınırı > 0, "
        "Holm p < 0,05 ve hiçbir sınıfta 0,01'den fazla düşüş olmaması gerekir.\n"
        "- **Maliyet ve karmaşıklık:** M9 dokuz ayrı modelin çıktısına dayanır; çıkarım maliyeti yaklaşık 17 kat, disk "
        "boyutu yaklaşık 10 kattır. Anlamsız bir kazanç için bu maliyet gerekçelendirilemez.\n"
        "- **Validation tekrar kullanıldı:** Validation yüzlerce aday için kullanıldığından küçük farklar seçim "
        "yanlılığı içerir. Test kümesi yeni adaylar için açılmadı.\n"
        "- **G82:** M9'u tek modele damıtma ve cümle düzeyi birleştirme de T02'yi anlamlı geçmedi (tümünde Holm p = 1,00).")


def _render_research_map() -> None:
    """Yöntem ailesi özeti + filtrelenebilir tam deney envanteri (G79 envanteri)."""
    inv = state.experiment_inventory()
    if inv is None:
        ui.note("Deney envanteri bulunamadı (reports/final_evidence/tum_deneyler_envanteri.csv).", "warn")
        return
    real = inv[inv["sayılır"]]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("Gerçek deney", ui.fmt_int(len(real)), "Eğitilmiş/uydurulmuş ve değerlendirilmiş ayrı yapılandırma",
               tone="accent")
    with c2:
        ui.kpi("Yöntem ailesi", ui.fmt_int(real["yöntem_ailesi"].nunique()), "Klasik ML'den bilgi damıtmaya")
    with c3:
        ui.kpi("Sayılmayan satır", ui.fmt_int(len(inv) - len(real)),
               "Smoke test, yeniden değerlendirme, uygulanmayan fikir, kayıp artefakt")
    with c4:
        ui.kpi("Terfi eden aday", "0", "T02 G10'dan beri yayında")
    st.markdown("**Yöntem ailesi özeti.** Her ailenin en iyi değeri, **ölçüldüğü kümeyle birlikte** verilir. Farklı "
                "kümelerdeki değerler (ör. dev çapraz uydurma ile validation) birbiriyle doğrudan karşılaştırılmamalıdır.")
    ui.metric_table(services.family_summary(inv), digits=4)
    fig = services.report_figure("figures/final_g78/yontem_kazanclari.png")
    if fig:
        with st.expander("Yöntem ailelerinin T02'ye (veya kontrollü referansa) göre kazancı — grafik"):
            st.image(str(fig), width="stretch")
            st.caption("G37 çubukları validation'da seçilmiş en iyi pilottur; bu yüzden iyimserdir.")
    ui.section("Tam deney envanteri")
    f1, f2, f3 = st.columns([2, 2, 1])
    families = f1.multiselect("Yöntem ailesi", sorted(inv["yöntem_ailesi"].dropna().unique()), placeholder="Tümü")
    stages = f2.multiselect("Aşama", sorted(inv["aşama"].dropna().astype(str).unique()), placeholder="Tümü")
    only_real = f3.toggle("Yalnız gerçek deneyler", value=True)
    query = st.text_input("Yöntemde ara", placeholder="ör. LoRA, focal, damıtma, TF-IDF", key="inventory_query")
    view = inv[inv["sayılır"]] if only_real else inv
    if families:
        view = view[view["yöntem_ailesi"].isin(families)]
    if stages:
        view = view[view["aşama"].astype(str).isin(stages)]
    if query.strip():
        q = query.strip()
        view = view[view["yöntem"].astype(str).str.contains(q, case=False, regex=False)
                    | view["kimlik"].astype(str).str.contains(q, case=False, regex=False)]
    cols = ["kimlik", "yöntem", "macro_f1", "f1_Nötr", "değerlendirme_kümesi", "yöntem_ailesi", "aşama", "durum", "accuracy"]
    shown = view[cols].rename(columns={"kimlik": "Kimlik", "aşama": "Aşama", "yöntem_ailesi": "Aile", "yöntem": "Yöntem",
                                       "durum": "Durum", "değerlendirme_kümesi": "Küme", "macro_f1": "Macro-F1",
                                       "f1_Nötr": "Nötr F1", "accuracy": "Accuracy"})
    st.caption(f"{ui.fmt_int(len(shown))} satır gösteriliyor. Değerler kayıtlı deney çıktılarından gelir; boş hücre, o "
               "deney için ölçünün kaydedilmediği anlamına gelir.")
    st.dataframe(shown, hide_index=True, width="stretch", height=420,
                 column_config={"Macro-F1": st.column_config.NumberColumn(format="%.4f"),
                                "Nötr F1": st.column_config.NumberColumn(format="%.4f"),
                                "Accuracy": st.column_config.NumberColumn(format="%.4f"),
                                "Yöntem": st.column_config.TextColumn(width="medium")})
    with st.expander("Ablasyon, öğrenme eğrileri, maliyet ve güven aralıkları (kayıtlı akademik grafikler)"):
        for rel, cap in (("figures/final_g78/ablasyon.png", "Ablasyon çalışmaları (validation)"),
                         ("figures/final_g78/maliyet_basarim.png", "Çıkarım maliyeti ve başarım"),
                         ("figures/final_g78/guven_araliklari.png", "Macro-F1 %95 güven aralıkları (validation)"),
                         ("figures/final_g78/macro_f1_gelisimi.png",
                          "Macro-F1 gelişimi — test değeri ayrı panelde, validation eğrisine bağlanmaz")):
            path = services.report_figure(rel)
            if path:
                st.image(str(path), caption=cap, width="stretch")


def _render_human_validation() -> None:
    """G81 — A60: yapay zekâ danışmanlı, tek değerlendiricili doğrulama. Yorum metni gösterilmez."""
    data = state.evidence_json("g81_insan_dogrulamasi.json")
    if not data:
        ui.note("G81 insan doğrulaması sonuçları bulunamadı (reports/final_evidence/g81_insan_dogrulamasi.json).", "warn")
        return
    ui.note("Bu çalışma yapay zekâ danışmanlı, tek değerlendiricili bir doğrulamadır: değerlendirici (proje sahibi) bazı "
            "kayıtlarda ChatGPT'ye danıştı, nihai kararları kendisi verdi. Bağımsız veya kör insan etiketlemesi değildir. "
            "60 kayıttan tüm veri setine kesin genelleme yapılmaz.", "warn")
    comp = data["karşılaştırmalar"]
    star = comp["yildiz_etiketi_vs_insan"]
    val = data["doğrulama"]
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("Etiketlenen kayıt", f"{val['etiketli']} / {val['kuyruk_kayıt']}",
               "Fit bölümünden, yıldıza göre tabakalı (12 × 5★)", tone="accent")
    with c2:
        lo, hi = star["uyum_wilson95"]
        ui.kpi("Yıldız etiketi ↔ insan uyumu", ui.fmt_pct(star["uyum"]), f"%95 GA {ui.fmt_pct(lo)}–{ui.fmt_pct(hi)}")
    with c3:
        ui.kpi("Cohen κ (yıldız ↔ insan)", ui.fmt_num(star["cohen_kappa"], 3), "Orta düzey uyum")
    with c4:
        per = data["yıldız_başına"]
        ui.kpi("3★ kayıtlarda uyum", ui.fmt_pct(per["3★"]["uyum"]), "12 kaydın yalnız 3'ü insana göre Nötr", tone="neu")
    ui.section("Karşılaştırmalar (referans: değerlendiricinin dilsel duygu etiketi)")
    names = {"yildiz_etiketi_vs_insan": "Yıldızdan türetilen etiket",
             "OOF_TFIDF_LR_vs_insan": "TF-IDF+LR (kaydı eğitimde görmedi)",
             "T02_vs_insan": "T02 — bu kayıtlarla EĞİTİLDİ (örneklem-içi, iyimser)"}
    rows = []
    for key, label in names.items():
        c = comp.get(key)
        if c:
            rows.append({"Karşılaştırma": label, "n": c["n"], "Uyum": c["uyum"], "Cohen κ": c["cohen_kappa"],
                         "Macro-F1": c["macro_f1"], "Nötr F1": c["sınıf"]["Nötr"]["f1"]})
    ui.metric_table(pd.DataFrame(rows), digits=3)
    st.caption("A60 fit bölümündendir; T02 bu 60 kaydı eğitimde gördü. T02 satırı bağımsız test başarısı değildir. "
               "Yıldız etiketinin insana göre aldığı Nötr F1, modelin Nötr F1'i için bir üst sınır değildir: model başarısı "
               "yıldız etiketine göre ölçülür.")
    per_rows = [{"Yıldız": k, "n": v["n"], "Uyum": v["uyum"],
                 "Wilson %95 GA": f"{ui.fmt_num(v['wilson95'][0], 2)}–{ui.fmt_num(v['wilson95'][1], 2)}",
                 "Ortalama algılanan memnuniyet (1–5)": v["ortalama_memnuniyet"]} for k, v in per.items()]
    a, b = st.columns([1, 1])
    with a:
        ui.section("Yıldız bazında uyum")
        ui.metric_table(pd.DataFrame(per_rows), digits=3)
        flags = data["işaretler"]
        nd = data["nötr_ayrıntısı"]
        st.markdown(
            f"- **Karışık duygu:** {flags['Karışık duygu']['k']}/60 kayıt. İnsanın Nötr dediği {nd['insan_Nötr']} kaydın "
            f"karışık duygu payı {ui.fmt_pct(nd['insan_Nötr_kayıtlarda_karışık_payı'], 0)}.\n"
            f"- **Nötr'ün zorluğu:** 3★ kayıtlarda insan etiketi {nd['3★_kayıtlarda_insan_dilsel']['Olumsuz']} Olumsuz, "
            f"{nd['3★_kayıtlarda_insan_dilsel']['Nötr']} Nötr, {nd['3★_kayıtlarda_insan_dilsel']['Olumlu']} Olumlu.\n"
            f"- **İroni:** {flags['İroni']['k']}/60; **yetersiz bilgi:** {flags['Yetersiz bilgi']['k']}/60 — bu örneklemde nadir.\n"
            f"- **Memnuniyet ↔ yıldız:** Spearman ρ {ui.fmt_num(data['memnuniyet_vs_yildiz']['spearman_rho'], 2)}; "
            f"tam eşleşme {ui.fmt_pct(data['memnuniyet_vs_yildiz']['tam_eşleşme'], 0)}.")
    with b:
        fig = services.report_figure("figures/final_g81/yildiz_basina_uyusmazlik.png")
        if fig:
            st.image(str(fig), caption="Yıldız başına uyuşmazlık (A60, n = 60)", width="stretch")
    with st.expander("Karışıklık matrisleri, Nötr ayrıntısı, işaretler ve güven (grafikler)"):
        for rel, cap in (("figures/final_g81/karisiklik_matrisleri_insan.png", "Karışıklık matrisleri (satır = insan)"),
                         ("figures/final_g81/notr_ayrintisi.png", "Nötr ayrıntısı"),
                         ("figures/final_g81/memnuniyet_yildiz_iliskisi.png", "Algılanan memnuniyet ve yıldız"),
                         ("figures/final_g81/isaretler_ve_guven.png", "İşaretler ve değerlendirici güveni")):
            path = services.report_figure(rel)
            if path:
                st.image(str(path), caption=cap, width="stretch")
    ui.section("Etiketleme tutarlılık uyarıları (etiketler değiştirilmedi)")
    st.markdown(
        "- **#13 (2★):** Etiket Olumsuz ve memnuniyet 1, metinle tutarlı; ancak gerekçe alanı \"memnuniyet ifadesi\" "
        "diyor. Büyük olasılıkla gerekçe yazım kayması.\n"
        "- **#10 (3★):** Gerekçe \"hem beğeni hem şikâyet\" diyor, ancak karışık duygu işareti kapalı ve etiket Olumsuz. "
        "Etiket Nötr olsaydı yıldız ↔ insan uyumu 44/60'tan 45/60'a çıkardı.\n"
        "- Karar değerlendiricinindir; uygulama ve analiz etiketleri değiştirmez.")
    st.caption("Ayrıntı: docs/g81_etiketleme_analizi_ve_nihai_kapanis.md · docs/g82_insan_dogrulamali_son_arastirma.md. "
               "Yorum metinleri gizlilik gereği burada gösterilmez.")


def _render_research_g82() -> None:
    """G82 — bilgi damıtma ve cümle/karşıtlık parçası düzeyi birleştirme pilotları (validation; test yok)."""
    data = state.evidence_json("g82_son_arastirma.json")
    if not data:
        ui.note("G82 sonuçları bulunamadı (reports/final_evidence/g82_son_arastirma.json).", "warn")
        return
    ui.section("G82 · Bilgi damıtma ve cümle düzeyi duygu birleştirme")
    st.markdown("İki yeni yöntem ailesi 11 CPU pilotuyla sınandı. Değerler **validation** bölümündendir (dev ofsetli); test "
                "kullanılmadı. A60 insan etiketleri eğitimde kullanılmadı.")
    res = data["adaylar"]
    rows = []
    for name, v in res.items():
        vs = v.get("vs_T02")
        rows.append({"Aday": name.replace("_", " "), "Aile": v["aile"], "Macro-F1": v["val_macro_f1"],
                     "Nötr F1": v["val_f1_Nötr"], "Δ T02": vs["fark"] if vs else None,
                     "%95 GA": f"{vs['ga95'][0]:+.4f} … {vs['ga95'][1]:+.4f}".replace(".", ",").replace("-", "−") if vs else "—",
                     "p (Holm)": vs["p_holm"] if vs else None})
    ui.metric_table(pd.DataFrame(rows), digits=4, signed=("Δ T02",))
    fig = services.report_figure("figures/final_g82/g82_t02_farklari.png")
    if fig:
        st.image(str(fig), caption="G82 adaylarının T02'ye göre farkı (%95 grup bootstrap GA)", width=900)
    ui.note("Sonuç: Hiçbir aday T02'yi anlamlı biçimde geçmedi. Damıtılan öğrenci, M9'un T02'ye göre kazancının hiçbirini "
            "koruyamadı; diğer modellerin bilgisi T02 temsilinde yok. Cümle parçası puanları tam metin puanına bilgi eklemedi. "
            "Ayrıntı: docs/g82_insan_dogrulamali_son_arastirma.md")
