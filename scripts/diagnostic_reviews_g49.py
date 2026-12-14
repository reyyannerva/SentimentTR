"""G49 — Tekil yorum analizi için yapılandırılmış tanılama paketi (55 elle tasarlanmış SENTETİK örnek).

Uygulamanın kullandığı servis katmanı (``sentimenttr.app.services``) doğrudan çağrılır: aynı model yükleme, girdi
denetimi, olasılık/kalibrasyon ve yıldız modeli. Örnekler eğitimde KULLANILMAZ; bu bir akademik kıyaslama değil,
davranış tanılamasıdır. "beklenen" sütunu tasarımcının sezgisel beklentisidir (insan etiketi değildir); modeli bu
örneklere göre değiştirmek yasaktır.

Kullanım:  python scripts/diagnostic_reviews_g49.py
Çıktı:     reports/final_evidence/uygulama/g49_tanilama_sonuclari.csv ve .json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

OUT = ROOT / "reports" / "final_evidence" / "uygulama"

# (kategori, metin, sezgisel beklenti: Olumlu/Nötr/Olumsuz/— [— = belirsiz ya da geçersiz girdi])
CASES = [
    ("açık olumlu", "Ürün gerçekten çok kaliteli, beklentimin üzerinde.", "Olumlu"),
    ("açık olumlu", "Bu fiyata gayet başarılı.", "Olumlu"),
    ("açık olumlu", "Kumaşı yumuşacık, dikişleri düzgün, tam bedenime oldu. Herkese tavsiye ederim.", "Olumlu"),
    ("açık olumlu", "Hızlı kargo, özenli paketleme, teşekkürler satıcıya.", "Olumlu"),
    ("açık olumlu", "Annem çok beğendi, ikinci kez sipariş verdim.", "Olumlu"),
    ("açık olumsuz", "Hiç memnun kalmadım, iade edeceğim.", "Olumsuz"),
    ("açık olumsuz", "İlk yıkamada rengi attı, param çöpe gitti.", "Olumsuz"),
    ("açık olumsuz", "Resimdekiyle alakası yok, kalitesiz bir ürün.", "Olumsuz"),
    ("açık olumsuz", "Dikişleri söküldü, kimseye tavsiye etmem.", "Olumsuz"),
    ("açık olumsuz", "Beden tablosu yanlış, giyilecek gibi değil.", "Olumsuz"),
    ("nötr / çekinceli", "Fena değil ama daha iyi olabilirdi.", "Nötr"),
    ("nötr / çekinceli", "Ne çok iyi ne de çok kötü.", "Nötr"),
    ("nötr / çekinceli", "İdare eder.", "Nötr"),
    ("nötr / çekinceli", "Fiyatına göre idare eder, çok kaliteli değil ama iş görür.", "Nötr"),
    ("nötr / çekinceli", "Ortalama bir ürün, beklentimi tam karşılamadı.", "Nötr"),
    ("nötr / çekinceli", "Eh işte, normal.", "Nötr"),
    ("karışık", "Ürün güzel fakat kargo çok geç geldi.", "—"),
    ("karışık", "Rengi çok güzel ama kalıbı dar, bir beden büyük alın.", "—"),
    ("karışık", "Kumaşı iyi fakat dikişleri özensiz.", "—"),
    ("karışık", "Görüntüsü hoş ancak bir hafta sonra rengi soldu.", "—"),
    ("olumsuzlama", "Beklediğim kadar iyi değil.", "Nötr"),
    ("olumsuzlama", "Hiç fena değil, beklediğimden iyi çıktı.", "Olumlu"),
    ("olumsuzlama", "Kötü değil.", "—"),
    ("olumsuzlama", "Kaliteli olduğunu söyleyemem.", "Olumsuz"),
    ("olumsuzlama", "Hiç beğenmedim.", "Olumsuz"),
    ("zıtlık / beklenti", "Güzel sanmıştım ama hemen bozuldu.", "Olumsuz"),
    ("zıtlık / beklenti", "Yorumlara güvenip aldım, hayal kırıklığı oldu.", "Olumsuz"),
    ("ironi", "Mükemmel(!) daha ilk günden kırıldı.", "Olumsuz"),
    ("ironi", "Harika, tam üç haftada geldi, çok teşekkürler(!)", "Olumsuz"),
    ("gayriresmî yazım", "cok guzel urun bayildim tesekkurler", "Olumlu"),
    ("gayriresmî yazım", "berbatt bi ürün almayın", "Olumsuz"),
    ("gayriresmî yazım", "süperrrr ya çok beğendimmm", "Olumlu"),
    ("emoji", "👎", "—"),
    ("emoji", "Süper 😍😍 hızlı kargo 👍", "Olumlu"),
    ("emoji", "Rezalet 😡", "Olumsuz"),
    ("büyük / küçük harf", "ÜRÜN ÇOK GÜZEL TEŞEKKÜRLER", "Olumlu"),
    ("büyük / küçük harf", "ürün çok güzel teşekkürler", "Olumlu"),
    ("noktalama", "Güzel!!!", "Olumlu"),
    ("noktalama", "Güzel...", "—"),
    ("çok kısa", "Güzel", "Olumlu"),
    ("çok kısa", "Kötü", "Olumsuz"),
    ("çok kısa", "Annem için aldım.", "—"),
    ("ürün + kargo", "Ürün harika ama kargo paketi ezik geldi.", "—"),
    ("ürün + kargo", "Kargo hızlıydı ama ürün kalitesiz.", "Olumsuz"),
    ("sayı", "123456", "—"),
    ("sayı", "10 numara 5 yıldız", "Olumlu"),
    ("anlamsız", "asdfgh qwerty", "—"),
    ("çok dilli", "Very good product, thanks!", "—"),
    ("çok dilli", "Ürün güzel, very nice quality.", "Olumlu"),
    ("kişisel bilgi", "Satıcıya ali.veli@ornek.com adresinden ulaşın, 0532 123 45 67 arayın, ürün güzel.", "Olumlu"),
    ("boş", "", "—"),
    ("boşluk", "     ", "—"),
    ("çok uzun", ("Ürünü uzun süre araştırdıktan sonra aldım. " * 60).strip(), "—"),
    ("çok uzun (sınır üstü)", "a" * 5200, "—"),
    ("yalnız noktalama", "?!.,", "—"),
]


def main() -> int:
    from sentimenttr.app import services

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    diag = services.load_active_model()
    load_s = time.perf_counter() - t0
    active = diag.active
    if active is None:
        print("Etkin model yüklenemedi:", diag.messages)
        return 1
    star_status = services.star_model_status()
    star, star_reason = services.load_star_model() if star_status["available"] else (None, "manifest/ağırlık yok")
    rows = []
    for i, (cat, text, expected) in enumerate(CASES, 1):
        t = time.perf_counter()
        (res,), seconds = services.predict(active, [text])
        row = {"no": i, "kategori": cat, "metin": text if len(text) <= 120 else text[:117] + "…",
               "uzunluk": len(text), "sezgisel_beklenti": expected, "gecerli": res["valid"],
               "girdi_durumu": res.get("input_status"), "mesaj": res.get("message") or "",
               "tahmin": res.get("label"), "guven_duzeyi": res.get("confidence_level"),
               "kalibre_guven": None if res.get("estimated_reliability") is None else round(float(res["estimated_reliability"]), 3),
               "entropi": None if res.get("normalized_entropy") is None else round(float(res["normalized_entropy"]), 3),
               "sure_ms": round(1000 * (time.perf_counter() - t), 1)}
        scores = res.get("decision_scores") or {}
        for k in ("Olumsuz", "Nötr", "Olumlu"):
            row[f"p_{k}"] = None if k not in scores else round(float(scores[k]), 4)
        if scores:
            row["olasilik_toplami"] = round(sum(float(v) for v in scores.values()), 6)
        if star is not None and res["valid"]:
            s = star.predict([text])[0]
            row["yildiz_en_olasi"] = s["most_likely_star"]
            row["yildiz_beklenen"] = round(float(s["expected_star"]), 2)
            row["yildiz_p_toplam"] = round(sum(float(v) for v in s["star_probabilities"].values()), 6) \
                if isinstance(s["star_probabilities"], dict) else round(float(sum(s["star_probabilities"])), 6)
            row["yildiz_uyumu"] = services.star_head_agreement(res.get("label"), s)
        if expected != "—" and res["valid"]:
            row["beklentiyle_ayni"] = res.get("label") == expected
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "g49_tanilama_sonuclari.csv", index=False, encoding="utf-8-sig")
    valid = df[df["gecerli"]]
    judged = df[df["sezgisel_beklenti"] != "—"]
    summary = {
        "active_model": {"model_id": active.model_id, "display_name": active.display_name,
                         "calibrated": bool(active.calibration)},
        "model_load_seconds": round(load_s, 2), "cases": len(df), "valid_inputs": int(df["gecerli"].sum()),
        "rejected_inputs": df.loc[~df["gecerli"], ["no", "kategori", "mesaj"]].to_dict(orient="records"),
        "probability_sums_ok": bool(valid["olasilik_toplami"].sub(1).abs().max() < 1e-4) if "olasilik_toplami" in valid else None,
        "cases_with_intuitive_expectation": int(len(judged)),
        "matches_intuitive_expectation": int(judged.get("beklentiyle_ayni", pd.Series(dtype=bool)).fillna(False).sum()),
        "by_category_mismatch": judged[judged.get("beklentiyle_ayni") == False]["kategori"].value_counts().to_dict()  # noqa: E712
        if "beklentiyle_ayni" in judged else {},
        "star_model_available": star is not None, "star_model_reason": star_reason,
        "star_probability_sums_ok": bool(valid["yildiz_p_toplam"].sub(1).abs().max() < 1e-4) if "yildiz_p_toplam" in valid else None,
        "median_inference_ms": float(valid["sure_ms"].median()),
        "note": "Sentetik tanılama örnekleri; 'sezgisel_beklenti' insan etiketi değildir ve model bu örneklere göre "
                "ayarlanmamıştır. Uyumsuzluklar model sınırlılığı olarak raporlanır.",
    }
    (OUT / "g49_tanilama_ozeti.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(df[["no", "kategori", "metin", "tahmin", "guven_duzeyi", "kalibre_guven", "sezgisel_beklenti"]
             + [c for c in ("yildiz_en_olasi",) if c in df]].to_string(index=False, max_colwidth=50))
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
