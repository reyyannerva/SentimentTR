"""G76 — insan doğrulamasının son hazırlığı: öncelikli 60 kayıtlık paket + otomatik analiz altyapısı.

Komutlar:
    python scripts/g76_insan_analizi.py paket     # A60 öncelikli kuyruğunu üretir (A_temsili'nin alt kümesi)
    python scripts/g76_insan_analizi.py analiz    # mevcut insan etiketlerinden oranları hesaplar

Analiz, insan etiketi YOKSA hiçbir oran üretmez ve durumu "bekleniyor" olarak yazar. İnsan etiketi üretilmez,
benzetilmez; gerçek etiket hata oranı veya düzeltilmiş model başarımı iddia edilmez.

Popülasyon: kuyruklar YALNIZ fit bölümündendir. A/A60 yıldız-tabakalıdır → oranlar fit'in doğal yıldız dağılımına
ağırlıklandırılarak genellenir. B (Confident Learning işaretli) seçim-yanlıdır; yaygınlık tahmini için KULLANILMAZ.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from sentimenttr.datacentric import deney as X
from sentimenttr.datacentric import insan as H

OUT = X.OUT / "g76_insan_analizi.json"
PER_STAR = 12
QUEUES = ("A60_oncelikli", "A_temsili", "B_hedefli")


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, float(c - h)), 4), round(min(1.0, float(c + h)), 4)]


def build_priority_package() -> pd.DataFrame:
    """A_temsili zaten rastgele karıştırılmış; her yıldızdan kuyruk sırasındaki ilk 12 kayıt → 60 kayıt.

    A60, A'nın alt kümesidir ve AYRI dosyaya etiketlenir. A daha sonra tamamlanırsa aynı 60 kayıt ikinci kez
    etiketlenmiş olur → etiketleyici-içi tutarlılık (test-tekrar) ölçülebilir (``analyse`` bunu otomatik hesaplar).
    """
    a = H.load_queue("A_temsili")
    a = a.sort_values("sira", kind="mergesort")
    p = pd.concat([a[a["_gizli_ozgun_yildiz"] == s].head(PER_STAR) for s in range(1, 6)])
    p = p.sort_values("sira", kind="mergesort").copy()
    p["kuyruk"] = "A60_oncelikli"
    p["sira"] = np.arange(1, len(p) + 1)
    p.to_csv(H.queue_path("A60_oncelikli"), index=False, encoding="utf-8-sig")
    return p


def natural_star_share() -> dict[int, float]:
    from sentimenttr.datacentric.veri import load_research_frames

    r = load_research_frames()["fit"]["rating"].value_counts(normalize=True)
    return {int(k): float(v) for k, v in r.items()}


def rates(q: pd.DataFrame, ann: pd.DataFrame, share: dict[int, float] | None) -> dict:
    m = q.merge(ann, on="review_id")
    n = len(m)
    if n == 0:
        return {"n": 0}
    decided = m[m["dilsel_duygu"] != "Karar verilemiyor"]
    star_text = decided["_gizli_ozgun_etiket"] != decided["dilsel_duygu"]
    model_err = decided["_gizli_model_tahmini"] != decided["dilsel_duygu"]
    amb = (m["belirsiz"].astype(int) == 1) | (m["dilsel_duygu"] == "Karar verilemiyor")

    def r(mask, base):
        k, nn = int(mask.sum()), int(len(base))
        return {"k": k, "n": nn, "oran": round(k / nn, 4) if nn else None, "wilson95": wilson(k, nn)}

    out = {
        "n": n,
        "yıldız_metin_uyuşmazlığı": r(star_text, decided),
        "model_hatası_insana_göre": r(model_err, decided),
        "karışık_duygu": r(m["karisik_duygu"].astype(int) == 1, m),
        "belirsizlik": r(amb, m),
        "yetersiz_bilgi": r(m["yetersiz_bilgi"].astype(int) == 1, m),
        "ironi": r(m["ironi"].astype(int) == 1, m),
        "yıldız_vs_insan": H.star_vs_human(q, ann, share),
    }
    if share and len(decided):
        ps = decided.groupby("_gizli_ozgun_yildiz").apply(
            lambda d: (d["_gizli_ozgun_etiket"] != d["dilsel_duygu"]).mean(), include_groups=False)
        w = sum(share.get(int(k), 0) * v for k, v in ps.items()) / sum(share.get(int(k), 0) for k in ps.index)
        out["yıldız_metin_uyuşmazlığı"]["doğal_yıldız_dağılımına_ağırlıklı"] = round(float(w), 4)
    return out


def analyse() -> dict:
    files = sorted(H.QUEUE_DIR.glob("g64_etiketler_*_*.csv"))
    out: dict = {"durum": "bekleniyor", "etiket_dosyaları": [f.name for f in files],
                 "uyarı": "İnsan etiketi olmadan hiçbir oran raporlanmaz; B kuyruğu yaygınlık tahmini için kullanılmaz.",
                 "çaba_tablosu": H.effort_table().to_dict(orient="records")}
    if not files:
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("İnsan etiketi yok — durum: bekleniyor")
        return out
    share = natural_star_share()
    out["durum"] = "etiket var (oranlar yalnız etiketlenen kayıtlar için)"
    by_queue: dict[str, dict[str, pd.DataFrame]] = {}
    for f in files:
        rest = f.stem.removeprefix("g64_etiketler_")
        queue = next((qn for qn in QUEUES if rest.startswith(qn + "_")), None)
        if queue is None:
            continue
        by_queue.setdefault(queue, {})[rest[len(queue) + 1:]] = H.load_annotations(f)
    out["kuyruklar"] = {}
    for queue, anns in by_queue.items():
        try:
            q = H.load_queue(queue)
        except FileNotFoundError:
            continue
        q["review_id"] = q["review_id"].astype(str)
        rep = {"etiketleyenler": sorted(anns), "yaygınlık_tahmini_geçerli": queue != "B_hedefli"}
        for a, df in anns.items():
            rep[a] = rates(q, df, share if queue != "B_hedefli" else None)
        names = sorted(anns)
        if len(names) >= 2:
            rep["etiketleyiciler_arası"] = {f: H.agreement(anns[names[0]], anns[names[1]], f)
                                            for f in ("dilsel_duygu", "algilanan_memnuniyet")}
        out["kuyruklar"][queue] = rep
    if "A60_oncelikli" in by_queue and "A_temsili" in by_queue:
        out["etiketleyici_içi_tutarlılık_A60_vs_A"] = {
            a: H.agreement(by_queue["A60_oncelikli"][a], by_queue["A_temsili"][a])
            for a in set(by_queue["A60_oncelikli"]) & set(by_queue["A_temsili"])}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float)[:3000])
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analiz"
    if cmd == "paket":
        p = build_priority_package()
        print(len(p), p["_gizli_ozgun_yildiz"].value_counts().sort_index().to_dict())
    else:
        analyse()
