"""G24 — Davranışsal sağlamlık ve açıklama sadakati sınamaları (ölçütler: docs/g24_saglamlik.md §1).

Etkin uygulama modeli servis katmanı üzerinden sınanır (girdi kapısı + kalibrasyon dahil). Rapor JSON'u metin içermez;
madde düzeyindeki ayrıntılar yerelde ``artifacts/evaluation/g24/`` altında tutulur.
"""

from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from sentimenttr import config

V1 = config.PROJECT_ROOT / "examples" / "davranis_v1.tsv"
V2 = config.PROJECT_ROOT / "examples" / "davranis_v2.tsv"
G16_RESULT = config.PROJECT_ROOT / ".tmp" / "g16" / "davranis_sonuc.json"
REPORT_JSON = config.METRICS_DIR / "g24_saglamlik.json"
DETAIL_DIR = config.PROJECT_ROOT / "artifacts" / "evaluation" / "g24"

CLEAR = {"olumlu_net", "olumsuz_net", "olumsuzlama", "gunluk_dil", "ascii_yazim", "yazim_hatasi", "emoji", "cok_kisa",
         "uzun", "kargo_vs_urun"}
HARD = {"ironi", "karisik", "notr_cekinceli", "satici_vs_urun", "alakasiz", "olgusal"}
GATE = {"gecersiz", "desteklenmeyen"}
FOLD = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
NEG_SUFFIX = " Ama kargo çok geç geldi ve ürün kırık çıktı."
NEG_INTENSIFIER = " Kesinlikle tavsiye etmiyorum."


def _lower_tr(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def _elongate(text: str) -> str:
    """İlk ≥ 4 harfli kelimenin son harfini üç kez tekrarlar (ör. 'güzel' → 'güzelll')."""
    return re.sub(r"\b(\w{3,}?)(\w)\b", lambda m: m.group(1) + m.group(2) * 3, text, count=1)


TRANSFORMS = {
    "turkce_karakter_katlama": lambda t: t.translate(FOLD),
    "kucuk_harf": _lower_tr,
    "noktalama_silme": lambda t: re.sub(r"[^\w\s]", "", t).strip() or t,
    "harf_uzatma": _elongate,
}


def load_suite(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return [{k: (v or "") for k, v in row.items()} for row in csv.DictReader(handle, delimiter="\t")]


def outcome(result: dict[str, Any]) -> str:
    if result.get("valid"):
        return result["label"]
    return "DESTEKLENMEYEN" if result.get("input_status") == "unsupported" else "GEÇERSİZ"


def run(progress=print) -> dict[str, Any]:
    from sentimenttr import storage_boot

    storage_boot.apply()
    from sentimenttr.app import services
    from sentimenttr.explain import occlusion_importance
    from sentimenttr.features import prepare_inference_texts
    from sentimenttr.transformer_integration import mask_mentions

    started = time.time()
    diagnostics = services.load_active_model()
    active = diagnostics.active
    if active is None or active.kind != "transformer":
        raise RuntimeError("G24 sınaması etkin BERTurk modelini gerektirir.")
    report: dict[str, Any] = {"stage": "G24 sağlamlık", "model_id": active.model_id,
                              "calibration": bool(active.calibration), "criteria": "docs/g24_saglamlik.md §1"}

    # R-V1: G16 regresyonu -----------------------------------------------------------------------------
    v1 = load_suite(V1)
    res_v1, _ = services.predict(active, [r["metin"] for r in v1])
    previous = json.loads(G16_RESULT.read_text(encoding="utf-8")) if G16_RESULT.exists() else None
    now_ok = [outcome(p) in r["beklenen"].split("|") for r, p in zip(v1, res_v1)]
    changes = []
    if previous:
        for i, (r, p, old) in enumerate(zip(v1, res_v1, previous)):
            if old["tahmin"] != outcome(p):
                changes.append({"madde": i + 1, "kategori": r["kategori"], "beklenen": r["beklenen"],
                                "onceki": old["tahmin"], "simdi": outcome(p), "simdi_uyumlu": now_ok[i]})
    report["R-V1"] = {"items": len(v1), "matching_now": int(sum(now_ok)),
                      "matching_g16": int(sum(o["uyumlu"] for o in previous)) if previous else None,
                      "changed_items": changes,
                      "passed": previous is None or sum(now_ok) >= sum(o["uyumlu"] for o in previous)}

    # v2 ------------------------------------------------------------------------------------------------
    v2 = load_suite(V2)
    texts = [r["metin"] for r in v2]
    res, _ = services.predict(active, texts)
    res_again, _ = services.predict(active, texts)
    outs = [outcome(p) for p in res]
    ok = [o in r["beklenen"].split("|") for r, o in zip(v2, outs)]
    by_cat: dict[str, list[bool]] = {}
    for r, flag in zip(v2, ok):
        by_cat.setdefault(r["kategori"], []).append(flag)
    mft_idx = [i for i, r in enumerate(v2) if r["kategori"] in CLEAR and r["metin"] != "Normal"]
    mft_rate = float(np.mean([ok[i] for i in mft_idx]))
    report["R-MFT"] = {"items": len(mft_idx), "pass_rate": round(mft_rate, 4), "threshold": 0.85,
                       "failed": [v2[i]["kimlik"] for i in mft_idx if not ok[i]], "passed": mft_rate >= 0.85}
    gate_idx = [i for i, r in enumerate(v2) if r["kategori"] in GATE]
    report["R-GATE"] = {"items": len(gate_idx), "correct": int(sum(ok[i] for i in gate_idx)),
                        "passed": all(ok[i] for i in gate_idx)}
    report["R-HARD"] = {cat: {"items": len(flags), "matching": int(sum(flags))} for cat, flags in by_cat.items() if cat in HARD}
    report["by_category"] = {cat: {"items": len(flags), "matching": int(sum(flags))} for cat, flags in sorted(by_cat.items())}
    report["R-DET"] = {"passed": all((a.get("label"), a.get("decision_scores")) == (b.get("label"), b.get("decision_scores"))
                                     for a, b in zip(res, res_again))}

    # R-INV --------------------------------------------------------------------------------------------
    base = [i for i in mft_idx if ok[i]]
    inv: dict[str, Any] = {}
    for name, fn in TRANSFORMS.items():
        changed_texts = [fn(texts[i]) for i in base]
        out_t, _ = services.predict(active, changed_texts)
        flips = [v2[i]["kimlik"] for i, p in zip(base, out_t) if outcome(p) != outs[i]]
        inv[name] = {"items": len(base), "label_flips": len(flips), "flip_rate": round(len(flips) / max(len(base), 1), 4),
                     "flipped": flips, "passed": len(flips) / max(len(base), 1) <= 0.10}
    report["R-INV"] = inv

    # R-DIR --------------------------------------------------------------------------------------------
    pos = [i for i in base if outs[i] == "Olumlu"]
    neg = [i for i in base if outs[i] == "Olumsuz"]
    out_pos, _ = services.predict(active, [texts[i] + NEG_SUFFIX for i in pos])
    out_neg, _ = services.predict(active, [texts[i] + NEG_INTENSIFIER for i in neg])
    viol_pos = [v2[i]["kimlik"] for i, p in zip(pos, out_pos)
                if p["decision_scores"]["Olumlu"] - res[i]["decision_scores"]["Olumlu"] > 0.01]
    viol_neg = [v2[i]["kimlik"] for i, p in zip(neg, out_neg)
                if res[i]["decision_scores"]["Olumsuz"] - p["decision_scores"]["Olumsuz"] > 0.01]
    flipped_pos = sum(outcome(p) != "Olumlu" for p in out_pos)
    total = len(pos) + len(neg)
    report["R-DIR"] = {"positive_items": len(pos), "negative_items": len(neg),
                       "violations": viol_pos + viol_neg,
                       "violation_rate": round((len(viol_pos) + len(viol_neg)) / max(total, 1), 4),
                       "positive_label_changed_after_negative_clause": int(flipped_pos),
                       "passed": (len(viol_pos) + len(viol_neg)) / max(total, 1) <= 0.10}

    # R-EXP --------------------------------------------------------------------------------------------
    rng = np.random.default_rng(42)
    from sentimenttr.calibration import apply_calibration

    def target_prob(variants: list[str], target: int) -> np.ndarray:
        logits = active.model.logits(variants)
        proba = apply_calibration(logits, active.calibration) if active.calibration else np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        return proba[:, target]

    exp_rows = []
    for i in base:
        clean = mask_mentions(prepare_inference_texts([texts[i]])[0])
        words = clean.split()
        if len(words) < 4:
            continue
        occ = occlusion_importance(active.model, clean)
        target = ["Olumsuz", "Nötr", "Olumlu"].index(occ["target"])
        top2 = set(np.argsort([-w["importance"] for w in occ["words"]])[:2])
        variants = [" ".join(w for k, w in enumerate(words) if k not in top2) or "."]
        for _ in range(5):
            rand = set(rng.choice(len(words), 2, replace=False))
            variants.append(" ".join(w for k, w in enumerate(words) if k not in rand) or ".")
        probs = target_prob([clean] + variants, target)
        drop_top = probs[0] - probs[1]
        drop_rand = float(np.mean(probs[0] - probs[2:]))
        exp_rows.append({"kimlik": v2[i]["kimlik"], "drop_top2": round(float(drop_top), 4),
                         "drop_random2_mean": round(drop_rand, 4), "top_better": bool(drop_top > drop_rand)})
    share = float(np.mean([r["top_better"] for r in exp_rows])) if exp_rows else 0.0
    report["R-EXP"] = {"items": len(exp_rows), "share_top_better": round(share, 4), "threshold": 0.70,
                       "mean_drop_top2": round(float(np.mean([r["drop_top2"] for r in exp_rows])), 4) if exp_rows else None,
                       "mean_drop_random2": round(float(np.mean([r["drop_random2_mean"] for r in exp_rows])), 4) if exp_rows else None,
                       "passed": share >= 0.70, "rows": exp_rows}
    report["seconds"] = round(time.time() - started, 1)

    DETAIL_DIR.mkdir(parents=True, exist_ok=True)
    detail = [{**r, "tahmin": o, "uyumlu": f, "olasiliklar": p.get("decision_scores"), "duzey": p.get("confidence_level")}
              for r, o, f, p in zip(v2, outs, ok, res)]
    (DETAIL_DIR / "davranis_v2_tahminler.json").write_text(json.dumps(detail, ensure_ascii=False, indent=1), encoding="utf-8")
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    progress(json.dumps({k: v.get("passed") if isinstance(v, dict) and "passed" in v else None for k, v in report.items()}))
    return report


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
