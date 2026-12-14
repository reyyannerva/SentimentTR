"""G32 / G34 1. aşama — yeni eğitim gerektirmeyen tanılamalar (yalnızca dev + validation, kayıtlı logitler).

1. **Kalibrasyon karşılaştırması** (G23'ün tamamlayıcısı): yok / sıcaklık / vektör / çok sınıflı izotonik (sınıf başına
   bire-karşı-diğerleri, normalize) — dev'de uydurulur, validation'da ölçülür. Yüksek güvenli hatalar, risk–kapsam
   (seçici tahmin) ve sınıf bazlı ECE. Kalibrasyon **sınıflandırma metriklerinden ayrı** raporlanır; belirsiz tahminler
   standart metriklerden çıkarılmaz.
2. **Sonradan logit ayarı (C07)**: τ yalnızca dev Macro-F1'i ile seçilir; validation'da sınıf bazlı etkisi raporlanır.
3. **Kök neden ölçümleri (G32)**: belirteç uzunluğu ve kesme, [UNK] oranı, emoji, çok kısa yorumlar, olumsuzlama ve
   karşıtlık bağlaçları, karışık duygu ipuçları; her alt grupta T02 sınıf bazlı F1 (validation). Metin dosyaya yazılmaz.
4. **Öğrenme eğrileri özeti**: T02, G21-R43/R44, G21-MT; eğitim izleme / dev / validation açıkları, en iyi epok.

Çıktı: ``reports/metrics/g32_tani.json``. Özgün test bölümü okunmaz.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from sentimenttr import calibration as cal
from sentimenttr import config
from sentimenttr.finetune import load_export, three_class_metrics
from sentimenttr.research import losses
from sentimenttr.research.selection import CLASS_ORDER, group_bootstrap_diff

OUTPUT_JSON = config.METRICS_DIR / "g32_tani.json"
RUNS = {
    "G092-T02": (config.MODELS_DIR / "g092" / "T02", "logits_dev.npy", "logits_validation.npy"),
    "G21-R43": (config.MODELS_DIR / "g21" / "G21-R43", "logits_dev.npy", "logits_val.npy"),
    "G21-R44": (config.MODELS_DIR / "g21" / "G21-R44", "logits_dev.npy", "logits_val.npy"),
    "G21-MT": (config.MODELS_DIR / "g21" / "G21-MT", "logits_dev.npy", "logits_val.npy"),
}
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
NEGATION = re.compile(r"\b(değil|yok|hiç|asla|olmadı|olmuyor|yapmıyor|etmiyor|değildi)\b|m[ıiuü]yor\b|ma[zd]\b|me[zd]\b")
CONTRAST = re.compile(r"\b(ama|fakat|ancak|lakin|yalnız|sadece|keşke)\b")
POS_CUE = re.compile(r"\b(güzel|harika|mükemmel|süper|beğendim|memnun|kaliteli|teşekkür)\w*")
NEG_CUE = re.compile(r"\b(kötü|berbat|rezalet|iade|bozuk|kırık|pişman|beğenmedim|sorun)\w*")
SERVICE = re.compile(r"\b(kargo|paket|teslimat|satıcı|mağaza|kurye)\w*")


def _load_runs() -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for name, (d, fd, fv) in RUNS.items():
        if (d / fd).exists() and (d / fv).exists():
            out[name] = {"dev": np.load(d / fd), "val": np.load(d / fv)}
    return out


# --------------------------------------------------------------------------- kalibrasyon


def fit_isotonic_multiclass(logits_dev: np.ndarray, y_dev: np.ndarray):
    from sklearn.isotonic import IsotonicRegression

    p = cal.softmax(logits_dev)
    models = [IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p[:, k], (y_dev == k).astype(float))
              for k in range(p.shape[1])]

    def apply(logits: np.ndarray) -> np.ndarray:
        q = cal.softmax(logits)
        out = np.stack([m.predict(q[:, k]) for k, m in enumerate(models)], axis=1) + 1e-6
        return out / out.sum(1, keepdims=True)

    return apply


def selective(proba: np.ndarray, y: np.ndarray, coverages=(0.5, 0.8, 0.9, 0.95, 1.0)) -> dict[str, Any]:
    conf = proba.max(1)
    correct = proba.argmax(1) == y
    order = np.argsort(-conf, kind="stable")
    out = {}
    for c in coverages:
        n = max(1, int(round(c * len(y))))
        keep = order[:n]
        out[f"kapsam_{int(c * 100)}"] = {"risk": round(float(1 - correct[keep].mean()), 4),
                                         "neutral_share_kept": round(float((y[keep] == 1).mean()), 4)}
    return out


def calibration_comparison(runs, y_dev, y_val) -> dict[str, Any]:
    result = {}
    for name, s in runs.items():
        t = cal.fit_temperature(s["dev"], y_dev)
        w, b = cal.fit_vector_scaling(s["dev"], y_dev)
        iso = fit_isotonic_multiclass(s["dev"], y_dev)
        variants = {"yok": cal.softmax(s["val"]), "sicaklik": cal.softmax(s["val"] / t),
                    "vektor": cal.softmax(s["val"] * w + b), "izotonik_cok_sinifli": iso(s["val"])}
        rows = {}
        for method, p in variants.items():
            ev = cal.evaluate(p, y_val)
            conf, wrong = p.max(1), p.argmax(1) != y_val
            ev["macro_f1_after"] = round(float(three_class_metrics(y_val, np.log(p)).get("macro_f1")), 4)
            ev["decision_change_share"] = round(float((p.argmax(1) != s["val"].argmax(1)).mean()), 4)
            ev["high_confidence_errors_ge_0_95"] = int((wrong & (conf >= 0.95)).sum())
            ev["high_confidence_errors_by_true_class"] = {c: int((wrong & (conf >= 0.95) & (y_val == i)).sum())
                                                          for i, c in enumerate(CLASS_ORDER)}
            ev["selective"] = selective(p, y_val)
            rows[method] = ev
        result[name] = {"temperature": round(t, 4), "methods": rows}
    return result


# --------------------------------------------------------------------------- sonradan logit ayarı (C07)


def posthoc_adjustment(runs, y_dev, y_val, groups, prior) -> dict[str, Any]:
    out = {}
    for name, s in runs.items():
        tau, dev_score = losses.select_posthoc_tau(s["dev"], y_dev, prior)
        adj = losses.posthoc_logit_adjust(s["val"], prior, tau)
        before, after = three_class_metrics(y_val, s["val"]), three_class_metrics(y_val, adj)
        boot = group_bootstrap_diff(y_val, adj.argmax(1), s["val"].argmax(1), groups, reps=1000)
        out[name] = {"tau_selected_on_dev": tau, "dev_macro_f1_at_tau": round(dev_score, 4),
                     "validation_before": _brief(before), "validation_after": _brief(after),
                     "diff_ci95": [round(x, 4) for x in boot["ci95"]],
                     "decision_change_share": round(float((adj.argmax(1) != s["val"].argmax(1)).mean()), 4)}
    return out


def _brief(m: dict[str, Any]) -> dict[str, Any]:
    return {"macro_f1": round(m["macro_f1"], 4), "accuracy": round(m["accuracy"], 4),
            "balanced_accuracy": round(m["balanced_accuracy"], 4),
            **{f"f1_{c}": round(m["per_class"][c]["f1"], 4) for c in CLASS_ORDER},
            **{f"recall_{c}": round(m["per_class"][c]["recall"], 4) for c in CLASS_ORDER},
            **{f"precision_{c}": round(m["per_class"][c]["precision"], 4) for c in CLASS_ORDER}}


# --------------------------------------------------------------------------- kök neden


def subgroup_table(frame: pd.DataFrame, logits: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, Any]:
    y = frame["label_id"].to_numpy()
    out = {}
    for name, m in masks.items():
        if m.sum() < 30:
            out[name] = {"records": int(m.sum()), "note": "çok az kayıt"}
            continue
        met = three_class_metrics(y[m], logits[m])
        out[name] = {"records": int(m.sum()), "share": round(float(m.mean()), 4),
                     "class_counts": {c: int((y[m] == i).sum()) for i, c in enumerate(CLASS_ORDER)},
                     "macro_f1": round(met["macro_f1"], 4),
                     **{f"f1_{c}": round(met["per_class"][c]["f1"], 4) for c in CLASS_ORDER}}
    return out


def representation(fit: pd.DataFrame, val: pd.DataFrame, t02_val: np.ndarray) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(RUNS["G092-T02"][0] / "tokenizer"))
    unk = tok.unk_token_id
    out: dict[str, Any] = {}
    for name, frame in {"train_fit": fit, "validation": val}.items():
        ids = tok(frame["text"].tolist(), truncation=False, add_special_tokens=True)["input_ids"]
        lengths = np.array([len(x) for x in ids])
        n_unk = np.array([sum(1 for t in x if t == unk) for x in ids])
        words = frame["text"].str.split().str.len().to_numpy()
        out[name] = {
            "token_length": {"median": float(np.median(lengths)), "p90": float(np.percentile(lengths, 90)),
                             "p99": float(np.percentile(lengths, 99)), "max": int(lengths.max())},
            "truncated_at_72": round(float((lengths > 72).mean()), 4),
            "truncated_at_128": round(float((lengths > 128).mean()), 4),
            "truncated_at_72_by_class": {c: round(float((lengths[frame["label_id"] == i] > 72).mean()), 4)
                                         for i, c in enumerate(CLASS_ORDER)},
            "records_with_unk": round(float((n_unk > 0).mean()), 4),
            "unk_token_share": round(float(n_unk.sum() / lengths.sum()), 5),
            "tokens_per_word": round(float((lengths - 2).sum() / max(1, words.sum())), 3),
            "emoji_records": round(float(frame["text"].str.contains(EMOJI).mean()), 4),
            "text_without_turkish_chars_share": round(float((~frame["text"].str.contains("[çğıöşüÇĞİÖŞÜ]")).mean()), 4),
        }
        if name == "validation":
            text = frame["text"].str.lower()
            masks = {
                "kesilen_72_ustu": lengths > 72, "kesilmeyen": lengths <= 72,
                "cok_kisa_1_3_sozcuk": words <= 3, "kisa_4_10_sozcuk": (words > 3) & (words <= 10),
                "uzun_10_ustu_sozcuk": words > 10,
                "olumsuzlama_var": text.str.contains(NEGATION).to_numpy(),
                "karsitlik_baglaci_var": text.str.contains(CONTRAST).to_numpy(),
                "olumlu_ve_olumsuz_ipucu": (text.str.contains(POS_CUE) & text.str.contains(NEG_CUE)).to_numpy(),
                "kargo_satici_ifadesi": text.str.contains(SERVICE).to_numpy(),
                "emoji_var": text.str.contains(EMOJI).to_numpy(),
                "turkce_karakter_yok": (~frame["text"].str.contains("[çğıöşüÇĞİÖŞÜ]")).to_numpy(),
            }
            out["t02_validation_subgroups"] = subgroup_table(frame, t02_val, masks)
            neutral = frame["label_id"].to_numpy() == 1
            out["neutral_profile_validation"] = {
                "with_contrast_conjunction": round(float(masks["karsitlik_baglaci_var"][neutral].mean()), 4),
                "with_both_cues": round(float(masks["olumlu_ve_olumsuz_ipucu"][neutral].mean()), 4),
                "with_positive_cue_only": round(float((text.str.contains(POS_CUE) & ~text.str.contains(NEG_CUE)).to_numpy()[neutral].mean()), 4),
                "very_short": round(float(masks["cok_kisa_1_3_sozcuk"][neutral].mean()), 4),
                "positive_cue_only_share_in_Olumlu": round(float((text.str.contains(POS_CUE) & ~text.str.contains(NEG_CUE)).to_numpy()[frame["label_id"].to_numpy() == 2].mean()), 4),
            }
    return out


def learning_summary() -> dict[str, Any]:
    out = {}
    for name, (d, _, _) in RUNS.items():
        lc = d / "learning_curves.csv"
        mj = d / "metrics.json"
        if not lc.exists() or not mj.exists():
            continue
        h = pd.read_csv(lc)
        m = json.loads(mj.read_text(encoding="utf-8"))
        best = h.loc[h["dev_macro_f1"].idxmax()]
        out[name] = {
            "evaluations": int(len(h)), "best_epoch": float(best["epoch"]), "best_dev_macro_f1": round(float(best["dev_macro_f1"]), 4),
            "dev_loss_min_epoch": float(h.loc[h["dev_loss"].idxmin(), "epoch"]),
            "last_train_monitor_macro_f1": round(float(h["train_monitor_macro_f1"].iloc[-1]), 4),
            "last_dev_macro_f1": round(float(h["dev_macro_f1"].iloc[-1]), 4),
            "dev_neutral_f1_range": [round(float(h["dev_f1_Nötr"].min()), 4), round(float(h["dev_f1_Nötr"].max()), 4)],
            "validation_macro_f1": round(m["validation"]["macro_f1"], 4),
            "train_sample_macro_f1_at_selected": round(m["train_sample"]["macro_f1"], 4) if "train_sample" in m else None,
            "gap_train_sample_minus_validation": round(m["train_sample"]["macro_f1"] - m["validation"]["macro_f1"], 4)
            if "train_sample" in m else None,
            "dev_loss_rises_after_min": bool(h["dev_loss"].iloc[-1] > h["dev_loss"].min() + 1e-3),
        }
    return out


def run(progress=print) -> dict[str, Any]:
    fit, dev, val, _ = load_export()
    y_dev, y_val = dev["label_id"].to_numpy(), val["label_id"].to_numpy()
    groups = val["group"].to_numpy()
    runs = _load_runs()
    prior = losses.class_prior(np.bincount(fit["label_id"].to_numpy(), minlength=3))
    ens = {"dev": np.log(np.mean([cal.softmax(runs[k]["dev"]) for k in ("G092-T02", "G21-R43", "G21-R44")], 0)),
           "val": np.log(np.mean([cal.softmax(runs[k]["val"]) for k in ("G092-T02", "G21-R43", "G21-R44")], 0))}
    runs_plus = {**runs, "ENS-3tohum": ens}
    progress("Kalibrasyon karşılaştırması...")
    calib = calibration_comparison({k: runs[k] for k in ("G092-T02", "G21-MT")}, y_dev, y_val)
    progress("Sonradan logit ayarı...")
    posthoc = posthoc_adjustment(runs_plus, y_dev, y_val, groups, prior)
    progress("Temsil ve alt grup analizi...")
    rep = representation(fit, val, runs["G092-T02"]["val"])
    t02 = three_class_metrics(y_val, runs["G092-T02"]["val"])
    pred = runs["G092-T02"]["val"].argmax(1)
    report = {
        "stage": "G32 kök neden + G34 1. aşama tanılamalar",
        "splits": {"fit_dev": "train içi (dev 7.441)", "evaluation": "validation 15.949 (daha önce görülmüş; geliştirme sonucu)",
                   "test_partition_accessed": False},
        "class_imbalance": {
            "fit_counts": {c: int(v) for c, v in zip(CLASS_ORDER, np.bincount(fit["label_id"], minlength=3))},
            "validation_counts": {c: int(v) for c, v in zip(CLASS_ORDER, np.bincount(y_val, minlength=3))},
            "majority_to_minority_ratio_fit": round(float(np.bincount(fit["label_id"]).max() / np.bincount(fit["label_id"]).min()), 2),
            "t02_validation_confusion": t02["confusion_matrix"],
            "t02_predicted_distribution": {c: int((pred == i).sum()) for i, c in enumerate(CLASS_ORDER)},
            "t02_neutral_errors": {"to_Olumsuz": int(((y_val == 1) & (pred == 0)).sum()),
                                   "to_Olumlu": int(((y_val == 1) & (pred == 2)).sum())},
            "t02_false_neutral_from": {"Olumsuz": int(((y_val == 0) & (pred == 1)).sum()),
                                       "Olumlu": int(((y_val == 2) & (pred == 1)).sum())},
        },
        "calibration": calib,
        "posthoc_logit_adjustment": posthoc,
        "representation": rep,
        "learning_curves": learning_summary(),
    }
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    progress(f"Yazıldı: {OUTPUT_JSON}")
    return report


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
