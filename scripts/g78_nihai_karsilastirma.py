"""G78 — nihai model karşılaştırması (validation), sınıf metrikleri, güven aralıkları, terfi denetimi ve grafikler.

- Bütün adaylar AYNI validation kümesinde, dev'de uydurulan ofsetlerle karşılaştırılır.
- T02'nin bağımsız test sonucu yalnız ayrı bir satırda, `bölüm = test` olarak verilir; validation ile aynı tabloda
  sıralanmaz ve aynı eğri üzerinde çizilmez. Yeni adaylar testte DEĞERLENDİRİLMEDİ (sahip onayı gerekir).
- Terfi kuralı G57'deki ile aynıdır (``transfer.evaluation.promotion``): bootstrap+Holm anlamlılığı, hiçbir sınıfta
  > 0,02 F1 düşüşü yok, Nötr Precision düşüşü sınırlı, dev ile tutarlılık. Kural gevşetilmedi.
"""

from __future__ import annotations

import importlib.util
import json
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sentimenttr import config  # noqa: E402
from sentimenttr.datacentric import deney as X  # noqa: E402
from sentimenttr.lab import decision  # noqa: E402
from sentimenttr.lab import metrics as LM  # noqa: E402
from sentimenttr.transfer import evaluation as E  # noqa: E402
from sentimenttr.transfer.data import dev_folds  # noqa: E402
from sentimenttr.visual_style import SENTIMENT_COLORS, apply_matplotlib_style  # noqa: E402

ROOT = config.PROJECT_ROOT
PRED = ROOT / "artifacts" / "evaluation" / "datacentric"
FE = ROOT / "reports" / "final_evidence"
FIG = ROOT / "reports" / "figures" / "final_g78"
OUT = X.OUT / "g78_nihai_secim.json"
CLS = ("Olumsuz", "Nötr", "Olumlu")

# Maliyet bilgisi: ölçülen (G28: T02 CPU tek yorum 21 ms) ve parametre oranına dayalı TAHMİN.
# Göreli maliyet = BERT-base (110M) ileri geçişine oran; XLM-R large ≈ 560M, Qwen3-0.6B ≈ 600M (yaklaşık, belgelerden).
COST = {
    "T02": ("BERTurk-base, ağırlıklı CE", 0.44, 1.0, "bilinmiyor (Colab; süre kaydı yok)"),
    "G21-R43": ("BERTurk-base, tohum 43", 0.44, 1.0, "283 dk (CPU)"),
    "G21-R44": ("BERTurk-base, tohum 44", 0.44, 1.0, "250 dk (CPU)"),
    "G21-MT": ("BERTurk-base, 3+5 çok görevli", 0.44, 1.0, "280 dk (CPU)"),
    "K1b": ("Qwen3-0.6B + LoRA", 1.2, 5.5, "44,2 dk (GPU)"),
    "K2": ("BERTurk-base + TAPT", 0.21, 1.0, "14,1 dk (GPU)"),
    "K2-S43": ("BERTurk-base + TAPT, tohum 43", 0.21, 1.0, "13,0 dk (GPU)"),
    "K3": ("XLM-R large", 1.1, 5.1, "46,6 dk (GPU)"),
    "LEX": ("TF-IDF + LR (P4)", 0.05, 0.0, "≈1 dk (CPU)"),
}
STACK_COST = sum(v[2] for v in COST.values())


def _g73():
    spec = importlib.util.spec_from_file_location("g73", ROOT / "scripts" / "g73_g75_meta_deneyler.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g73"] = mod
    spec.loader.exec_module(mod)
    return mod


def boot_ci(y, pred, groups, reps=1000, seed=42):
    """Grup-farkında bootstrap: Macro-F1 ve sınıf F1 için %95 aralık."""
    rng = np.random.default_rng(seed)
    members = LM.group_members(groups)
    vals = {"macro_f1": [], **{f"f1_{c}": [] for c in CLS}}
    for _ in range(reps):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        yy, pp = y[idx], pred[idx]
        f = [_f1(yy, pp, c) for c in range(3)]
        vals["macro_f1"].append(np.mean(f))
        for c, cn in enumerate(CLS):
            vals[f"f1_{cn}"].append(f[c])
    return {k: [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)] for k, v in vals.items()}


def _f1(y, p, c):
    tp = ((p == c) & (y == c)).sum()
    d = (p == c).sum() + (y == c).sum()
    return 2 * tp / d if d else 0.0


def main() -> dict:
    g = _g73()
    F, dev, val, M, three, ling = g.load_inputs()
    y_dev, y_val = dev["label_id"].to_numpy(), val["label_id"].to_numpy()
    g_val = val["group"].to_numpy()
    folds = dev_folds(dev["group"].to_numpy())
    meta = json.loads((X.OUT / "g73_g75_meta.json").read_text(encoding="utf-8"))
    cands: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
    for m in three:
        cands[m] = (np.exp(M[m][0]), np.exp(M[m][1]), "tek model")
    for k in ("M0_G70_yigin", "M9_olceksiz_yigin+belirsizlik", "M5_anlasmazlik_kapili_uzmanlar",
              "M4_sinifa_ozel_kisitli_fuzyon"):
        tag = k.split("_")[0]
        cands[k] = (np.load(PRED / f"g73_{tag}_dev.npy").astype(float), np.load(PRED / f"g73_{tag}_val.npy").astype(float),
                    "üst-düzey birleştirici (9 model + MT5)" if k != "M4_sinifa_ozel_kisitli_fuzyon" else "kısıtlı füzyon (9 model)")
    rows, cls_rows, full, preds = [], [], {}, {}
    for name, (pd_, pv, kind) in cands.items():
        ev = E.evaluate_model(X.logp(pd_), y_dev, folds, X.logp(pv), y_val)
        b = np.array(ev["offsets"])
        pred = decision.apply_offsets(pv, b)
        rep = ev["val_offset_full"]
        preds[name] = pred
        ci = boot_ci(y_val, pred, g_val)
        full[name] = {"dev_cf": ev["dev_crossfit"], "val": E.short(rep), "ci95": ci,
                      "confusion": rep["confusion_matrix"], "offsets": ev["offsets"]}
        c = COST.get(name)
        rows.append({
            "model": name, "tür": kind, "bölüm": "validation", "n": rep["n"],
            "dev_cf_macro_f1": ev["dev_crossfit"]["macro_f1"],
            "accuracy": round(rep["accuracy"], 4), "macro_f1": round(rep["macro_f1"], 4),
            "macro_f1_ci95": f"[{ci['macro_f1'][0]}; {ci['macro_f1'][1]}]",
            "weighted_f1": round(rep["weighted_f1"], 4), "macro_precision": round(rep["macro_precision"], 4),
            "macro_recall": round(rep["macro_recall"], 4), "balanced_accuracy": round(rep["balanced_accuracy"], 4),
            "macro_pr_auc": round(rep["macro_pr_auc"], 4), "ece": round(rep["ece"], 4), "nll": round(rep["nll"], 4),
            "boyut_gb": c[1] if c else round(sum(v[1] for v in COST.values()), 2),
            "göreli_çıkarım_maliyeti_BERTbase": c[2] if c else round(STACK_COST, 1),
            "tahmini_tek_yorum_ms_CPU": round(21.0 * (c[2] if c else STACK_COST), 0) if (c is None or c[2]) else 1,
            "eğitim_süresi": c[3] if c else "üyeler + meta < 1 dk (CPU)",
        })
        for i, cn in enumerate(CLS):
            cls_rows.append({"model": name, "bölüm": "validation", "sınıf": cn, "precision": round(rep[f"precision_{cn}"], 4),
                             "recall": round(rep[f"recall_{cn}"], 4), "f1": round(rep[f"f1_{cn}"], 4),
                             "f1_ci95": f"[{ci[f'f1_{cn}'][0]}; {ci[f'f1_{cn}'][1]}]", "pr_auc": round(rep[f"pr_auc_{cn}"], 4),
                             "destek": rep[f"support_{cn}"]})
    # T02 bağımsız test (G10; yalnız ayrı satır)
    t = json.loads((ROOT / "reports/metrics/final_test_evaluation.json").read_text(encoding="utf-8"))["final_model"]
    tci = json.loads((ROOT / "reports/metrics/final_test_evaluation.json").read_text(encoding="utf-8"))["final_model"]["bootstrap_ci95"]
    rows.append({"model": "T02", "tür": "üretim modeli (dondurulmuş)", "bölüm": "test (G10, bir kez)", "n": 15946,
                 "dev_cf_macro_f1": None, "accuracy": round(t["accuracy"], 4), "macro_f1": round(t["macro_f1"], 4),
                 "macro_f1_ci95": f"[{tci['macro_f1'][0]}; {tci['macro_f1'][1]}]", "weighted_f1": round(t["weighted_f1"], 4),
                 "macro_precision": round(t["macro_precision"], 4), "macro_recall": round(t["macro_recall"], 4),
                 "balanced_accuracy": round(t["balanced_accuracy"], 4), "macro_pr_auc": None, "ece": None, "nll": None,
                 "boyut_gb": 0.44, "göreli_çıkarım_maliyeti_BERTbase": 1.0, "tahmini_tek_yorum_ms_CPU": 21.0,
                 "eğitim_süresi": COST["T02"][3]})
    for cn in CLS:
        pc = t["per_class"][cn]
        cls_rows.append({"model": "T02", "bölüm": "test (G10, bir kez)", "sınıf": cn, "precision": round(pc["precision"], 4),
                         "recall": round(pc["recall"], 4), "f1": round(pc["f1"], 4),
                         "f1_ci95": f"[{tci[f'f1_{cn}'][0]}; {tci[f'f1_{cn}'][1]}]" if f"f1_{cn}" in tci else "",
                         "pr_auc": None, "destek": pc["support"]})
    tab = pd.DataFrame(rows)
    FE.mkdir(parents=True, exist_ok=True)
    tab.to_csv(FE / "nihai_model_karsilastirmasi.csv", index=False, encoding="utf-8")
    pd.DataFrame(cls_rows).to_csv(FE / "nihai_sinif_metrikleri.csv", index=False, encoding="utf-8")
    # terfi denetimi (kural gevşetilmedi); Holm ailesi G73 ile aynı (10 aday) — değerler G73 JSON'undan
    promo = {}
    ref_val, ref_dev = full["T02"]["val"], full["T02"]["dev_cf"]["macro_f1"]
    for k in ("M9_olceksiz_yigin+belirsizlik", "M0_G70_yigin", "M5_anlasmazlik_kapili_uzmanlar"):
        b = meta["adaylar"][k]["vs_T02"]
        boot = {"ci95": b["ci95"], "p_holm": b["p_holm"]}
        promo[k] = E.promotion(full[k]["val"], ref_val, boot, full[k]["dev_cf"]["macro_f1"], ref_dev)
        promo[k]["vs_T02"] = b
    out = {"not": "validation karşılaştırması; ofsetler dev'de; yeni adaylar testte değerlendirilmedi",
           "adaylar": full, "terfi_denetimi": promo,
           "karar": "T02 korunur" if not any(v["eligible"] for v in promo.values()) else "terfi adayı var — sahip onayı",
           "maliyet_notu": "çıkarım süresi T02 için ölçülmüştür (G28, 21 ms); diğerleri parametre oranına dayalı TAHMİNDİR"}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    _figs(tab, pd.DataFrame(cls_rows), full)
    print(tab[["model", "bölüm", "dev_cf_macro_f1", "accuracy", "macro_f1", "macro_f1_ci95", "macro_recall"]].to_string())
    print(json.dumps({k: {"eligible": v["eligible"], **v["checks"]} for k, v in promo.items()}, ensure_ascii=False))
    return out


def _figs(tab, cls, full):
    apply_matplotlib_style()
    FIG.mkdir(parents=True, exist_ok=True)
    show = ["T02", "G21-R43", "K2", "K3", "K1b", "LEX", "M0_G70_yigin", "M9_olceksiz_yigin+belirsizlik"]
    short = {"M0_G70_yigin": "G70 yığın", "M9_olceksiz_yigin+belirsizlik": "M9 yığın+belirsizlik"}
    v = cls[(cls["bölüm"] == "validation") & cls["model"].isin(show)]
    # 1) sınıf bazlı P/R/F1
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=False)
    for ax, metric in zip(axes, ("precision", "recall", "f1")):
        w = 0.26
        x = np.arange(len(show))
        for j, cn in enumerate(CLS):
            vals = [float(v[(v["model"] == m) & (v["sınıf"] == cn)][metric].iloc[0]) for m in show]
            ax.bar(x + (j - 1) * w, vals, w, color=SENTIMENT_COLORS[cn], label=cn)
        ax.set_xticks(x, [short.get(m, m) for m in show], rotation=40, ha="right", fontsize=8)
        ax.set_title(f"Sınıf bazında {metric.capitalize()} (validation)")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "sinif_precision_recall_f1.png", dpi=150)
    plt.close(fig)
    # 2) güven aralıkları (validation Macro-F1)
    t = tab[tab["bölüm"] == "validation"].sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (_, r) in enumerate(t.iterrows()):
        lo, hi = full[r["model"]]["ci95"]["macro_f1"]
        ax.plot([lo, hi], [i, i], color="#1757ac", lw=2)
        ax.plot(r["macro_f1"], i, "o", color="#0e3d7e")
    ax.set_yticks(range(len(t)), [short.get(m, m) for m in t["model"]])
    ax.axvline(float(tab[(tab["model"] == "T02") & (tab["bölüm"] == "validation")]["macro_f1"].iloc[0]), ls="--",
               color="#999", lw=1, label="T02 (validation)")
    ax.set_xlabel("Macro-F1 (validation) ve %95 grup bootstrap aralığı")
    ax.set_title("G78 · Aday modellerin güven aralıkları")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "guven_araliklari.png", dpi=150)
    plt.close(fig)
    # 3) karışıklık matrisleri
    cm_models = ["T02", "M0_G70_yigin", "M9_olceksiz_yigin+belirsizlik"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, m in zip(axes, cm_models):
        cm = np.array(full[m]["confusion"], float)
        n = cm / cm.sum(1, keepdims=True)
        ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{int(cm[i, j])}\n{n[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=8,
                        color="white" if n[i, j] > 0.6 else "#222")
        ax.set_xticks(range(3), CLS)
        ax.set_yticks(range(3), CLS)
        ax.set_xlabel("tahmin")
        ax.set_ylabel("gerçek")
        ax.set_title(short.get(m, m) + " (validation)")
    fig.tight_layout()
    fig.savefig(FIG / "karisiklik_matrisleri.png", dpi=150)
    plt.close(fig)
    # 4) maliyet–başarım
    t = tab[tab["bölüm"] == "validation"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(t["göreli_çıkarım_maliyeti_BERTbase"].astype(float) + 0.05, t["macro_f1"], color="#2370cd")
    for _, r in t.iterrows():
        ax.annotate(short.get(r["model"], r["model"]), (float(r["göreli_çıkarım_maliyeti_BERTbase"]) + 0.05, r["macro_f1"]),
                    fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Göreli çıkarım maliyeti (BERT-base = 1; parametre oranına dayalı TAHMİN, log)")
    ax.set_ylabel("Macro-F1 (validation)")
    ax.set_title("G78 · Çıkarım maliyeti ve başarım")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "maliyet_basarim.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
