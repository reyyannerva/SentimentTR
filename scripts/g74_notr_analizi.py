"""G74 — Nötr sınıfının Precision/Recall ayrıştırması, Nötr eşik eğrileri ve G73 ölçekleme ablasyonu.

- Eğriler YALNIZ dev çapraz uydurma olasılıklarıyla çizilir (seçim verisi). Validation değeri yalnız dev'de seçilen
  çalışma noktasında, teşhis için raporlanır; validation'da eşik seçilmez. Test kullanılmaz.
- Taban oranı hesabı: Olumlu sınıfı Nötr'ün ≈18 katı olduğundan, Olumlu kayıtların küçük bir yüzdesinin Nötr'e
  kayması Nötr Precision'ını sert biçimde düşürür. Bu, Precision tavanını ölçülen hata oranlarından türetir.
- Ablasyon: M1'in M0'dan düşük çıkması özellik mi yoksa standartlaştırma etkisi mi? (ölçekli BASE, ölçeksiz META)
"""

from __future__ import annotations

import importlib.util
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sentimenttr import config  # noqa: E402
from sentimenttr.datacentric import birlestirme as B  # noqa: E402
from sentimenttr.datacentric import deney as X  # noqa: E402
from sentimenttr.datacentric import meta as MT  # noqa: E402
from sentimenttr.lab import decision  # noqa: E402
from sentimenttr.transfer.data import dev_folds  # noqa: E402

PRED = config.PROJECT_ROOT / "artifacts" / "evaluation" / "datacentric"
OUT = X.OUT / "g74_notr_analizi.json"
FIG = X.OUT / "grafikler"


def _g73():
    spec = importlib.util.spec_from_file_location("g73", config.PROJECT_ROOT / "scripts" / "g73_g75_meta_deneyler.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g73"] = mod
    spec.loader.exec_module(mod)
    return mod


def prf(y, pred, c=1):
    tp = int(((pred == c) & (y == c)).sum())
    p = tp / max(1, int((pred == c).sum()))
    r = tp / max(1, int((y == c).sum()))
    return p, r, 2 * p * r / max(1e-12, p + r)


def curve(p, y, b):
    rows = []
    for d in np.round(np.arange(-2.0, 2.01, 0.1), 2):
        bb = b.copy()
        bb[1] += d
        pred = decision.apply_offsets(p, bb)
        P, R, F = prf(y, pred)
        f = [prf(y, pred, c)[2] for c in range(3)]
        rows.append({"nötr_ofset_kayması": float(d), "precision_Nötr": round(P, 4), "recall_Nötr": round(R, 4),
                     "f1_Nötr": round(F, 4), "macro_f1": round(float(np.mean(f)), 4), "min_f1": round(min(f), 4)})
    return rows


def main() -> dict:
    g = _g73()
    F, dev, val, M, three, ling = g.load_inputs()
    y_dev, y_val = dev["label_id"].to_numpy(), val["label_id"].to_numpy()
    g_dev = dev["group"].to_numpy()
    cands = {"T02": (np.exp(M["T02"][0]), np.exp(M["T02"][1])),
             "M0_G70_yigin": (np.load(PRED / "g73_M0_dev.npy").astype(float), np.load(PRED / "g73_M0_val.npy").astype(float)),
             "M5_anlasmazlik_kapili": (np.load(PRED / "g73_M5_dev.npy").astype(float), np.load(PRED / "g73_M5_val.npy").astype(float))}
    out: dict = {"not": "eğriler dev çapraz uydurma; val yalnız dev'de seçilen noktada; test yok"}
    from sentimenttr.visual_style import apply_matplotlib_style

    apply_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for name, (pd_, pv) in cands.items():
        b = np.array(decision.fit_offsets(pd_, y_dev)["offsets"])
        cv = curve(pd_, y_dev, b)
        best = max(cv, key=lambda r: r["macro_f1"])
        pred_v = decision.apply_offsets(pv, b)
        Pv, Rv, Fv = prf(y_val, pred_v)
        cm = np.array([[int(((y_val == i) & (pred_v == j)).sum()) for j in range(3)] for i in range(3)])
        out[name] = {"dev_eğrisi": cv, "dev_en_iyi_nokta": best, "dev_ofsetleri": b.round(3).tolist(),
                     "val_dev_ofsetiyle": {"precision_Nötr": round(Pv, 4), "recall_Nötr": round(Rv, 4), "f1_Nötr": round(Fv, 4)},
                     "val_karışıklık": cm.tolist(),
                     "nötr_yanlış_pozitif_kaynağı_val": {"Olumsuz": int(cm[0, 1]), "Olumlu": int(cm[2, 1])},
                     "nötr_kaçırılan_hedefi_val": {"Olumsuz": int(cm[1, 0]), "Olumlu": int(cm[1, 2])}}
        axes[0].plot([r["recall_Nötr"] for r in cv], [r["precision_Nötr"] for r in cv], marker=".", label=name)
        axes[1].plot([r["nötr_ofset_kayması"] for r in cv], [r["macro_f1"] for r in cv], label=name)
    # taban oranı: T02 val'de Olumlu→Nötr oranı ve Nötr recall ile ulaşılabilir Precision
    cm = np.array(out["M0_G70_yigin"]["val_karışıklık"])
    n_neu, n_pos = cm[1].sum(), cm[2].sum()
    fpr_pos = cm[2, 1] / n_pos
    out["taban_oranı"] = {
        "Olumlu/Nötr_oranı_val": round(n_pos / n_neu, 2), "Olumlu→Nötr_oranı_M0_val": round(float(fpr_pos), 4),
        "yorum": "Olumlu kayıtların yalnız %{:.1f}'i Nötr'e kaysa bile bu {} yanlış pozitif eder; Nötr'ün doğru "
                 "pozitif sayısı {}. Recall 0,80'e çıksa ve Olumlu→Nötr oranı aynı kalsa Precision ≈ {:.2f} olurdu."
        .format(100 * fpr_pos, int(cm[2, 1]), int(cm[1, 1]),
                0.8 * n_neu / (0.8 * n_neu + cm[2, 1] + cm[0, 1]))}
    axes[0].set_xlabel("Nötr Recall (dev, çapraz uydurma)")
    axes[0].set_ylabel("Nötr Precision")
    axes[0].set_title("Nötr Precision–Recall (Nötr ofseti kaydırılarak)")
    axes[1].axvline(0, color="#999", lw=0.8, ls="--")
    axes[1].set_xlabel("Nötr ofsetinin dev-seçimli değerden kayması")
    axes[1].set_ylabel("Macro-F1 (dev)")
    axes[1].set_title("Nötr eşiği – Macro-F1 ödünleşimi")
    for a in axes:
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.suptitle("G74 · Nötr sınıfı eşik analizi (yalnız dev)")
    fig.tight_layout()
    fig.savefig(FIG / "g74_notr_pr_egrisi.png", dpi=150)
    plt.close(fig)
    # ---- ölçekleme ablasyonu (yalnız dev; seçim yapılmaz, açıklama içindir)
    S, _ = g.build_sets(M, three, ling)
    outer = B.group_folds(g_dev, 5, "outer")
    folds = dev_folds(g_dev)
    abl = {}
    for lab, feat, scaled in (("BASE ölçeksiz (M0)", "BASE", False), ("BASE ölçekli", "BASE", True),
                              ("META ölçeksiz", "META", False), ("META ölçekli (M1)", "META", True)):
        best = None
        for C in (0.01, 0.03, 0.1, 0.3, 1.0):
            fit = MT.lr_fit(C) if scaled else (lambda C: (lambda Xa, ya, w=None: B._lr(C).fit(Xa, ya)))(C)
            p = MT.crossfit(S[feat]["dev"], y_dev, outer, fit, MT.proba_apply)
            from sentimenttr.transfer import evaluation as E
            sc = E.crossfit_offset_score(p, y_dev, folds, grid=decision.OFFSET_GRID)
            if best is None or sc > best[1]:
                best = (C, sc)
        abl[lab] = {"C": best[0], "dev_cf_macro_f1_dış_katta_en_iyi_C": round(best[1], 4)}
    out["ölçekleme_ablasyonu_dev"] = {"uyarı": "C dış katlarda seçildiği için iyimserdir; yalnız göreli karşılaştırma",
                                      **abl}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for k in cands:
        print(k, out[k]["dev_en_iyi_nokta"], out[k]["val_dev_ofsetiyle"], out[k]["nötr_yanlış_pozitif_kaynağı_val"],
              out[k]["nötr_kaçırılan_hedefi_val"])
    print(out["taban_oranı"])
    print(out["ölçekleme_ablasyonu_dev"])
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
