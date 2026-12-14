"""G72 — model tamamlayıcılığı ve hata analizi (eğitim yok; kayıtlı tahminler).

- Her model için dev'de uydurulan sınıf ofsetleriyle karar verilir (T02 protokolü).
- Dilimler etiket kullanmaz: kısa/uzun, olumsuzlama, karşıtlık, karışık duygu göstergesi, emoji, ürün+kargo birlikte,
  düşük güven (T02), modeller arası anlaşmazlık.
- Hata korelasyonu: hata göstergeleri arasındaki Pearson (phi) korelasyonu.
- Kâhin ("herhangi bir model doğru") YALNIZ teşhistir; gerçek bir model başarımı ya da mutlak üst sınır değildir.
- Dilim analizi dev'de (tasarım kararı için) ve validation'da (yalnız teşhis) ayrı raporlanır. Test kullanılmaz.
"""

from __future__ import annotations

import importlib.util
import json
import re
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

FIG = X.OUT / "grafikler"
OUT = X.OUT / "g72_tamamlayicilik.json"
CLS = ("Olumsuz", "Nötr", "Olumlu")
KARGO = re.compile(r"kargo|teslim|paketle|kurye|gönderi", re.I)
URUN = re.compile(r"ürün|kalite|kumaş|beden|malzeme|renk|güzel|kötü|tavsiye", re.I)


def _g73():
    spec = importlib.util.spec_from_file_location("g73", config.PROJECT_ROOT / "scripts" / "g73_g75_meta_deneyler.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g73"] = mod
    spec.loader.exec_module(mod)
    return mod


def slices(df: pd.DataFrame, ling: pd.DataFrame, conf_t02: np.ndarray, disagree: np.ndarray) -> dict[str, np.ndarray]:
    t = df["cased_masked"].astype(str)
    neg = (ling["neg_word"] + ling["neg_suffix"]).to_numpy() > 0
    con = ling["contrast"].to_numpy() > 0
    return {
        "tümü": np.ones(len(df), bool),
        "kısa (≤5 sözcük)": ling["len_word"].to_numpy() <= 5,
        "uzun (≥30 sözcük)": ling["len_word"].to_numpy() >= 30,
        "olumsuzlama": neg,
        "karşıtlık bağlacı": con,
        "karışık duygu göstergesi (karşıtlık+olumsuzlama)": con & neg,
        "emoji": ling["emoji"].to_numpy() > 0,
        "ürün ve kargo birlikte": t.str.contains(KARGO).to_numpy() & t.str.contains(URUN).to_numpy(),
        "düşük güven (T02 maks. olasılık < 0,6)": conf_t02 < 0.6,
        "modeller arası anlaşmazlık": disagree,
    }


def slice_table(y, preds, sl):
    rows = []
    for s, m in sl.items():
        if m.sum() < 30:
            continue
        row = {"dilim": s, "n": int(m.sum()), "Nötr_payı": round(float((y[m] == 1).mean()), 3)}
        for k, p in preds.items():
            row[k] = round(float(decision.macro_f1(y[m], p[m])), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> dict:
    g = _g73()
    F, dev, val, M, three, ling = g.load_inputs()
    y = {"dev": dev["label_id"].to_numpy(), "val": val["label_id"].to_numpy()}
    models = [m for m in three]
    preds, offsets = {"dev": {}, "val": {}}, {}
    for m in models:
        pd_, pv = np.exp(M[m][0]), np.exp(M[m][1])
        b = np.array(decision.fit_offsets(pd_, y["dev"])["offsets"])
        offsets[m] = b.tolist()
        preds["dev"][m] = decision.apply_offsets(pd_, b)
        preds["val"][m] = decision.apply_offsets(pv, b)
    out: dict = {"modeller": models, "not": "kâhin yalnız teşhistir; dilimler etiket kullanmaz; test yok"}
    tf = [m for m in models if m != "LEX"]
    for part in ("dev", "val"):
        yy = y[part]
        P = preds[part]
        i = 0 if part == "dev" else 1
        dis = np.array([len(set(v)) > 1 for v in zip(*[P[m] for m in tf])])
        sl = slices(F[part], ling[part], np.exp(M["T02"][i]).max(1), dis)
        tab = slice_table(yy, P, sl)
        out[f"dilim_{part}"] = tab.to_dict(orient="records")
        err = np.column_stack([P[m] != yy for m in models]).astype(float)
        corr = np.corrcoef(err.T)
        out[f"hata_korelasyonu_{part}"] = pd.DataFrame(corr, index=models, columns=models).round(3).to_dict()
        # sınıf bazında tamamlayıcılık: T02 yanlış iken modelin doğru olduğu pay
        comp = {}
        for c, cn in enumerate(CLS):
            mc = yy == c
            t02_wrong = mc & (P["T02"] != yy)
            comp[cn] = {m: round(float((P[m][t02_wrong] == c).mean()), 3) for m in models if m != "T02"}
            comp[cn]["T02_yanlış_sayısı"] = int(t02_wrong.sum())
        out[f"T02_yanlışken_doğru_payı_{part}"] = comp
        any_ok = np.zeros(len(yy), bool)
        all_wrong = np.ones(len(yy), bool)
        for m in models:
            any_ok |= P[m] == yy
            all_wrong &= P[m] != yy
        out[f"kâhin_teşhis_{part}"] = {
            "herhangi_biri_doğru_duyarlılık": {cn: round(float(any_ok[yy == c].mean()), 4) for c, cn in enumerate(CLS)},
            "hepsi_yanlış_pay": {cn: round(float(all_wrong[yy == c].mean()), 4) for c, cn in enumerate(CLS)},
            "hepsi_yanlış_sayı": int(all_wrong.sum())}
        if part == "val":
            # ortak hataların karışıklık yönü (hepsi yanlışken çoğunluk tahmini)
            maj = np.array([np.bincount(v, minlength=3).argmax() for v in zip(*[P[m] for m in models])])
            cm = LM.confusion_matrix(yy[all_wrong], maj[all_wrong], labels=[0, 1, 2]) if hasattr(LM, "confusion_matrix") \
                else pd.crosstab(yy[all_wrong], maj[all_wrong]).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0).to_numpy()
            out["ortak_hata_yönü_val"] = np.asarray(cm).tolist()
            _figs(corr, models, tab, out)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(pd.DataFrame(out["dilim_dev"]).to_string())
    print(json.dumps({k: out[k] for k in ("kâhin_teşhis_dev", "kâhin_teşhis_val", "ortak_hata_yönü_val")},
                     ensure_ascii=False))
    return out


def _figs(corr, models, tab, out):
    from sentimenttr.visual_style import apply_matplotlib_style as apply_style

    apply_style()
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(models)), models, rotation=45, ha="right")
    ax.set_yticks(range(len(models)), models)
    for i in range(len(models)):
        for j in range(len(models)):
            ax.text(j, i, f"{corr[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=8,
                    color="white" if corr[i, j] > 0.6 else "#222")
    fig.colorbar(im, ax=ax, shrink=0.8, label="hata göstergesi korelasyonu")
    ax.set_title("G72 · Model hata örtüşmesi (validation, teşhis)")
    fig.tight_layout()
    fig.savefig(FIG / "g72_hata_korelasyonu.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
