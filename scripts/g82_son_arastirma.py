"""G82 — İnsan doğrulaması temelli son performans araştırması (iki pilot deney ailesi; tam ince ayar YOK).

A ailesi — Bilgi damıtma (KD): M9 yığınının (9 öğretmen) dev üzerindeki çapraz uydurulmuş olasılıkları, donmuş T02
temsili (pooler, 768) üzerinde eğitilen tek bir öğrenci başlığa aktarılır. Öğrenci T02 ile aynı çıkarım maliyetindedir.
  * Öğretmen tahminleri yalnız dev ve validation'da vardır; fit için yoktur. Bu yüzden yumuşak hedef yalnız dev'e
    uygulanır. Fit sert etiketle kalır (sert + yumuşak birleşimi).
  * Kontroller: A0 (yalnız fit, sert) ve A1 (fit + dev, sert) — "daha fazla veri" etkisini damıtmadan ayırır.
  * Validation etiketi hiçbir zaman hedef değildir. Dev çapraz uydurmasında tahmin edilen kat eğitimden çıkarılır.

B ailesi — Cümle / karşıtlık bağlacı düzeyinde duygu birleştirme: metin cümle sonlarından ve karşıtlık bağlaçlarından
(ama, fakat, ancak, lakin, ne var ki, yine de, gerçi, oysa, halbuki, buna rağmen, "-e rağmen") parçalara ayrılır;
her parça dağıtımdaki T02 ile YALNIZ ÇIKARIMLA puanlanır. Parça özetleri (ilk/son parça, sınıf başına en yüksek/en düşük
olasılık, kutup çatışması) dev'de çapraz uydurulan doğrusal birleştiriciye girer.
  * Kontrol: B0 (yalnız T02 tam metin log-olasılığı; yeniden kalibrasyon etkisi).
  * B2: M9 özellikleri + parça özellikleri (topluluğa tamamlayıcı mı?).

Protokol (G73 ile aynı): dev'de 5 kat grup-ayrık dış çapraz uydurma, iç katlarda hiperparametre, ofsetler dev'de,
validation BİR KEZ, test YÜKLENMEZ. Eşleştirilmiş grup bootstrap (2000) + Holm. Validation çok kez kullanıldığı için
sonuçlar keşif niteliğindedir (seçim yanlılığı).

A60 insan etiketleri eğitimde KULLANILMAZ; yalnız sonradan teşhis amaçlı karşılaştırılır (A60 fit bölümündedir: T02 ve
A ailesi için örneklem-içi).

Kullanım:  python scripts/g82_son_arastirma.py [parca|deney|hepsi]
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentimenttr import config  # noqa: E402
from sentimenttr.datacentric import birlestirme as B  # noqa: E402
from sentimenttr.datacentric import deney as X  # noqa: E402
from sentimenttr.datacentric.veri import load_research_frames  # noqa: E402
from sentimenttr.lab import decision  # noqa: E402
from sentimenttr.transfer import evaluation as E  # noqa: E402
from sentimenttr.transfer.data import dev_folds  # noqa: E402

CACHE = ROOT / ".tmp" / "audit" / "g82"
EMB = ROOT / ".tmp" / "audit" / "emb"
PRED = ROOT / "artifacts" / "evaluation" / "datacentric"
T02 = ROOT / "artifacts" / "models" / "g092" / "T02"
OUT = ROOT / "reports" / "final_evidence" / "g82_son_arastirma.json"
LABELS = ROOT / "reports" / "manual_review" / "g64_etiketler_A60_oncelikli_inceleyen1.csv"
CLS = ("Olumsuz", "Nötr", "Olumlu")
MAX_LEN = 72
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)

# ------------------------------------------------------------------------------------------------ bölütleme

_SENT = re.compile(r"(?<=[.!?…])\s+|\n+")
_CON = re.compile(r"\s*,?\s*\b(?=(?:ama|fakat|ancak|lakin|ne var ki|yine de|gerçi|oysa|halbuki|buna rağmen)\b)", re.I)
_RAGMEN = re.compile(r"(?<=\brağmen)\s*,?\s+", re.I)


def segments(text: str) -> list[str]:
    """Cümle sonu ve karşıtlık bağlacından bölütleme. Bağlaç, izleyen parçada kalır. İki sözcükten kısa parçalar
    komşusuyla birleştirilir. Tek parçalı metin olduğu gibi döner."""
    raw = []
    for s in _SENT.split(str(text)):
        for c in _CON.split(s):
            for r in _RAGMEN.split(c):
                r = r.strip(" ,;")
                if r:
                    raw.append(r)
    out: list[str] = []
    for s in raw:
        if out and len(s.split()) < 2:
            out[-1] += " " + s
        else:
            out.append(s)
    if len(out) > 1 and len(out[0].split()) < 2:
        out[1] = out[0] + " " + out[1]
        out = out[1:]
    return out or [str(text)]


def score_segments(parts: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Dağıtımdaki T02 ile yalnız çıkarım (ağırlıklar yalnız okunur)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok_dir = T02 / "tokenizer" if (T02 / "tokenizer").exists() else T02 / "model"
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(T02 / "model"), use_safetensors=True).eval()
    out = {}
    for name, texts in parts.items():
        order = np.argsort([len(t) for t in texts], kind="stable")
        logits = np.zeros((len(texts), 3), dtype=np.float32)
        t0 = time.time()
        with torch.inference_mode():
            for s in range(0, len(order), 128):
                idx = order[s:s + 128]
                b = tok([texts[i] for i in idx], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
                logits[idx] = model(**b).logits.numpy()
        print(f"{name}: {len(texts)} parça, {time.time() - t0:.0f} sn", flush=True)
        out[name] = logits
    return out


def build_segments(F: dict[str, pd.DataFrame], a60_ids: list[str]) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    a60 = F["fit"].set_index("review_id").loc[a60_ids].reset_index()
    frames = {"dev": F["dev"], "val": F["val"], "a60": a60}
    texts, owners = {}, {}
    for k, df in frames.items():
        segs = [segments(t) for t in df["text"]]
        flat, own = [], []
        for i, s in enumerate(segs):
            if len(s) > 1:
                flat += s
                own += [i] * len(s)
        texts[k], owners[k] = flat, np.array(own, dtype=int)
    # hizalama denetimi: a60 tam metin logitleri, kaydedilmiş fit logitleriyle karşılaştırılır
    texts["a60_full"] = a60["text"].tolist()
    L = score_segments(texts)
    fit_logits = np.load(EMB / "t02_logits_fit.npy")
    pos = F["fit"].reset_index().set_index("review_id").loc[a60_ids, "index"].to_numpy()
    diff = float(np.abs(L["a60_full"] - fit_logits[pos]).max())
    for k in frames:
        np.save(CACHE / f"seg_logits_{k}.npy", L[k])
        np.save(CACHE / f"seg_owner_{k}.npy", owners[k])
    (CACHE / "parca_raporu.json").write_text(json.dumps(
        {k: {"kayit": len(frames[k]), "cok_parcali_kayit": int(len(np.unique(owners[k]))), "parca": len(texts[k])}
         for k in frames} | {"a60_tam_metin_max_logit_farki": diff}, indent=1), encoding="utf-8")
    print("hizalama: a60 tam metin max |Δlogit| =", diff)


def lsm(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def segment_features(full_logits: np.ndarray, seg_logits: np.ndarray, owner: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Etiket kullanmayan parça özetleri. Tek parçalı kayıtta parça = tam metin, çatışma = 0."""
    n = len(full_logits)
    lp_full = lsm(full_logits.astype(np.float64))
    p_full = np.exp(lp_full)
    first, last = lp_full.copy(), lp_full.copy()
    pmax, pmin = p_full.copy(), p_full.copy()
    nseg = np.ones(n)
    lp_seg = lsm(seg_logits.astype(np.float64)) if len(seg_logits) else seg_logits
    for i in np.unique(owner):
        rows = lp_seg[owner == i]
        first[i], last[i] = rows[0], rows[-1]
        p = np.exp(rows)
        pmax[i], pmin[i] = p.max(0), p.min(0)
        nseg[i] = len(rows)
    conflict = pmax[:, 0] * pmax[:, 2]  # bir parça olumsuz, bir parça olumlu
    flip = (first.argmax(1) != last.argmax(1)).astype(float)
    feats = np.column_stack([first, last, pmax, pmin, conflict, flip, np.log(nseg), (nseg > 1).astype(float)])
    names = ([f"ilk_{c}" for c in CLS] + [f"son_{c}" for c in CLS] + [f"maks_{c}" for c in CLS]
             + [f"min_{c}" for c in CLS] + ["catisma", "ilk_son_farkli", "log_parca", "cok_parcali"])
    return feats, names


# ------------------------------------------------------------------------------------------------ öğrenci (A)

def train_head(Xtr, T, w, hidden: int, seed: int = 42, epochs: int = 12, lr: float = 2e-3, wd: float = 1e-4):
    """Donmuş temsil üzerinde başlık: ağırlıklı yumuşak çapraz entropi. Sert etiket = tek-sıcak hedef."""
    import torch

    torch.manual_seed(seed)
    d = Xtr.shape[1]
    net = (torch.nn.Linear(d, 3) if hidden == 0 else
           torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1),
                               torch.nn.Linear(hidden, 3)))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Xt, Tt, wt = (torch.tensor(Xtr, dtype=torch.float32), torch.tensor(T, dtype=torch.float32),
                  torch.tensor(w, dtype=torch.float32))
    g = torch.Generator().manual_seed(seed)
    n = len(Xt)
    steps = epochs * ((n + 1023) // 1024)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, 1024):
            i = perm[s:s + 1024]
            logp = torch.log_softmax(net(Xt[i]), 1)
            loss = -((Tt[i] * logp).sum(1) * wt[i]).sum() / wt[i].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    return net


def head_proba(net, Xa) -> np.ndarray:
    import torch

    with torch.inference_mode():
        return torch.softmax(net(torch.tensor(Xa, dtype=torch.float32)), 1).numpy().astype(np.float64)


def soften(p: np.ndarray, T: float) -> np.ndarray:
    q = np.power(np.clip(p, 1e-9, 1), 1.0 / T)
    return q / q.sum(1, keepdims=True)


def dev_targets(kind: str, y: np.ndarray, teacher: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dev kayıtları için hedef ve örnek ağırlığı (ağırlık: hedefin beklenen T02 sınıf ağırlığı)."""
    hard = np.eye(3)[y]
    if kind == "sert":
        T = hard
    elif kind == "kd":
        T = teacher
    elif kind == "kd_T2":
        T = soften(teacher, 2.0)
    elif kind == "kd_sert_karisim":
        T = 0.5 * hard + 0.5 * teacher
    elif kind == "sinif_duyarli_kd":
        # Yalnız Nötr sınırına dokunan kayıtlarda (etiket ya da öğretmen Nötr) yumuşak bilgi; diğerlerinde sert etiket
        nb = (y == 1) | (teacher.argmax(1) == 1)
        T = np.where(nb[:, None], 0.5 * hard + 0.5 * teacher, hard)
    else:
        raise ValueError(kind)
    return T, T @ X.CLASS_W


def run_student(cfg: dict, Zfit, yfit, Zdev, ydev, Zval, Zextra, teacher_dev, outer):
    mu, sd = Zfit.mean(0), Zfit.std(0) + 1e-6
    zf, zd, zv, ze = ((Z - mu) / sd for Z in (Zfit, Zdev, Zval, Zextra))
    Tf, wf = np.eye(3)[yfit], X.CLASS_W[yfit]
    if cfg["dev"] is None:
        net = train_head(zf, Tf, wf, cfg["gizli"])
        return head_proba(net, zd), head_proba(net, zv), head_proba(net, ze)
    Td, wd = dev_targets(cfg["dev"], ydev, teacher_dev)
    p_dev = np.zeros((len(ydev), 3))
    for k in np.unique(outer):
        tr = outer != k
        net = train_head(np.vstack([zf, zd[tr]]), np.vstack([Tf, Td[tr]]), np.concatenate([wf, wd[tr]]), cfg["gizli"])
        p_dev[~tr] = head_proba(net, zd[~tr])
    net = train_head(np.vstack([zf, zd]), np.vstack([Tf, Td]), np.concatenate([wf, wd]), cfg["gizli"])
    return p_dev, head_proba(net, zv), head_proba(net, ze)


# ------------------------------------------------------------------------------------------------ ana akış

FIG = ROOT / "reports" / "figures" / "final_g82"
DISPLAY = {"A0_fit_sert_dogrusal": "A0 kontrol: fit, sert etiket (doğrusal)",
           "A1_fit+dev_sert_dogrusal": "A1 kontrol: fit + dev, sert etiket",
           "A2_KD_M9_dogrusal": "A2 damıtma: M9 yumuşak hedef",
           "A3_KD_M9_T2_dogrusal": "A3 damıtma: yumuşatılmış hedef (T = 2)",
           "A4_KD_sert+yumusak_dogrusal": "A4 damıtma: sert + yumuşak karışım",
           "A5_sinif_duyarli_KD_dogrusal": "A5 sınıf duyarlı damıtma (Nötr sınırı)",
           "A6_fit+dev_sert_MLP": "A6 kontrol: MLP, sert etiket",
           "A7_KD_M9_MLP": "A7 damıtma: MLP öğrenci",
           "B0_T02_yeniden_kalibrasyon": "B0 kontrol: T02 yeniden kalibrasyon",
           "B1_T02+parca_ozellikleri": "B1 T02 + cümle/karşıtlık parçaları",
           "B2_M9+parca_ozellikleri": "B2 M9 + cümle/karşıtlık parçaları"}


def figure(res: dict) -> None:
    """Validation Macro-F1 farkı (aday − T02), eşleştirilmiş grup bootstrap %95 GA. Tek seri: tek renk, gösterge yok."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    FIG.mkdir(parents=True, exist_ok=True)
    names = [k for k in res if "vs_T02" in res[k]][::-1]
    d = [res[k]["vs_T02"]["fark"] for k in names]
    lo = [res[k]["vs_T02"]["ga95"][0] for k in names]
    hi = [res[k]["vs_T02"]["ga95"][1] for k in names]
    ink, muted, mark = "#1f2328", "#6e7781", "#2f5f98"
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=300)
    y = np.arange(len(names))
    ax.hlines(y, lo, hi, color=mark, lw=2)
    ax.plot(d, y, "o", color=mark, ms=7, mec="white", mew=1.5)
    ax.axvline(0, color=muted, lw=1)
    ax.axvline(0.01, color=muted, lw=1, ls=(0, (3, 3)))
    ax.text(0.0103, len(names) - 0.55, "terfi eşiği +0,01", color=muted, fontsize=8, va="center")
    ax.set_yticks(y, [DISPLAY.get(n, n) for n in names], fontsize=8.5, color=ink)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else f"{v:+.3f}".replace(".", ",")))
    ax.set_xlabel("Validation Macro-F1 farkı (aday − T02), %95 grup bootstrap GA", color=ink, fontsize=9)
    ax.set_title("G82 pilot deneyleri: hiçbir aday T02'yi anlamlı biçimde geçmiyor", color=ink, fontsize=10.5, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(muted)
    ax.spines["bottom"].set_color(muted)
    ax.tick_params(colors=muted)
    ax.grid(axis="x", color="#d0d7de", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "g82_t02_farklari.png", facecolor="white")
    plt.close(fig)


def _g73():
    spec = importlib.util.spec_from_file_location("g73", ROOT / "scripts" / "g73_g75_meta_deneyler.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g73"] = mod
    spec.loader.exec_module(mod)
    return mod


def a60_frame(F) -> pd.DataFrame:
    lab = pd.read_csv(LABELS, encoding="utf-8-sig")
    fit = F["fit"].reset_index().rename(columns={"index": "fit_pos"}).set_index("review_id")
    lab["fit_pos"] = fit.loc[lab["review_id"], "fit_pos"].to_numpy()
    lab["star_label"] = fit.loc[lab["review_id"], "label_id"].to_numpy()
    lab["human"] = lab["dilsel_duygu"].map({c: i for i, c in enumerate(CLS)})
    return lab


def short(ev: dict) -> dict:
    v = ev["val_offset"]
    return {"dev_cf_macro_f1": round(ev["dev_cf"]["macro_f1"], 4), "dev_cf_f1_Nötr": round(ev["dev_cf"]["f1_Nötr"], 4),
            "val_macro_f1": round(v["macro_f1"], 4), "val_f1_Nötr": round(v["f1_Nötr"], 4),
            "val_f1_Olumsuz": round(v["f1_Olumsuz"], 4), "val_f1_Olumlu": round(v["f1_Olumlu"], 4),
            "val_precision_Nötr": round(v["precision_Nötr"], 4), "val_recall_Nötr": round(v["recall_Nötr"], 4),
            "val_balanced_accuracy": round(v.get("balanced_accuracy", float("nan")), 4)}


def human_agreement(pred: np.ndarray, human: np.ndarray) -> dict:
    from sklearn.metrics import cohen_kappa_score, f1_score

    m = ~np.isnan(human)
    h = human[m].astype(int)
    p = pred[m]
    return {"n": int(m.sum()), "uyum": round(float((p == h).mean()), 3),
            "kappa": round(float(cohen_kappa_score(h, p)), 3),
            "macro_f1": round(float(f1_score(h, p, average="macro", labels=[0, 1, 2], zero_division=0)), 3)}


def main() -> dict:
    t0 = time.time()
    F = load_research_frames()
    lab = a60_frame(F)
    if not (CACHE / "seg_logits_val.npy").exists():
        build_segments(F, lab["review_id"].tolist())
    g = _g73()
    _, dev, val, M, three, ling = g.load_inputs()
    S, _names = g.build_sets(M, three, ling)
    y_dev, y_val = dev["label_id"].to_numpy(), val["label_id"].to_numpy()
    g_dev, g_val = dev["group"].to_numpy(), val["group"].to_numpy()
    folds = dev_folds(g_dev)
    outer = B.group_folds(g_dev, 5, "outer")
    t02_dev, t02_val = np.load(T02 / "logits_dev.npy"), np.load(T02 / "logits_validation.npy")
    m9_dev, m9_val = np.load(PRED / "g73_M9_dev.npy").astype(np.float64), np.load(PRED / "g73_M9_val.npy").astype(np.float64)
    m9_dev /= m9_dev.sum(1, keepdims=True)
    m9_val /= m9_val.sum(1, keepdims=True)

    res, preds, a60_pred = {}, {}, {}
    ref = X.val_eval(np.exp(lsm(t02_dev)), y_dev, folds, np.exp(lsm(t02_val)), y_val)
    ref_m9 = X.val_eval(m9_dev, y_dev, folds, m9_val, y_val)
    res["T02 (referans)"] = {**short(ref), "aile": "referans"}
    res["M9 (öğretmen)"] = {**short(ref_m9), "aile": "referans"}
    ref_pred, m9_pred = ref.pop("_pred"), ref_m9.pop("_pred")
    fit_logits = np.load(EMB / "t02_logits_fit.npy")
    a60_t02 = decision.apply_offsets(np.exp(lsm(fit_logits[lab["fit_pos"]])), np.array(ref["offsets"]))
    a60_pred["T02 (referans)"] = a60_t02

    def record(name, fam, hyp, p_dev, p_val, p_a60=None, extra=None):
        ev = X.val_eval(p_dev, y_dev, folds, p_val, y_val)
        preds[name] = ev.pop("_pred")
        res[name] = {**short(ev), "aile": fam, "hipotez": hyp, **(extra or {})}
        if p_a60 is not None:
            a60_pred[name] = decision.apply_offsets(p_a60, np.array(ev["offsets"]))
        r = res[name]
        print(f"{name:42s} dev_cf {r['dev_cf_macro_f1']:.4f} | val {r['val_macro_f1']:.4f} Nötr {r['val_f1_Nötr']:.3f} "
              f"({time.time() - t0:.0f} sn)", flush=True)

    # ---------------------------------------------------------------- A: damıtma
    Zfit, Zdev, Zval = (np.load(EMB / f"t02_pooled_{k}.npy") for k in ("fit", "dev", "val"))
    Za60 = Zfit[lab["fit_pos"].to_numpy()]
    yfit = np.load(EMB / "labels_fit.npy")
    A = [("A0_fit_sert_dogrusal", None, 0, "Kontrol: yalnız fit sert etiket (G56 cRT benzeri)"),
         ("A1_fit+dev_sert_dogrusal", "sert", 0, "Kontrol: dev'i sert etiketle eklemek (veri miktarı etkisi)"),
         ("A2_KD_M9_dogrusal", "kd", 0, "M9 yumuşak hedefleri dev'de doğrusal öğrenciye aktarılır"),
         ("A3_KD_M9_T2_dogrusal", "kd_T2", 0, "Yumuşatılmış (T=2) öğretmen hedefleri"),
         ("A4_KD_sert+yumusak_dogrusal", "kd_sert_karisim", 0, "Sert ve yumuşak hedefin eşit karışımı"),
         ("A5_sinif_duyarli_KD_dogrusal", "sinif_duyarli_kd", 0, "Yalnız Nötr sınırındaki kayıtlarda yumuşak bilgi"),
         ("A6_fit+dev_sert_MLP", "sert", 256, "Kontrol: kapasite (MLP 256)"),
         ("A7_KD_M9_MLP", "kd", 256, "M9 yumuşak hedefleri, MLP öğrenci (öğretmeni taklit kapasitesi)")]
    for name, kind, hidden, hyp in A:
        ts = time.time()
        p_dev, p_val, p_a60 = run_student({"dev": kind, "gizli": hidden}, Zfit, yfit, Zdev, y_dev, Zval, Za60,
                                          m9_dev, outer)
        record(name, "A: damıtma", hyp, p_dev, p_val, p_a60, {"sure_sn": round(time.time() - ts, 1),
                                                              "a60_orneklem_ici": True})

    # ---------------------------------------------------------------- B: parça düzeyi birleştirme
    seg = {k: (np.load(CACHE / f"seg_logits_{k}.npy"), np.load(CACHE / f"seg_owner_{k}.npy")) for k in ("dev", "val", "a60")}
    a60_full = fit_logits[lab["fit_pos"].to_numpy()]
    Fd, fnames = segment_features(t02_dev, *seg["dev"])
    Fv, _ = segment_features(t02_val, *seg["val"])
    Fa, _ = segment_features(a60_full, *seg["a60"])
    Ld, Lv, La = lsm(t02_dev.astype(np.float64)), lsm(t02_val.astype(np.float64)), lsm(a60_full.astype(np.float64))

    def stack_rec(name, hyp, Xd, Xv, Xa=None):
        ts = time.time()
        st = B.stack(Xd, y_dev, Xv, g_dev, grid=C_GRID)
        p_a = B._lr(st["C"]).fit(Xd, y_dev).predict_proba(Xa) if Xa is not None else None
        record(name, "B: parça birleştirme", hyp, st["p_dev"], st["p_val"], p_a,
               {"C": st["C"], "sure_sn": round(time.time() - ts, 1)})

    stack_rec("B0_T02_yeniden_kalibrasyon", "Kontrol: yalnız T02 tam metin log-olasılığı üzerinde LR", Ld, Lv, La)
    stack_rec("B1_T02+parca_ozellikleri", "Cümle/karşıtlık parçalarının duygu özetleri T02'ye bilgi ekler",
              np.hstack([Ld, Fd]), np.hstack([Lv, Fv]), np.hstack([La, Fa]))
    stack_rec("B2_M9+parca_ozellikleri", "Parça özetleri 9 modelli yığına tamamlayıcı bilgi ekler",
              np.hstack([S["META"]["dev"], Fd]), np.hstack([S["META"]["val"], Fv]))

    # ---------------------------------------------------------------- istatistik
    boots = E.compare_to_reference(y_val, g_val, preds, ref_pred, reps=2000)
    boots_m9 = E.compare_to_reference(y_val, g_val, {k: preds[k] for k in ("A2_KD_M9_dogrusal", "A7_KD_M9_MLP",
                                                                         "B2_M9+parca_ozellikleri")}, m9_pred, reps=2000)
    ref_val_full = {**{f"f1_{c}": res["T02 (referans)"][f"val_f1_{c}"] for c in CLS},
                    "precision_Nötr": res["T02 (referans)"]["val_precision_Nötr"]}
    for k, b in boots.items():
        res[k]["vs_T02"] = {"fark": round(b["diff"], 4), "ga95": [round(x, 4) for x in b["ci95"]],
                            "p_holm": round(b["p_holm"], 4),
                            "nötr_fark": round(b["class_diff"]["Nötr"], 4),
                            "nötr_ga95": [round(x, 4) for x in b["class_ci95"]["Nötr"]]}
        cand = {**{f"f1_{c}": res[k][f"val_f1_{c}"] for c in CLS}, "precision_Nötr": res[k]["val_precision_Nötr"]}
        res[k]["terfi"] = E.promotion(cand, ref_val_full, b, res[k]["dev_cf_macro_f1"],
                                      res["T02 (referans)"]["dev_cf_macro_f1"])
    for k, b in boots_m9.items():
        res[k]["vs_M9"] = {"fark": round(b["diff"], 4), "ga95": [round(x, 4) for x in b["ci95"]],
                           "p_holm": round(b["p_holm"], 4)}

    # Hipotezin hedef dilimi (teşhis, seçimde kullanılmaz): çok parçalı ve kutup çatışmalı validation kayıtları
    multi = np.zeros(len(y_val), bool)
    multi[np.unique(seg["val"][1])] = True
    conflict = Fv[:, fnames.index("catisma")] >= 0.25
    from sklearn.metrics import f1_score

    slices = {}
    for sname, m in (("çok parçalı", multi), ("kutup çatışması ≥ 0,25", conflict & multi)):
        row = {"n": int(m.sum()), "nötr_payı": round(float((y_val[m] == 1).mean()), 3)}
        for k, p in (("T02 (referans)", ref_pred), ("M9 (öğretmen)", m9_pred), *((k, preds[k]) for k in
                     ("A2_KD_M9_dogrusal", "B0_T02_yeniden_kalibrasyon", "B1_T02+parca_ozellikleri",
                      "B2_M9+parca_ozellikleri"))):
            f = f1_score(y_val[m], p[m], labels=[0, 1, 2], average=None, zero_division=0)
            row[k] = {"macro_f1": round(float(f.mean()), 4), "f1_Nötr": round(float(f[1]), 4)}
        slices[sname] = row
    figure(res)

    # A60 teşhisi (eğitimde kullanılmadı)
    human = lab["human"].to_numpy(dtype=float)
    a60 = {k: human_agreement(p, human) for k, p in a60_pred.items()}
    a60["yildiz_etiketi"] = human_agreement(lab["star_label"].to_numpy(), human)

    dev_order = sorted([k for k in res if res[k]["aile"] != "referans"], key=lambda k: -res[k]["dev_cf_macro_f1"])
    out = {"protokol": "dev 5-kat grup-ayrık dış çapraz uydurma; ofsetler dev'de; validation bir kez; test yok; "
                       "Holm ailesi = tüm G82 adayları (T02'ye karşı)",
           "parca_raporu": json.loads((CACHE / "parca_raporu.json").read_text(encoding="utf-8")),
           "parca_ozellik_adlari": fnames, "hedef_dilim_teshisi": slices, "dev_siralamasi": dev_order, "adaylar": res,
           "a60_teshis": {"not": "A60 eğitimde kullanılmadı. A60 fit bölümündedir: T02 ve A ailesi için örneklem-içi; "
                                 "B ailesinin birleştiricisi dev'de eğitildi ama T02 girdisi örneklem-içidir. n = 60.",
                          "sonuclar": a60},
           "sure_sn": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(a60, ensure_ascii=False))
    print("toplam", round(time.time() - t0), "sn")
    return out


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "hepsi"
    if arg == "parca":
        F = load_research_frames()
        build_segments(F, a60_frame(F)["review_id"].tolist())
    else:
        main()
