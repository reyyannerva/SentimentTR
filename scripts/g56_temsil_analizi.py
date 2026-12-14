"""G56 — Eğitim denetimi (B bölümü): T02 temsilleri üzerinde ayrışma ölçümleri ve EĞİTİMSİZ/ucuz seçenekler.

Girdi: `scripts/g56_temsil_cikarimi.py` çıktıları (`.tmp/audit/emb/`). Kodlayıcı yeniden eğitilmez; yalnızca dondurulmuş
768 boyutlu temsiller üzerinde doğrusal başlıklar (saniyeler) ve kNN kullanılır. Tüm seçimler dev'de yapılır, validation
bir kez ölçülür. Özgün test kullanılmaz. Çıktı: `reports/metrics/g56_temsil_analizi.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sentimenttr.lab import decision  # noqa: E402
from sentimenttr.lab.trainer import load_package  # noqa: E402

EMB = ROOT / ".tmp" / "audit" / "emb"
OUT = ROOT / "reports" / "metrics" / "g56_temsil_analizi.json"
CLASSES = ["Olumsuz", "Nötr", "Olumlu"]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def f1s(y, p):
    out = []
    for c in range(3):
        tp = ((p == c) & (y == c)).sum()
        pr = tp / max(1, (p == c).sum())
        rc = tp / max(1, (y == c).sum())
        out.append(2 * pr * rc / max(1e-12, pr + rc))
    return {"macro_f1": round(float(np.mean(out)), 4), **{f"f1_{CLASSES[c]}": round(float(out[c]), 4) for c in range(3)}}


def with_dev_offsets(p_dev, y_dev, p_val, y_val):
    fit = decision.fit_offsets(p_dev, y_dev)
    return {"dev_ofsetli": fit["dev_score"], "ofset": fit["offsets"],
            "val": f1s(y_val, decision.apply_offsets(p_val, np.array(fit["offsets"]))),
            "val_ham": f1s(y_val, p_val.argmax(1))}


def l2n(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)


def knn_proba(train_x, train_y, query_x, k=32, batch=2048, exclude_self=False):
    t = l2n(train_x).astype(np.float32)
    out = np.zeros((len(query_x), 3), np.float32)
    q = l2n(query_x).astype(np.float32)
    for s in range(0, len(q), batch):
        sim = q[s:s + batch] @ t.T
        if exclude_self:
            for i in range(sim.shape[0]):
                sim[i, s + i] = -9
        idx = np.argpartition(-sim, k, axis=1)[:, :k]
        lab = train_y[idx]
        for c in range(3):
            out[s:s + batch, c] = (lab == c).mean(1)
    return out


def separation(x, y, rng):
    xn = l2n(x)
    cent = np.stack([xn[y == c].mean(0) for c in range(3)])
    cos = cent @ cent.T / np.outer(np.linalg.norm(cent, axis=1), np.linalg.norm(cent, axis=1))
    # Fisher oranı (sınıf çifti, LDA yönünde değil; merkezler arası uzaklık / sınıf içi yayılım)
    spread = {c: float(np.linalg.norm(xn[y == c] - cent[c], axis=1).mean()) for c in range(3)}
    pairs = {}
    for a, b in ((0, 1), (1, 2), (0, 2)):
        d = float(np.linalg.norm(cent[a] - cent[b]))
        pairs[f"{CLASSES[a]}–{CLASSES[b]}"] = {"merkez_kosinus": round(float(cos[a, b]), 4),
                                               "merkez_uzaklik_bolu_yayilim": round(d / ((spread[a] + spread[b]) / 2), 3)}
    from sklearn.metrics import silhouette_samples

    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), size=min(700, (y == c).sum()), replace=False) for c in range(3)])
    sil = silhouette_samples(xn[idx], y[idx], metric="cosine")
    return {"cift": pairs, "siluet_sinif_ort": {CLASSES[c]: round(float(sil[y[idx] == c].mean()), 4) for c in range(3)}}


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(56)
    frames, _, _ = load_package(ROOT / ".tmp" / "audit" / "g37_paket", verify=False)
    X = {k: np.load(EMB / f"t02_pooled_{k}.npy") for k in ("fit", "dev", "val")}
    L = {k: np.load(EMB / f"t02_logits_{k}.npy") for k in ("fit", "dev", "val")}
    Y = {k: np.load(EMB / f"labels_{k}.npy") for k in ("fit", "dev", "val")}
    R = {k: np.load(EMB / f"rating_{k}.npy") for k in ("fit", "dev", "val")}
    for k, fr in (("fit", "fit"), ("dev", "dev"), ("val", "val")):
        assert (Y[k] == frames[fr]["label_id"].to_numpy()).all(), k
    res = {"kapsam": "Dondurulmuş T02 temsilleri; kodlayıcı eğitimi yok; seçim dev'de; validation bir kez; test yok."}

    # 1. eğitim kümesindeki ezber düzeyi (fit üzerinde T02)
    res["fit_uzerinde_t02"] = f1s(Y["fit"], L["fit"].argmax(1))
    res["dev_uzerinde_t02"] = f1s(Y["dev"], L["dev"].argmax(1))
    res["val_uzerinde_t02"] = f1s(Y["val"], L["val"].argmax(1))

    # 2. temsil ayrışması
    res["ayrisma"] = {k: separation(X[k], Y[k], rng) for k in ("fit", "val")}
    # yıldız bazında: 2★/3★/4★ merkezlerinin uzaklığı (val)
    xv = l2n(X["val"])
    cs = {s: xv[R["val"] == s].mean(0) for s in range(1, 6)}
    res["yildiz_merkez_kosinus_val"] = {f"{a}★–{b}★": round(float(cs[a] @ cs[b] / np.linalg.norm(cs[a]) / np.linalg.norm(cs[b])), 4)
                                        for a, b in ((1, 2), (2, 3), (3, 4), (4, 5), (2, 4), (1, 5))}

    # 3. kNN komşu saflığı (fit komşuları, k=32): Nötr val kayıtlarının komşularının sınıf dağılımı
    pk_val = knn_proba(X["fit"], Y["fit"], X["val"])
    pk_dev = knn_proba(X["fit"], Y["fit"], X["dev"])
    res["knn_komsu_dagilimi_val"] = {CLASSES[c]: np.round(pk_val[Y["val"] == c].mean(0), 4).tolist() for c in range(3)}
    res["knn_tek_basina"] = with_dev_offsets(pk_dev + 1e-4, Y["dev"], pk_val + 1e-4, Y["val"])

    # 4. kNN–model karışımı (λ dev'de)
    pm_dev, pm_val = softmax(L["dev"] / 1.149228), softmax(L["val"] / 1.149228)
    best = None
    for lam in np.round(np.arange(0, 1.01, 0.1), 1):
        s = decision.fit_offsets((1 - lam) * pm_dev + lam * pk_dev + 1e-6, Y["dev"])["dev_score"]
        if best is None or s > best[1] + 1e-9:
            best = (lam, s)
    lam = best[0]
    res["knn_model_karisimi"] = {"lambda_dev": float(lam),
                                 **with_dev_offsets((1 - lam) * pm_dev + lam * pk_dev + 1e-6, Y["dev"],
                                                    (1 - lam) * pm_val + lam * pk_val + 1e-6, Y["val"])}
    res["t02_dev_ofsetli_referans"] = with_dev_offsets(pm_dev, Y["dev"], pm_val, Y["val"])

    # 5. sınıflandırıcıyı yeniden dengeleme (cRT; Kang vd. 2020) — dondurulmuş temsil, yeni doğrusal başlık
    sc = StandardScaler().fit(X["fit"])
    Z = {k: sc.transform(X[k]) for k in X}
    crt = {}
    counts = np.bincount(Y["fit"], minlength=3)
    for name, cw in (("agirliksiz", None), ("dengeli", "balanced"),
                     ("guc_0.5", {c: float((len(Y["fit"]) / (3 * counts[c])) ** 0.5) for c in range(3)})):
        clf = LogisticRegression(C=0.05, max_iter=2000, class_weight=cw).fit(Z["fit"], Y["fit"])
        crt[f"fit_uzerinde_{name}"] = with_dev_offsets(clf.predict_proba(Z["dev"]), Y["dev"], clf.predict_proba(Z["val"]), Y["val"])
    # sınıf-dengeli örnekleme ile cRT (her sınıftan eşit sayıda; Kang vd.'nin sınıf-dengeli örneklemesinin karşılığı)
    idx = np.concatenate([rng.choice(np.flatnonzero(Y["fit"] == c), size=counts.min(), replace=False) for c in range(3)])
    clf = LogisticRegression(C=0.05, max_iter=2000).fit(Z["fit"][idx], Y["fit"][idx])
    crt["fit_sinif_dengeli_orneklem"] = with_dev_offsets(clf.predict_proba(Z["dev"]), Y["dev"], clf.predict_proba(Z["val"]), Y["val"])
    # güvenilirlik ağırlıklı başlık: OOF şüpheli (G19) fit kayıtlarına 0,5 ağırlık
    flag = frames["fit"]["oof_flagged"].to_numpy() == 1
    sw = np.where(flag, 0.5, 1.0) * np.array([(len(Y["fit"]) / (3 * counts[c])) ** 0.5 for c in range(3)])[Y["fit"]]
    clf = LogisticRegression(C=0.05, max_iter=2000).fit(Z["fit"], Y["fit"], sample_weight=sw)
    crt["fit_guvenilirlik_agirlikli"] = with_dev_offsets(clf.predict_proba(Z["dev"]), Y["dev"], clf.predict_proba(Z["val"]), Y["val"])
    crt["oof_supheli_pay_fit"] = round(float(flag.mean()), 4)
    res["siniflandirici_yeniden_dengeleme"] = crt

    # 6. Nötr uzmanı (dondurulmuş temsil, ikili LR) + T02 füzyonu (λ dev'de)
    neu = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(Z["fit"], (Y["fit"] == 1).astype(int))
    s_dev, s_val = neu.predict_proba(Z["dev"])[:, 1], neu.predict_proba(Z["val"])[:, 1]
    best = None
    for lam in np.round(np.arange(0, 1.01, 0.1), 1):
        p = decision.neutral_specialist_fusion(pm_dev, s_dev, lam)
        s = decision.fit_offsets(p, Y["dev"])["dev_score"]
        if best is None or s > best[1] + 1e-9:
            best = (lam, s)
    res["notr_uzmani_fuzyon"] = {"lambda_dev": float(best[0]),
                                 **with_dev_offsets(decision.neutral_specialist_fusion(pm_dev, s_dev, best[0]), Y["dev"],
                                                    decision.neutral_specialist_fusion(pm_val, s_val, best[0]), Y["val"])}

    # 7. Yalnız dev'de eğitilmiş başlık (ezberlenmemiş temsiller; 5 kat çapraz uydurma ile dev olasılıkları)
    from sklearn.model_selection import StratifiedGroupKFold

    g = frames["dev"]["group"].to_numpy()
    p_dev_cv = np.zeros((len(Y["dev"]), 3))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=56).split(Z["dev"], Y["dev"], g):
        p_dev_cv[te] = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(Z["dev"][tr], Y["dev"][tr]).predict_proba(Z["dev"][te])
    clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(Z["dev"], Y["dev"])
    res["dev_uzerinde_egitilen_baslik"] = with_dev_offsets(p_dev_cv, Y["dev"], clf.predict_proba(Z["val"]), Y["val"])

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
