r"""Karar mekanizmaları, olasılık birleşimleri ve topluluklar. **Tüm serbest parametreler yalnızca dev'de uydurulur**;
validation yalnızca ölçüm içindir, test bu modüle hiç gelmez. Standart değerlendirmede tüm kayıtlar tahmin edilir
(belirsiz kayıt dışarıda bırakılmaz); seçici tahmin ayrı bir risk–kapsam analizidir.

* **K1 — sınıf ofsetleri:** :math:`\hat y = \arg\max_c (\log p_c + b_c)`, :math:`b_{Olumlu}=0`; b dev Macro-F1'ini
  maksimize eden ızgarada aranır. *Sağlamlaştırma:* skor, dev üzerinde B grup-bootstrap örneğinin ortalaması
  (tek bir dev bölümüne aşırı uyumu azaltır). G21-PH aynı fikrin T02'ye tek-örnekli uygulamasıydı (kazanç GA'sı 0'ı
  içeriyordu); burada yeni adaylara **ayrı bir varyant** olarak uygulanır ve ham sonuçla yan yana raporlanır.
* **K2 — ordinal Bayes kuralı:** maliyet :math:`C_{ij} = |i-j|` iken beklenen maliyeti en aza indiren karar dağılımın
  **medyanıdır** (Olumsuz < Nötr < Olumlu). Serbest parametresi yoktur; sıralı yapıyı karar anında kullanır.
* **K3 — sıcaklık ölçekleme:** yalnız kalibrasyon (argmax değişmez).
* **Nötr uzmanı füzyonu:** :math:`p' = [(1-q)\frac{p_0}{p_0+p_2},\ q,\ (1-q)\frac{p_2}{p_0+p_2}]`, :math:`q = (1-\lambda) p_1 + \lambda\, s_N`
  (s_N: Nötr/değil uzmanının olasılığı); satır toplamı 1, λ dev'de seçilir.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from sentimenttr.lab.metrics import _macro_f1_fast, group_members, to_proba

OFFSET_GRID = np.round(np.arange(-2.0, 2.01, 0.1), 2)


def macro_f1(y, pred) -> float:
    return float(_macro_f1_fast(np.asarray(y, int), np.asarray(pred, int)).mean())


def apply_offsets(proba: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.log(np.clip(proba, 1e-12, 1)) + np.asarray(b)[None, :]).argmax(1)


def fit_offsets(proba_dev: np.ndarray, y_dev: np.ndarray, groups_dev: np.ndarray | None = None, boots: int = 0,
                grid: np.ndarray = OFFSET_GRID, seed: int = 0) -> dict[str, Any]:
    """İki boyutlu ızgara (b_Olumsuz, b_Nötr). Eşitlikte en küçük |b| (en az müdahale) seçilir."""
    logp = np.log(np.clip(proba_dev, 1e-12, 1))
    samples = [np.arange(len(y_dev))]
    if boots and groups_dev is not None:
        members = group_members(groups_dev)
        rng = np.random.default_rng(seed)
        samples = [np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]) for _ in range(boots)]
    best, best_b = -1.0, np.zeros(3)
    for b0, b1 in itertools.product(grid, grid):
        b = np.array([b0, b1, 0.0])
        pred = (logp + b).argmax(1)
        score = np.mean([macro_f1(y_dev[s], pred[s]) for s in samples])
        if score > best + 1e-9 or (abs(score - best) <= 1e-9 and np.abs(b).sum() < np.abs(best_b).sum()):
            best, best_b = score, b
    return {"offsets": best_b.tolist(), "dev_score": round(float(best), 5), "bootstrap_samples": len(samples)}


def ordinal_median(proba: np.ndarray) -> np.ndarray:
    """Mutlak sıra maliyetinde Bayes kararı: kümülatif olasılığın ilk kez ≥ 0,5 olduğu sınıf."""
    return (np.cumsum(proba, 1) >= 0.5).argmax(1)


def fit_temperature(logp_dev: np.ndarray, y_dev: np.ndarray) -> float:
    from sentimenttr.calibration import fit_temperature as _fit

    return float(_fit(np.asarray(logp_dev, float), np.asarray(y_dev, int)))


def temperature_scale(logp: np.ndarray, t: float) -> np.ndarray:
    return to_proba(np.asarray(logp, float) / t, log=True)


def risk_coverage(proba: np.ndarray, y: np.ndarray, points: int = 50) -> dict[str, Any]:
    """Güvene göre sıralayıp kapsamı azaltınca hata oranı ve Nötr payı (seçici tahmin; ana metriklerden AYRIDIR)."""
    conf = proba.max(1)
    order = np.argsort(-conf, kind="stable")
    wrong = (proba.argmax(1) != y)[order]
    neutral = (y == 1)[order]
    cov = np.linspace(0.05, 1.0, points)
    risk, ns = [], []
    for c in cov:
        k = max(1, int(round(c * len(y))))
        risk.append(float(wrong[:k].mean()))
        ns.append(float(neutral[:k].mean()))
    aurc = float(np.mean(np.cumsum(wrong) / np.arange(1, len(wrong) + 1)))
    return {"coverage": cov.round(4).tolist(), "risk": risk, "neutral_share_kept": ns, "aurc": aurc}


def neutral_specialist_fusion(p3: np.ndarray, s_neutral: np.ndarray, lam: float) -> np.ndarray:
    q = (1 - lam) * p3[:, 1] + lam * s_neutral
    rest = np.clip(p3[:, 0] + p3[:, 2], 1e-12, None)
    return np.stack([(1 - q) * p3[:, 0] / rest, q, (1 - q) * p3[:, 2] / rest], 1)


def fit_lambda(fn, y_dev, grid=np.round(np.arange(0, 1.01, 0.1), 2)) -> tuple[float, float]:
    best, best_l = -1.0, 0.0
    for lam in grid:
        s = macro_f1(y_dev, fn(lam).argmax(1))
        if s > best + 1e-9:
            best, best_l = s, float(lam)
    return best_l, best


# ------------------------------------------------------------------------------------------------ topluluklar


def ensemble_equal(probas: list[np.ndarray]) -> np.ndarray:
    return np.mean(probas, axis=0)


def fit_ensemble_weights(dev_probas: list[np.ndarray], y_dev: np.ndarray, step: float = 0.1) -> dict[str, Any]:
    """Olasılık simpleksinde ızgara (en çok 4 üye). Eşitlikte eşit ağırlığa en yakın çözüm seçilir."""
    m = len(dev_probas)
    if m > 4:
        raise ValueError("Ağırlık araması en çok 4 üye içindir (aşırı uyumu sınırlamak için).")
    ticks = np.round(np.arange(0, 1 + 1e-9, step), 4)
    best, best_w = -1.0, np.full(m, 1 / m)
    for w in itertools.product(ticks, repeat=m - 1):
        last = 1 - sum(w)
        if last < -1e-9:
            continue
        wv = np.array(list(w) + [max(0.0, last)])
        s = macro_f1(y_dev, np.tensordot(wv, np.stack(dev_probas), 1).argmax(1))
        tie = abs(s - best) <= 1e-9 and np.abs(wv - 1 / m).sum() < np.abs(best_w - 1 / m).sum()
        if s > best + 1e-9 or tie:
            best, best_w = s, wv
    return {"weights": best_w.round(4).tolist(), "dev_macro_f1": round(best, 5)}


def stack_on_dev(dev_probas: list[np.ndarray], y_dev: np.ndarray, other: dict[str, list[np.ndarray]], seed: int = 42):
    """Dev üzerinde eğitilen çok terimli LR üst-öğrenici (girdi: üyelerin log-olasılıkları). Uyarı: dev kontrol noktası
    seçiminde de kullanıldığından hafif iyimserdir; validation'da ayrıca ölçülür. Sınıf ağırlığı 'balanced'."""
    from sklearn.linear_model import LogisticRegression

    def feats(ps):
        return np.concatenate([np.log(np.clip(p, 1e-12, 1)) for p in ps], 1)

    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)
    clf.fit(feats(dev_probas), y_dev)
    return {k: clf.predict_proba(feats(v)) for k, v in other.items()}


def diversity(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Topluluk üyelerinin tamamlayıcılığı: anlaşmazlık oranı ve hata korelasyonu."""
    ea, eb = (pred_a != y).astype(float), (pred_b != y).astype(float)
    corr = float(np.corrcoef(ea, eb)[0, 1]) if ea.std() > 0 and eb.std() > 0 else float("nan")
    return {"disagreement": float((pred_a != pred_b).mean()), "error_correlation": corr}
