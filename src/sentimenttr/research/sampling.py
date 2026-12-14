"""G34 Aile B — yalnızca eğitim kümesine uygulanan sınıf örnekleme planları.

Hedef dağılım, özgün önsel ile tam denge arasında üs ile ara değerlenir:

    q_c(α) ∝ n_c^α      (α = 1 özgün dağılım, α = 0 tam denge 1:1:1, α = 0,5 ılımlı)

| Kod | Yöntem | Davranış |
|---|---|---|
| B01 | ``weighted_random`` | Örnek ağırlığı q_c / n_c, iadeli N çekiliş (``WeightedRandomSampler`` eşdeğeri) |
| B02 | ``oversample``      | Çoğunluk aynen; azınlık q oranına kadar iadeli çoğaltılır (epok büyür) |
| B03 | ``undersample``     | Azınlık aynen; çoğunluk q oranına kadar iadesiz azaltılır (epok küçülür) |
| B04 | ``hybrid``          | Epok boyu N sabit; her sınıf q_c·N kotası (azınlık çoğaltılır, çoğunluk azaltılır) |
| B05 | ``hybrid`` α = 0,5  | Ilımlı denge (varsayılan öneri) |
| B06 | ``hybrid`` α = 0    | Tam denge — yalnızca keşif amaçlı karşılaştırma |
| B07 | ``dynamic``         | α epoklar boyunca 1 → α_son doğrusal azalır (müfredat benzeri) |

Doğrulama, dev ve test dağılımlarına **hiçbir zaman** uygulanmaz. Her plan; özgün ve etkin dağılımı, görülen benzersiz
kayıt sayısını, en yüksek ve ortalama tekrar sayısını raporlar (aşırı çoğaltılan gürültülü azınlık örneklerini görünür
kılmak için). Ağırlıklı CE ile güçlü örnekleme varsayılan olarak birleştirilmez (bkz. ``experiments``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

METHODS = ("none", "weighted_random", "oversample", "undersample", "hybrid", "dynamic")


def target_distribution(counts: np.ndarray, alpha: float) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha [0, 1] aralığında olmalı.")
    if (counts <= 0).any():
        raise ValueError("Örnekleme için her sınıfta en az bir eğitim örneği gerekir.")
    q = counts ** alpha
    return q / q.sum()


def _quotas(counts: np.ndarray, q: np.ndarray, method: str) -> np.ndarray:
    n = counts.sum()
    if method == "hybrid":
        quotas = q * n
    elif method == "oversample":
        scale = max(counts / q)          # en büyük sınıf korunur, diğerleri büyür
        quotas = np.maximum(q * scale, counts)
    elif method == "undersample":
        scale = min(counts / q)          # en küçük sınıf korunur, diğerleri küçülür
        quotas = np.minimum(q * scale, counts)
    else:
        raise ValueError(method)
    return np.maximum(1, np.round(quotas)).astype(int)


@dataclass
class SamplingPlan:
    indices: np.ndarray
    stats: dict[str, Any]


def epoch_plan(labels: np.ndarray, method: str = "none", alpha: float = 1.0, seed: int = 42, epoch: int = 0,
               total_epochs: int = 1, final_alpha: float = 0.5) -> SamplingPlan:
    """Bir epok için eğitim indeksleri (karıştırılmış). Aynı (seed, epoch) her zaman aynı planı verir (devam ettirme)."""
    labels = np.asarray(labels, dtype=int)
    k = int(labels.max()) + 1
    counts = np.bincount(labels, minlength=k)
    rng = np.random.default_rng([seed, epoch, 7919])
    by_class = [np.flatnonzero(labels == c) for c in range(k)]
    if method not in METHODS:
        raise ValueError(f"Bilinmeyen örnekleme: {method}")
    if method == "none":
        indices = rng.permutation(len(labels))
        effective_alpha = 1.0
    elif method == "weighted_random":
        q = target_distribution(counts, alpha)
        p = (q / counts)[labels]
        indices = rng.choice(len(labels), size=len(labels), replace=True, p=p / p.sum())
        effective_alpha = alpha
    else:
        if method == "dynamic":
            frac = epoch / max(1, total_epochs - 1)
            effective_alpha = 1.0 + (final_alpha - 1.0) * frac
            base = "hybrid"
        else:
            effective_alpha, base = alpha, method
        q = target_distribution(counts, effective_alpha)
        quotas = _quotas(counts, q, base)
        parts = []
        for c in range(k):
            pool, quota = by_class[c], quotas[c]
            if quota <= len(pool):
                parts.append(rng.choice(pool, size=quota, replace=False))
            else:  # tüm örnekler bir kez + kalan kota iadeli
                parts.append(np.concatenate([pool, rng.choice(pool, size=quota - len(pool), replace=True)]))
        indices = rng.permutation(np.concatenate(parts))
    return SamplingPlan(indices=indices, stats=plan_statistics(labels, indices, method, effective_alpha))


def plan_statistics(labels: np.ndarray, indices: np.ndarray, method: str, alpha: float) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=int)
    k = int(labels.max()) + 1
    counts = np.bincount(labels, minlength=k)
    drawn = np.bincount(labels[indices], minlength=k)
    reps = np.bincount(indices, minlength=len(labels))
    out: dict[str, Any] = {
        "method": method, "alpha": round(float(alpha), 4),
        "original_counts": counts.tolist(),
        "original_distribution": np.round(counts / counts.sum(), 6).tolist(),
        "effective_counts": drawn.tolist(),
        "effective_distribution": np.round(drawn / drawn.sum(), 6).tolist(),
        "epoch_size": int(len(indices)),
        "unique_records_seen": int((reps > 0).sum()),
        "unique_share": round(float((reps > 0).mean()), 6),
        "per_class": {},
    }
    for c in range(k):
        r = reps[labels == c]
        seen = r[r > 0]
        out["per_class"][str(c)] = {"unique_seen": int((r > 0).sum()), "max_repetition": int(r.max()),
                                    "mean_repetition_of_seen": round(float(seen.mean()), 4) if len(seen) else 0.0}
    return out
