r"""Yalnızca eğitim (fit) kümesine uygulanan dengeleme planları — dev, validation ve test **hiçbir zaman** dengelenmez.

Hedef dağılım iki biçimde verilebilir:

* açık hedef :math:`q` (ör. Olumsuz/Nötr/Olumlu = 0,15/0,15/0,70), veya
* üs ile ara değer :math:`q_c \propto n_c^{\alpha}` (α = 1 özgün, α = 0,5 karekök, α = 0 eşit).

| Yöntem | Bir "plan epoku" | Not |
|---|---|---|
| ``none`` | Özgün dağılım, karıştırılmış | Referans |
| ``hybrid`` | Boy N sabit; sınıf kotası q·N (azınlık iadeli çoğaltılır, çoğunluk iadesiz azaltılır) | Adım sayısı değişmez |
| ``oversample`` | Çoğunluk aynen; azınlıklar q oranına kadar çoğaltılır | Epok büyür |
| ``undersample`` | Azınlıklar aynen; çoğunluk q oranına kadar azaltılır (her epokta **farklı** alt küme) | Epok küçülür; çoğunluk bilgisi epoklar boyunca döner |
| ``weighted_random`` | Ağırlık q_c/n_c ile iadeli N çekiliş (``WeightedRandomSampler``) | |
| ``class_aware`` | Her parti sabit sınıf kotası (round(q·B)); sınıf havuzları iadesiz döner | SupCon için her partide pozitif garanti |

**Ertelenmiş örnekleme (DRS):** ``defer_epochs = d`` ise ilk d plan epoku ``none``, sonrası seçilen yöntem
(Cao vd., NeurIPS 2019 — DRW/DRS fikri). Plan (tohum, epok) ikilisiyle deterministiktir → devam ettirmede aynı sıra.
Her plan; etkin dağılım, görülen benzersiz kayıt, en yüksek/ortalama tekrar sayısını raporlar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

METHODS = ("none", "hybrid", "oversample", "undersample", "weighted_random", "class_aware")


def resolve_target(counts: np.ndarray, target: list[float] | None = None, alpha: float = 1.0) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    if (counts <= 0).any():
        raise ValueError("Her sınıfta en az bir eğitim örneği gerekir.")
    if target is not None:
        q = np.asarray(target, dtype=float)
        if q.shape != counts.shape or (q <= 0).any():
            raise ValueError("Hedef dağılım her sınıf için pozitif olmalı.")
        return q / q.sum()
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha [0, 1] aralığında olmalı.")
    q = counts ** alpha
    return q / q.sum()


@dataclass
class BalanceSpec:
    method: str = "none"
    target: list[float] | None = None
    alpha: float = 1.0
    defer_epochs: int = 0


@dataclass
class EpochPlan:
    batches: list[np.ndarray]
    stats: dict[str, Any] = field(default_factory=dict)


def _draw(pool: np.ndarray, quota: int, rng) -> np.ndarray:
    if quota <= len(pool):
        return rng.choice(pool, size=quota, replace=False)
    return np.concatenate([pool, rng.choice(pool, size=quota - len(pool), replace=True)])


def _bucket(indices: np.ndarray, lengths: np.ndarray | None, batch_size: int, rng) -> list[np.ndarray]:
    """Benzer uzunluktaki örnekleri aynı partiye koyar (dinamik dolgu verimliliği); parti sırası karıştırılır."""
    order = rng.permutation(len(indices))
    idx = indices[order]
    if lengths is None:
        batches = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    else:
        batches = []
        chunk = batch_size * 50
        for s in range(0, len(idx), chunk):
            c = idx[s:s + chunk]
            c = c[np.argsort(lengths[c], kind="stable")]
            batches += [c[i:i + batch_size] for i in range(0, len(c), batch_size)]
    perm = rng.permutation(len(batches))
    return [batches[i] for i in perm]


def plan_epoch(labels: np.ndarray, spec: BalanceSpec, batch_size: int, seed: int, epoch: int,
               lengths: np.ndarray | None = None) -> EpochPlan:
    labels = np.asarray(labels, dtype=int)
    if spec.method not in METHODS:
        raise ValueError(f"Bilinmeyen dengeleme: {spec.method}")
    k = 3
    counts = np.bincount(labels, minlength=k)
    rng = np.random.default_rng([seed, epoch, 104729])
    method = "none" if epoch < spec.defer_epochs else spec.method
    pools = [np.flatnonzero(labels == c) for c in range(k)]
    n = len(labels)
    if method == "none":
        batches = _bucket(np.arange(n), lengths, batch_size, rng)
        q = counts / counts.sum()
    else:
        q = resolve_target(counts, spec.target, spec.alpha)
        if method == "class_aware":
            per = np.maximum(1, np.round(q * batch_size)).astype(int)
            per[np.argmax(per)] += batch_size - per.sum()
            n_batches = int(np.ceil(n / batch_size))
            cursors, orders = [0] * k, [rng.permutation(p) for p in pools]
            batches = []
            for _ in range(n_batches):
                parts = []
                for c in range(k):
                    take = []
                    while len(take) < per[c]:
                        if cursors[c] >= len(orders[c]):
                            orders[c], cursors[c] = rng.permutation(pools[c]), 0
                        need = per[c] - len(take)
                        chunk = orders[c][cursors[c]:cursors[c] + need]
                        cursors[c] += len(chunk)
                        take.extend(chunk.tolist())
                    parts.append(np.asarray(take))
                batches.append(rng.permutation(np.concatenate(parts)))
        elif method == "weighted_random":
            p = (q / counts)[labels]
            idx = rng.choice(n, size=n, replace=True, p=p / p.sum())
            batches = _bucket(idx, lengths, batch_size, rng)
        else:
            if method == "hybrid":
                quotas = q * n
            elif method == "oversample":
                quotas = np.maximum(q * max(counts / q), counts)
            else:  # undersample
                quotas = np.minimum(q * min(counts / q), counts)
            quotas = np.maximum(1, np.round(quotas)).astype(int)
            idx = np.concatenate([_draw(pools[c], quotas[c], rng) for c in range(k)])
            batches = _bucket(idx, lengths, batch_size, rng)
    return EpochPlan(batches=batches, stats=plan_statistics(labels, batches, method, q))


def plan_statistics(labels: np.ndarray, batches: list[np.ndarray], method: str, q: np.ndarray) -> dict[str, Any]:
    idx = np.concatenate(batches) if batches else np.array([], dtype=int)
    k = 3
    counts = np.bincount(labels, minlength=k)
    drawn = np.bincount(labels[idx], minlength=k)
    reps = np.bincount(idx, minlength=len(labels))
    per_class = {}
    for c in range(k):
        r = reps[labels == c]
        seen = r[r > 0]
        per_class[str(c)] = {"unique_seen": int((r > 0).sum()), "max_repetition": int(r.max()) if len(r) else 0,
                             "mean_repetition_of_seen": round(float(seen.mean()), 4) if len(seen) else 0.0}
    min_batch_counts = [int(min(np.sum(labels[b] == c) for b in batches)) if batches else 0 for c in range(k)]
    return {"method": method, "target": np.round(q, 4).tolist(), "original_counts": counts.tolist(),
            "effective_counts": drawn.tolist(),
            "effective_distribution": np.round(drawn / max(1, drawn.sum()), 4).tolist(),
            "epoch_records": int(len(idx)), "batches": len(batches),
            "unique_records_seen": int((reps > 0).sum()), "unique_share": round(float((reps > 0).mean()), 4),
            "min_per_batch_by_class": min_batch_counts, "per_class": per_class}


def describe_targets(counts: np.ndarray) -> list[dict[str, Any]]:
    """Defterdeki aday dağılım tablosu: kullanıcı adayları + karşılık gelen α ve beklenen tekrar oranları."""
    counts = np.asarray(counts, dtype=float)
    candidates = {"özgün": None, "70/15/15": [0.15, 0.15, 0.70], "60/20/20": [0.20, 0.20, 0.60],
                  "50/25/25": [0.25, 0.25, 0.50], "eşit": [1 / 3, 1 / 3, 1 / 3], "karekök (α=0,5)": "a0.5"}
    out = []
    n = counts.sum()
    for name, t in candidates.items():
        q = counts / n if t is None else (resolve_target(counts, alpha=0.5) if t == "a0.5" else resolve_target(counts, t))
        hybrid = q * n
        out.append({"aday": name, "Olumsuz": round(q[0], 3), "Nötr": round(q[1], 3), "Olumlu": round(q[2], 3),
                    "hibrit_Nötr_tekrar_ort": round(hybrid[1] / counts[1], 2),
                    "hibrit_Olumlu_görülen_pay": round(min(1.0, hybrid[2] / counts[2]), 3),
                    "altörnekleme_epok_boyu": int(round(min(counts / q) * q.sum()))})
    return out
