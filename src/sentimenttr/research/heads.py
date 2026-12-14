"""G34 Aile F ve G — hiyerarşik (iki aşamalı) ve ordinal (CORAL) çıktı başlıkları.

**Hiyerarşik, yumuşak birleştirme** (sert yönlendirme yok; olasılıklar her zaman tutarlı, satır toplamı 1):

* ``pos_first``: s₁ = P(Olumlu), s₂ = P(Olumsuz | Olumlu değil)
  → p = [(1−s₁)·s₂, (1−s₁)·(1−s₂), s₁]
* ``neu_first``: s₁ = P(Nötr), s₂ = P(Olumlu | Nötr değil)
  → p = [(1−s₁)·(1−s₂), s₁, (1−s₁)·s₂]

Kayıp: aşama 1 için tüm örneklerde BCE, aşama 2 için yalnızca ilgili alt kümede (koşullu) BCE. Log-olasılıklar
``logsigmoid`` ile kararlı hesaplanır.

**CORAL** (Cao, Mirjalili, Raschka; Pattern Recognition Letters 2020, arXiv:1901.07884): K yıldız için K−1 ikili
"y > k" görevi; ağırlık paylaşılır, yalnızca eşik yanlılıkları farklıdır (sıra tutarlılığı).
P(y = 1) = 1 − σ₁, P(y = k) = σ_{k−1} − σ_k, P(y = K) = σ_{K−1}. Eğitim sırasında yanlılıklar geçici olarak sırasız
olabileceğinden olasılıklar 0'da kırpılır ve yeniden normalize edilir. Yıldız olasılıklarından 3 sınıf:
[P(1)+P(2), P(3), P(4)+P(5)] (özgün eşleme).
"""

from __future__ import annotations

import numpy as np

HIERARCHIES = ("pos_first", "neu_first")


# --------------------------------------------------------------------------- hiyerarşik


def hierarchical_log_proba(stage_logits, order: str = "pos_first"):
    """(B×2) aşama logitleri → (B×3) log-olasılık [Olumsuz, Nötr, Olumlu]. PyTorch tensörü."""
    import torch
    import torch.nn.functional as F  # noqa: N812

    a, b = stage_logits[:, 0].float(), stage_logits[:, 1].float()
    ls_a, ls_na = F.logsigmoid(a), F.logsigmoid(-a)
    ls_b, ls_nb = F.logsigmoid(b), F.logsigmoid(-b)
    if order == "pos_first":       # a: Olumlu mu? b: (Olumlu değilse) Olumsuz mu?
        cols = [ls_na + ls_b, ls_na + ls_nb, ls_a]
    elif order == "neu_first":     # a: Nötr mü? b: (Nötr değilse) Olumlu mu?
        cols = [ls_na + ls_nb, ls_a, ls_na + ls_b]
    else:
        raise ValueError(order)
    return torch.stack(cols, dim=1)


def hierarchical_loss(stage_logits, y, order: str = "pos_first", stage1_pos_weight: float | None = None,
                      stage2_pos_weight: float | None = None):
    """Aşama 1: tüm örnekler; aşama 2: yalnızca koşullu alt küme. Alt küme boşsa aşama 2 kaybı 0'dır."""
    import torch
    import torch.nn.functional as F  # noqa: N812

    a, b = stage_logits[:, 0].float(), stage_logits[:, 1].float()
    if order == "pos_first":
        t1, mask, t2 = (y == 2), (y != 2), (y == 0)
    elif order == "neu_first":
        t1, mask, t2 = (y == 1), (y != 1), (y == 2)
    else:
        raise ValueError(order)
    pw1 = None if stage1_pos_weight is None else torch.tensor(stage1_pos_weight, device=a.device)
    loss = F.binary_cross_entropy_with_logits(a, t1.float(), pos_weight=pw1)
    if mask.any():
        pw2 = None if stage2_pos_weight is None else torch.tensor(stage2_pos_weight, device=b.device)
        loss = loss + F.binary_cross_entropy_with_logits(b[mask], t2[mask].float(), pos_weight=pw2)
    return loss


def hierarchical_proba_np(stage_logits: np.ndarray, order: str = "pos_first") -> np.ndarray:
    """NumPy karşılığı (değerlendirme ve testler için)."""
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))  # noqa: E731
    s1, s2 = sig(stage_logits[:, 0]), sig(stage_logits[:, 1])
    if order == "pos_first":
        return np.stack([(1 - s1) * s2, (1 - s1) * (1 - s2), s1], axis=1)
    if order == "neu_first":
        return np.stack([(1 - s1) * (1 - s2), s1, (1 - s1) * s2], axis=1)
    raise ValueError(order)


# --------------------------------------------------------------------------- CORAL


def coral_levels(stars, num_classes: int = 5):
    """Yıldız (1..K) → (B×(K−1)) ikili hedef: [y > 1, y > 2, ..., y > K−1]."""
    import torch

    stars = stars.long()
    thresholds = torch.arange(1, num_classes, device=stars.device)
    return (stars.unsqueeze(1) > thresholds.unsqueeze(0)).float()


def coral_loss(level_logits, stars, num_classes: int = 5, importance=None):
    import torch.nn.functional as F  # noqa: N812

    target = coral_levels(stars, num_classes)
    loss = F.binary_cross_entropy_with_logits(level_logits.float(), target, reduction="none")
    if importance is not None:
        loss = loss * importance.to(loss.device)
    return loss.sum(1).mean()


def coral_proba_np(level_logits: np.ndarray) -> np.ndarray:
    """(B×(K−1)) → (B×K) yıldız olasılığı; negatifler kırpılıp normalize edilir."""
    sig = 1.0 / (1.0 + np.exp(-np.asarray(level_logits, dtype=float)))
    upper = np.concatenate([np.ones((len(sig), 1)), sig], axis=1)
    lower = np.concatenate([sig, np.zeros((len(sig), 1))], axis=1)
    proba = np.clip(upper - lower, 0.0, None)
    total = proba.sum(1, keepdims=True)
    total[total == 0] = 1.0
    return proba / total


def stars_to_three_class(proba5: np.ndarray) -> np.ndarray:
    """Özgün eşleme: 1–2 Olumsuz, 3 Nötr, 4–5 Olumlu."""
    proba5 = np.asarray(proba5)
    return np.stack([proba5[:, 0] + proba5[:, 1], proba5[:, 2], proba5[:, 3] + proba5[:, 4]], axis=1)


def build_coral_head(hidden: int, num_classes: int = 5):
    """Paylaşılan ağırlık + K−1 bağımsız yanlılık (sıra tutarlı)."""
    import torch

    class CoralHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(hidden, 1, bias=False)
            self.bias = torch.nn.Parameter(torch.arange(num_classes - 1, 0, -1).float() / (num_classes - 1))

        def forward(self, x):
            return self.fc(x) + self.bias

    return CoralHead()
