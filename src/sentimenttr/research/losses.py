"""G34 Aile C — kayıp işlevleri.

Gösterim: ``z`` (B×K) ham logitler, ``y`` (B) sınıf indeksleri, ``n_c`` **yalnızca eğitim** kümesindeki sınıf sayıları,
``π_c = n_c / Σ n`` eğitim önseli. Tüm kayıplar örnek ortalaması döndürür ve ``log_softmax`` ile sayısal olarak kararlı
hesaplanır.

| Kod | Kayıp | Formül | Kaynak |
|---|---|---|---|
| C01 | Ağırlıklı CE | −Σ w_y log softmax(z)_y / Σ w_y,  w_c = (N / K n_c)^p | T02 tarifi (p = 0,5) |
| C02 | Focal | −α_y (1 − p_y)^γ log p_y | Lin vd., ICCV 2017 (arXiv:1708.02002) |
| C03 | Class-Balanced CE | w_c = (1 − β) / (1 − β^{n_c}), K'ya normalize | Cui vd., CVPR 2019 (arXiv:1901.05555) |
| C04 | CB-Focal | C02, α = C03 ağırlıkları | Cui vd., 2019 |
| C05 | Balanced Softmax | CE(z + log π, y) | Ren vd., NeurIPS 2020 (arXiv:2007.10740) |
| C06 | Logit-ayarlı kayıp | CE(z + τ log π, y) | Menon vd., ICLR 2021 (arXiv:2007.07314) |
| C07 | Sonradan logit ayarı | argmax(z − τ log π), τ yalnızca dev'de seçilir | Menon vd., 2021 |
| C08 | Etiket yumuşatma | CE, hedef (1 − ε) e_y + ε / K | Szegedy vd., CVPR 2016; Müller vd., NeurIPS 2019 |
| C09 | Ordinal yumuşatma | ε kütlesi yalnızca komşu sınıflara (Olumsuz↔Nötr↔Olumlu) | Bu proje; sıralı sınıf yapısı |
| C10 | Generalized CE | (1 − p_y^q) / q | Zhang & Sabuncu, NeurIPS 2018 (arXiv:1805.07836) |

**Not (C05 ≡ C06, τ = 1):** Balanced Softmax'ın tek-etiketli sınıflandırmadaki kaybı, Menon vd.'nin logit-ayarlı
kaybının τ = 1 özel hâlidir. Bu nedenle kayıt defterinde C06 yalnızca τ ≠ 1 ile ayrı bir deney olarak tutulur; aynı
deney iki adla iki kez koşturulmaz. Her iki yöntemde de **çıkarımda ham logit** kullanılır (önsel eklenmez); bu,
sınıf ağırlıklı CE'den (C01) farklıdır: C01 örnek kaybını ölçekler, C05/C06 karar sınırını önsel kadar kaydırır.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

LossFn = Callable[["torch.Tensor", "torch.Tensor"], "torch.Tensor"]  # noqa: F821

LOSS_NAMES = ("weighted_ce", "focal", "class_balanced", "cb_focal", "balanced_softmax", "logit_adjusted",
              "label_smoothing", "ordinal_smoothing", "gce", "ce")


# --------------------------------------------------------------------------- önsel ve ağırlıklar (NumPy)


def class_counts(labels: np.ndarray, num_classes: int) -> np.ndarray:
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes)
    return counts


def class_prior(counts: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Eğitim önseli. Eksik sınıf (n_c = 0) hata verir: log π tanımsızdır ve sessizce düzeltilmez."""
    counts = np.asarray(counts, dtype=float)
    if (counts <= 0).any():
        raise ValueError(f"Eğitim kümesinde örneği olmayan sınıf var: {counts.tolist()}")
    return counts / counts.sum()


def power_weights(counts: np.ndarray, power: float = 0.5) -> np.ndarray:
    """T02 ağırlıkları: w_c = (N / (K n_c))^p. p = 1 tam ters frekans, p = 0 ağırlıksız."""
    counts = np.asarray(counts, dtype=float)
    if (counts <= 0).any():
        raise ValueError("Sınıf ağırlığı için tüm sınıflarda en az bir örnek gerekir.")
    return (counts.sum() / (len(counts) * counts)) ** power


def effective_number_weights(counts: np.ndarray, beta: float = 0.999) -> np.ndarray:
    """Cui vd. (2019): E_n = (1 − β^n) / (1 − β); w ∝ 1 / E_n, Σ w = K olacak şekilde normalize."""
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta [0, 1) aralığında olmalı.")
    counts = np.asarray(counts, dtype=float)
    if (counts <= 0).any():
        raise ValueError("Etkin örnek sayısı için tüm sınıflarda en az bir örnek gerekir.")
    effective = (1.0 - np.power(beta, counts)) / (1.0 - beta) if beta > 0 else np.ones_like(counts)
    weights = 1.0 / effective
    return weights * len(counts) / weights.sum()


def ordinal_smoothing_targets(y: np.ndarray, num_classes: int, eps: float) -> np.ndarray:
    """C09: ε kütlesi yalnızca sıralı komşulara dağıtılır (uçlarda tek komşu). Satır toplamı 1."""
    y = np.asarray(y, dtype=int)
    target = np.zeros((len(y), num_classes))
    target[np.arange(len(y)), y] = 1.0 - eps
    for i, c in enumerate(y):
        neighbours = [k for k in (c - 1, c + 1) if 0 <= k < num_classes]
        for k in neighbours:
            target[i, k] += eps / len(neighbours)
    return target


def posthoc_logit_adjust(logits: np.ndarray, prior: np.ndarray, tau: float) -> np.ndarray:
    """C07: z − τ log π. τ yalnızca dev ayrımında seçilmelidir (bkz. ``select_posthoc_tau``)."""
    return np.asarray(logits) - tau * np.log(np.asarray(prior))


def select_posthoc_tau(logits_dev: np.ndarray, y_dev: np.ndarray, prior: np.ndarray,
                       grid: np.ndarray | None = None) -> tuple[float, float]:
    """Dev Macro-F1'ini en yükselten τ. Eşitlikte küçük τ (daha az müdahale) seçilir."""
    from sklearn.metrics import f1_score

    grid = np.round(np.arange(0.0, 2.01, 0.1), 2) if grid is None else grid
    best_tau, best = 0.0, -1.0
    for tau in grid:
        score = f1_score(y_dev, posthoc_logit_adjust(logits_dev, prior, tau).argmax(1), average="macro")
        if score > best + 1e-9:
            best_tau, best = float(tau), float(score)
    return best_tau, best


# --------------------------------------------------------------------------- PyTorch kayıpları


def _up(z):
    """Yarı duyarlıklı logitleri float32'ye yükseltir; float32/float64 korunur (gradyan denetimi için)."""
    import torch

    # G37 düzeltmesi: önceki sürüm burada kendini çağırıyordu (sonsuz özyineleme → fp16/bf16 GPU eğitiminde
    # RecursionError). Yerel duman testi fp32 CPU'da koştuğu için yakalanmamıştı.
    return z.float() if z.dtype in (torch.float16, torch.bfloat16) else z


def _torch():
    import torch
    import torch.nn.functional as F  # noqa: N812

    return torch, F


def focal_loss(logits, y, gamma: float = 2.0, alpha=None):
    """−α_y (1 − p_y)^γ log p_y. γ = 0 ve α = None iken ağırlıksız CE'ye eşittir."""
    torch, F = _torch()
    logp = F.log_softmax(_up(logits), dim=-1)
    logp_y = logp.gather(1, y.unsqueeze(1)).squeeze(1)
    p_y = logp_y.exp()
    loss = -((1.0 - p_y).clamp_min(0.0) ** gamma) * logp_y
    if alpha is not None:
        loss = loss * alpha.to(loss.device, loss.dtype)[y]
    return loss.mean()


def soft_target_ce(logits, target):
    torch, F = _torch()
    return -(target * F.log_softmax(_up(logits), dim=-1)).sum(-1).mean()


def generalized_ce(logits, y, q: float = 0.7):
    """Zhang & Sabuncu (2018): (1 − p_y^q) / q. q → 0 CE'ye, q = 1 MAE'ye yaklaşır."""
    torch, F = _torch()
    if not 0.0 < q <= 1.0:
        raise ValueError("q (0, 1] aralığında olmalı.")
    # p_y^q = exp(q · log p_y): log-uzayında hesaplanır; kırpma (clamp) gradyanı yapay olarak sıfırlamaz.
    # Not: çok güvenle yanlış örneklerde gradyan yine de çok küçüktür — GCE'nin gürültüye dayanıklılığı buradan gelir.
    logp_y = F.log_softmax(_up(logits), dim=-1).gather(1, y.unsqueeze(1)).squeeze(1)
    return ((1.0 - torch.exp(q * logp_y)) / q).mean()


def make_loss(name: str, counts: np.ndarray, *, class_weight_power: float = 0.5, gamma: float = 2.0,
              beta: float = 0.999, tau: float = 1.0, smoothing: float = 0.1, gce_q: float = 0.7,
              device=None) -> LossFn:
    """Yalnızca eğitim sınıf sayılarından (``counts``) parametrelenen kayıp işlevi döndürür."""
    torch, F = _torch()
    counts = np.asarray(counts, dtype=float)
    k = len(counts)
    as_t = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=device)  # noqa: E731
    if name == "ce":
        return lambda z, y: F.cross_entropy(_up(z), y)
    if name == "weighted_ce":
        w = as_t(power_weights(counts, class_weight_power))
        return lambda z, y: F.cross_entropy(_up(z), y, weight=w.to(z.device, _up(z).dtype))
    if name == "focal":
        return lambda z, y: focal_loss(z, y, gamma=gamma)
    if name == "class_balanced":
        w = as_t(effective_number_weights(counts, beta))
        return lambda z, y: F.cross_entropy(_up(z), y, weight=w.to(z.device, _up(z).dtype))
    if name == "cb_focal":
        w = as_t(effective_number_weights(counts, beta))
        return lambda z, y: focal_loss(z, y, gamma=gamma, alpha=w)
    if name in ("balanced_softmax", "logit_adjusted"):
        t = 1.0 if name == "balanced_softmax" else tau
        shift = as_t(t * np.log(class_prior(counts)))
        return lambda z, y: F.cross_entropy(_up(z) + shift.to(z.device, _up(z).dtype), y)
    if name == "label_smoothing":
        w = as_t(power_weights(counts, class_weight_power)) if class_weight_power else None
        return lambda z, y: F.cross_entropy(_up(z), y, weight=None if w is None else w.to(z.device, _up(z).dtype),
                                            label_smoothing=smoothing)
    if name == "ordinal_smoothing":
        def ordinal(z, y):
            target = torch.tensor(ordinal_smoothing_targets(y.cpu().numpy(), k, smoothing), dtype=_up(z).dtype,
                                  device=z.device)
            return soft_target_ce(z, target)
        return ordinal
    if name == "gce":
        return lambda z, y: generalized_ce(z, y, q=gce_q)
    raise ValueError(f"Bilinmeyen kayıp: {name}. Geçerli: {LOSS_NAMES}")
