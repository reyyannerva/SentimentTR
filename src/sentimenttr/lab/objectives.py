r"""G37 kayıp işlevleri — örnek bazında tanım + tek tip ağırlıklı indirgeme.

Gösterim: :math:`z \in \mathbb{R}^{B\times K}` ham logit, :math:`y` sınıf indeksi, :math:`p = \mathrm{softmax}(z)`,
:math:`n_c` **yalnızca eğitim (fit)** sınıf sayısı, :math:`\pi_c = n_c / \sum n`.

Tüm sınıflandırma kayıpları önce **örnek bazında** :math:`\ell_i` olarak hesaplanır, sonra

.. math:: L = \frac{\sum_i w_i\, \ell_i}{\sum_i w_i}, \qquad w_i = a_{y_i}\cdot s_i

ile indirgenir: :math:`a_c` sınıf ağırlığı (yok / üs / etkin örnek sayısı; DRW ile ertelenebilir), :math:`s_i` örnek
ağırlığı (gürültü / müfredat). Bu, PyTorch'un ``cross_entropy(weight=...)`` anlamıyla aynıdır.

| Ad | :math:`\ell_i` | Kaynak |
|---|---|---|
| ``ce`` | :math:`-\log p_{y}` | — |
| ``focal`` | :math:`-(1-p_y)^\gamma \log p_y` | Lin vd., ICCV 2017 |
| ``balanced_softmax`` / ``logit_adjusted`` | :math:`-\log \mathrm{softmax}(z + \tau\log\pi)_y` | Ren vd. NeurIPS 2020; Menon vd. ICLR 2021 |
| ``ldam`` | :math:`-\log \mathrm{softmax}(z - s\,m_y e_y)_y`, :math:`m_c = C / n_c^{1/4}`, :math:`\max m = m_{max}` | Cao vd., NeurIPS 2019 |
| ``label_smoothing`` | :math:`-\sum_k [(1-\varepsilon)e_y + \varepsilon/K]_k \log p_k` | Szegedy vd. 2016; Müller vd. 2019 |
| ``ordinal_smoothing`` | ε yalnızca sıralı komşulara | Bu proje (G34-C09) |
| ``gce`` | :math:`(1 - p_y^q)/q` | Zhang & Sabuncu, NeurIPS 2018 |
| ``sce`` | :math:`\alpha(-\log p_y) + \beta(-A(1-p_y))`, :math:`A=\log 10^{-4}` | Wang vd., ICCV 2019 |
| ``soft_target`` | :math:`-\sum_k t_{ik}\log p_{ik}` (ör. ampirik grup dağılımı) | Bu proje; Gao vd. 2017 (dağılım öğrenmesi) |

LDAM'da logitler kosinüs sınıflandırıcıdan gelir (:math:`z = s\cos\theta`, ``model.CosineHead``); marj ölçekli
uzayda :math:`s\,m_y` olarak çıkarılır. Çıkarımda marj uygulanmaz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sentimenttr.research.losses import class_prior, effective_number_weights, ordinal_smoothing_targets, power_weights

CLS_LOSSES = ("ce", "focal", "balanced_softmax", "logit_adjusted", "ldam", "label_smoothing", "ordinal_smoothing",
              "gce", "sce", "soft_target")
CLASS_WEIGHTING = ("none", "power", "effective_number")
STAR_HEADS = ("none", "ce5", "coral", "corn", "ldl")


def _t():
    import torch
    import torch.nn.functional as F  # noqa: N812

    return torch, F


# ------------------------------------------------------------------------------------------ sınıf ağırlıkları / marj


def _up(x):
    """Yarım duyarlıklı (fp16/bf16) tensörleri fp32'ye yükseltir; fp32/fp64 olduğu gibi kalır (gradyan denetimi fp64)."""
    torch, _ = _t()
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def class_weights(counts: np.ndarray, scheme: str, power: float = 0.5, beta: float = 0.9999) -> np.ndarray:
    if scheme == "none":
        return np.ones(len(counts))
    if scheme == "power":
        return power_weights(counts, power)
    if scheme == "effective_number":
        return effective_number_weights(counts, beta)
    raise ValueError(f"Bilinmeyen sınıf ağırlığı: {scheme}")


def ldam_margins(counts: np.ndarray, max_margin: float = 0.5) -> np.ndarray:
    """m_c ∝ n_c^{-1/4}, en büyük marj ``max_margin`` (Cao vd. 2019, resmi kod: max_m = 0,5)."""
    m = 1.0 / np.power(np.asarray(counts, dtype=float), 0.25)
    return m * (max_margin / m.max())


def drw_active(step: int, total_steps: int, start_fraction: float | None) -> bool:
    """Ertelenmiş yeniden ağırlıklandırma (DRW): ağırlıklar ``start_fraction·total`` adımından sonra açılır."""
    return start_fraction is None or step >= int(start_fraction * total_steps)


# ------------------------------------------------------------------------------------------ örnek bazında kayıplar


@dataclass
class LossSpec:
    name: str = "ce"
    gamma: float = 2.0
    tau: float = 1.0
    smoothing: float = 0.1
    gce_q: float = 0.7
    sce_alpha: float = 1.0
    sce_beta: float = 0.5
    sce_log_floor: float = -4.0      # RCE'de log 0 yerine A. Makalede A = −4 bildirildiği hatırlanıyor; yaygın uygulamalar
    #                                  one-hot'u 1e-4'e kırpar (A = log 1e-4 ≈ −9,21). Tam metin doğrulanmadı → β ile birlikte
    #                                  ayarlanacak bir ölçek olarak ele alınır (RCE = −A·(1 − p_y)).
    ldam_max_margin: float = 0.5
    ldam_scale: float = 30.0


def per_sample_loss(spec: LossSpec, logits, y, *, prior=None, margins=None, soft_targets=None):
    torch, F = _t()
    z = _up(logits)
    k = z.shape[-1]
    name = spec.name
    if name in ("ce", "focal"):
        logp = F.log_softmax(z, -1)
        lp_y = logp.gather(1, y[:, None]).squeeze(1)
        if name == "ce":
            return -lp_y
        return -((1 - lp_y.exp()).clamp_min(0) ** spec.gamma) * lp_y
    if name in ("balanced_softmax", "logit_adjusted"):
        tau = 1.0 if name == "balanced_softmax" else spec.tau
        shift = tau * torch.log(prior.to(z.device, z.dtype))
        return F.cross_entropy(z + shift, y, reduction="none")
    if name == "ldam":
        m = margins.to(z.device, z.dtype)[y] * spec.ldam_scale
        z_m = z - F.one_hot(y, k).to(z.dtype) * m[:, None]
        return F.cross_entropy(z_m, y, reduction="none")
    if name == "label_smoothing":
        return F.cross_entropy(z, y, reduction="none", label_smoothing=spec.smoothing)
    if name == "ordinal_smoothing":
        t = torch.tensor(ordinal_smoothing_targets(y.cpu().numpy(), k, spec.smoothing), dtype=z.dtype, device=z.device)
        return -(t * F.log_softmax(z, -1)).sum(-1)
    if name == "gce":
        lp_y = F.log_softmax(z, -1).gather(1, y[:, None]).squeeze(1)
        return (1 - torch.exp(spec.gce_q * lp_y)) / spec.gce_q
    if name == "sce":
        logp = F.log_softmax(z, -1)
        ce = -logp.gather(1, y[:, None]).squeeze(1)
        p_y = logp.gather(1, y[:, None]).squeeze(1).exp()
        rce = -spec.sce_log_floor * (1 - p_y)          # −Σ_k p_k log q_k, log 0 → A
        return spec.sce_alpha * ce + spec.sce_beta * rce
    if name == "soft_target":
        if soft_targets is None:
            raise ValueError("soft_target kaybı yumuşak hedef ister")
        return -(soft_targets.to(z.device, z.dtype) * F.log_softmax(z, -1)).sum(-1)
    raise ValueError(f"Bilinmeyen kayıp: {name}. Geçerli: {CLS_LOSSES}")


def weighted_reduce(per_sample, y, class_w=None, sample_w=None):
    torch, _ = _t()
    w = torch.ones_like(per_sample)
    if class_w is not None:
        w = w * class_w.to(per_sample.device, per_sample.dtype)[y]
    if sample_w is not None:
        w = w * sample_w.to(per_sample.device, per_sample.dtype)
    return (w * per_sample).sum() / w.sum().clamp_min(1e-12)


# ------------------------------------------------------------------------------------------ OvR ve olasılık birleşimi


def ovr_loss(logits, y, pos_weight=None):
    """Bire-karşı-hepsi: her sınıf için bağımsız ikili uzman (BCE)."""
    torch, F = _t()
    target = F.one_hot(y, logits.shape[-1]).float()
    pw = None if pos_weight is None else pos_weight.to(logits.device)
    return F.binary_cross_entropy_with_logits(logits.float(), target, pos_weight=pw)


def ovr_log_proba(logits):
    """σ(z_c) / Σ_k σ(z_k) → geçerli 3 sınıf dağılımı (log uzayında, kararlı)."""
    torch, F = _t()
    ls = F.logsigmoid(logits.float())
    return ls - torch.logsumexp(ls, dim=-1, keepdim=True)


def ovr_proba_np(logits: np.ndarray) -> np.ndarray:
    s = 1 / (1 + np.exp(-np.asarray(logits, float)))
    return s / s.sum(1, keepdims=True)


# ------------------------------------------------------------------------------------------ yıldız (ordinal) başlıkları


def corn_loss(logits, ranks, num_classes: int = 5):
    """CORN (Shi, Cao, Raschka; Pattern Anal. Appl. 2023, arXiv:2111.08851). ``ranks`` 0..K−1 (yıldız − 1).

    Görev k (k = 0..K−2): yalnızca r > k − 1 alt kümesinde, ikili hedef [r > k]. Koşullu olasılıklar; sıra tutarlılığı
    ağırlık paylaşımı gerektirmeden, çarpım kuralıyla sağlanır.
    """
    torch, F = _t()
    logits = _up(logits)
    total, n = logits.new_zeros(()), 0
    for k in range(num_classes - 1):
        mask = ranks > k - 1
        if not mask.any():
            continue
        target = (ranks[mask] > k).float()
        pred = logits[mask, k]
        total = total - (F.logsigmoid(pred) * target + (F.logsigmoid(pred) - pred) * (1 - target)).sum()
        n += int(mask.sum())
    return total / max(1, n)


def corn_proba(logits):
    """P(r > k) = Π_{j≤k} σ(l_j); P(r = k) farklarla. Satır toplamı 1, negatif olasılık oluşmaz."""
    torch, _ = _t()
    cum = torch.cumprod(torch.sigmoid(logits.float()), dim=1)                  # P(r > k)
    ones = torch.ones_like(cum[:, :1])
    upper = torch.cat([ones, cum], 1)
    lower = torch.cat([cum, torch.zeros_like(ones)], 1)
    return (upper - lower).clamp_min(0)


def corn_proba_np(logits: np.ndarray) -> np.ndarray:
    s = 1 / (1 + np.exp(-np.asarray(logits, float)))
    cum = np.cumprod(s, axis=1)
    upper = np.concatenate([np.ones((len(s), 1)), cum], 1)
    lower = np.concatenate([cum, np.zeros((len(s), 1))], 1)
    return np.clip(upper - lower, 0, None)


def coral_proba(logits):
    torch, _ = _t()
    s = torch.sigmoid(logits.float())
    ones = torch.ones_like(s[:, :1])
    p = (torch.cat([ones, s], 1) - torch.cat([s, torch.zeros_like(ones)], 1)).clamp_min(0)
    return p / p.sum(1, keepdim=True).clamp_min(1e-12)


def gaussian_star_targets(stars, num_classes: int = 5, sigma: float = 0.75):
    """Dağılım öğrenmesi (Gao vd., IEEE TIP 2017): yıldız y etrafında ayrık Gauss, toplam 1."""
    torch, _ = _t()
    grid = torch.arange(1, num_classes + 1, device=stars.device, dtype=torch.float32)
    d = (grid[None, :] - stars.float()[:, None]) ** 2
    t = torch.exp(-d / (2 * sigma * sigma))
    return t / t.sum(1, keepdim=True)


def stars_to_three(p5):
    """P(Olumsuz) = P(1★)+P(2★), P(Nötr) = P(3★), P(Olumlu) = P(4★)+P(5★) — özgün eşleme."""
    torch, _ = _t()
    return torch.stack([p5[:, 0] + p5[:, 1], p5[:, 2], p5[:, 3] + p5[:, 4]], 1)


def star_loss_and_proba(kind: str, out5, stars, w5=None, ldl_sigma: float = 0.75):
    """(kayıp, yıldız olasılıkları). ``stars`` 1..5."""
    torch, F = _t()
    from sentimenttr.research.heads import coral_loss

    o = out5.float()
    if kind == "ce5":
        return F.cross_entropy(o, stars - 1, weight=None if w5 is None else w5.to(o.device)), F.softmax(o, -1)
    if kind == "coral":
        return coral_loss(o, stars), coral_proba(o)
    if kind == "corn":
        return corn_loss(o, stars - 1), corn_proba(o)
    if kind == "ldl":
        t = gaussian_star_targets(stars, sigma=ldl_sigma)
        return -(t * F.log_softmax(o, -1)).sum(-1).mean(), F.softmax(o, -1)
    raise ValueError(kind)


def star_proba_np(kind: str, out5: np.ndarray) -> np.ndarray:
    from sentimenttr.research.heads import coral_proba_np

    if kind == "coral":
        return coral_proba_np(out5)
    if kind == "corn":
        return corn_proba_np(out5)
    z = out5 - out5.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def symmetric_kl(p, q, eps: float = 1e-7):
    torch, _ = _t()
    p, q = p.clamp_min(eps), q.clamp_min(eps)
    return 0.5 * ((p * (p.log() - q.log())).sum(-1) + (q * (q.log() - p.log())).sum(-1)).mean()


def consistency_loss(logp3, p5):
    """Duygu başlığı ile yıldız başlığından türetilen 3 sınıf dağılımı arasındaki simetrik KL."""
    return symmetric_kl(logp3.exp(), stars_to_three(p5))


def rdrop_kl(logits_a, logits_b):
    """R-Drop (Liang vd., NeurIPS 2021): iki dropout geçişinin çıktı dağılımları arasında çift yönlü KL."""
    torch, F = _t()
    return symmetric_kl(F.softmax(logits_a.float(), -1), F.softmax(logits_b.float(), -1))


def uncertainty_combine(losses, log_vars):
    r"""Kendall, Gal, Cipolla (CVPR 2018): :math:`L = \sum_t e^{-s_t} L_t + \tfrac12 s_t`, :math:`s_t = \log\sigma_t^2`
    öğrenilir. Ağırlıklar eğitimde kendiliğinden ayarlanır; :math:`s_t` sınırsız küçülmesin diye ±4'e kırpılır."""
    s = log_vars.clamp(-4.0, 4.0)
    return sum(torch_exp(-s[i]) * l + 0.5 * s[i] for i, l in enumerate(losses))


def torch_exp(x):
    torch, _ = _t()
    return torch.exp(x)


# ------------------------------------------------------------------------------------------ denetimli karşıtsal


def supcon_loss(features, y, groups=None, tau: float = 0.1, far_negative_weight: float = 1.0):
    r"""Denetimli karşıtsal kayıp (Khosla vd., NeurIPS 2020, :math:`L^{sup}_{out}`), grup-farkında:

    .. math:: \ell_i = -\frac{1}{|P(i)|}\sum_{p\in P(i)} \log
              \frac{\exp(z_i\cdot z_p/\tau)}{\sum_{a\in A(i)} w_{ia}\exp(z_i\cdot z_a/\tau)}

    * :math:`A(i)`: partideki, **aynı metin grubundan olmayan** diğer örnekler (kendisi ve aynı metnin farklı yıldızlı
      kopyaları hem pozitif hem negatif kümeden çıkarılır — aynı metnin farklı etiketli kopyası "zor negatif" yapılmaz).
    * :math:`P(i) \subseteq A(i)`: aynı sınıftan olanlar. Pozitifi olmayan çapalar kayba girmez.
    * :math:`w_{ia}`: sıralı farkındalık (isteğe bağlı) — Olumsuz↔Olumlu (uzaklık 2) negatiflerine ``far_negative_weight``,
      diğerlerine 1. Bu ağırlık proje önerisidir (literatürde doğrudan karşılığı doğrulanmadı).
    """
    torch, F = _t()
    z = F.normalize(_up(features), dim=1)
    b = z.shape[0]
    sim = z @ z.T / tau
    eye = torch.eye(b, dtype=torch.bool, device=z.device)
    same = (groups[:, None] == groups[None, :]) if groups is not None else eye
    valid = ~(same | eye)
    pos = (y[:, None] == y[None, :]) & valid
    w = valid.to(z.dtype)
    if far_negative_weight != 1.0:
        far = (y[:, None] - y[None, :]).abs() >= 2
        w = torch.where(far & valid, torch.full_like(w, far_negative_weight), w)
    logits = sim - sim.max(1, keepdim=True).values.detach()
    log_denom = torch.log((w * logits.exp()).sum(1).clamp_min(1e-12))
    log_prob = logits - log_denom[:, None]
    n_pos = pos.sum(1)
    has = n_pos > 0
    if not has.any():
        return features.sum() * 0.0
    per = -(pos.to(z.dtype) * log_prob).sum(1) / n_pos.clamp_min(1)
    return per[has].mean()


def representation_stats(emb: np.ndarray, labels: np.ndarray) -> dict:
    """Sınıf merkezleri arası kosinüs uzaklığı, sınıf içi dağılım ve ayrışma oranı (temsil ayrımı; L2 normalize)."""
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    cents = np.stack([e[labels == c].mean(0) for c in range(3)])
    cents_n = cents / np.linalg.norm(cents, axis=1, keepdims=True).clip(1e-12)
    intra = [float(np.mean(1 - e[labels == c] @ cents_n[c])) for c in range(3)]
    inter = {f"{i}-{j}": float(1 - cents_n[i] @ cents_n[j]) for i in range(3) for j in range(i + 1, 3)}
    return {"intra_class_dispersion": dict(zip(["Olumsuz", "Nötr", "Olumlu"], [round(x, 4) for x in intra])),
            "centroid_cosine_distance": {k: round(v, 4) for k, v in inter.items()},
            "separation_ratio": round(float(np.mean(list(inter.values())) / max(1e-9, np.mean(intra))), 4)}


def numerical_gradient_check(fn, x, eps: float = 1e-6, n: int = 6, seed: int = 0) -> float:
    """Merkezi sonlu farkla analitik gradyanın göreli hatası (float64). Kayıp birim testleri ve defterde kullanılır."""
    torch, _ = _t()
    x = x.detach().double().requires_grad_(True)
    fn(x).backward()
    analytic = x.grad.detach().clone()
    rng = np.random.default_rng(seed)
    flat = x.detach().view(-1)
    worst = 0.0
    for idx in rng.choice(flat.numel(), size=min(n, flat.numel()), replace=False):
        xp, xm = x.detach().clone().view(-1), x.detach().clone().view(-1)
        xp[idx] += eps
        xm[idx] -= eps
        num = (fn(xp.view_as(x)) - fn(xm.view_as(x))).item() / (2 * eps)
        a = analytic.view(-1)[idx].item()
        worst = max(worst, abs(num - a) / max(1e-8, abs(num) + abs(a)))
    return worst


def prior_tensor(counts: np.ndarray):
    torch, _ = _t()
    return torch.tensor(class_prior(counts), dtype=torch.float32)

