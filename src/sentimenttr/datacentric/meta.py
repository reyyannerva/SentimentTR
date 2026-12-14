"""G73–G75 — kayıtlı model çıktıları üzerinde üst-düzey (meta) birleştiriciler.

Bütün yöntemler aynı protokolü izler (G67 ile birebir):

- Temel modeller YALNIZ fit'te eğitildi; dev onlar için gerçekten dışarıda tutulmuş (held-out) bir bölümdür. Fit üzerinde
  transformer OOF tahmini yoktur; bu yüzden üst-öğrenici dev'de **grup-ayrık dış çapraz uydurmayla** eğitilir ve
  değerlendirilir. Hiperparametreler dış katlardan farklı tuzlanmış iç katlarda seçilir.
- Son model tüm dev'de uydurulur ve validation'a bir kez uygulanır. Test bu modülde hiç kullanılmaz.
- Girdi: model log-olasılıkları, belirsizlik/anlaşmazlık özetleri ve etiket kullanmayan dilsel özellikler.
  Yıldız puanı ve yıldızdan türetilen hiçbir şey girdi değildir.

Yöntemler (G70'te bulunmayanlar):
- ``meta_features``      entropi, marj, modeller arası anlaşmazlık, oy sayıları, MT5 beklenen yıldız ve varyansı
- ``ClassWiseBlend``     sınıfa özel, negatif olmayan ve toplamı 1 olan model ağırlıklarıyla logit uzayında füzyon
- ``pairwise_coupling``  üç ikili sınır uzmanının (Olumsuz/Nötr, Nötr/Olumlu, Olumsuz/Olumlu) olasılık açısından
                         tutarlı birleşimi (Wu, Lin & Weng 2004, yöntem 2)
- ``crossfit``           herhangi bir uydur/uygula çiftini grup katlarında çapraz uydurur; ağırlık işlevi yalnız
                         eğitim parçasından hesaplanır (sızıntısız gürültü ağırlığı ve yumuşak hedef için)
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

EPS = 1e-9


# ================================================================================================ özellikler


def entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, EPS, 1))).sum(1)


def margin(p: np.ndarray) -> np.ndarray:
    s = np.sort(p, 1)
    return s[:, -1] - s[:, -2]


def meta_features(logps3: list[np.ndarray], logp5: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    """Etiket kullanmayan güven/anlaşmazlık özetleri. ``logps3``: n×3 log-olasılık listesi (model sırası sabit)."""
    P = np.stack([np.exp(l) for l in logps3])  # m×n×3
    mean = P.mean(0)
    votes = np.stack([np.bincount(a, minlength=3) for a in P.argmax(2).T])  # n×3
    cols, names = [], []
    cols += [entropy(mean), margin(mean)]
    names += ["ent_mean", "margin_mean"]
    cols += [P[:, :, c].std(0) for c in range(3)]
    names += ["std_p_neg", "std_p_neu", "std_p_pos"]
    cols += [votes[:, c] / len(logps3) for c in range(3)]
    names += ["vote_neg", "vote_neu", "vote_pos"]
    cols.append((votes.max(1) < len(logps3)).astype(float))
    names.append("disagree")
    cols.append(np.stack([entropy(p) for p in P]).mean(0))
    names.append("mean_member_entropy")
    if logp5 is not None:
        p5 = np.exp(logp5)
        es = (p5 * np.arange(1, 6)).sum(1)
        cols += [es, (p5 * (np.arange(1, 6) - es[:, None]) ** 2).sum(1), p5[:, 2]]
        names += ["exp_star", "var_star", "p_star3"]
    return np.column_stack(cols), names


def text_features(ling: np.ndarray) -> np.ndarray:
    """Dilsel sayım özelliklerini log1p ile sıkıştırır (oranlar zaten [0, 1])."""
    return np.log1p(np.clip(ling, 0, None))


# ================================================================================================ çapraz uydurma

Fit = Callable[[np.ndarray, np.ndarray, np.ndarray | None], Any]
Apply = Callable[[Any, np.ndarray], np.ndarray]


def crossfit(X: np.ndarray, y: np.ndarray, folds: np.ndarray, fit: Fit, apply: Apply,
             weight_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
             idx: np.ndarray | None = None) -> np.ndarray:
    """Dış çapraz uydurma. ``weight_fn(X_tr, y_tr, idx_tr)`` yalnız eğitim parçasını görür."""
    idx = np.arange(len(y)) if idx is None else idx
    out = np.zeros((len(y), 3))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        w = weight_fn(X[tr], y[tr], idx[tr]) if weight_fn else None
        out[te] = apply(fit(X[tr], y[tr], w), X[te])
    return out


# ================================================================================================ modeller


def lr_fit(C: float, class_weight=None) -> Fit:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def f(X, y, w=None):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight=class_weight))
        return m.fit(X, y, logisticregression__sample_weight=w)

    return f


def hgb_fit(depth: int, iters: int, lr: float = 0.05, l2: float = 1.0, leaf: int = 40, seed: int = 42) -> Fit:
    from sklearn.ensemble import HistGradientBoostingClassifier

    def f(X, y, w=None):
        return HistGradientBoostingClassifier(max_depth=depth, max_iter=iters, learning_rate=lr, l2_regularization=l2,
                                              min_samples_leaf=leaf, early_stopping=False, random_state=seed
                                              ).fit(X, y, sample_weight=w)

    return f


def proba_apply(m, X):
    return m.predict_proba(X)


class ClassWiseBlend:
    """z_c = t_c · Σ_m w_{m,c} · logp_{m,c} + b_c ;  w_{·,c} = softmax(a_{·,c}) (negatif değil, toplamı 1).

    Tam doğrusal yığından farkı: sınıflar arası çapraz terim yoktur ve ağırlıklar kısıtlıdır → çok daha az parametre
    (m·3 + 6), küçük dev'de daha düşük varyans. ``X`` = m model log-olasılığının yan yana dizilmiş hâli (n × 3m).
    """

    def __init__(self, n_models: int, l2: float = 1e-3, iters: int = 300):
        self.m, self.l2, self.iters = n_models, l2, iters

    def _z(self, X, a, t, b):
        import torch

        L = X.view(X.shape[0], self.m, 3)
        w = torch.softmax(a, 0)  # m×3
        return (L * w).sum(1) * torch.exp(t) + b

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> "ClassWiseBlend":
        import torch

        torch.manual_seed(0)
        Xt, yt = torch.tensor(X, dtype=torch.float64), torch.tensor(y)
        wt = torch.ones(len(y), dtype=torch.float64) if w is None else torch.tensor(w, dtype=torch.float64)
        a = torch.zeros(self.m, 3, dtype=torch.float64, requires_grad=True)
        t = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([a, t, b], max_iter=self.iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            nll = torch.nn.functional.cross_entropy(self._z(Xt, a, t, b), yt, reduction="none")
            loss = (nll * wt).sum() / wt.sum() + self.l2 * (a ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.a, self.t, self.b = a.detach(), t.detach(), b.detach()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            return torch.softmax(self._z(torch.tensor(X, dtype=torch.float64), self.a, self.t, self.b), 1).numpy()

    def weights(self) -> np.ndarray:
        import torch

        return torch.softmax(self.a, 0).numpy()


def blend_fit(n_models: int, l2: float = 1e-3) -> Fit:
    return lambda X, y, w=None: ClassWiseBlend(n_models, l2).fit(X, y, w)


# ================================================================================================ ikili sınır uzmanları

PAIRS = ((0, 1), (1, 2), (0, 2))  # Olumsuz/Nötr, Nötr/Olumlu, Olumsuz/Olumlu


def pairwise_coupling(r: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    """r[(i,j)] = P(y=i | y∈{i,j}, x). Wu-Lin-Weng (2004) yöntem 2: min Σ_i Σ_{j≠i} (r_ji p_i − r_ij p_j)², Σp = 1.

    Her kayıt için 4×4 doğrusal sistem çözülür; sonuç olasılık simpleksine kırpılır.
    """
    n = len(next(iter(r.values())))
    R = np.zeros((n, 3, 3))
    for (i, j), v in r.items():
        v = np.clip(v, 1e-6, 1 - 1e-6)
        R[:, i, j], R[:, j, i] = v, 1 - v
    Q = np.zeros((n, 3, 3))
    for i in range(3):
        for j in range(3):
            if i == j:
                Q[:, i, i] = sum(R[:, s, i] ** 2 for s in range(3) if s != i)
            else:
                Q[:, i, j] = -R[:, j, i] * R[:, i, j]
    A = np.zeros((n, 4, 4))
    A[:, :3, :3] = Q
    A[:, :3, 3] = 1
    A[:, 3, :3] = 1
    rhs = np.zeros((n, 4))
    rhs[:, 3] = 1
    p = np.linalg.solve(A, rhs[..., None])[:, :3, 0]
    p = np.clip(p, 1e-6, None)
    return p / p.sum(1, keepdims=True)


class PairwiseExperts:
    """Üç ikili sınır uzmanı (her biri yalnız ilgili iki sınıfın kayıtlarında uydurulur) + çift birleştirme."""

    def __init__(self, C: float):
        self.C = C

    def fit(self, X, y, w=None):
        self.models = {}
        for i, j in PAIRS:
            m = (y == i) | (y == j)
            yy = (y[m] == i).astype(int)
            self.models[(i, j)] = lr_fit(self.C, class_weight="balanced")(X[m], yy, None if w is None else w[m])
        return self

    def predict_proba(self, X):
        return pairwise_coupling({k: m.predict_proba(X)[:, 1] for k, m in self.models.items()})


def pairwise_fit(C: float) -> Fit:
    return lambda X, y, w=None: PairwiseExperts(C).fit(X, y, w)


class GatedExperts:
    """Düşük karmaşıklıklı uzmanlar karışımı: sert kapı (ör. modeller anlaşmazlık içinde mi?) → bölge başına ayrı LR.

    Bir bölgede bir sınıf çok azsa (< ``min_class``), o bölge için genel model kullanılır (kararlılık için).
    """

    def __init__(self, gate_col: int, C: float, min_class: int = 15):
        self.g, self.C, self.min_class = gate_col, C, min_class

    def fit(self, X, y, w=None):
        self.all = lr_fit(self.C)(X, y, w)
        self.exp = {}
        for r in (0, 1):
            m = (X[:, self.g] > 0.5) == bool(r)
            if np.bincount(y[m], minlength=3).min() >= self.min_class:
                self.exp[r] = lr_fit(self.C)(X[m], y[m], None if w is None else w[m])
        return self

    def predict_proba(self, X):
        out = self.all.predict_proba(X)
        for r, m in self.exp.items():
            sel = (X[:, self.g] > 0.5) == bool(r)
            if sel.any():
                out[sel] = m.predict_proba(X[sel])
        return out


def gated_fit(gate_col: int, C: float) -> Fit:
    return lambda X, y, w=None: GatedExperts(gate_col, C).fit(X, y, w)


# ================================================================================================ gürültü farkındalığı


def reliability_weights(inner_p: np.ndarray, y: np.ndarray, floor: float = 0.3, q: float = 0.2) -> np.ndarray:
    """Sınıf içi göreli güvenilirlik ağırlığı (yalnız eğitim parçasının iç çapraz uydurma olasılıklarından).

    Kendi etiketine verilen olasılık, sınıfının q-yüzdeliğinin altındaysa ağırlık doğrusal olarak ``floor``'a iner.
    Her sınıfın toplam ağırlığı korunur → Nötr sistematik olarak bastırılmaz; kayıt silinmez.
    """
    sc = inner_p[np.arange(len(y)), y]
    w = np.ones(len(y))
    for c in range(3):
        m = y == c
        if m.sum() < 5:
            continue
        thr = np.quantile(sc[m], q)
        low = m & (sc < thr)
        w[low] = floor + (1 - floor) * sc[low] / max(thr, EPS)
        w[m] *= m.sum() / w[m].sum()
    return w


def soft_target_rows(X: np.ndarray, y: np.ndarray, groups: np.ndarray, w: np.ndarray | None = None
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aynı metin grubundaki etiket dağılımını ampirik yumuşak hedef yapar (satır çoğaltma + ağırlık).

    Tek etiketli gruplar değişmez. Özgün etiketler değiştirilmez; yalnız eğitim kaybındaki hedef dağılımı değişir.
    """
    w = np.ones(len(y)) if w is None else w
    import pandas as pd

    dist = pd.crosstab(groups, y, normalize="index").reindex(columns=[0, 1, 2], fill_value=0.0)
    D = dist.loc[groups].to_numpy()
    rows, ys, ws = [], [], []
    for c in range(3):
        m = D[:, c] > 0
        rows.append(np.where(m)[0])
        ys.append(np.full(m.sum(), c))
        ws.append(D[m, c] * w[m])
    r = np.concatenate(rows)
    return X[r], np.concatenate(ys), np.concatenate(ws)
