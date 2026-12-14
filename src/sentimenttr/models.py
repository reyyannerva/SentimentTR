"""G09 sınıflandırıcı yardımcıları: sınıf ağırlıkları, karar skorları, NB-SVM ve skor topluluğu."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC

from sentimenttr.evaluation import CLASS_ORDER

LABELS = np.array(CLASS_ORDER, dtype=object)


def label_codes(y) -> np.ndarray:
    """Etiketleri CLASS_ORDER indekslerine çevirir."""
    lookup = {label: i for i, label in enumerate(CLASS_ORDER)}
    return np.array([lookup[label] for label in y], dtype=np.int64)


def balanced_class_weights(y: np.ndarray, power: float) -> dict[str, float] | None:
    """Eğitim frekanslarından ``(n / (k * n_c)) ** power`` ağırlıkları.

    power=0 ağırlıksız, power=1 sklearn ``balanced`` ile aynıdır; aradaki değerler
    ara dengeleme sağlar.
    """
    if power == 0:
        return None
    y = np.asarray(y)
    n, k = len(y), len(CLASS_ORDER)
    weights = {}
    for label in CLASS_ORDER:
        count = int(np.sum(y == label))
        if count == 0:
            raise ValueError(f"Eğitimde {label} sınıfı yok.")
        weights[label] = round(float((n / (k * count)) ** power), 6)
    return weights


def decision_scores(model: Any, x) -> np.ndarray:
    """Modelin sınıf skorlarını CLASS_ORDER sütun sırasında döndürür.

    Doğrusal modellerde ``decision_function`` (olasılık değildir); NB modellerinde
    log-olasılık kullanılır.
    """
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(x), dtype=np.float64)
    else:
        raw = np.asarray(model.predict_log_proba(x), dtype=np.float64)
    classes = list(model.classes_)
    if raw.ndim != 2 or raw.shape[1] != len(classes):
        raise ValueError("Üç sınıflı skor matrisi bekleniyordu.")
    return raw[:, [classes.index(label) for label in CLASS_ORDER]]


def predict_from_scores(scores: np.ndarray, offsets: dict[str, float] | None = None) -> np.ndarray:
    """Skorlara sınıf bazlı sabit ofset ekleyip en yüksek skoru seçer."""
    adjusted = scores + offset_vector(offsets)
    return LABELS[np.argmax(adjusted, axis=1)]


def offset_vector(offsets: dict[str, float] | None) -> np.ndarray:
    offsets = offsets or {}
    return np.array([float(offsets.get(label, 0.0)) for label in CLASS_ORDER])


def make_estimator(spec: dict[str, Any], y_train: np.ndarray, seed: int = 42):
    """Saf yapılandırma sözlüğünden fit edilmemiş sınıflandırıcı üretir."""
    family = spec["family"]
    weights = balanced_class_weights(y_train, spec.get("class_weight_power", 0.0))
    if family == "lr":
        return LogisticRegression(
            C=spec["C"], solver="lbfgs", max_iter=spec.get("max_iter", 2000),
            class_weight=weights, random_state=seed,
        )
    if family == "svc":
        return LinearSVC(
            C=spec["C"], class_weight=weights, max_iter=spec.get("max_iter", 5000),
            random_state=seed, dual="auto",
        )
    if family == "mnb":
        return MultinomialNB(alpha=spec["alpha"])
    if family == "cnb":
        return ComplementNB(alpha=spec["alpha"])
    if family == "ordinal":
        return CumulativeOrdinalClassifier(C=spec["C"], class_weight_power=spec.get("class_weight_power", 0.0), random_state=seed)
    if family == "hierarchical":
        return HierarchicalClassifier(C=spec["C"], class_weight_power=spec.get("class_weight_power", 0.0), random_state=seed)
    if family == "nbsvm":
        return NBSVMClassifier(
            C=spec["C"], class_weight=weights, alpha=spec.get("alpha", 1.0),
            max_iter=spec.get("max_iter", 5000), random_state=seed,
        )
    raise ValueError(f"Bilinmeyen model ailesi: {family}")


class NBSVMClassifier(ClassifierMixin, BaseEstimator):
    """Wang & Manning (2012) tarzı bire-karşı-hepsi NB-SVM.

    Log-sayım oranı ``r`` yalnızca ``fit`` sırasında verilen eğitim verisinden hesaplanır;
    TF-IDF özellikleri ``r`` ile ölçeklenip sınıf başına LinearSVC eğitilir.
    """

    def __init__(self, C=1.0, class_weight=None, alpha=1.0, max_iter=5000, random_state=42):
        self.C = C
        self.class_weight = class_weight
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, x, y):
        x = sparse.csr_matrix(x, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.array(sorted(set(y)), dtype=object)
        binary = x.copy()
        binary.data = np.ones_like(binary.data)
        sample_weight = (
            np.array([self.class_weight[label] for label in y], dtype=np.float64)
            if self.class_weight
            else None
        )
        self.ratios_, self.estimators_ = [], []
        for label in self.classes_:
            mask = y == label
            p = self.alpha + np.asarray(binary[mask].sum(axis=0)).ravel()
            q = self.alpha + np.asarray(binary[~mask].sum(axis=0)).ravel()
            ratio = np.log((p / p.sum()) / (q / q.sum())).astype(np.float32)
            estimator = LinearSVC(C=self.C, max_iter=self.max_iter, random_state=self.random_state, dual="auto")
            estimator.fit(x @ sparse.diags(ratio), mask.astype(int), sample_weight=sample_weight)
            self.ratios_.append(ratio)
            self.estimators_.append(estimator)
        self.n_features_in_ = x.shape[1]
        return self

    def decision_function(self, x):
        x = sparse.csr_matrix(x, dtype=np.float32)
        return np.column_stack(
            [est.decision_function(x @ sparse.diags(r)) for r, est in zip(self.ratios_, self.estimators_)]
        )

    def predict(self, x):
        return self.classes_[np.argmax(self.decision_function(x), axis=1)]


class ScoreEnsemble:
    """Aynı temsil üzerindeki modellerin standartlaştırılmış skor ortalaması.

    Her model için tek bir (skaler) ortalama/standart sapma kullanılır; böylece her modelin
    kendi argmax kararı korunur, yalnızca skor ölçekleri eşitlenir. İstatistikler yalnızca
    eğitim skorlarından hesaplanır.
    """

    def __init__(self, members: list[Any], means: list[np.ndarray], stds: list[np.ndarray]):
        self.members = members
        self.means = means
        self.stds = stds
        self.classes_ = LABELS.copy()

    @classmethod
    def from_training(cls, members: list[Any], x_train) -> "ScoreEnsemble":
        means, stds = [], []
        for member in members:
            scores = decision_scores(member, x_train)
            means.append(np.float64(scores.mean()))
            stds.append(np.float64(scores.std()) + 1e-9)
        return cls(members, means, stds)

    def decision_function(self, x) -> np.ndarray:
        stacked = [
            (decision_scores(member, x) - mean) / std
            for member, mean, std in zip(self.members, self.means, self.stds)
        ]
        return np.mean(stacked, axis=0)

    def predict(self, x):
        return LABELS[np.argmax(self.decision_function(x), axis=1)]


# --- G09.1: sıralı (ordinal), hiyerarşik ve beş yıldız sınıflandırıcıları ------------------


def binary_sample_weights(target: np.ndarray, power: float) -> np.ndarray | None:
    """İkili hedef için ``(n / (2 * n_c)) ** power`` örnek ağırlıkları (yalnızca eğitimden)."""
    if power == 0:
        return None
    target = np.asarray(target, dtype=bool)
    n, positives = len(target), int(target.sum())
    if positives in (0, n):
        raise ValueError("İkili hedefte iki sınıf da bulunmalıdır.")
    w_pos = (n / (2 * positives)) ** power
    w_neg = (n / (2 * (n - positives))) ** power
    return np.where(target, w_pos, w_neg)


def _binary_lr(x, target, *, C, power, max_iter, seed):
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, random_state=seed)
    return model.fit(x, np.asarray(target, dtype=int), sample_weight=binary_sample_weights(target, power))


class _ProbabilisticThreeClass(ClassifierMixin, BaseEstimator):
    """predict_proba sütunları CLASS_ORDER sırasındadır; skor olarak log-olasılık kullanılır."""

    def predict_log_proba(self, x):
        return np.log(np.clip(self.predict_proba(x), 1e-12, 1.0))

    def predict(self, x):
        return LABELS[np.argmax(self.predict_proba(x), axis=1)]


class CumulativeOrdinalClassifier(_ProbabilisticThreeClass):
    """İki sıralı ikili sınır: P(y > Olumsuz) ve P(y > Nötr).

    Sınırlar çelişirse (P(y > Nötr) > P(y > Olumsuz)) ikinci sınır birinciye kırpılır;
    böylece sınıf olasılıkları negatif olmaz ve sıra korunur. Çelişki oranı raporlanır.
    """

    def __init__(self, C=1.0, class_weight_power=0.5, max_iter=2000, random_state=42):
        self.C = C
        self.class_weight_power = class_weight_power
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, x, y):
        y = np.asarray(y)
        self.classes_ = LABELS.copy()
        self.boundaries_ = [
            _binary_lr(x, target, C=self.C, power=self.class_weight_power, max_iter=self.max_iter, seed=self.random_state)
            for target in (y != "Olumsuz", y == "Olumlu")
        ]
        self.n_features_in_ = x.shape[1]
        return self

    def boundary_probabilities(self, x) -> tuple[np.ndarray, np.ndarray]:
        return tuple(model.predict_proba(x)[:, 1] for model in self.boundaries_)  # type: ignore[return-value]

    def inconsistency_rate(self, x) -> float:
        above_negative, above_neutral = self.boundary_probabilities(x)
        return float(np.mean(above_neutral > above_negative))

    def predict_proba(self, x):
        above_negative, above_neutral = self.boundary_probabilities(x)
        above_neutral = np.minimum(above_neutral, above_negative)
        return np.column_stack([1 - above_negative, above_negative - above_neutral, above_neutral])


class HierarchicalClassifier(_ProbabilisticThreeClass):
    """Önce Nötr ↔ kutuplu, sonra (yalnızca kutuplu eğitim örnekleriyle) Olumsuz ↔ Olumlu."""

    def __init__(self, C=1.0, class_weight_power=0.5, max_iter=2000, random_state=42):
        self.C = C
        self.class_weight_power = class_weight_power
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, x, y):
        y = np.asarray(y)
        self.classes_ = LABELS.copy()
        kwargs = dict(C=self.C, power=self.class_weight_power, max_iter=self.max_iter, seed=self.random_state)
        self.neutral_model_ = _binary_lr(x, y == "Nötr", **kwargs)
        polar = y != "Nötr"
        self.polarity_model_ = _binary_lr(x[polar], y[polar] == "Olumsuz", **kwargs)
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, x):
        neutral = self.neutral_model_.predict_proba(x)[:, 1]
        negative = self.polarity_model_.predict_proba(x)[:, 1]
        return np.column_stack([(1 - neutral) * negative, neutral, (1 - neutral) * (1 - negative)])


STAR_TO_SENTIMENT = {1: "Olumsuz", 2: "Olumsuz", 3: "Nötr", 4: "Olumlu", 5: "Olumlu"}


class FiveStarClassifier(_ProbabilisticThreeClass):
    """Metinden 1–5 yıldız tahmini (çok sınıflı LR); olasılıklar 1–2 / 3 / 4–5 olarak toplanır.

    Yıldız puanı yalnızca eğitim hedefidir, hiçbir zaman girdi özelliği değildir.
    """

    def __init__(self, C=1.0, class_weight_power=0.5, max_iter=2000, random_state=42):
        self.C = C
        self.class_weight_power = class_weight_power
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, x, ratings):
        ratings = np.asarray(ratings, dtype=int)
        stars, counts = np.unique(ratings, return_counts=True)
        if set(stars) != set(STAR_TO_SENTIMENT):
            raise ValueError("Eğitimde 1–5 yıldızın tamamı bulunmalıdır.")
        weights = {int(s): float((len(ratings) / (len(stars) * c)) ** self.class_weight_power) for s, c in zip(stars, counts)}
        self.star_weights_ = weights
        self.star_model_ = LogisticRegression(
            C=self.C, solver="lbfgs", max_iter=self.max_iter, random_state=self.random_state,
            class_weight=weights if self.class_weight_power else None,
        ).fit(x, ratings)
        self.classes_ = LABELS.copy()
        self.n_features_in_ = x.shape[1]
        return self

    def predict_stars(self, x):
        return self.star_model_.predict(x)

    def predict_proba(self, x):
        star_proba = self.star_model_.predict_proba(x)
        column = {int(s): i for i, s in enumerate(self.star_model_.classes_)}
        return np.column_stack(
            [
                star_proba[:, column[1]] + star_proba[:, column[2]],
                star_proba[:, column[3]],
                star_proba[:, column[4]] + star_proba[:, column[5]],
            ]
        )


class ScoreFusionModel:
    """Sözcüksel ve anlamsal modellerin standartlaştırılmış skor füzyonu.

    Girdi matrisi ``[sözcüksel | anlamsal]`` sütun bloklarından oluşur; ``n_lexical`` ayırma
    noktasıdır. Ölçekleme istatistikleri ve ağırlık yalnızca eğitimden (OOF) belirlenir.
    """

    def __init__(self, lexical_model, semantic_model, n_lexical: int, semantic_weight: float, stats: dict[str, tuple[float, float]]):
        self.lexical_model = lexical_model
        self.semantic_model = semantic_model
        self.n_lexical = int(n_lexical)
        self.semantic_weight = float(semantic_weight)
        self.stats = stats
        self.classes_ = LABELS.copy()

    def component_scores(self, x):
        x = sparse.csr_matrix(x)
        lexical = decision_scores(self.lexical_model, x[:, : self.n_lexical])
        semantic = decision_scores(self.semantic_model, x[:, self.n_lexical :])
        return lexical, semantic

    def decision_function(self, x):
        lexical, semantic = self.component_scores(x)
        (lm, ls), (sm, ss) = self.stats["lexical"], self.stats["semantic"]
        return (1 - self.semantic_weight) * (lexical - lm) / ls + self.semantic_weight * (semantic - sm) / ss

    def predict(self, x):
        return LABELS[np.argmax(self.decision_function(x), axis=1)]


class DenseMLPClassifier(ClassifierMixin, BaseEstimator):
    """Küçük (384 boyutlu) gömme bloğu için yoğun girdili MLP.

    Erken durdurma (iç doğrulama payı) ve L2 ağırlık çürümesi (``alpha``) kullanır; scikit-learn
    MLP dropout desteklemez. Yalnızca düşük boyutlu anlamsal blokta kullanılır; TF-IDF matrisleri
    asla yoğunlaştırılmaz.
    """

    def __init__(self, hidden=128, alpha=1e-3, random_state=42):
        self.hidden = hidden
        self.alpha = alpha
        self.random_state = random_state

    @staticmethod
    def _dense(x):
        if sparse.issparse(x):
            if x.shape[1] > 4096:
                raise ValueError("DenseMLPClassifier yalnızca düşük boyutlu girdiler içindir.")
            return x.toarray()
        return np.asarray(x)

    def fit(self, x, y):
        from sklearn.neural_network import MLPClassifier

        self.model_ = MLPClassifier(
            hidden_layer_sizes=(self.hidden,), alpha=self.alpha, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=5, max_iter=200, batch_size=256, random_state=self.random_state,
        ).fit(self._dense(x), label_codes(y))  # sklearn 1.8: erken durdurma string etiketlerde hata verir
        self.classes_ = LABELS[self.model_.classes_]
        self.n_iter_ = self.model_.n_iter_
        return self

    def predict_log_proba(self, x):
        return self.model_.predict_log_proba(self._dense(x))

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_log_proba(x), axis=1)]
