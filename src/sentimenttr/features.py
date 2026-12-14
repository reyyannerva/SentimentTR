"""G07: kelime ve karakter düzeyinde TF-IDF temsilleri.

Vektörleştiriciler yalnızca eğitim metinleri üzerinde fit edilir; doğrulama ve çıkarım
metinleri yalnızca ``transform`` edilir. Girdi her zaman G04 ``clean_text`` alanıdır.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from sentimenttr.preprocessing import preprocess_text_series

import pandas as pd

# Türkçe'ye duyarlı küçük harfe çevirme G04'te yapıldı; burada lowercase=False.
# Kelime deseni tek karakterli kelimeleri, noktalama işaretlerini ve emojileri ayrı
# belirteç olarak korur (ör. "!", "😍", "5").
WORD_TOKEN_PATTERN = r"(?u)\w+|[^\w\s]"

REPRESENTATION_PARAMS: dict[str, dict[str, Any]] = {
    "word": {
        "analyzer": "word",
        "token_pattern": WORD_TOKEN_PATTERN,
        "ngram_range": (1, 2),
        "min_df": 2,
        "sublinear_tf": True,
        "lowercase": False,
        "dtype": np.float32,
    },
    "char": {
        "analyzer": "char",
        "ngram_range": (3, 5),
        "min_df": 2,
        "sublinear_tf": True,
        "lowercase": False,
        "dtype": np.float32,
    },
}

# G09 için sınırlı sayıda alternatif (yalnızca eğitimde fit edilir).
REPRESENTATION_PARAMS["word_1_3"] = {**REPRESENTATION_PARAMS["word"], "ngram_range": (1, 3)}
REPRESENTATION_PARAMS["word_df1"] = {**REPRESENTATION_PARAMS["word"], "min_df": 1}
REPRESENTATION_PARAMS["char_wb_2_5"] = {**REPRESENTATION_PARAMS["char"], "analyzer": "char_wb", "ngram_range": (2, 5)}


class CombinedVectorizer:
    """Fit edilmiş vektörleştiricilerin ağırlıklı seyrek yatay birleşimi.

    Blok sırası sabittir; her blok kendi L2 normunu korur ve ``weight`` ile ölçeklenir.
    """

    def __init__(self, blocks: list[tuple[str, TfidfVectorizer, float]]):
        if not blocks:
            raise ValueError("En az bir temsil bloğu gerekir.")
        self.blocks = [(name, vectorizer, float(weight)) for name, vectorizer, weight in blocks]

    @property
    def block_sizes(self) -> list[int]:
        return [len(vectorizer.vocabulary_) for _, vectorizer, _ in self.blocks]

    @property
    def n_features(self) -> int:
        return sum(self.block_sizes)

    def transform(self, texts: Iterable[str]) -> sparse.csr_matrix:
        texts = list(texts)
        parts = []
        for _, vectorizer, weight in self.blocks:
            part = vectorizer.transform(texts)
            parts.append(part * np.float32(weight) if weight != 1.0 else part)
        return sparse.hstack(parts, format="csr", dtype=np.float32)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {"representation": name, "weight": weight, "features": size}
            for (name, _, weight), size in zip(self.blocks, self.block_sizes)
        ]


def build_vectorizer(representation: str) -> TfidfVectorizer:
    """Adı verilen temsil için fit edilmemiş bir TF-IDF vektörleştirici döndürür."""
    if representation not in REPRESENTATION_PARAMS:
        raise ValueError(f"Bilinmeyen temsil: {representation}")
    return TfidfVectorizer(**REPRESENTATION_PARAMS[representation])


def public_params(representation: str) -> dict[str, Any]:
    """Raporlanabilir (JSON uyumlu) yapılandırma."""
    params = dict(REPRESENTATION_PARAMS[representation])
    params["ngram_range"] = list(params["ngram_range"])
    params["dtype"] = np.dtype(params["dtype"]).name
    return params


def matrix_stats(matrix: sparse.spmatrix) -> dict[str, Any]:
    rows, cols = matrix.shape
    nnz = int(matrix.nnz)
    return {
        "shape": [int(rows), int(cols)],
        "nnz": nnz,
        "density": round(nnz / (rows * cols), 8) if rows and cols else 0.0,
        "sparsity": round(1 - nnz / (rows * cols), 8) if rows and cols else 1.0,
        "mean_nnz_per_row": round(nnz / rows, 3) if rows else 0.0,
        "empty_rows": int(np.sum(np.diff(matrix.indptr) == 0)),
    }


def fit_representation(
    representation: str,
    train_texts: Iterable[str],
    validation_texts: Iterable[str],
) -> tuple[TfidfVectorizer, sparse.csr_matrix, sparse.csr_matrix, dict[str, Any]]:
    """Vektörleştiriciyi yalnızca eğitimde fit eder, doğrulamayı yalnızca dönüştürür."""
    vectorizer = build_vectorizer(representation)
    started = time.perf_counter()
    x_train = vectorizer.fit_transform(list(train_texts)).tocsr()
    fit_seconds = time.perf_counter() - started
    vocabulary_size = len(vectorizer.vocabulary_)
    started = time.perf_counter()
    x_validation = vectorizer.transform(list(validation_texts)).tocsr()
    transform_seconds = time.perf_counter() - started
    if len(vectorizer.vocabulary_) != vocabulary_size:
        raise RuntimeError("Doğrulama dönüşümü sözlüğü değiştirdi.")
    # Eski sklearn sürümlerinde min_df ile elenen terimler saklanır; yerel artefaktı küçült.
    if hasattr(vectorizer, "stop_words_"):
        vectorizer.stop_words_ = None
    stats = {
        "representation": representation,
        "config": public_params(representation),
        "vocabulary_size": vocabulary_size,
        "fit_transform_train_seconds": round(fit_seconds, 3),
        "transform_validation_seconds": round(transform_seconds, 3),
        "train_matrix": matrix_stats(x_train),
        "validation_matrix": matrix_stats(x_validation),
    }
    return vectorizer, x_train, x_validation, stats


def prepare_inference_texts(raw_texts: Iterable[object]) -> list[str]:
    """Ham metinlere eğitimdeki G04 ön işlemesinin aynısını uygular."""
    series = pd.Series(list(raw_texts), dtype="object")
    return preprocess_text_series(series)["clean_text"].astype(str).tolist()
