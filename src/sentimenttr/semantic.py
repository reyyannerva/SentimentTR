"""G09.1: CPU üzerinde dondurulmuş çok dilli cümle kodlayıcı ile anlamsal temsil.

Kodlayıcı proje verisiyle hiçbir zaman eğitilmez (dondurulmuş); deterministik gömmeler
yalnızca train/validation metinleri için hesaplanıp D: üzerinde önbelleğe alınır.
Gömmeler üzerindeki öğrenilen dönüşümler (ölçekleme vb.) yalnızca eğitimde fit edilir.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from sentimenttr import config

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_LICENSE = "MIT"
TEXT_PREFIX = "query: "  # E5 belgeleri sınıflandırma/simetrik görevler için "query: " önerir.
MAX_LENGTH = 128
BATCH_SIZE = 64
THREADS = 8
EMBEDDING_DIR = config.MODELS_DIR / "g091" / "embeddings"


def configure_model_cache() -> dict[str, str]:
    """HF/Torch önbelleklerini proje içine (D:) yönlendirir; indirmeden önce çağrılmalıdır."""
    paths = config.configure_local_storage()
    for key, sub in (("HF_HOME", "huggingface"), ("TORCH_HOME", "torch")):
        target = config.PROJECT_ROOT / ".cache" / sub
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
        paths[key] = str(target)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    return paths


class SemanticEncoder:
    """Dondurulmuş transformer kodlayıcı; ortalama havuzlama + L2 normalizasyon."""

    def __init__(self, model_id: str = MODEL_ID, max_length: int = MAX_LENGTH,
                 batch_size: int = BATCH_SIZE, threads: int = THREADS, prefix: str = TEXT_PREFIX):
        self.model_id = model_id
        self.max_length = max_length
        self.batch_size = batch_size
        self.threads = threads
        self.prefix = prefix
        self._model = None
        self._tokenizer = None
        self.revision: str | None = None
        self.dimension: int | None = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_model"] = None
        state["_tokenizer"] = None
        return state

    def load(self) -> "SemanticEncoder":
        if self._model is None:
            configure_model_cache()
            import torch
            from transformers import AutoModel, AutoTokenizer

            torch.set_num_threads(self.threads)
            kwargs = {"revision": self.revision} if self.revision else {}
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, **kwargs)
            self._model = AutoModel.from_pretrained(self.model_id, **kwargs).eval()
            self.revision = self.revision or getattr(self._model.config, "_commit_hash", None)
            self.dimension = int(self._model.config.hidden_size)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        """Metinleri kodlar; doldurmayı azaltmak için uzunluğa göre sıralar, sırayı geri yükler."""
        self.load()
        import torch

        prefixed = [self.prefix + text for text in texts]
        order = np.argsort([len(text) for text in prefixed], kind="stable")
        output = np.zeros((len(texts), self.dimension), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                index = order[start : start + self.batch_size]
                batch = self._tokenizer(
                    [prefixed[i] for i in index], padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                )
                hidden = self._model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                output[index] = pooled.numpy()
        return output

    def describe(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "license": MODEL_LICENSE,
            "dimension": self.dimension,
            "max_length": self.max_length,
            "prefix": self.prefix,
            "pooling": "attention-mask ortalama havuzlama + L2 normalizasyon",
            "threads": self.threads,
            "batch_size": self.batch_size,
        }


def ids_digest(review_ids: list[str]) -> str:
    return hashlib.sha256("\n".join(review_ids).encode("utf-8")).hexdigest()


def cached_embeddings(encoder: SemanticEncoder, name: str, review_ids: list[str], texts: list[str],
                      cache_dir: Path = EMBEDDING_DIR, chunk_size: int = 4096, progress=print) -> np.ndarray:
    """Parça parça kodlar ve kaydeder; kesintide kalınan yerden devam eder."""
    target = cache_dir / name
    target.mkdir(parents=True, exist_ok=True)
    meta_path = target / "meta.json"
    digest = ids_digest(review_ids)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("ids_sha256") != digest or meta.get("model_id") != encoder.model_id:
            raise RuntimeError(f"{name} gömme önbelleği farklı kayıt/model için oluşturulmuş.")
    chunks = []
    started = time.perf_counter()
    for number, start in enumerate(range(0, len(texts), chunk_size)):
        path = target / f"chunk_{number:04d}.npy"
        if path.exists():
            chunks.append(np.load(path))
            continue
        vectors = encoder.encode(texts[start : start + chunk_size])
        np.save(path, vectors)
        chunks.append(vectors)
        done = min(start + chunk_size, len(texts))
        rate = done / max(time.perf_counter() - started, 1e-9)
        progress(f"  {name}: {done:,}/{len(texts):,} ({rate:.0f} metin/sn)")
    embeddings = np.vstack(chunks) if chunks else np.zeros((0, encoder.dimension or 0), np.float32)
    meta = {"ids_sha256": digest, "records": len(review_ids), **encoder.describe()}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return embeddings


class EmbeddingScaler:
    """Eğitimde fit edilen standartlaştırma; satır normu ≈ 1 olacak şekilde √boyut ile bölünür."""

    def fit(self, embeddings: np.ndarray) -> "EmbeddingScaler":
        self.mean_ = embeddings.mean(axis=0)
        self.scale_ = embeddings.std(axis=0) + 1e-6
        self.divisor_ = float(np.sqrt(embeddings.shape[1]))
        return self

    def transform(self, embeddings: np.ndarray) -> sparse.csr_matrix:
        scaled = ((embeddings - self.mean_) / self.scale_ / self.divisor_).astype(np.float32)
        return sparse.csr_matrix(scaled)


class HybridVectorizer:
    """Sözcüksel CombinedVectorizer + (ağırlıklı) ölçeklenmiş anlamsal gömme bloğu."""

    def __init__(self, lexical, encoder: SemanticEncoder, scaler: EmbeddingScaler, semantic_weight: float = 1.0):
        self.lexical = lexical
        self.encoder = encoder
        self.scaler = scaler
        self.semantic_weight = float(semantic_weight)

    @property
    def n_features(self) -> int:
        return (self.lexical.n_features if self.lexical else 0) + int(self.scaler.mean_.shape[0])

    def transform(self, texts) -> sparse.csr_matrix:
        texts = list(texts)
        semantic = self.scaler.transform(self.encoder.encode(texts))
        if self.semantic_weight != 1.0:
            semantic = semantic * np.float32(self.semantic_weight)
        if self.lexical is None:
            return semantic.tocsr()
        return sparse.hstack([self.lexical.transform(texts), semantic], format="csr", dtype=np.float32)

    def describe(self) -> list[dict[str, Any]]:
        return (self.lexical.describe() if self.lexical else []) + [
            {"representation": "e5", "weight": self.semantic_weight, "features": int(self.scaler.mean_.shape[0])}
        ]
