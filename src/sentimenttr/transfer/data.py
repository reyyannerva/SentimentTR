"""G57 veri katmanı: doğrulanmış paketten fit / dev / val çerçeveleri.

* Veri dosyaları G37 paketindekilerle **bayt bayt aynıdır** (``sentimenttr_colab_v1.csv`` + ``g37_text_views.csv``);
  dolayısıyla bölüm atamaları, etiketler ve dev ayrımı G37/G56 ile aynıdır. Test bölümü pakette yoktur.
* ``fit``  = train ∧ dev_holdout = 0  (eğitim; tek eğitim kaynağı, TAPT dahil)
* ``dev``  = train ∧ dev_holdout = 1  (grup-ayrık; kontrol noktası seçimi, ofset/füzyon uydurma)
* ``val``  = validation               (daha önce defalarca incelenmiş geliştirme doğrulaması; bağımsız test DEĞİLDİR)
* Yıldız puanı (``rating``) yalnız analiz içindir; hiçbir modele girdi olarak verilmez.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_FILE = "data/sentimenttr_colab_v1.csv"
VIEWS_FILE = "data/g37_text_views.csv"
LABELS = ["Olumsuz", "Nötr", "Olumlu"]
SPLITS = ("fit", "dev", "val")
TEXT_VIEWS = ("text", "cased_masked")


class DataError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_package(package_dir: Path) -> dict[str, Any]:
    """Manifestteki her dosyanın SHA-256'sı, test yokluğu ve etiket eşlemesi. Tek uyuşmazlıkta durur."""
    package_dir = Path(package_dir)
    manifest = json.loads((package_dir / "manifest.json").read_text(encoding="utf-8"))
    bad = [n for n, h in manifest["files"].items() if not (package_dir / n).exists() or sha256_file(package_dir / n) != h]
    if bad:
        raise DataError(f"Paket SHA-256 doğrulaması başarısız: {bad[:5]}")
    if manifest.get("test_records", 1) != 0:
        raise DataError("Manifest test kaydı bildiriyor; paket kullanılmaz.")
    if manifest.get("label_map") != {"Olumsuz": 0, "Nötr": 1, "Olumlu": 2}:
        raise DataError(f"Beklenmeyen etiket eşlemesi: {manifest.get('label_map')}")
    return manifest


def data_fingerprint(package_dir: Path) -> str:
    """G37 ile aynı tanım: sha256(sha(veri) + sha(görünümler))."""
    package_dir = Path(package_dir)
    return hashlib.sha256((sha256_file(package_dir / DATA_FILE) + sha256_file(package_dir / VIEWS_FILE)).encode()).hexdigest()


def split_frames(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if "test" in set(data["split"]):
        raise DataError("Test bölümü veride; eğitim başlatılmaz.")
    if set(data["label_id"].unique()) - {0, 1, 2}:
        raise DataError("Geçersiz etiket kimliği.")
    mapping = dict(zip(data["label"], data["label_id"]))
    if any(mapping.get(lbl) != i for i, lbl in enumerate(LABELS)):
        raise DataError(f"Etiket adı–kimlik eşlemesi bozuk: {mapping}")
    train = data[data["split"] == "train"].sort_values("sample_index")
    frames = {
        "fit": train[train["dev_holdout"] == 0].reset_index(drop=True),
        "dev": train[train["dev_holdout"] == 1].reset_index(drop=True),
        "val": data[data["split"] == "validation"].sort_values("sample_index").reset_index(drop=True),
    }
    fit_groups, dev_groups = set(frames["fit"]["group"]), set(frames["dev"]["group"])
    if fit_groups & dev_groups:
        raise DataError("fit ve dev metin grupları çakışıyor (grup-ayrıklık bozuk).")
    return frames


def load_frames(package_dir: Path, verify: bool = True) -> tuple[dict[str, pd.DataFrame], dict[str, Any], str]:
    package_dir = Path(package_dir)
    manifest = verify_package(package_dir) if verify else {}
    data = pd.read_csv(package_dir / DATA_FILE, keep_default_na=False)
    views = pd.read_csv(package_dir / VIEWS_FILE, keep_default_na=False)[["split", "sample_index", "cased_masked"]]
    data = data.merge(views, on=["split", "sample_index"], how="left", validate="one_to_one")
    if data["cased_masked"].isna().any():
        raise DataError("Harf düzeni korunmuş görünüm her kayıt için mevcut değil.")
    frames = split_frames(data)
    return frames, manifest, data_fingerprint(package_dir)


def subsample(frames: dict[str, pd.DataFrame], n: dict[str, int], seed: int = 0) -> dict[str, pd.DataFrame]:
    """Yalnız duman testi: her bölümden tabakalı küçük alt küme (bilimsel sonuç üretmez)."""
    out = {}
    for k, f in frames.items():
        m = n.get(k, len(f))
        parts = [g.sample(n=max(2, int(round(m * len(g) / len(f)))), random_state=seed) for _, g in f.groupby("label_id")]
        out[k] = pd.concat(parts).sort_values("sample_index").reset_index(drop=True)
    return out


def class_weights(labels: np.ndarray, power: float = 0.5) -> np.ndarray:
    """T02 ağırlıkları: w_c = (n / (3·n_c))^p — **yalnız fit** sayımlarından. p = 0,5 → [2.4503, 2.6212, 0.6099]."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=3).astype(float)
    if (counts == 0).any():
        raise DataError("Bir sınıfta hiç fit kaydı yok.")
    return (counts.sum() / (3 * counts)) ** power


def dev_folds(groups: np.ndarray, k: int = 2) -> np.ndarray:
    """Dev'in grup-ayrık, deterministik k katı (grup kimliğinin SHA-256'sına göre). Çapraz uydurulmuş ofset skoru için."""
    return np.array([int(hashlib.sha256(str(g).encode()).hexdigest(), 16) % k for g in groups], dtype=int)
