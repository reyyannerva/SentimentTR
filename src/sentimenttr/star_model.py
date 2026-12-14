"""G22: Deneysel 1–5 yıldız tahmini (G21-MT çok görevli BERTurk modelinin yıldız başlığı).

Güvenlik ve dürüstlük kuralları:
* Model yalnızca ``safetensors`` biçiminden ve depodaki ``resources/star_model_G21-MT.json`` kaydında sabitlenmiş
  SHA-256 özeti eşleşirse yüklenir; joblib/pickle hiçbir zaman açılmaz.
* Yıldız, 3 sınıf tahmininden türetilmez; ayrı bir başlığın çıktısıdır. Etkin 3 sınıf modeliyle uyuşmazlık
  arayüzde gizlenmez.
* Bütün metrikler validation bölümüne aittir (test bölümüne erişilmedi). Yıldız olasılıkları kalibre edilmemiştir.
* Gösterim ölçütü ``docs/g17_deney_protokolu.md`` §6: validation QWK ≥ 0,60, 1★ ve 5★ F1 ≥ 0,50.

Manifest yeniden üretimi (yalnızca validation metrikleri okunur)::

    python -m sentimenttr.star_model --write-manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from sentimenttr import config

STAR_MODEL_ID = "G21-MT"
STAR_MODEL_DIR = config.MODELS_DIR / "g21" / STAR_MODEL_ID
WEIGHTS = "model/multitask.safetensors"
MANIFEST_NAME = f"star_model_{STAR_MODEL_ID}.json"
CRITERIA = {"min_qwk": 0.60, "min_f1_star1": 0.50, "min_f1_star5": 0.50}
STARS = np.arange(1, 6)


class StarModelError(RuntimeError):
    """Yıldız modeli bulunamadı, doğrulanamadı veya gösterim ölçütünü karşılamıyor."""


def meets_criteria(metrics: dict[str, Any]) -> dict[str, Any]:
    """Protokol §6 gösterim ölçütü; ``metrics`` ``finetune.star_metrics`` çıktısıdır (validation)."""
    checks = {
        "qwk": metrics["qwk"] >= CRITERIA["min_qwk"],
        "f1_star1": metrics["per_star"]["1"]["f1"] >= CRITERIA["min_f1_star1"],
        "f1_star5": metrics["per_star"]["5"]["f1"] >= CRITERIA["min_f1_star5"],
    }
    return {"checks": checks, "passed": all(checks.values()), "criteria": CRITERIA}


def load_manifest() -> dict[str, Any] | None:
    try:
        text = resources.files("sentimenttr").joinpath("resources", MANIFEST_NAME).read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return None
    return json.loads(text)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(proba5: np.ndarray) -> list[dict[str, Any]]:
    """Satır başına en olası yıldız, beklenen yıldız (olasılık ağırlıklı ortalama) ve gruplanmış duygu."""
    from sentimenttr.evaluation import CLASS_ORDER

    out = []
    for row in proba5:
        grouped = np.array([row[0] + row[1], row[2], row[3] + row[4]])
        out.append({
            "star_probabilities": {int(s): round(float(p), 4) for s, p in zip(STARS, row)},
            "most_likely_star": int(STARS[int(np.argmax(row))]),
            "expected_star": round(float((STARS * row).sum()), 2),
            "grouped_class": CLASS_ORDER[int(np.argmax(grouped))],
            "grouped_probabilities": {c: round(float(p), 4) for c, p in zip(CLASS_ORDER, grouped)},
            "top_probability": round(float(row.max()), 4),
        })
    return out


class StarModel:
    """CPU'da çalışan, hash doğrulamalı deneysel yıldız tahmincisi."""

    def __init__(self, bundle_dir: Path = STAR_MODEL_DIR, manifest: dict[str, Any] | None = None, threads: int = 8):
        manifest = manifest if manifest is not None else load_manifest()
        if manifest is None:
            raise StarModelError("Yıldız modeli kaydı (manifest) paket içinde bulunamadı.")
        if not manifest.get("display_criteria", {}).get("passed"):
            raise StarModelError("Yıldız modeli validation gösterim ölçütünü karşılamıyor; arayüzde gösterilmez.")
        bundle_dir = Path(bundle_dir)
        weights = bundle_dir / WEIGHTS
        if not weights.is_file():
            raise StarModelError(f"Yıldız modeli ağırlıkları bulunamadı: {weights}")
        if _sha256(weights) != manifest["model_sha256"]:
            raise StarModelError("Yıldız modeli ağırlıklarının SHA-256 özeti kayıtla eşleşmiyor; yüklenmedi.")

        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, BertConfig, BertModel

        torch.set_num_threads(threads)
        encoder_config = BertConfig.from_json_file(str(bundle_dir / "model" / "encoder_config.json"))

        class _MultiTask(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = BertModel(encoder_config, add_pooling_layer=True)
                self.head3 = torch.nn.Linear(encoder_config.hidden_size, 3)
                self.head5 = torch.nn.Linear(encoder_config.hidden_size, 5)

            def forward(self, input_ids, attention_mask):
                pooled = self.encoder(input_ids=input_ids, attention_mask=attention_mask).pooler_output
                return self.head3(pooled), self.head5(pooled)

        model = _MultiTask()
        state = load_file(str(weights))
        # Eğitimde kullanılan position_ids tamponu sürüme göre durum sözlüğünde bulunmayabilir; diğer anahtarlar tam eşleşmeli.
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.endswith("position_ids")]
        if missing or unexpected:
            raise StarModelError(f"Yıldız modeli ağırlıkları mimariyle eşleşmiyor (eksik {len(missing)}, fazla {len(unexpected)}).")
        self.model = model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(bundle_dir / "tokenizer")
        self.max_length = int(manifest["max_length"])
        self.manifest = manifest
        self._torch = torch

    def predict(self, texts: list[str]) -> list[dict[str, Any]]:
        """Yalnızca girdi kalite kapısından geçmiş metinler verilmelidir."""
        from sentimenttr.features import prepare_inference_texts
        from sentimenttr.finetune import softmax
        from sentimenttr.transformer_integration import mask_mentions

        clean = [mask_mentions(t) for t in prepare_inference_texts(list(texts))]
        with self._torch.inference_mode():
            batch = self.tokenizer(clean, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
            _, logits5 = self.model(batch["input_ids"], batch["attention_mask"])
        return summarize(softmax(logits5.float().numpy()))


@lru_cache(maxsize=1)
def available() -> bool:
    manifest = load_manifest()
    return bool(manifest and manifest.get("display_criteria", {}).get("passed") and (STAR_MODEL_DIR / WEIGHTS).is_file())


def _star_ece(stars_true: np.ndarray, proba5: np.ndarray, bins: int = 10) -> float:
    conf = proba5.max(1)
    correct = (STARS[proba5.argmax(1)] == stars_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def _group_bootstrap(stars_true: np.ndarray, pred: np.ndarray, groups: np.ndarray, reps: int = 1000,
                     seed: int = 42) -> dict[str, list[float]]:
    """``text_group_id`` önekli grup bootstrap'ı ile QWK ve 1★/5★ F1 için %95 yüzdelik aralıklar."""
    from sklearn.metrics import cohen_kappa_score, f1_score

    _, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    qwk, f1_1, f1_5 = [], [], []
    for _ in range(reps):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        qwk.append(cohen_kappa_score(stars_true[idx], pred[idx], weights="quadratic"))
        f1 = f1_score(stars_true[idx], pred[idx], labels=[1, 5], average=None, zero_division=0)
        f1_1.append(f1[0])
        f1_5.append(f1[1])
    ci = lambda a: [round(float(x), 4) for x in np.percentile(a, [2.5, 97.5])]  # noqa: E731
    return {"qwk": ci(qwk), "f1_star1": ci(f1_1), "f1_star5": ci(f1_5), "reps": reps, "unit": "text_group_id öneki"}


def write_manifest() -> dict[str, Any]:
    """Validation metriklerinden ve ağırlık özetinden manifesti üretir (test bölümü okunmaz)."""
    from sentimenttr.finetune import load_export, softmax, star_metrics

    _, _, val, _ = load_export()
    proba5 = softmax(np.load(STAR_MODEL_DIR / "logits5_val.npy"))
    stars_true = val["rating"].to_numpy()
    metrics = star_metrics(stars_true, proba5)
    run = json.loads((STAR_MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    head3 = np.load(STAR_MODEL_DIR / "logits_val.npy").argmax(1)
    grouped = np.column_stack([proba5[:, :2].sum(1), proba5[:, 2], proba5[:, 3:].sum(1)]).argmax(1)
    manifest = {
        "model_id": STAR_MODEL_ID,
        "status": "deneysel",
        "model_sha256": _sha256(STAR_MODEL_DIR / WEIGHTS),
        "weights_format": "safetensors",
        "max_length": int(run["config"]["max_len"]),
        "seed": int(run["config"]["seed"]),
        "evaluation_split": "validation (15.949 kayıt); test bölümüne erişilmedi",
        "test_partition_accessed": False,
        "probabilities_calibrated": False,
        "validation": {
            "accuracy": round(metrics["accuracy"], 4), "macro_f1": round(metrics["macro_f1"], 4),
            "qwk": round(metrics["qwk"], 4), "mae_most_likely": round(metrics["mae_most_likely"], 4),
            "mae_expected": round(metrics["mae_expected"], 4), "adjacent_accuracy": round(metrics["adjacent_accuracy"], 4),
            "per_star_f1": {k: round(v["f1"], 4) for k, v in metrics["per_star"].items()},
            "per_star_support": {k: v["support"] for k, v in metrics["per_star"].items()},
            "top_star_ece": round(_star_ece(stars_true, proba5), 4),
            "mt_head_consistency_3class_vs_grouped_stars": round(float((head3 == grouped).mean()), 4),
            "bootstrap_ci95": _group_bootstrap(stars_true, STARS[proba5.argmax(1)], val["group"].to_numpy()),
        },
        "display_criteria": meets_criteria(metrics),
        "protocol": "docs/g17_deney_protokolu.md §6",
    }
    path = Path(__file__).parent / "resources" / MANIFEST_NAME
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args(argv)
    if args.write_manifest:
        print(json.dumps(write_manifest(), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
