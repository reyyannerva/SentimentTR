"""G27 — Model artefakt güveni ve sürümleme.

Üç güven düzeyi:
1. **Orijinal dondurulmuş** (``reports/metrics/final_model_registry.json``, depoda): G092-T02. Özetler depodaki kayıtla
   doğrulanır; uyuşmazlıkta kullanılmaz.
2. **Yerel kayıtlı** (``artifacts/models/local_registry.json``, Git dışı): Kullanıcının kendi ortamında yeniden eğittiği
   (ör. Colab veya ``python -m sentimenttr.finetune``) bir paket. Yalnızca açık ``--trust`` onayıyla ve şu denetimler
   geçerse kaydedilir: safetensors ağırlıkları (pickle yok), 3 sınıflı dizi sınıflandırıcı yapılandırması, tokenizer,
   bölme parmak izi = dondurulmuş değer, test bölümüne erişilmemiş olması. Kayıt anında tüm dosyaların SHA-256 özetleri
   alınır; sonraki her yüklemede yeniden doğrulanır. Kalibrasyon, paketin kendi dev logitleriyle (varsa) sıcaklık
   ölçeklemeyle fit edilir ve model özetine bağlanır.
3. **Güvenilmeyen / bozuk**: Özeti uyuşmayan, kaydedilmemiş veya pickle içeren paket yüklenmez.

Bütünlük doğrulaması hiçbir koşulda devre dışı bırakılmaz. Etkin modelin metrikleri (validation; test yalnızca
dondurulmuş model için) bu modülden okunur; böylece uygulama başka bir modelin metriklerini göstermez.

Kullanım:
    python -m sentimenttr.model_registry list
    python -m sentimenttr.model_registry register artifacts/models/g21/G21-R43 --model-id YEREL-R43 --trust
    set SENTIMENTTR_MODEL=YEREL-R43   (uygulamada yerel modeli seçmek için; varsayılan: dondurulmuş G092-T02)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from sentimenttr import config

FROZEN_REGISTRY = config.METRICS_DIR / "final_model_registry.json"
LOCAL_REGISTRY = config.MODELS_DIR / "local_registry.json"
EXPECTED_ASSIGNMENT_FINGERPRINT = "4aa0b26ace49a6302b1837cd9b7bd46579a6a6fc4d61797593b238081a7f7aaa"
FORBIDDEN_SUFFIXES = (".pkl", ".pickle", ".joblib", ".bin", ".pt", ".pth")
REQUIRED = ("model/model.safetensors", "model/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")


class TrustError(RuntimeError):
    """Artefakt güven denetimi başarısız."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(config.PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def load_local_registry(path: Path = LOCAL_REGISTRY) -> dict[str, Any]:
    if not path.exists():
        return {"registry_version": 1, "models": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _bundle_metadata(bundle: Path) -> dict[str, Any]:
    """Colab (G09.2) veya finetune.py biçimindeki paketten eğitim ve veri meta verisini okur."""
    if (bundle / "metrics.json").exists() and "config" in json.loads((bundle / "metrics.json").read_text(encoding="utf-8")):
        metrics = json.loads((bundle / "metrics.json").read_text(encoding="utf-8"))
        return {"format": "finetune", "fingerprint": metrics["data"]["assignment_fingerprint"],
                "test_accessed": metrics["data"]["test_partition_accessed"], "max_length": metrics["config"]["max_len"],
                "validation": metrics["validation"], "config": metrics["config"], "environment": metrics.get("environment")}
    if (bundle / "run_manifest.json").exists():
        manifest = json.loads((bundle / "run_manifest.json").read_text(encoding="utf-8"))
        training = json.loads((bundle / "training_config.json").read_text(encoding="utf-8"))
        metrics = json.loads((bundle / "metrics.json").read_text(encoding="utf-8")) if (bundle / "metrics.json").exists() else {}
        return {"format": "colab_g092", "fingerprint": manifest["assignment_fingerprint"],
                "test_accessed": manifest.get("test_partition_accessed", True), "max_length": training["max_length"],
                "validation": metrics.get("validation"), "config": training, "environment": {k: manifest.get(k) for k in ("gpu", "torch", "transformers")}}
    raise TrustError("Paket meta verisi bulunamadı (metrics.json veya run_manifest.json).")


def _fit_local_calibration(bundle: Path, model_sha: str) -> dict[str, Any] | None:
    from sentimenttr.calibration import apply_calibration, confidence_thresholds, fit_temperature
    from sentimenttr.finetune import load_export

    dev_path = bundle / "logits_dev.npy"
    if not dev_path.exists():
        return None
    _, dev, _, _ = load_export()
    logits = np.load(dev_path)
    if len(logits) != len(dev):
        return None
    y = dev["label_id"].to_numpy()
    spec = {"method": "temperature", "temperature": round(fit_temperature(logits, y), 6)}
    proba = apply_calibration(logits, spec)
    high, medium = confidence_thresholds(proba.max(1), (proba.argmax(1) == y).astype(float))
    return {**spec, "thresholds": {"high": high, "medium": medium}, "model_sha256": model_sha,
            "fitted_on": "train içi grup-ayrık dev ayrımı", "version": 1}


def register(bundle_dir: Path, model_id: str, trust: bool, registry_path: Path = LOCAL_REGISTRY) -> dict[str, Any]:
    bundle = Path(bundle_dir).resolve()
    if not trust:
        raise TrustError("Yerel model kaydı açık onay gerektirir: --trust ekleyin (paketi sizin ürettiğinizi doğrular).")
    if model_id == "G092-T02" or not model_id.replace("-", "").replace("_", "").isalnum():
        raise TrustError("Geçersiz veya ayrılmış model kimliği.")
    missing = [r for r in REQUIRED if not (bundle / r).exists()]
    if missing:
        raise TrustError(f"Eksik dosyalar: {missing}")
    forbidden = [p.name for p in (bundle / "model").rglob("*") if p.suffix.lower() in FORBIDDEN_SUFFIXES]
    if forbidden:
        raise TrustError(f"Model dizininde pickle tabanlı dosya var, kabul edilmez: {forbidden}")
    model_config = json.loads((bundle / "model" / "config.json").read_text(encoding="utf-8"))
    if model_config.get("architectures") != ["BertForSequenceClassification"] or len(model_config.get("id2label", {})) != 3:
        raise TrustError("Yalnızca 3 sınıflı BertForSequenceClassification paketleri kaydedilebilir.")
    meta = _bundle_metadata(bundle)
    if meta["fingerprint"] != EXPECTED_ASSIGNMENT_FINGERPRINT:
        raise TrustError("Paketin bölme parmak izi dondurulmuş bölmeyle uyuşmuyor.")
    if meta["test_accessed"] is not False:
        raise TrustError("Paket test bölümüne erişildiğini bildiriyor veya bilgi yok; kabul edilmez.")
    files = [p for p in bundle.rglob("*") if p.is_file() and p.suffix.lower() not in (".npy", ".csv", ".png")]
    hashes = {p.relative_to(bundle).as_posix(): sha256_file(p) for p in sorted(files)}
    registry = load_local_registry(registry_path)
    entry = {
        "model_id": model_id, "kind": "transformer", "trust": "yerel kayıtlı (kullanıcı onaylı)",
        "bundle_dir": _rel(bundle), "artifact_sha256": hashes, "max_length": meta["max_length"],
        "format": meta["format"], "training_config": meta["config"], "environment": meta["environment"],
        "assignment_fingerprint": meta["fingerprint"], "validation_metrics": meta["validation"],
        "test_metrics": None, "calibration": _fit_local_calibration(bundle, hashes["model/model.safetensors"]),
        "registered": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": "Bağımsız test değerlendirmesi yoktur; validation metrikleri geliştirme kümesine aittir.",
    }
    registry["models"][model_id] = entry
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


def verify_entry(entry: dict[str, Any]) -> Path:
    bundle = config.PROJECT_ROOT / entry["bundle_dir"] if not Path(entry["bundle_dir"]).is_absolute() else Path(entry["bundle_dir"])
    for name, digest in entry["artifact_sha256"].items():
        path = bundle / name
        if not path.exists() or sha256_file(path) != digest:
            raise TrustError(f"Yerel artefakt doğrulanamadı: {name}")
    return bundle


def requested_model_id() -> str:
    return os.environ.get("SENTIMENTTR_MODEL", "G092-T02").strip() or "G092-T02"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SentimentTR model kaydı")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    reg = sub.add_parser("register")
    reg.add_argument("bundle")
    reg.add_argument("--model-id", required=True)
    reg.add_argument("--trust", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "list":
        frozen = json.loads(FROZEN_REGISTRY.read_text(encoding="utf-8"))
        print(f"[dondurulmuş] {frozen['selected_model_id']}  {frozen['artifact_dir']}")
        for model_id, entry in load_local_registry()["models"].items():
            print(f"[yerel]       {model_id}  {entry['bundle_dir']}  kayıt {entry['registered']}")
        return 0
    entry = register(Path(args.bundle), args.model_id, args.trust)
    print(f"Kaydedildi: {entry['model_id']} ({len(entry['artifact_sha256'])} dosya özeti). Kullanmak için: "
          f"set SENTIMENTTR_MODEL={entry['model_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
