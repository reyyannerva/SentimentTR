"""G09.2: BERTurk GPU eğitimi için veri dışa aktarımı ve Colab sonuçlarının yerel entegrasyonu.

Akış:
  1. ``--export``   Yalnızca train+validation, en az alanla (metin, etiket, yıldız hedefi, kısaltılmış
                    grup anahtarı, sıra numarası, dev ayrımı) dışa aktarılır. Test kaydı yoktur.
  2. Colab          ``notebooks/03_berturk_gpu_egitimi.ipynb`` (kullanıcı onayıyla, kullanıcı tarafından).
  3. ``--import``   Colab paketi güvenli açılır; bölme/dışa aktarım parmak izleri doğrulanır.
  4. ``--evaluate`` Metrikler yerelde logit'lerden yeniden hesaplanır, CPU tahmin eşitliği ölçülür,
                    güvenilirlik kalibrasyonu yalnızca dev ayrımında (eğitim bölümü) fit edilir.
  5. ``--fusion``   T04: G091-010 yapılandırması dev dışı eğitim verisiyle yeniden eğitilir; füzyon
                    ağırlığı dev ayrımında seçilir; validation'da bir kez ölçülür.
  6. ``--compare``  G08–G09.2 karşılaştırma tablosu.

Test bölümü hiçbir adımda okunmaz.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import sqlite3
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedGroupKFold

from sentimenttr import config
from sentimenttr.evaluation import CLASS_ORDER, evaluate_predictions
from sentimenttr.features import CombinedVectorizer, build_vectorizer, prepare_inference_texts
from sentimenttr.inference import MAX_INPUT_CHARS, _invalid, confidence_level
from sentimenttr.preprocessing import EMAIL_PATTERN, EMAIL_TOKEN, PHONE_PATTERN, PHONE_TOKEN, URL_PATTERN, URL_TOKEN
from sentimenttr.training import EXPECTED_ASSIGNMENT_FINGERPRINT, load_development_data, verify_frozen_split

EXPORT_DIR = config.DATA_DIR / "export"
EXPORT_NAME = "sentimenttr_colab_v1"
G092_DIR = config.MODELS_DIR / "g092"
LABEL_TO_ID = {label: i for i, label in enumerate(CLASS_ORDER)}
DEV_FOLDS = 10
GROUP_PREFIX = 16
BERTURK_ID = "dbmdz/bert-base-turkish-cased"
FUSION_GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)
PARITY_SAMPLE = 200
REQUIRED_FILES = (
    "model/config.json", "model/model.safetensors", "tokenizer/tokenizer_config.json",
    "label_map.json", "training_config.json", "metrics.json", "run_manifest.json",
    "logits_dev.npy", "logits_validation.npy",
)
EXPORT_COLUMNS = {
    "split": "train veya validation (test yok)",
    "sample_index": "Bölüm içi sıra numarası (review_id sırasına göre); tahmin girdisi değildir",
    "text": "G04 clean_text; ek olarak @kullanıcı adları <mention> ile maskelenmiştir (tek tahmin girdisi)",
    "label": "Duygu etiketi (hedef)",
    "label_id": "0=Olumsuz, 1=Nötr, 2=Olumlu (hedef)",
    "rating": "1–5 yıldız; yalnızca isteğe bağlı yardımcı hedef (T03), asla girdi değil",
    "group": "text_group_id'nin ilk 16 hex karakteri; yalnızca sızıntı önleme",
    "dev_holdout": "Eğitim içi grup-ayrık erken durdurma ayrımı (yalnızca train satırlarında 1)",
}
DIGIT_RUN = re.compile(r"\d{8,}")
MENTION_TOKEN = "<mention>"
MENTION_PATTERN = re.compile(r"(?<![\w.])@[\w.]{2,}")


def mask_mentions(text: str) -> str:
    """Sosyal medya kullanıcı adlarını (@kullanici) maskeler; yalnızca Transformer girdisinde uygulanır."""
    return MENTION_PATTERN.sub(MENTION_TOKEN, text)


class IntegrationError(ValueError):
    """Dışa/içe aktarım veya doğrulama kurallarını ihlal eden durumlar."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------------
# 1. Dışa aktarım
# --------------------------------------------------------------------------------------------


def build_export_frame(connection: sqlite3.Connection, expected_fingerprint: str = EXPECTED_ASSIGNMENT_FINGERPRINT,
                       seed: int = config.RANDOM_SEED) -> tuple[pd.DataFrame, dict[str, Any]]:
    from sentimenttr.advanced import load_analysis_frame

    split_check = verify_frozen_split(connection, expected_fingerprint)
    data = load_development_data(connection)
    analysis = load_analysis_frame(connection).set_index("review_id")
    frames = []
    for split in ("train", "validation"):
        part = data[split].sort_values("review_id", kind="mergesort").reset_index(drop=True)
        if part["text_group_id"].str[3 + GROUP_PREFIX:].eq("").any():
            raise IntegrationError("Beklenmeyen text_group_id biçimi.")
        frame = pd.DataFrame({
            "split": split,
            "sample_index": np.arange(len(part)),
            "text": part["clean_text"].map(mask_mentions),
            "label": part["sentiment_label"],
            "label_id": part["sentiment_label"].map(LABEL_TO_ID).astype(int),
            "rating": analysis.loc[part["review_id"], "review_rating"].to_numpy(dtype=int),
            "group": part["text_group_id"].str.replace("tg_", "", regex=False).str[:GROUP_PREFIX],
            "dev_holdout": 0,
            "_full_group": part["text_group_id"],
        })
        frames.append(frame)
    export = pd.concat(frames, ignore_index=True)
    if export["_full_group"].nunique() != export["group"].nunique():
        raise IntegrationError("Kısaltılmış grup anahtarında çakışma var.")
    train_mask = export["split"].eq("train").to_numpy()
    train = export[train_mask]
    splitter = StratifiedGroupKFold(n_splits=DEV_FOLDS, shuffle=True, random_state=seed)
    _, dev_idx = next(iter(splitter.split(train["text"], train["label"], groups=train["group"])))
    export.loc[train.index[dev_idx], "dev_holdout"] = 1
    dev_groups = set(export.loc[export["dev_holdout"].eq(1), "group"])
    fit_groups = set(export.loc[train_mask & export["dev_holdout"].eq(0).to_numpy(), "group"])
    if dev_groups & fit_groups:
        raise IntegrationError("Dev ayrımı grup-ayrık değil.")
    export = export.drop(columns="_full_group")
    if not set(export["split"]) <= {"train", "validation"}:
        raise IntegrationError("Dışa aktarıma test kaydı karıştı.")
    return export, split_check


def privacy_scan(texts: pd.Series) -> dict[str, Any]:
    """Toplu kişisel veri kalıntı taraması (yalnızca sayımlar; metin döndürmez)."""
    return {
        "masked_email_tokens": int(texts.str.count(re.escape(EMAIL_TOKEN)).sum()),
        "masked_url_tokens": int(texts.str.count(re.escape(URL_TOKEN)).sum()),
        "masked_phone_tokens": int(texts.str.count(re.escape(PHONE_TOKEN)).sum()),
        "masked_mention_tokens": int(texts.str.count(re.escape(MENTION_TOKEN)).sum()),
        "residual_mention_pattern_matches": int(texts.str.count(MENTION_PATTERN).sum()),
        "residual_email_pattern_matches": int(texts.str.count(EMAIL_PATTERN).sum()),
        "residual_url_pattern_matches": int(texts.str.count(URL_PATTERN).sum()),
        "residual_phone_pattern_matches": int(texts.str.count(PHONE_PATTERN).sum()),
        "records_with_8plus_digit_runs": int(texts.str.contains(DIGIT_RUN).sum()),
        "records_with_at_sign": int(texts.str.contains("@", regex=False).sum()),
        "note": ("Düzenli ifade maskelemesi sezgiseldir; serbest metindeki ad-soyad, adres veya dolaylı "
                 "tanımlayıcılar tespit edilmez. Tam anonimleştirme garanti edilmez."),
    }


def export_for_colab(*, database_path: Path | None = None, out_dir: Path | None = None,
                     expected_fingerprint: str = EXPECTED_ASSIGNMENT_FINGERPRINT) -> dict[str, Any]:
    out_dir = out_dir or EXPORT_DIR
    with sqlite3.connect(database_path or config.DB_PATH) as connection:
        export, split_check = build_export_frame(connection, expected_fingerprint)
    csv_bytes = export.to_csv(index=False, lineterminator="\n").encode("utf-8")
    counts = {
        split: {
            "records": int(part.shape[0]),
            "classes": {c: int(part["label"].eq(c).sum()) for c in CLASS_ORDER},
        }
        for split, part in export.groupby("split")
    }
    dev = export[export["dev_holdout"].eq(1)]
    manifest = {
        "export_name": EXPORT_NAME,
        "assignment_fingerprint": split_check["assignment_fingerprint"],
        "csv_file": f"{EXPORT_NAME}.csv",
        "csv_sha256": _sha256_bytes(csv_bytes),
        "columns": EXPORT_COLUMNS,
        "counts": counts,
        "test_records": 0,
        "dev_holdout": {
            "definition": f"Train içinde StratifiedGroupKFold({DEV_FOLDS}, shuffle, seed={config.RANDOM_SEED}) ilk katı",
            "records": int(len(dev)),
            "classes": {c: int(dev["label"].eq(c).sum()) for c in CLASS_ORDER},
        },
        "privacy_scan": privacy_scan(export["text"]),
        "excluded_fields": ["review_id", "source_row_id", "product_name", "review_body (ham metin)", "çelişki bayrakları", "test bölümü"],
        "label_map": LABEL_TO_ID,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{EXPORT_NAME}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(manifest["csv_file"], csv_bytes)
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    manifest["zip_sha256"] = _sha256_file(zip_path)
    manifest["zip_bytes"] = zip_path.stat().st_size
    (out_dir / f"{EXPORT_NAME}.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _local_manifest(export_dir: Path | None = None) -> dict[str, Any]:
    path = (export_dir or EXPORT_DIR) / f"{EXPORT_NAME}.manifest.json"
    if not path.exists():
        raise IntegrationError("Yerel dışa aktarım manifesti yok; önce --export çalıştırın.")
    return json.loads(path.read_text(encoding="utf-8"))


def _local_export_frame(export_dir: Path | None = None) -> pd.DataFrame:
    manifest = _local_manifest(export_dir)
    with zipfile.ZipFile((export_dir or EXPORT_DIR) / f"{EXPORT_NAME}.zip") as archive:
        data = archive.read(manifest["csv_file"])
    if _sha256_bytes(data) != manifest["csv_sha256"]:
        raise IntegrationError("Yerel dışa aktarım dosyası değişmiş.")
    return pd.read_csv(io.BytesIO(data), keep_default_na=False)


# --------------------------------------------------------------------------------------------
# 3. İçe aktarım
# --------------------------------------------------------------------------------------------


def import_colab_bundle(zip_path: Path, *, target_root: Path | None = None, export_dir: Path | None = None,
                        expected_fingerprint: str = EXPECTED_ASSIGNMENT_FINGERPRINT) -> Path:
    manifest = _local_manifest(export_dir)
    target_root = target_root or G092_DIR
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        for name in names:
            if name.startswith(("/", "\\")) or ".." in Path(name).parts or ":" in name:
                raise IntegrationError(f"Güvensiz arşiv yolu: {name}")
        run = json.loads(archive.read("run_manifest.json"))
        experiment = str(run.get("experiment_id", ""))
        if not re.fullmatch(r"T0[1-4][A-Za-z0-9_-]*", experiment):
            raise IntegrationError("Geçersiz deney kimliği.")
        if run.get("assignment_fingerprint") != expected_fingerprint:
            raise IntegrationError("Colab paketi farklı bir bölme fingerprint'i taşıyor.")
        if run.get("export_csv_sha256") != manifest["csv_sha256"]:
            raise IntegrationError("Colab paketi farklı bir dışa aktarım dosyasıyla eğitilmiş.")
        missing = [f for f in REQUIRED_FILES if f not in names]
        if missing:
            raise IntegrationError(f"Pakette eksik dosya: {missing}")
        if any(n.endswith((".bin", ".pkl", ".pickle", ".pt")) for n in names):
            raise IntegrationError("Güvenli olmayan serileştirme biçimi (pickle) kabul edilmez; safetensors kullanın.")
        target = target_root / experiment
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        archive.extractall(target)
    label_map = json.loads((target / "label_map.json").read_text(encoding="utf-8"))
    if {k: int(v) for k, v in label_map.items()} != LABEL_TO_ID:
        raise IntegrationError("Etiket eşlemesi SentimentTR sınıf sırasıyla uyuşmuyor.")
    counts = manifest["counts"]
    if np.load(target / "logits_validation.npy").shape != (counts["validation"]["records"], 3):
        raise IntegrationError("Validation logit boyutu beklenenle uyuşmuyor.")
    if np.load(target / "logits_dev.npy").shape != (manifest["dev_holdout"]["records"], 3):
        raise IntegrationError("Dev logit boyutu beklenenle uyuşmuyor.")
    return target


# --------------------------------------------------------------------------------------------
# 4. CPU çıkarım modeli ve değerlendirme
# --------------------------------------------------------------------------------------------


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def aggregate_star_logits(star_logits: np.ndarray) -> np.ndarray:
    """T03 beş yıldız başlığı: 1–2→Olumsuz, 3→Nötr, 4–5→Olumlu; log-olasılık döndürür."""
    proba = softmax(star_logits)
    grouped = np.column_stack([proba[:, 0] + proba[:, 1], proba[:, 2], proba[:, 3] + proba[:, 4]])
    return np.log(np.clip(grouped, 1e-12, None))


class TransformerSentimentModel:
    """İnce ayarlı BERTurk'ü CPU'da çalıştırır; çıktı biçimi SentimentModel ile uyumludur."""

    def __init__(self, bundle_dir: Path, threads: int = 8, calibration: dict[str, Any] | None = None,
                 max_length: int | None = None):
        """``calibration``: G23 JSON tanımı (sıcaklık/vektör). Verilirse kalibre sınıf olasılıkları ve dev'de seçilmiş
        güven eşikleri kullanılır; verilmezse G09.2/G10 davranışı (softmax + izotonik güvenilirlik) aynen korunur."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(threads)
        self.bundle_dir = Path(bundle_dir)
        config_path = self.bundle_dir / "training_config.json"
        self.training_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        self.max_length = int(max_length or self.training_config["max_length"])
        self.tokenizer = AutoTokenizer.from_pretrained(self.bundle_dir / "tokenizer")
        self.model = AutoModelForSequenceClassification.from_pretrained(self.bundle_dir / "model", use_safetensors=True).eval()
        calibrator = self.bundle_dir / "reliability_calibrator.joblib"
        self.reliability_calibrator = joblib.load(calibrator) if calibrator.exists() and calibration is None else None
        self.calibration = calibration
        self._torch = torch

    def logits(self, clean_texts: list[str], batch_size: int = 32, progress=None) -> np.ndarray:
        """Uzunluğa göre sıralı sınırlı toplu çıkarım; çıktı giriş sırasına geri döndürülür."""
        n_labels = self.model.config.num_labels
        out = np.zeros((len(clean_texts), n_labels), dtype=np.float32)
        order = np.argsort([len(t) for t in clean_texts], kind="stable")
        with self._torch.inference_mode():
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                batch = self.tokenizer([clean_texts[i] for i in idx], truncation=True,
                                       max_length=self.max_length, padding=True, return_tensors="pt")
                out[idx] = self.model(**batch).logits.float().numpy()
                if progress is not None and (start // batch_size) % 50 == 0:
                    progress(start + len(idx), len(order))
        return aggregate_star_logits(out) if n_labels == 5 else out

    def predict(self, texts: list[object]) -> list[dict[str, Any]]:
        results: list[dict[str, Any] | None] = [None] * len(texts)
        valid_idx, valid = [], []
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                results[i] = _invalid("Metin bekleniyordu.")
            elif not text.strip():
                results[i] = _invalid("Metin boş veya yalnızca boşluk içeriyor.")
            elif len(text) > MAX_INPUT_CHARS:
                results[i] = _invalid(f"Metin {MAX_INPUT_CHARS} karakter sınırını aşıyor.")
            else:
                valid_idx.append(i)
                valid.append(text)
        if valid:
            clean = [mask_mentions(t) for t in prepare_inference_texts(valid)]
            raw_logits = self.logits(clean)
            if self.calibration is not None:
                from sentimenttr.calibration import apply_calibration, level_of

                proba = apply_calibration(raw_logits, self.calibration)
                top = proba.max(axis=1)
                reliability = top
                levels = [level_of(float(c), self.calibration) for c in top]
            else:
                proba = softmax(raw_logits)
                top = proba.max(axis=1)
                reliability = self.reliability_calibrator.predict(top) if self.reliability_calibrator is not None else np.full(len(top), np.nan)
                levels = [confidence_level(float(r), 1) for r in reliability]
            entropy = -(proba * np.log(np.clip(proba, 1e-12, None))).sum(1) / np.log(proba.shape[1])
            for row, i in enumerate(valid_idx):
                if not clean[row].strip():
                    results[i] = _invalid("Ön işleme sonrası metin boş kaldı.")
                    continue
                ordered = np.sort(proba[row])
                results[i] = {
                    "valid": True,
                    "label": CLASS_ORDER[int(np.argmax(proba[row]))],
                    "decision_scores": {c: round(float(proba[row, k]), 4) for k, c in enumerate(CLASS_ORDER)},
                    "decision_margin": round(float(ordered[-1] - ordered[-2]), 4),
                    "estimated_reliability": None if np.isnan(reliability[row]) else round(float(reliability[row]), 4),
                    "confidence_level": levels[row],
                    "probabilities_calibrated": self.calibration is not None,
                    "normalized_entropy": round(float(entropy[row]), 4),
                    "known_feature_count": 1,
                    "message": "",
                }
        return results  # type: ignore[return-value]


def _ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.clip((confidence * bins).astype(int), 0, bins - 1)
    return float(sum(abs(confidence[edges == b].mean() - correct[edges == b].mean()) * np.mean(edges == b)
                     for b in range(bins) if np.any(edges == b)))


def evaluate_import(bundle_dir: Path, *, export_dir: Path | None = None, parity_sample: int = PARITY_SAMPLE) -> dict[str, Any]:
    """Logit'lerden metrikleri yeniden hesaplar, CPU eşitliğini ölçer, dev'de kalibratör fit eder."""
    bundle_dir = Path(bundle_dir)
    export = _local_export_frame(export_dir)
    dev = export[export["dev_holdout"].eq(1)].sort_values("sample_index")
    val = export[export["split"].eq("validation")].sort_values("sample_index")
    logits_dev, logits_val = np.load(bundle_dir / "logits_dev.npy"), np.load(bundle_dir / "logits_validation.npy")
    p_dev, p_val = softmax(logits_dev), softmax(logits_val)
    pred_dev = [CLASS_ORDER[i] for i in p_dev.argmax(1)]
    pred_val = [CLASS_ORDER[i] for i in p_val.argmax(1)]
    dev_metrics = evaluate_predictions(dev["label"].tolist(), pred_dev)
    val_metrics = evaluate_predictions(val["label"].tolist(), pred_val)
    colab = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    reported = colab.get("validation", {}).get("macro_f1")
    consistent = reported is None or abs(float(reported) - val_metrics["macro_f1"]) < 1e-4
    # Güvenilirlik: en yüksek olasılık → doğruluk; yalnızca dev (eğitim bölümü) ile fit edilir.
    correct_dev = (np.array(pred_dev) == dev["label"].to_numpy()).astype(float)
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(p_dev.max(1), correct_dev)
    joblib.dump(calibrator, bundle_dir / "reliability_calibrator.joblib")
    correct_val = (np.array(pred_val) == val["label"].to_numpy()).astype(float)
    reliability_val = calibrator.predict(p_val.max(1))
    # CPU eşitliği ve gecikme
    import psutil

    process = psutil.Process()
    rss_before = process.memory_info().rss
    started = time.perf_counter()
    model = TransformerSentimentModel(bundle_dir)
    load_seconds = time.perf_counter() - started
    rss_loaded = process.memory_info().rss
    sample = val.head(parity_sample)
    started = time.perf_counter()
    local_logits = model.logits(sample["text"].tolist())
    batch_seconds = time.perf_counter() - started
    single = []
    for text in sample["text"].head(20):
        t0 = time.perf_counter()
        model.predict([text])
        single.append(time.perf_counter() - t0)
    colab_sample = logits_val[: len(sample)]
    rss_after = process.memory_info().rss
    result = {
        "experiment_id": bundle_dir.name,
        "dev_holdout": dev_metrics,
        "validation": val_metrics,
        "colab_reported_validation_macro_f1": reported,
        "metrics_consistent_with_colab": bool(consistent),
        "train_sample": colab.get("train_sample"),
        "generalization_gap_macro_f1": (round(colab["train_sample"]["macro_f1"] - val_metrics["macro_f1"], 6)
                                        if colab.get("train_sample") else None),
        "probability_calibration": {
            "validation_ece_raw_max_probability": round(_ece(p_val.max(1), correct_val), 4),
            "validation_ece_after_dev_isotonic": round(_ece(reliability_val, correct_val), 4),
        },
        "cpu_parity": {
            "sample": int(len(sample)),
            "argmax_agreement": round(float(np.mean(local_logits.argmax(1) == colab_sample.argmax(1))), 4),
            "max_abs_logit_difference": round(float(np.abs(local_logits - colab_sample).max()), 5),
        },
        "cpu_inference": {
            "threads": 8,
            "model_rss_mb": round((rss_loaded - rss_before) / 2**20, 1),
            "process_rss_after_inference_mb": round(rss_after / 2**20, 1),
            "load_seconds": round(load_seconds, 2),
            "batch_texts_per_second": round(len(sample) / batch_seconds, 1),
            "single_prediction_ms_median": round(float(np.median(single)) * 1000, 1),
        },
        "artifact_bytes": int(sum(p.stat().st_size for p in bundle_dir.rglob("*") if p.is_file())),
        "training": colab.get("training"),
    }
    result["cpu_parity"]["ok"] = result["cpu_parity"]["argmax_agreement"] >= 0.99
    (bundle_dir / "local_evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


# --------------------------------------------------------------------------------------------
# 5. T04: sözcüksel–bağlamsal karar füzyonu (ağırlık dev ayrımında seçilir)
# --------------------------------------------------------------------------------------------


def fusion_t04(bundle_dir: Path, *, export_dir: Path | None = None, database_path: Path | None = None,
               expected_fingerprint: str | None = None, seed: int = config.RANDOM_SEED) -> dict[str, Any]:
    from sentimenttr.models import ScoreEnsemble, decision_scores, make_estimator

    bundle_dir = Path(bundle_dir)
    export = _local_export_frame(export_dir)
    with sqlite3.connect(database_path or config.DB_PATH) as connection:
        verify_frozen_split(connection, EXPECTED_ASSIGNMENT_FINGERPRINT if expected_fingerprint is None else expected_fingerprint)
        local = load_development_data(connection)
    for split in ("train", "validation"):
        ordered = local[split].sort_values("review_id", kind="mergesort").reset_index(drop=True)
        mask = export["split"].eq(split).to_numpy()
        if mask.sum() != len(ordered) or not np.array_equal(export.loc[mask, "label"].to_numpy(), ordered["sentiment_label"].to_numpy()):
            raise IntegrationError("Dışa aktarım ile yerel veri hizalanamadı.")
        # Sözcüksel model, G091-010 ile aynı biçimde maskesiz yerel clean_text kullanır.
        export.loc[mask, "text"] = ordered["clean_text"].to_numpy()
    fit = export[export["split"].eq("train") & export["dev_holdout"].eq(0)]
    dev = export[export["dev_holdout"].eq(1)].sort_values("sample_index")
    val = export[export["split"].eq("validation")].sort_values("sample_index")
    rep = (("word_df3", 0.5), ("char_df3", 1.0))
    from sentimenttr import advanced  # noqa: F401  (word_df3/char_df3 yapılandırmalarını kaydeder)

    vectorizer = CombinedVectorizer([(n, build_vectorizer(n).fit(fit["text"].tolist()), w) for n, w in rep])
    x_fit = vectorizer.transform(fit["text"].tolist())
    y_fit = fit["label"].to_numpy(dtype=object)
    members = [make_estimator(s, y_fit, seed).fit(x_fit, y_fit) for s in (advanced.LEXICAL_LR, advanced.LEXICAL_SVC)]
    lexical = ScoreEnsemble.from_training(members, x_fit)
    lex_dev = decision_scores(lexical, vectorizer.transform(dev["text"].tolist()))
    lex_val = decision_scores(lexical, vectorizer.transform(val["text"].tolist()))
    tr_dev, tr_val = np.load(bundle_dir / "logits_dev.npy"), np.load(bundle_dir / "logits_validation.npy")
    stats = {"lexical": (lex_dev.mean(), lex_dev.std() + 1e-9), "transformer": (tr_dev.mean(), tr_dev.std() + 1e-9)}

    def fused(lex, tr, w):
        (lm, ls), (tm, ts) = stats["lexical"], stats["transformer"]
        return (1 - w) * (lex - lm) / ls + w * (tr - tm) / ts

    y_dev = dev["label"].tolist()
    scores = {float(w): evaluate_predictions(y_dev, [CLASS_ORDER[i] for i in fused(lex_dev, tr_dev, w).argmax(1)])["macro_f1"] for w in FUSION_GRID}
    best_w = max(scores, key=lambda w: (round(scores[w], 10), w))  # eşitlikte daha fazla Transformer ağırlığı
    fused_val = fused(lex_val, tr_val, best_w)
    # Yalnızca sınıf kodları (metin yok) yerel artefakt olarak saklanır; eşleştirilmiş bootstrap için.
    np.save(bundle_dir / "fusion_t04_validation_pred.npy", fused_val.argmax(1).astype(np.int8))
    np.save(bundle_dir / "fusion_t04_lexical_validation_pred.npy", lex_val.argmax(1).astype(np.int8))
    val_metrics = evaluate_predictions(val["label"].tolist(), [CLASS_ORDER[i] for i in fused_val.argmax(1)])
    lexical_only = evaluate_predictions(val["label"].tolist(), [CLASS_ORDER[i] for i in lex_val.argmax(1)])
    result = {
        "experiment_id": f"T04({bundle_dir.name}+G091-010)",
        "lexical_configuration": "G091-010 (dev dışı eğitim verisiyle yeniden eğitildi)",
        "transformer": bundle_dir.name,
        "transformer_weight": best_w,
        "dev_macro_by_transformer_weight": {str(k): round(v, 4) for k, v in scores.items()},
        "validation": val_metrics,
        "validation_lexical_only_dev_excluded": lexical_only,
    }
    (bundle_dir / "fusion_t04.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


# --------------------------------------------------------------------------------------------
# 6. Karşılaştırma tablosu
# --------------------------------------------------------------------------------------------


def build_comparison(*, metrics_dir: Path | None = None, g092_dir: Path | None = None) -> pd.DataFrame:
    metrics_dir = metrics_dir or config.METRICS_DIR
    rows = []

    def add(group, cid, desc, val, gap=None, train_s=None, infer=None):
        rows.append({
            "grup": group, "aday": cid, "açıklama": desc, "accuracy": val["accuracy"], "macro_f1": val["macro_f1"],
            "weighted_f1": val["weighted_f1"], **{f"f1_{c}": val["per_class"][c]["f1"] for c in CLASS_ORDER},
            "genelleme_açığı": gap, "eğitim_sn": train_s,
            "çıkarım": infer if isinstance(infer, str) or infer is None else f"{infer:.3f} sn (15.949 metin, vektörler hazır)",
        })

    g08 = json.loads((metrics_dir / "baseline_experiments.json").read_text(encoding="utf-8"))
    for e in g08["experiments"]:
        if e["experiment_id"] in ("E00", "E02"):
            add("G08", e["experiment_id"], e["description"], e["validation"], None, e["train_seconds"], e["validation_inference_seconds"])
    descriptions = {
        "G09-049": "Kelime+karakter TF-IDF, LR+LinearSVC skor topluluğu",
        "G09-050": "G09-049 + OOF ofset",
        "G091-002": "Hiyerarşik (olumlu/değil → olumsuz/nötr)",
        "G091-003": "Beş yıldız hedefli, üç sınıfa toplanmış",
        "G091-010": "min_df=3 kelime+karakter, LR+SVC topluluğu (G09.1 seçilen)",
        "G091-012": "Dondurulmuş e5-small gömme + LR",
        "G091-019": "Sözcüksel + e5 skor füzyonu (w=0.2)",
    }
    for name, group in (("optimization_experiments.json", "G09"), ("advanced_experiments.json", "G09.1")):
        report = json.loads((metrics_dir / name).read_text(encoding="utf-8"))
        for e in report["experiments"]:
            if e["candidate_id"] in descriptions and not (group == "G09.1" and e["is_reference"]):
                add(group, e["candidate_id"], descriptions[e["candidate_id"]], e["validation"],
                    e["generalization_gap"]["macro_f1"], e["train_seconds"], e["validation_inference_seconds"])
    for path in sorted((g092_dir or G092_DIR).glob("T0*/local_evaluation.json")):
        e = json.loads(path.read_text(encoding="utf-8"))
        add("G09.2", e["experiment_id"], "BERTurk ince ayar", e["validation"], e["generalization_gap_macro_f1"],
            (e.get("training") or {}).get("train_seconds"), f"{e['cpu_inference']['single_prediction_ms_median']} ms/metin (CPU)")
        fusion = path.parent / "fusion_t04.json"
        if fusion.exists():
            f = json.loads(fusion.read_text(encoding="utf-8"))
            add("G09.2", f["experiment_id"], f"Füzyon w={f['transformer_weight']}", f["validation"])
    frame = pd.DataFrame(rows)
    if frame["grup"].eq("G09.2").any():  # Rapor yalnızca gerçek Colab sonuçları içe aktarıldıktan sonra yazılır.
        frame.to_csv(metrics_dir / "transformer_comparison.csv", index=False, encoding="utf-8", lineterminator="\n")
        (metrics_dir / "transformer_experiments.json").write_text(
            json.dumps({"test_partition_accessed": False, "rows": frame.to_dict(orient="records")}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    return frame


def main(argv: list[str] | None = None) -> int:
    from sentimenttr import storage_boot

    storage_boot.apply()
    parser = argparse.ArgumentParser(description="SentimentTR G09.2 BERTurk dışa/içe aktarım ve yerel değerlendirme.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--export", action="store_true")
    group.add_argument("--import", dest="import_zip", type=Path)
    group.add_argument("--evaluate", type=Path)
    group.add_argument("--fusion", type=Path)
    group.add_argument("--compare", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.export:
            manifest = export_for_colab()
            print(json.dumps({k: manifest[k] for k in ("counts", "dev_holdout", "privacy_scan", "zip_bytes", "zip_sha256")}, ensure_ascii=False, indent=2))
        elif args.import_zip:
            print(f"İçe aktarıldı: {import_colab_bundle(args.import_zip)}")
        elif args.evaluate:
            print(json.dumps(evaluate_import(args.evaluate), ensure_ascii=False, indent=2))
        elif args.fusion:
            print(json.dumps(fusion_t04(args.fusion), ensure_ascii=False, indent=2))
        else:
            print(build_comparison().to_string(index=False))
    except (IntegrationError, OSError, sqlite3.Error, KeyError) as error:
        print(f"G09.2 işlemi başarısız: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
