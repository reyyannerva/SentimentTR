"""G37 Colab eğitim paketi — test içermeyen, gizlilik denetimli, SHA-256 manifestli.

Çıktı: ``data/export/sentimenttr_g37_colab_paketi.zip`` (Git dışı) + yanında ``.manifest.json``.

İçerik:

* ``data/sentimenttr_colab_v1.csv`` — G09.2'de onaylanan dışa aktarımın bayt bayt aynısı (train + validation; test yok).
* ``data/g37_text_views.csv`` — aynı kayıtların ön işleme görünümleri (cased_masked, classic_aggressive,
  normalized_repeats). Silver ``review_body``'den, G04 ile **aynı** gizlilik maskeleriyle üretilir; her satırda
  ``turkish_lower(cased_masked) == text`` eşitliği doğrulanır.
* ``data/g37_product_keys.csv`` — ürün adının SHA-256 önekinden (12 hex) türetilen anahtar (ürün adı yoktur).
* ``data/train_noise_signals.csv`` — G19 OOF sinyalleri (yalnız train; etiket değildir).
* ``reference/t02_logp3_{dev,val}.npy`` + ``reference/t02_reference.json`` — dağıtımdaki T02'nin dev/validation
  logitleri (eşleştirilmiş karşılaştırma için) ve **yalnız özet** özgün test metrikleri (test metni/etiketi yoktur).
* ``src/sentimenttr/`` — gerekli en az kod (``lab`` + ``research`` + ``finetune``/``calibration``/``config``).
* ``requirements-colab.txt``, ``g37_registry.json``, ``manifest.json``.

Paket hiçbir yere yüklenmez; yükleme kullanıcının kararıdır.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentimenttr import config

PACKAGE_NAME = "sentimenttr_g37_colab_paketi"
OUT_DIR = config.DATA_DIR / "export"
T02_DIR = config.MODELS_DIR / "g092" / "T02"
SOURCE_FILES = [
    "__init__.py", "config.py", "finetune.py", "calibration.py",
    "research/__init__.py", "research/losses.py", "research/sampling.py", "research/heads.py",
    "research/checkpointing.py", "research/selection.py", "research/experiments.py", "research/runner.py",
    "lab/__init__.py", "lab/textviews.py", "lab/data_research.py", "lab/objectives.py", "lab/balancing.py",
    "lab/model.py", "lab/metrics.py", "lab/decision.py", "lab/registry.py", "lab/trainer.py", "lab/figures.py",
    "lab/package.py", "lab/importer.py",
]
REQUIREMENTS = """# G37 Colab GPU ortamı. torch Colab'da CUDA ile kuruludur; yeniden kurulmaz.
# transformers >= 4.48: TabiBERT (ModernBERT) desteği için. T02 4.57.6 ile eğitildi.
transformers>=4.48,<5
safetensors>=0.4.5
scikit-learn>=1.5
scipy>=1.11
pandas>=2.1
matplotlib>=3.8
"""
TEXT_COLUMNS = ("cased_masked", "classic_aggressive", "normalized_repeats")


class PackageError(RuntimeError):
    pass


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def silver_frame(split: str) -> pd.DataFrame:
    with sqlite3.connect(f"file:{config.DB_PATH.as_posix()}?mode=ro", uri=True) as con:
        return pd.read_sql_query("SELECT review_id, product_name, review_body, clean_text FROM silver_reviews "
                                 "WHERE split = ? ORDER BY review_id", con, params=(split,))


def text_views(export: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Export (split, sample_index) sırasıyla hizalı metin görünümleri ve ürün anahtarları. Hizalama metin
    eşitliğiyle doğrulanır; tek bir uyuşmazlıkta paket üretilmez."""
    from sentimenttr.lab import textviews as tv
    from sentimenttr.transformer_integration import mask_mentions

    views, products, checks = [], [], {}
    for split in ("train", "validation"):
        db = silver_frame(split)
        ex = export[export["split"] == split].sort_values("sample_index").reset_index(drop=True)
        if len(db) != len(ex):
            raise PackageError(f"{split}: satır sayısı uyuşmuyor")
        if not (db["clean_text"].map(mask_mentions).to_numpy() == ex["text"].to_numpy()).all():
            raise PackageError(f"{split}: review_id sırası export sample_index sırasıyla eşleşmiyor")
        cased = db["review_body"].map(tv.cased_masked)
        lower_ok = (cased.map(tv.turkish_lower).to_numpy() == ex["text"].to_numpy())
        if not lower_ok.all():
            raise PackageError(f"{split}: cased görünüm {int((~lower_ok).sum())} satırda clean_text ile tutarsız")
        frame = pd.DataFrame({"split": split, "sample_index": ex["sample_index"].to_numpy(), "cased_masked": cased.to_numpy(),
                              "classic_aggressive": ex["text"].map(tv.classic_aggressive).to_numpy()})
        frame["normalized_repeats"] = frame["cased_masked"].map(tv.normalized_repeats)
        views.append(frame)
        products.append(pd.DataFrame({"split": split, "sample_index": ex["sample_index"].to_numpy(),
                                      "product_key": db["product_name"].map(lambda s: _sha(s.encode("utf-8"))[:12]).to_numpy()}))
        checks[split] = {"rows": int(len(frame)), "cased_lower_equals_clean_text": True,
                         "cased_differs_share": round(float((frame["cased_masked"] != ex["text"]).mean()), 4)}
    return pd.concat(views, ignore_index=True), pd.concat(products, ignore_index=True), checks


def reference_t02(export: pd.DataFrame) -> tuple[dict[str, bytes], dict[str, Any]]:
    """T02 dev/validation log-olasılıkları; export etiketleriyle yeniden hesaplanan Macro-F1 kayıtlı değerle eşleşmeli."""
    from sentimenttr.lab import metrics

    train = export[export["split"] == "train"].sort_values("sample_index")
    dev = train[train["dev_holdout"] == 1]
    val = export[export["split"] == "validation"].sort_values("sample_index")
    out, info = {}, {}
    for name, frame, file in (("dev", dev, "logits_dev.npy"), ("val", val, "logits_validation.npy")):
        logits = np.load(T02_DIR / file)
        if len(logits) != len(frame):
            raise PackageError(f"T02 {name} logit sayısı uyuşmuyor")
        logp = logits - logits.max(1, keepdims=True)
        logp = (logp - np.log(np.exp(logp).sum(1, keepdims=True))).astype(np.float32)
        rep = metrics.classification_report(frame["label_id"].to_numpy(), metrics.to_proba(logp), partition=name)
        info[name] = {k: round(rep[k], 4) for k in ("macro_f1", "accuracy", "balanced_accuracy", "f1_Olumsuz", "f1_Nötr", "f1_Olumlu")}
        buf = io.BytesIO()
        np.save(buf, logp)
        out[f"reference/t02_logp3_{name}.npy"] = buf.getvalue()
    if abs(info["val"]["macro_f1"] - 0.6922) > 0.0006:
        raise PackageError(f"T02 validation Macro-F1 yeniden hesabı ({info['val']['macro_f1']}) kayıtla eşleşmiyor")
    final = json.loads((config.METRICS_DIR / "final_test_evaluation.json").read_text(encoding="utf-8"))["final_model"]
    test_summary = {k: round(final[k], 4) for k in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy")}
    for c in ("Olumsuz", "Nötr", "Olumlu"):
        for k in ("precision", "recall", "f1"):
            test_summary[f"{k}_{c}"] = round(final["per_class"][c][k], 4)
    lc = pd.read_csv(T02_DIR / "learning_curves.csv")
    ref = {"model": "G092-T02", "recomputed": info, "original_test_summary_only": test_summary,
           "original_test_note": "G10'da bir kez ölçüldü; test metni ve etiketi pakette yoktur, yalnız özet metrik.",
           "learning_curve": lc.to_dict(orient="records"),
           "g21": {"R43_val_macro_f1": 0.6918, "R44_val_macro_f1": 0.6838, "MT_val_macro_f1": 0.6950,
                   "seed_mean_std": [0.6893, 0.0047], "MT_val_qwk": 0.775},
           "high_conf_errors_val_ge_0_95": {"total": 231, "Olumsuz": 34, "Nötr": 156, "Olumlu": 41},
           "sources": ["reports/metrics/final_test_evaluation.json", "reports/metrics/g21_model_gelistirme.json",
                       "reports/metrics/g32_tani.json", "artifacts/models/g092/T02/learning_curves.csv"]}
    return out, ref


def registry_json() -> str:
    from sentimenttr.lab import registry as r

    return json.dumps({"registry": [{**e["config"].to_dict(), "priority": e["priority"]} for e in r.REGISTRY],
                       "previous": r.PREVIOUS, "rejected": r.REJECTED, "hypotheses": r.HYPOTHESES,
                       "profiles": r.PROFILES, "encoders": r.ENCODER_CARDS}, ensure_ascii=False, indent=1, default=str)


def scan_text_columns(frame: pd.DataFrame) -> dict[str, int]:
    from sentimenttr.preprocessing import EMAIL_PATTERN, PHONE_PATTERN, URL_PATTERN
    from sentimenttr.transformer_integration import MENTION_PATTERN

    out = {}
    for col in TEXT_COLUMNS:
        s = frame[col]
        out[col] = int(s.str.contains(EMAIL_PATTERN).sum() + s.str.contains(URL_PATTERN).sum()
                       + s.str.contains(PHONE_PATTERN).sum() + s.str.contains(MENTION_PATTERN).sum())
    return out


def verify_zip(path: Path) -> dict[str, Any]:
    from sentimenttr.research.colab_package import scan_member

    problems, info = [], {}
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        names = set(z.namelist()) - {"manifest.json"}
        if names != set(manifest["files"]):
            problems.append("manifest ile arşiv farklı")
        for n in names:
            data = z.read(n)
            if _sha(data) != manifest["files"].get(n):
                problems.append(f"SHA uyuşmuyor: {n}")
            if not n.endswith(".csv"):
                problems += scan_member(n, data)
        frame = pd.read_csv(io.BytesIO(z.read("data/sentimenttr_colab_v1.csv")), keep_default_na=False)
        views = pd.read_csv(io.BytesIO(z.read("data/g37_text_views.csv")), keep_default_na=False)
        info["splits"] = sorted(set(frame["split"]) | set(views["split"]))
        if "test" in info["splits"]:
            problems.append("test bölümü pakette")
        bad_cols = {"review_id", "product_name", "review_body", "source_row_id"} & (set(frame.columns) | set(views.columns))
        if bad_cols:
            problems.append(f"yasak sütun: {sorted(bad_cols)}")
        residual = scan_text_columns(views)
        if any(residual.values()):
            problems.append(f"maskelenmemiş kişisel kalıp: {residual}")
        info["residual_pattern_matches"] = residual
        info["rows"], info["view_rows"] = len(frame), len(views)
    info["problems"], info["ok"] = problems, not problems
    return info


def build(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    from sentimenttr.research.colab_package import approved_csv, noise_signals

    csv_bytes, export_manifest = approved_csv()
    export = pd.read_csv(io.BytesIO(csv_bytes), keep_default_na=False)
    views, products, view_checks = text_views(export)
    noise = noise_signals(export)
    ref_files, ref = reference_t02(export)
    src_root = Path(__file__).resolve().parents[1]
    members: dict[str, bytes] = {
        "data/sentimenttr_colab_v1.csv": csv_bytes,
        "data/g37_text_views.csv": views.to_csv(index=False).encode("utf-8"),
        "data/g37_product_keys.csv": products.to_csv(index=False).encode("utf-8"),
        "data/train_noise_signals.csv": noise.to_csv(index=False).encode("utf-8"),
        "reference/t02_reference.json": json.dumps(ref, ensure_ascii=False, indent=1).encode("utf-8"),
        "requirements-colab.txt": REQUIREMENTS.encode("utf-8"),
        "g37_registry.json": registry_json().encode("utf-8"),
        **ref_files,
    }
    for rel in SOURCE_FILES:
        members[f"src/sentimenttr/{rel}"] = (src_root / rel).read_bytes()
    manifest = {
        "package": PACKAGE_NAME, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "files": {n: _sha(d) for n, d in sorted(members.items())},
        "data_csv_sha256": export_manifest["csv_sha256"], "assignment_fingerprint": export_manifest["assignment_fingerprint"],
        "test_records": 0, "counts": export_manifest["counts"], "dev_holdout": export_manifest["dev_holdout"],
        "text_views": view_checks, "label_map": export_manifest["label_map"],
        "star_to_label": {"1": "Olumsuz", "2": "Olumsuz", "3": "Nötr", "4": "Olumlu", "5": "Olumlu"},
        "excluded": ["özgün test bölümü (metin + etiket)", "review_id / source_row_id / ürün adı / ham (maskesiz) metin",
                     "SQLite veritabanı", "dağıtımdaki model ağırlıkları", ".env / kimlik bilgisi", "yerel mutlak yollar"],
        "privacy_note": "Düzenli ifade maskelemesi sezgiseldir; serbest metindeki ad-soyad gibi dolaylı tanımlayıcılar "
                        "tespit edilmez. Paket yalnız kullanıcının kendi Colab oturumunda kullanılmalı, paylaşılmamalıdır.",
        "dataset_license_note": "Kaggle 'Trendyol Product Reviews and Ratings Dataset' (alpsencerzdemir).",
    }
    members["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{PACKAGE_NAME}.zip"
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(members.items()):
            zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, data)
    check = verify_zip(tmp)
    if not check["ok"]:
        tmp.unlink()
        raise PackageError(f"Paket denetimi başarısız: {check['problems']}")
    tmp.replace(zip_path)
    summary = {"zip": zip_path.relative_to(config.PROJECT_ROOT).as_posix(), "zip_sha256": _sha(zip_path.read_bytes()),
               "zip_bytes": zip_path.stat().st_size, "verification": check, "manifest": {k: v for k, v in manifest.items() if k != "files"},
               "file_sha256": manifest["files"]}
    (out_dir / f"{PACKAGE_NAME}.manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main() -> int:
    s = build()
    print(json.dumps({k: s[k] for k in ("zip", "zip_sha256", "zip_bytes")}, ensure_ascii=False))
    print("Denetim:", "GEÇTİ" if s["verification"]["ok"] else s["verification"]["problems"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
