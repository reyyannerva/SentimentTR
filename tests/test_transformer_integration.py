"""G09.2 entegrasyon testleri: indirme yapmadan, yerelde kurulan küçük rastgele BERT ile."""

import io
import json
import shutil
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from sentimenttr import transformer_integration as ti  # noqa: E402
from sentimenttr.evaluation import CLASS_ORDER  # noqa: E402
from sentimenttr.inference import _invalid  # noqa: E402
from tests.test_advanced import _db_with_ratings  # noqa: E402
from tests.test_training import PHRASES, TEST_SECRET  # noqa: E402


def _export(tmp_path):
    db = tmp_path / "r.db"
    fingerprint = _db_with_ratings(db)
    out = tmp_path / "export"
    manifest = ti.export_for_colab(database_path=db, out_dir=out, expected_fingerprint=fingerprint)
    return db, fingerprint, out, manifest


def _frame(out):
    with zipfile.ZipFile(out / f"{ti.EXPORT_NAME}.zip") as archive:
        raw = archive.read(f"{ti.EXPORT_NAME}.csv")
    return raw, pd.read_csv(io.BytesIO(raw), keep_default_na=False)


def _tiny_bert(root, max_length=16, five_star=False):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    words = sorted({w for phrases in PHRASES.values() for p in phrases for w in p.split()} | {"train", "validation", "<", ">", "mention"})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [str(i) for i in range(10)] + words
    (root / "tokenizer").mkdir(parents=True)
    vocab_file = root / "vocab.txt"
    vocab_file.write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=False)
    tokenizer.save_pretrained(root / "tokenizer")
    vocab_file.unlink()
    config = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=64, num_labels=5 if five_star else 3)
    import torch

    torch.manual_seed(0)
    BertForSequenceClassification(config).save_pretrained(root / "model", safe_serialization=True)
    (root / "training_config.json").write_text(json.dumps({"max_length": max_length}), encoding="utf-8")
    (root / "label_map.json").write_text(json.dumps(ti.LABEL_TO_ID, ensure_ascii=False), encoding="utf-8")


def _bundle_zip(tmp_path, manifest, frame, *, fingerprint, experiment="T01", extra=None):
    root = tmp_path / f"bundle_{experiment}"
    if root.exists():
        shutil.rmtree(root)
    _tiny_bert(root)
    model = ti.TransformerSentimentModel(root, threads=1)
    dev = frame[frame["dev_holdout"].eq(1)].sort_values("sample_index")
    val = frame[frame["split"].eq("validation")].sort_values("sample_index")
    logits_dev, logits_val = model.logits(dev["text"].tolist()), model.logits(val["text"].tolist())
    np.save(root / "logits_dev.npy", logits_dev)
    np.save(root / "logits_validation.npy", logits_val)
    val_pred = [CLASS_ORDER[i] for i in logits_val.argmax(1)]
    from sentimenttr.evaluation import evaluate_predictions

    metrics = {"validation": evaluate_predictions(val["label"].tolist(), val_pred),
               "train_sample": {"macro_f1": 0.5}, "training": {"train_seconds": 1.0}}
    (root / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
    (root / "run_manifest.json").write_text(json.dumps({
        "experiment_id": experiment, "assignment_fingerprint": fingerprint, "export_csv_sha256": manifest["csv_sha256"],
    }), encoding="utf-8")
    zip_path = tmp_path / f"{experiment}.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path in root.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(root).as_posix())
        for name, data in (extra or {}).items():
            archive.writestr(name, data)
    return zip_path


def test_export_contains_only_minimal_train_validation_fields(tmp_path):
    _, _, out, manifest = _export(tmp_path)
    raw, frame = _frame(out)
    assert list(frame.columns) == list(ti.EXPORT_COLUMNS)
    assert set(frame["split"]) == {"train", "validation"}
    assert TEST_SECRET.encode() not in raw and b"r000" not in raw  # test metni ve review_id yok
    assert manifest["test_records"] == 0 and manifest["counts"]["train"]["records"] == 54
    dev = frame[frame["dev_holdout"].eq(1)]
    fit = frame[frame["split"].eq("train") & frame["dev_holdout"].eq(0)]
    assert len(dev) > 0 and not set(dev["group"]) & set(fit["group"])
    assert frame.loc[frame["split"].eq("validation"), "dev_holdout"].eq(0).all()
    assert frame["group"].str.len().eq(ti.GROUP_PREFIX).all()
    assert "garanti edilmez" in manifest["privacy_scan"]["note"]
    assert ti._sha256_bytes(raw) == manifest["csv_sha256"]


def test_mentions_are_masked_and_star_logits_aggregate():
    assert ti.mask_mentions("çok iyi @kullanici.adi_1 tavsiye a@b") == "çok iyi <mention> tavsiye a@b"
    logits = np.log(np.array([[0.1, 0.2, 0.3, 0.25, 0.15]]))
    assert np.allclose(np.exp(ti.aggregate_star_logits(logits)), [[0.3, 0.3, 0.4]])


def test_import_validates_bundle_and_cpu_model_matches_contract(tmp_path):
    _, fingerprint, out, manifest = _export(tmp_path)
    _, frame = _frame(out)
    good = _bundle_zip(tmp_path, manifest, frame, fingerprint=fingerprint)
    target = ti.import_colab_bundle(good, target_root=tmp_path / "g092", export_dir=out, expected_fingerprint=fingerprint)
    result = ti.evaluate_import(target, export_dir=out, parity_sample=10)
    assert result["cpu_parity"]["ok"] and result["cpu_parity"]["argmax_agreement"] == 1.0
    assert result["metrics_consistent_with_colab"]
    assert (target / "reliability_calibrator.joblib").exists()

    model = ti.TransformerSentimentModel(target, threads=1)
    outputs = model.predict(["harika ürün çok güzel", "", 5, "x" * 6000])
    assert set(outputs[0]) == set(_invalid("")) and outputs[0]["valid"] and outputs[0]["label"] in CLASS_ORDER
    assert 0.0 <= outputs[0]["estimated_reliability"] <= 1.0
    assert [o["valid"] for o in outputs[1:]] == [False, False, False]

    with pytest.raises(ti.IntegrationError, match="fingerprint"):
        ti.import_colab_bundle(good, target_root=tmp_path / "g092", export_dir=out, expected_fingerprint="0" * 64)
    unsafe = _bundle_zip(tmp_path, manifest, frame, fingerprint=fingerprint, extra={"model/pytorch_model.bin": b"x"})
    with pytest.raises(ti.IntegrationError, match="pickle"):
        ti.import_colab_bundle(unsafe, target_root=tmp_path / "g092", export_dir=out, expected_fingerprint=fingerprint)
    traversal = _bundle_zip(tmp_path, manifest, frame, fingerprint=fingerprint, extra={"../evil.txt": b"x"})
    with pytest.raises(ti.IntegrationError, match="Güvensiz"):
        ti.import_colab_bundle(traversal, target_root=tmp_path / "g092", export_dir=out, expected_fingerprint=fingerprint)


def test_fusion_weight_is_selected_on_dev_and_deterministic(tmp_path):
    db, fingerprint, out, manifest = _export(tmp_path)
    _, frame = _frame(out)
    target = ti.import_colab_bundle(_bundle_zip(tmp_path, manifest, frame, fingerprint=fingerprint),
                                    target_root=tmp_path / "g092", export_dir=out, expected_fingerprint=fingerprint)
    kwargs = dict(export_dir=out, database_path=db, expected_fingerprint=fingerprint)
    first, second = ti.fusion_t04(target, **kwargs), ti.fusion_t04(target, **kwargs)
    assert first["transformer_weight"] == second["transformer_weight"]
    assert first["transformer_weight"] in set(ti.FUSION_GRID.tolist())
    assert first["validation"] == second["validation"]


def test_comparison_is_not_written_without_real_transformer_results(tmp_path):
    from sentimenttr import config

    metrics = tmp_path / "metrics"
    metrics.mkdir()
    for name in ("baseline_experiments.json", "optimization_experiments.json", "advanced_experiments.json"):
        shutil.copy(config.METRICS_DIR / name, metrics / name)
    frame = ti.build_comparison(metrics_dir=metrics, g092_dir=tmp_path / "none")
    assert "G091-010" in set(frame["aday"]) and not frame["grup"].eq("G09.2").any()
    assert not (metrics / "transformer_comparison.csv").exists()
