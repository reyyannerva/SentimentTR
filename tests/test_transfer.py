"""G57 transfer öğrenme / PEFT modülü testleri (CPU; küçük rastgele modeller, indirme yok)."""

from __future__ import annotations

import ast
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentimenttr.transfer import budget as B
from sentimenttr.transfer import candidates as C
from sentimenttr.transfer import data as D
from sentimenttr.transfer import evaluation as E
from sentimenttr.transfer import selftest, trainer

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "data" / "export" / "sentimenttr_g57_colab_paketi.zip"
NB = ROOT / "notebooks" / "07_sentimenttr_final_transfer_learning_colab.ipynb"


# ------------------------------------------------------------------------------------------- bütünlük (önceki hatalar)


def test_loss_matches_independent_reference_and_gradcheck():
    r = selftest.loss_reference()
    assert r["ok"] and r["torch_ce_weighted_match"] and r["gradcheck"]


def test_partial_accumulation_equals_full_batch_gradient():
    assert selftest.partial_accumulation()["max_abs_diff"] < 1e-12


def test_scheduler_not_advanced_on_fp16_overflow_and_no_order_warning():
    """G56'da doğrulanan hata: GradScaler adımı atladığında zamanlayıcı yine ilerliyordu."""
    r = selftest.overflow_sync()
    assert r["ok"], r
    assert r["scheduler_epoch_after_skip"] == 0 and r["scheduler_order_warnings"] == []


def test_warmup_linear_schedule():
    assert selftest.warmup_schedule()["ok"]


def test_resume_is_bitwise_equivalent_on_cpu():
    r = selftest.resume_equivalence()
    assert r["ok"] and r["max_weight_diff"] == 0.0


def test_lora_only_adapters_trainable_gradient_flow_and_roundtrip():
    pytest.importorskip("peft")
    r = selftest.lora_roundtrip()
    assert r["ok"], r
    assert set(r["target_counts"]) == set(C.LORA_TARGETS_QWEN)


def test_g37_trainer_order_bug_exists_in_frozen_code():
    """Belge niteliğinde: dondurulmuş G37 döngüsü zamanlayıcıyı koşulsuz ilerletir (değiştirilmedi)."""
    src = (ROOT / "src" / "sentimenttr" / "lab" / "trainer.py").read_text(encoding="utf-8")
    assert "scheduler.step()" in src
    new = (ROOT / "src" / "sentimenttr" / "transfer" / "trainer.py").read_text(encoding="utf-8")
    assert "if applied:\n        scheduler.step()" in new


# ------------------------------------------------------------------------------------------- bütçe


def test_budget_extension_requires_explicit_approval(tmp_path):
    with pytest.raises(B.BudgetError):
        B.Budget.create("FINAL_RESEARCH", tmp_path, extension_min=30)
    with pytest.raises(B.BudgetError):
        B.Budget.create("FINAL_RESEARCH", tmp_path / "x", extension_min=61, extension_approved=True)
    b = B.Budget.create("FINAL_RESEARCH", tmp_path / "y", extension_min=60, extension_approved=True)
    assert b.approved_min == 240


def test_budget_profiles_and_resume_accumulates(tmp_path):
    b = B.Budget.create("FAST_RESEARCH", tmp_path)
    assert b.approved_min == 90 and b.can_start(80) and not b.can_start(85)
    b.spent_before_min = 50.0
    b.checkpoint()
    with pytest.raises(B.BudgetError):
        B.Budget.create("FAST_RESEARCH", tmp_path)  # önceki kayıt varken sessizce sıfırlanmaz
    r = B.Budget.create("RESUME", tmp_path, resume=True)
    assert r.profile == "FAST_RESEARCH" and 49.9 < r.spent_min() < 50.5 and r.remaining_min() < 40.1


def test_final_profile_fits_budget():
    caps = sum(C.config_for("FINAL_RESEARCH", k).time_cap_min for k in C.PROFILES["FINAL_RESEARCH"]["order"])
    assert caps <= 180 - 8 - 15  # rezerv + bütünlük/indirme payı
    caps_fast = sum(C.config_for("FAST_RESEARCH", k).time_cap_min for k in C.PROFILES["FAST_RESEARCH"]["order"])
    assert caps_fast <= 90 - 8 - 10


def test_at_most_three_primary_candidates_and_rationale():
    assert len(C.PRIMARY) <= 3
    assert set(C.RATIONALE) == set(C.PRIMARY)
    assert all(len(C.PROFILES[p]["order"]) <= 3 for p in C.PROFILES)


# ------------------------------------------------------------------------------------------- plan / birikim


def test_plan_partial_groups_and_epoch_coverage():
    plan = trainer.build_plan(n=10, batch=3, accum=2, total_steps=4, seed=1)
    sizes = [[len(m) for m in step] for step in plan]
    assert sizes == [[3, 3], [3, 1], [3, 3], [3, 1]]  # her epok sonunda kısmi grup korunur
    first_epoch = np.concatenate([m for step in plan[:2] for m in step])
    assert sorted(first_epoch.tolist()) == list(range(10))
    assert [a.tolist() for s in plan for a in s] == [a.tolist() for s in trainer.build_plan(10, 3, 2, 4, 1) for a in s]


def test_plan_steps_respects_time_cap():
    cfg = C.K3
    bench = {"eval_texts_per_sec": 300.0, "load_sec": 60.0, "sec_per_step": 0.6}
    p = trainer.plan_steps(cfg, 66968, bench, cap_sec=40 * 60, n_dev=7441, n_val=15949)
    assert p["limited_by"] == "süre" and p["total_steps"] < p["max_steps"]
    assert p["warmup_steps"] == round(cfg.warmup_ratio * p["total_steps"])
    assert p["estimated_min"] <= 40 + 1e-6


def test_signature_excludes_time_cap_but_includes_recipe():
    a = C.signature(C.K2, "fp")
    assert a == C.signature(C.replace(C.K2, time_cap_min=99), "fp")
    assert a != C.signature(C.replace(C.K2, lr=3e-5), "fp")
    assert a != C.signature(C.K2, "baska_veri")


def test_layerwise_lr_decay_groups():
    import torch
    from transformers import BertConfig, BertModel

    from sentimenttr.transfer import models

    bb = BertModel(BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=3, num_attention_heads=2,
                              intermediate_size=32), add_pooling_layer=False)
    model = models._torch_classes()(bb, 16, "cls", 1, 0.1)
    cfg = C.replace(C.K3, lr=1.0, head_lr=5.0, layer_decay=0.5)
    lrs = {}
    groups = models.parameter_groups(model, cfg)
    for g in groups:
        for p in g["params"]:
            lrs[id(p)] = g["lr"]
    by_name = {n: lrs[id(p)] for n, p in model.named_parameters()}
    assert by_name["head.weight"] == 5.0
    assert by_name["backbone.encoder.layer.2.output.dense.weight"] == 1.0
    assert by_name["backbone.encoder.layer.0.output.dense.weight"] == 0.25
    assert by_name["backbone.embeddings.word_embeddings.weight"] == 0.125
    assert all(g["weight_decay"] == 0.0 for g in groups if any(p.ndim < 2 for p in g["params"]))
    assert torch.is_tensor(model.head.weight)


# ------------------------------------------------------------------------------------------- değerlendirme


def test_class_weights_are_t02_weights():
    y = np.array([0] * 3718 + [1] * 3249 + [2] * 60001)
    assert np.allclose(D.class_weights(y), [2.450295, 2.621188, 0.609949], atol=1e-6)


def test_crossfit_prediction_does_not_use_own_fold_labels():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(3), 400)
    y = rng.integers(0, 3, 400)
    folds = np.arange(400) % 2
    pred1, _ = E.crossfit_offset_pred(p, y, folds)
    y2 = y.copy()
    y2[folds == 1] = rng.integers(0, 3, (folds == 1).sum())  # 1. katın etiketleri değişir
    pred2, _ = E.crossfit_offset_pred(p, y2, folds)
    assert np.array_equal(pred1[folds == 1], pred2[folds == 1])  # 1. katın tahmini yalnız 0. kattan uydurulur


def test_dev_folds_group_disjoint_and_deterministic():
    g = np.array(["a", "b", "a", "c", "d", "b"])
    f = D.dev_folds(g)
    assert np.array_equal(f, D.dev_folds(g))
    for grp in set(g):
        assert len(set(f[g == grp])) == 1


def test_holm_matches_manual():
    out = E.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out["a"]["p_holm"] == pytest.approx(0.03)
    assert out["c"]["p_holm"] == pytest.approx(0.06)
    assert out["b"]["p_holm"] == pytest.approx(0.06)


def test_split_frames_rejects_test_and_group_overlap():
    df = pd.DataFrame({"split": ["train", "test"], "sample_index": [0, 1], "label": ["Olumsuz", "Nötr"],
                       "label_id": [0, 1], "group": ["g", "h"], "dev_holdout": [0, 0]})
    with pytest.raises(D.DataError):
        D.split_frames(df)
    df = pd.DataFrame({"split": ["train", "train", "validation"], "sample_index": [0, 1, 2],
                       "label": ["Olumsuz", "Nötr", "Olumlu"], "label_id": [0, 1, 2], "group": ["g", "g", "h"],
                       "dev_holdout": [0, 1, 0]})
    with pytest.raises(D.DataError):
        D.split_frames(df)


def test_tapt_refuses_non_fit_records(tmp_path):
    from sentimenttr.transfer import tapt

    frames = selftest._tiny_frames()
    bad = pd.concat([frames["fit"], frames["dev"]])
    with pytest.raises(ValueError):
        tapt.run_tapt(C.smoke_configs()["S1"], bad, tmp_path / "t", minutes=0.1)


# ------------------------------------------------------------------------------------------- kalıcılık / paket


def test_intermediate_package_manifest_and_safe_import(tmp_path):
    from sentimenttr.lab.importer import safe_extract, verify_manifest
    from sentimenttr.transfer import persist

    run = tmp_path / "runs" / "K9"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text("{}", encoding="utf-8")
    np.save(run / "logp_dev.npy", np.zeros((2, 3), np.float32))
    info = persist.intermediate_package(run, tmp_path / "paket", include_weights=False, log=lambda m: None)
    dest = safe_extract(Path(info["zip"]), tmp_path / "ice")
    man = verify_manifest(dest)
    assert man["test_partition_accessed"] is False and man["contains_review_text"] is False
    bad = tmp_path / "kotu.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../kacak.txt", "x")
    with pytest.raises(ValueError):
        safe_extract(bad, tmp_path / "ice2")


@pytest.mark.skipif(not PKG.exists(), reason="G57 paketi üretilmemiş (python -m sentimenttr.transfer.package)")
def test_package_verifies_and_has_no_test_split():
    from sentimenttr.transfer import package

    info = package.verify_zip(PKG)
    assert info["ok"] and info["splits"] == ["train", "validation"]
    with zipfile.ZipFile(PKG) as z:
        names = set(z.namelist())
    assert {f"src/sentimenttr/{f}" for f in package.SOURCE_FILES} <= names
    assert not any("lab/trainer.py" in n for n in names)


@pytest.mark.skipif(not PKG.exists(), reason="G57 paketi üretilmemiş")
def test_package_data_identical_to_g37_and_class_weights(tmp_path):
    with zipfile.ZipFile(PKG) as z:
        z.extractall(tmp_path)
    frames, manifest, fp = D.load_frames(tmp_path)
    assert {k: len(v) for k, v in frames.items()} == {"fit": 66968, "dev": 7441, "val": 15949}
    assert fp.startswith("75bc592847c3")  # G37 ile aynı veri parmak izi
    assert np.allclose(D.class_weights(frames["fit"]["label_id"].to_numpy()), [2.450295, 2.621188, 0.609949], atol=1e-6)


# ------------------------------------------------------------------------------------------- defter


@pytest.mark.skipif(not NB.exists(), reason="07 defteri üretilmemiş")
def test_notebook_07_valid_compiles_and_documents_protocol():
    import nbformat

    nb = nbformat.read(NB, as_version=4)
    nbformat.validate(nb)
    for c in nb.cells:
        if c.cell_type == "code":
            ast.parse(c.source)
            assert not c.get("outputs"), "teslim edilen defter çıktısız olmalı"
    text = "\n".join(c.source for c in nb.cells)
    for needed in ("LoRA", "QLoRA", "Transfer öğrenme", "Aşırı öğrenmeyi", "Deney protokolü", "Sınırlılıklar",
                   "Gerçek sonuçların yorumu", "RESUME", "ara paket", "Holm"):
        assert needed in text, needed
    assert not re.search(r"split\s*==\s*['\"]test", text)
    # Paket manifesti yerel bir çıktıdır (data/export, Git dışı); yalnız varsa defterdeki özetle karşılaştırılır.
    manifest_path = ROOT / "data" / "export" / "sentimenttr_g57_colab_paketi.manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["zip_sha256"] in text


# ------------------------------------------------------------------------------------------- G59 regresyon testleri


def _fake_run(d: Path, n_dev: int, n_val: int, seed: int, history: bool = True) -> None:
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)
    for name, n in (("logp_dev.npy", n_dev), ("logp_val.npy", n_val)):
        np.save(d / name, np.log(rng.dirichlet(np.ones(3), n)).astype(np.float32))
    if history:
        pd.DataFrame({c: [0.1, 0.2] for c in ("epoch", "dev_macro_f1", "dev_cf_f1", "train_macro_f1", "dev_f1_Nötr",
                                               "dev_P_Nötr", "dev_R_Nötr", "train_loss", "dev_nll")}).to_csv(
            d / "history.csv", index=False)


def test_g59_seed_average_is_separate_entry_and_figures_skip_runs_without_history(tmp_path):
    """G57 FINAL_RESEARCH hatası: K2'nin dizini K2-ORT ile değiştirildi → K2 satırı tohum ortalamasını gösterdi ve
    figures() `K2-ORT/history.csv` için FileNotFoundError verdi."""
    from sentimenttr.transfer import pipeline as P

    rng = np.random.default_rng(0)
    n_dev, n_val = 120, 90
    frames = {"dev": pd.DataFrame({"label_id": rng.integers(0, 3, n_dev)}),
              "val": pd.DataFrame({"label_id": rng.integers(0, 3, n_val)})}
    folds = D.dev_folds(np.arange(n_dev))
    runs = tmp_path / "runs"
    _fake_run(runs / "K2", n_dev, n_val, 1)
    _fake_run(runs / "K2-S43", n_dev, n_val, 2)
    k2_metrics = {"evaluation": {"marker": "tek tohum"}}
    results = {"K2": {"dir": str(runs / "K2"), "metrics": k2_metrics},
               "K2-S43": {"dir": str(runs / "K2-S43"), "metrics": {"evaluation": {}}}}
    avg_id = P.seed_average(results, "K2", "K2-S43", runs, frames, folds)
    assert avg_id == "K2-ORT"
    assert results["K2"]["dir"] == str(runs / "K2") and results["K2"]["metrics"] is k2_metrics
    assert results["K2-ORT"]["history"] is False and results["K2-ORT"]["metrics"]["members"] == ["K2", "K2-S43"]
    assert not results["K2"]["fusion_member"] and not results["K2-S43"]["fusion_member"]
    assert results["K2-ORT"]["fusion_member"]
    expected = (E.proba(np.load(runs / "K2" / "logp_val.npy")) + E.proba(np.load(runs / "K2-S43" / "logp_val.npy"))) / 2
    assert np.allclose(np.exp(np.load(runs / "K2-ORT" / "logp_val.npy")), expected, atol=1e-5)
    msgs = []
    made = P.figures(tmp_path, results, None, log=msgs.append)
    assert len(made) == 2 and any("K2-ORT" in m for m in msgs)


def test_g59_gradient_flow_reports_nonfinite_lora_grads_separately():
    """fp16 taşma adımındaki NaN gradyan 'sıfır gradyan' sayılmamalı; ayrıca raporlanmalı."""
    pytest.importorskip("peft")
    import torch

    from sentimenttr.transfer import models

    cfg = C.replace(C.smoke_configs()["S2"], grad_checkpointing=False)
    frames = selftest._tiny_frames()
    tok = models.load_tokenizer(cfg, frames["fit"][cfg.text_view].tolist())
    torch.manual_seed(0)
    model, _ = models.build_classifier(cfg, "fp32", len(tok))
    seqs = models.encode(tok, frames["fit"][cfg.text_view].tolist()[:8], 32, cfg.kind)
    ids, mask = trainer.pad(seqs, tok.pad_token_id)
    y = torch.tensor(frames["fit"]["label_id"].to_numpy()[:8])
    trainer.weighted_loss_sum(model(ids, mask), y, torch.ones(3)).backward()
    ok = trainer.gradient_flow(model, cfg)
    assert ok["ok"] and ok["lora_B_nonfinite"] == 0
    first_b = next(p for n, p in model.named_parameters() if "lora_B" in n)
    first_b.grad[0, 0] = float("nan")
    bad = trainer.gradient_flow(model, cfg)
    assert not bad["ok"] and bad["lora_B_nonfinite"] == 1


def test_g59_benchmark_flow_uses_first_applied_update():
    src = (ROOT / "src" / "sentimenttr" / "transfer" / "trainer.py").read_text(encoding="utf-8")
    assert "if s == 0:\n            flow = gradient_flow" not in src
    assert 'r["applied"] or not flow' in src
