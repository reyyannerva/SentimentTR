"""G30–G36 ileri optimizasyon çerçevesi birim testleri (sentetik veri; gerçek eğitim yok)."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from sentimenttr.research import checkpointing as ckpt  # noqa: E402
from sentimenttr.research import experiments as ex  # noqa: E402
from sentimenttr.research import heads, losses, sampling, selection  # noqa: E402

COUNTS = np.array([4131 - 413, 3610 - 361, 66668 - 6667])


# --------------------------------------------------------------------------- kayıplar


def _batch(seed=0, n=64, k=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, k, generator=g, requires_grad=True), torch.randint(0, k, (n,), generator=g)


def test_weighted_ce_matches_formula():
    z, y = _batch()
    w = losses.power_weights(COUNTS, 0.5)
    expected = -(torch.tensor(w, dtype=torch.float32)[y] * F.log_softmax(z, -1).gather(1, y[:, None]).squeeze()).sum() \
        / torch.tensor(w, dtype=torch.float32)[y].sum()
    assert torch.allclose(losses.make_loss("weighted_ce", COUNTS)(z, y), expected, atol=1e-6)


def test_focal_reduces_to_ce_when_gamma_zero_and_downweights_easy_examples():
    z, y = _batch()
    assert torch.allclose(losses.focal_loss(z, y, gamma=0.0), F.cross_entropy(z, y), atol=1e-6)
    easy = torch.tensor([[10.0, 0.0, 0.0]])
    hard = torch.tensor([[0.0, 0.0, 0.0]])
    t = torch.tensor([0])
    ratio_easy = losses.focal_loss(easy, t, 2.0) / F.cross_entropy(easy, t)
    ratio_hard = losses.focal_loss(hard, t, 2.0) / F.cross_entropy(hard, t)
    assert ratio_easy < 1e-6 < ratio_hard < 1


def test_effective_number_weights():
    w = losses.effective_number_weights(COUNTS, 0.9999)
    assert np.isclose(w.sum(), 3) and w[2] < w[0] and w[2] < w[1]
    assert np.allclose(losses.effective_number_weights(COUNTS, 0.0), 1.0)
    # β → 1: ters frekansa yaklaşır
    w_inv = losses.effective_number_weights(COUNTS, 0.999999)
    inv = (1 / COUNTS) / (1 / COUNTS).sum() * 3
    assert np.allclose(w_inv, inv, rtol=0.05)


def test_balanced_softmax_equals_logit_adjusted_tau_one_and_differs_from_weighted_ce():
    z, y = _batch()
    bs = losses.make_loss("balanced_softmax", COUNTS)(z, y)
    la = losses.make_loss("logit_adjusted", COUNTS, tau=1.0)(z, y)
    wce = losses.make_loss("weighted_ce", COUNTS, class_weight_power=1.0)(z, y)
    prior = torch.tensor(COUNTS / COUNTS.sum(), dtype=torch.float32)
    manual = F.cross_entropy(z + prior.log(), y)
    assert torch.allclose(bs, la) and torch.allclose(bs, manual, atol=1e-6)
    assert not torch.allclose(bs, wce)


def test_posthoc_logit_adjustment_and_tau_selection_on_dev_only():
    prior = COUNTS / COUNTS.sum()
    logits = np.zeros((2, 3))
    adj = losses.posthoc_logit_adjust(logits, prior, 1.0)
    assert adj[0].argmax() == np.argmin(prior)
    rng = np.random.default_rng(0)
    y = rng.choice(3, 500, p=prior)
    lg = np.log(prior) + rng.normal(0, 1, (500, 3)) + 2 * np.eye(3)[y]
    tau, score = losses.select_posthoc_tau(lg, y, prior)
    assert 0 <= tau <= 2 and 0 <= score <= 1


def test_label_and_ordinal_smoothing_targets():
    t = losses.ordinal_smoothing_targets(np.array([0, 1, 2]), 3, 0.1)
    assert np.allclose(t.sum(1), 1)
    assert np.allclose(t[0], [0.9, 0.1, 0.0]) and np.allclose(t[1], [0.05, 0.9, 0.05]) and np.allclose(t[2], [0, 0.1, 0.9])
    z, y = _batch()
    ls = losses.make_loss("label_smoothing", COUNTS, class_weight_power=0.0, smoothing=0.1)(z, y)
    assert torch.allclose(ls, F.cross_entropy(z, y, label_smoothing=0.1))


def test_gce_limits():
    z, y = _batch()
    p_y = F.softmax(z, -1).gather(1, y[:, None]).squeeze()
    assert torch.allclose(losses.generalized_ce(z, y, q=1.0), (1 - p_y).mean(), atol=1e-6)
    assert torch.allclose(losses.generalized_ce(z, y, q=1e-4), F.cross_entropy(z, y), atol=1e-3)
    with pytest.raises(ValueError):
        losses.generalized_ce(z, y, q=0.0)


@pytest.mark.parametrize("name", [n for n in losses.LOSS_NAMES])
def test_all_losses_finite_with_extreme_logits_and_have_gradients(name):
    z = torch.tensor([[1e4, -1e4, 0.0], [-1e4, 1e4, 0.0], [0.0, 0.0, 1e4], [30.0, -30.0, 5.0]], requires_grad=True)
    y = torch.tensor([1, 0, 2, 1])
    loss = losses.make_loss(name, COUNTS)(z, y)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_loss_gradients_match_numeric():
    z = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0, 1, 2, 1, 0])
    for name in ("focal", "class_balanced", "balanced_softmax", "gce", "ordinal_smoothing"):
        fn = losses.make_loss(name, COUNTS)
        assert torch.autograd.gradcheck(lambda t: fn(t, y).double(), (z,), eps=1e-6, atol=1e-3), name


def test_missing_class_is_rejected_not_silently_fixed():
    with pytest.raises(ValueError):
        losses.class_prior(np.array([10, 0, 5]))
    with pytest.raises(ValueError):
        losses.make_loss("balanced_softmax", np.array([10, 0, 5]))
    with pytest.raises(ValueError):
        losses.make_loss("bilinmeyen", COUNTS)


# --------------------------------------------------------------------------- örnekleme


LABELS = np.repeat([0, 1, 2], [40, 30, 930])


def test_target_distribution_interpolates_between_prior_and_balance():
    prior = LABELS_COUNTS = np.bincount(LABELS)
    assert np.allclose(sampling.target_distribution(LABELS_COUNTS, 1.0), prior / prior.sum())
    assert np.allclose(sampling.target_distribution(LABELS_COUNTS, 0.0), 1 / 3)
    mid = sampling.target_distribution(LABELS_COUNTS, 0.5)
    assert prior[0] / prior.sum() < mid[0] < 1 / 3


@pytest.mark.parametrize("method", ["hybrid", "oversample", "undersample", "weighted_random", "dynamic"])
def test_sampling_plans_are_deterministic_and_report_stats(method):
    a = sampling.epoch_plan(LABELS, method, 0.5, seed=1, epoch=0, total_epochs=3)
    b = sampling.epoch_plan(LABELS, method, 0.5, seed=1, epoch=0, total_epochs=3)
    assert np.array_equal(a.indices, b.indices)
    s = a.stats
    assert s["original_counts"] == [40, 30, 930]
    assert 0 < s["unique_records_seen"] <= len(LABELS)
    assert abs(sum(s["effective_distribution"]) - 1) < 1e-5


def test_oversample_keeps_majority_and_undersample_keeps_minority():
    over = sampling.epoch_plan(LABELS, "oversample", 0.5).stats
    under = sampling.epoch_plan(LABELS, "undersample", 0.5).stats
    assert over["effective_counts"][2] == 930 and over["effective_counts"][1] > 30
    assert under["effective_counts"][1] == 30 and under["effective_counts"][2] < 930
    assert under["per_class"]["2"]["max_repetition"] == 1      # iadesiz azaltma


def test_balanced_hybrid_and_none():
    bal = sampling.epoch_plan(LABELS, "hybrid", 0.0).stats
    assert max(bal["effective_distribution"]) - min(bal["effective_distribution"]) < 0.01
    none = sampling.epoch_plan(LABELS, "none").stats
    assert none["effective_counts"] == [40, 30, 930] and none["unique_records_seen"] == len(LABELS)


def test_dynamic_alpha_moves_toward_final():
    first = sampling.epoch_plan(LABELS, "dynamic", seed=0, epoch=0, total_epochs=3, final_alpha=0.5).stats
    last = sampling.epoch_plan(LABELS, "dynamic", seed=0, epoch=2, total_epochs=3, final_alpha=0.5).stats
    assert first["alpha"] == 1.0 and last["alpha"] == 0.5
    assert last["effective_distribution"][1] > first["effective_distribution"][1]


# --------------------------------------------------------------------------- başlıklar


@pytest.mark.parametrize("order", heads.HIERARCHIES)
def test_hierarchical_probabilities_are_consistent(order):
    logits = torch.randn(50, 2) * 5
    lp = heads.hierarchical_log_proba(logits, order)
    p = lp.exp()
    assert torch.allclose(p.sum(1), torch.ones(50), atol=1e-5)
    assert np.allclose(p.numpy(), heads.hierarchical_proba_np(logits.numpy(), order), atol=1e-5)
    y = torch.randint(0, 3, (50,))
    loss = heads.hierarchical_loss(logits.requires_grad_(), y, order)
    loss.backward()
    assert torch.isfinite(loss)


def test_hierarchical_stage_semantics():
    # pos_first: büyük a → Olumlu; a küçük ve b büyük → Olumsuz; ikisi küçük → Nötr
    lp = heads.hierarchical_log_proba(torch.tensor([[10.0, 0.0], [-10.0, 10.0], [-10.0, -10.0]]), "pos_first")
    assert lp.argmax(1).tolist() == [2, 0, 1]
    lp = heads.hierarchical_log_proba(torch.tensor([[10.0, 0.0], [-10.0, 10.0], [-10.0, -10.0]]), "neu_first")
    assert lp.argmax(1).tolist() == [1, 2, 0]


def test_hierarchical_loss_with_empty_stage_two_subset():
    logits = torch.zeros(4, 2, requires_grad=True)
    y = torch.tensor([2, 2, 2, 2])
    loss = heads.hierarchical_loss(logits, y, "pos_first")
    assert torch.isclose(loss, F.binary_cross_entropy_with_logits(torch.zeros(4), torch.ones(4)))


def test_coral_levels_proba_and_three_class_mapping():
    stars = torch.tensor([1, 3, 5])
    assert heads.coral_levels(stars).tolist() == [[0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]]
    levels = np.array([[-9.0, -9.0, -9.0, -9.0], [9.0, 9.0, -9.0, -9.0], [9.0, 9.0, 9.0, 9.0], [0.0, 1.0, -1.0, 2.0]])
    p = heads.coral_proba_np(levels)
    assert np.allclose(p.sum(1), 1) and (p >= 0).all()
    assert p.argmax(1)[:3].tolist() == [0, 2, 4]
    three = heads.stars_to_three_class(p)
    assert np.allclose(three.sum(1), 1) and three.argmax(1)[:3].tolist() == [0, 1, 2]
    head = heads.build_coral_head(8)
    out = head(torch.randn(4, 8))
    assert out.shape == (4, 4)
    loss = heads.coral_loss(out, torch.tensor([1, 2, 4, 5]))
    loss.backward()
    assert torch.isfinite(loss)


# --------------------------------------------------------------------------- yapılandırma ve kayıt defteri


def test_registry_configs_are_valid_and_unique():
    ids = [e["config"].experiment_id for e in ex.REGISTRY]
    assert len(ids) == len(set(ids))
    for e in ex.REGISTRY:
        assert ex.validate(e["config"]) == [], e["config"].experiment_id
    # dataset değiştiren hiçbir deney yok; dış veri / sentetik reddedilmiş
    assert {r["id"] for r in ex.REJECTED} >= {"SYNTH", "EXT-DATA", "RELABEL"}


def test_validation_rejects_invalid_and_double_rebalancing():
    cfg = ex.get("A01")
    cfg.loss = "yok"
    assert ex.validate(cfg)
    cfg = ex.get("A01")
    cfg.sampling, cfg.sampling_alpha = "hybrid", 0.0      # tam denge + T02 ağırlıkları = çift düzeltme
    assert any("aşırı düzeltme" in e for e in ex.validate(cfg))
    cfg.notes = {"allow_double_rebalancing": True}
    assert ex.validate(cfg) == []
    cfg = ex.get("F01")
    cfg.loss = "focal"
    assert ex.validate(cfg)


def test_config_roundtrip_and_unknown_fields():
    cfg = ex.get("C05")
    assert ex.ExpConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError):
        ex.ExpConfig.from_dict({"experiment_id": "X", "bilinmeyen": 1})


def test_profiles_default_is_smoke_and_ids_get_suffix():
    assert ex.DEFAULT_PROFILE == "SMOKE_TEST"
    smoke = ex.profile_configs("SMOKE_TEST")
    assert [c.experiment_id for c in smoke] == ["A01-SMOKE", "F01-SMOKE", "G01-SMOKE"]
    assert all(c.train_fraction < 0.1 and c.max_epochs == 1 for c in smoke)
    pilot = ex.profile_configs("QUICK_PILOT")
    assert all(c.experiment_id.endswith("-P") and c.train_fraction == ex.PILOT_FRACTION for c in pilot)


def _fake_result(eid, dev):
    return {"experiment_id": eid, "status": "completed", "metrics": {"dev": {"macro_f1": dev}}}


def test_combinations_only_from_methods_that_beat_reference_on_dev():
    results = [_fake_result("A01", 0.690), _fake_result("C05", 0.700), _fake_result("C02", 0.692),
               _fake_result("E01", 0.698), _fake_result("B05", 0.691)]
    combos = ex.resolve_combinations(results)
    ids = {c.experiment_id: c for c in combos}
    assert "J01" in ids and ids["J01"].loss == "balanced_softmax" and ids["J01"].model_id.endswith("128k-cased")
    assert "J02" not in ids                      # B05 eşiği (+0,005) geçmedi
    assert ex.resolve_combinations([_fake_result("C05", 0.7)]) == []   # referans yoksa birleşim yok


def test_confirmation_uses_best_dev_candidate():
    results = [_fake_result("A01", 0.69), _fake_result("C05", 0.70), _fake_result("E01", 0.71)]
    cfgs = ex.profile_configs("CONFIRMATION", results)
    assert [c.experiment_id for c in cfgs] == ["E01-S43", "E01-S44", "A01-S43", "A01-S44"]


# --------------------------------------------------------------------------- seçim


def test_holm_is_monotone_and_stricter_than_raw():
    out = selection.holm({"a": 0.01, "b": 0.04, "c": 0.03}, 0.05)
    assert out["a"]["p_holm"] == pytest.approx(0.03)
    assert out["c"]["p_holm"] == pytest.approx(0.06) and out["b"]["p_holm"] == pytest.approx(0.06)
    assert out["a"]["reject"] and not out["b"]["reject"]


def test_pareto_front():
    rows = [{"experiment_id": "a", "macro_f1": 0.70, "latency_ms": 20}, {"experiment_id": "b", "macro_f1": 0.72, "latency_ms": 40},
            {"experiment_id": "c", "macro_f1": 0.69, "latency_ms": 30}]
    assert set(selection.pareto_front(rows)) == {"a", "b"}


def _summ(macro, f1s, bal):
    return {"macro_f1": macro, "balanced_accuracy": bal, **{f"f1_{c}": v for c, v in zip(selection.CLASS_ORDER, f1s)}}


def test_selection_rejects_without_evidence_and_keeps_t02():
    rng = np.random.default_rng(0)
    y = rng.choice(3, 3000, p=[0.06, 0.05, 0.89])
    groups = np.arange(3000)
    ref_pred = np.where(rng.random(3000) < 0.8, y, rng.choice(3, 3000))
    same = ref_pred.copy()
    better = np.where(rng.random(3000) < 0.5, y, ref_pred)
    cands = {"REF": {"validation": _summ(0.69, [0.72, 0.39, 0.96], 0.69), "dev": _summ(0.69, [0.7, 0.4, 0.96], 0.69)},
             "SAME": {"validation": _summ(0.69, [0.72, 0.39, 0.96], 0.69), "dev": _summ(0.69, [0.7, 0.4, 0.96], 0.69),
                      "ece_after_ts": 0.02, "latency_ms": 20, "size_gb": 0.4},
             "GOOD": {"validation": _summ(0.75, [0.78, 0.50, 0.97], 0.76), "dev": _summ(0.74, [0.77, 0.5, 0.97], 0.75),
                      "ece_after_ts": 0.02, "latency_ms": 20, "size_gb": 0.4}}
    out = selection.select(cands, "REF", y, groups, {"REF": ref_pred, "SAME": same, "GOOD": better}, reps=300)
    assert "SAME" in out["rejected"]
    assert out["recommended"] == "GOOD" and not out["keep_deployed_T02"]
    assert out["test_partition_accessed"] is False
    # Gecikme ölçülmemişse aday uygun sayılmaz
    cands["GOOD"]["latency_ms"] = None
    out = selection.select(cands, "REF", y, groups, {"REF": ref_pred, "SAME": same, "GOOD": better}, reps=300)
    assert out["recommended"] is None and out["keep_deployed_T02"]


def test_class_drop_blocks_promotion():
    boot = {"ci95": [0.02, 0.05]}
    cand = {"validation": _summ(0.75, [0.90, 0.37, 0.98], 0.80), "dev": _summ(0.75, [0.9, 0.4, 0.98], 0.8),
            "ece_after_ts": 0.01, "latency_ms": 10, "size_gb": 0.4}
    ref = {"validation": _summ(0.69, [0.72, 0.39, 0.96], 0.69), "dev": _summ(0.69, [0.7, 0.4, 0.96], 0.69)}
    d = selection.evaluate_candidate(cand, ref, boot, {"reject": True})
    assert not d["eligible"] and "class_drop_ok" in d["rejection_reasons"]


# --------------------------------------------------------------------------- kontrol noktası


def _tiny_training_objects(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + s))
    return model, opt, sched


def _steps(model, opt, sched, n, seed):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        x, y = torch.randn(16, 4, generator=g), torch.randint(0, 3, (16,), generator=g)
        loss = F.cross_entropy(torch.nn.functional.dropout(model(x), 0.2), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()


def test_checkpoint_resume_is_exact_and_signature_guarded(tmp_path):
    cfg = ex.get("A01").to_dict()
    sig = ckpt.config_signature(cfg, "veri")
    m1, o1, s1 = _tiny_training_objects()
    _steps(m1, o1, s1, 3, seed=1)
    ckpt.save_checkpoint(tmp_path, model=m1, optimizer=o1, scheduler=s1, scaler=None,
                         trainer_state={"step": 3}, cfg=cfg, signature=sig)
    _steps(m1, o1, s1, 2, seed=2)
    m2, o2, s2 = _tiny_training_objects(seed=99)
    state = ckpt.load_checkpoint(tmp_path, model=m2, optimizer=o2, scheduler=s2, scaler=None, signature=sig)
    assert state["step"] == 3
    _steps(m2, o2, s2, 2, seed=2)
    for a, b in zip(m1.state_dict().values(), m2.state_dict().values()):
        assert torch.allclose(a, b)
    with pytest.raises(ckpt.IncompatibleCheckpoint):
        ckpt.load_checkpoint(tmp_path, model=m2, optimizer=o2, scheduler=s2, scaler=None,
                             signature=ckpt.config_signature({**cfg, "learning_rate": 1e-3}, "veri"))


def test_signature_ignores_operational_fields_only():
    cfg = ex.get("A01").to_dict()
    base = ckpt.config_signature(cfg, "d")
    assert ckpt.config_signature({**cfg, "max_minutes": 10, "gradient_checkpointing": True}, "d") == base
    assert ckpt.config_signature({**cfg, "seed": 43}, "d") != base
    assert ckpt.config_signature(cfg, "başka veri") != base


def test_incomplete_checkpoint_is_ignored(tmp_path):
    (tmp_path / "latest").mkdir()
    (tmp_path / "latest" / "trainer_state.json").write_text("{}", encoding="utf-8")
    assert ckpt.read_trainer_state(tmp_path) is None


# --------------------------------------------------------------------------- paket ve içe aktarma


def test_package_scanner_flags_secrets_and_paths():
    from sentimenttr.research import colab_package as cp

    assert cp.scan_member("a.py", b"API_KEY = 'abcdefghijkl'")
    assert cp.scan_member("a.py", "yol = 'C:\\\\Users\\\\birisi'".encode())
    assert cp.scan_member("a.py", b"iletisim: kisi@ornek.com")
    assert cp.scan_member(".env", b"")
    assert cp.scan_member("src/x.py", b"print('temiz')") == []


def test_built_package_verifies_if_present():
    from sentimenttr.research import colab_package as cp

    path = cp.OUT_DIR / f"{cp.PACKAGE_NAME}.zip"
    if not path.exists():
        pytest.skip("Paket yerelde oluşturulmamış.")
    info = cp.verify_zip(path)
    assert info["ok"], info["problems"]
    assert info["splits"] == ["train", "validation"]
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
    assert manifest["test_records"] == 0


def test_result_import_rejects_path_traversal(tmp_path):
    from sentimenttr.research import result_import as ri

    bad = tmp_path / "kotu.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../disari.txt", "x")
    with pytest.raises(ri.ImportErrorTR):
        ri.extract(bad, root=tmp_path / "hedef")


def test_ensembles_use_dev_for_weights():
    from sentimenttr.research import result_import as ri

    rng = np.random.default_rng(0)
    y_dev = rng.integers(0, 3, 300)
    members = {k: {"dev": rng.normal(size=(300, 3)) + 2 * np.eye(3)[y_dev], "val": rng.normal(size=(50, 3))}
               for k in ("X", "Y", "Z")}
    out = ri.ensembles(members, y_dev)
    assert len(out) == 2
    for v in out.values():
        assert np.isclose(sum(v["weights"]), 1) and v["val"].shape == (50, 3)


# --------------------------------------------------------------------------- koşucu yardımcıları (küçük model, indirme yok)


def _tokenizer_path():
    from sentimenttr import config

    path = config.MODELS_DIR / "g092" / "T02" / "tokenizer"
    if not path.exists():
        pytest.skip("Yerel tokenizer yok.")
    return str(path)


def test_layerwise_lr_decay_and_freezing():
    from sentimenttr.research import runner

    cfg = ex.get("D01")
    cfg.model_id, cfg.model_revision, cfg.layer_decay, cfg.freeze_embeddings = runner.TINY_MODEL, None, 0.5, True
    model, _, _ = runner.build(cfg, _tokenizer_path())
    groups, frozen = runner.param_groups(model, cfg)
    lrs = sorted({g["lr"] for g in groups})
    assert frozen > 0
    # 2 katman + başlık: başlık tam LR, üst katman 0,5×, alt katman 0,25×
    assert lrs == pytest.approx([cfg.learning_rate * 0.25, cfg.learning_rate * 0.5, cfg.learning_rate])
    emb = [p for n, p in model.named_parameters() if "embeddings" in n]
    assert all(not p.requires_grad for p in emb)
    assert any(g["weight_decay"] == 0.0 for g in groups) and any(g["weight_decay"] > 0 for g in groups)


@pytest.mark.parametrize("head", ["three_class", "hierarchical", "multitask_ce5", "multitask_coral"])
def test_build_and_predict_probabilities_valid(head):
    from sentimenttr.research import runner

    cfg = ex.get("A01")
    cfg.model_id, cfg.model_revision, cfg.head = runner.TINY_MODEL, None, head
    model, tok, _ = runner.build(cfg, _tokenizer_path())
    ids = tok(["çok güzel ürün", "berbat geldi iade ettim", "idare eder"], truncation=True, max_length=32)["input_ids"]
    s3, s5 = runner.predict(model, cfg, ids, tok.pad_token_id, torch.device("cpu"), "fp32")
    p = np.exp(s3 - s3.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    assert s3.shape == (3, 3) and np.isfinite(s3).all() and np.allclose(p.sum(1), 1)
    if head.startswith("multitask"):
        assert s5.shape == (3, 5) and np.allclose(s5.sum(1), 1) and (s5 >= 0).all()
    else:
        assert s5 is None


def test_resolve_precision_on_cpu_is_fp32():
    from sentimenttr.research import runner

    assert runner.resolve_precision("auto", torch.device("cpu")) == "fp32"


def test_compare_end_to_end_with_synthetic_runs(tmp_path):
    """Gerçek T02 dev/validation logitleriyle sahte deney klasörleri: seçim akışı uçtan uca çalışmalı, dağıtım değişmemeli."""
    from sentimenttr import config
    from sentimenttr.research import result_import as ri

    t02 = config.MODELS_DIR / "g092" / "T02"
    if not (t02 / "logits_validation.npy").exists() or not ri.load_export.__defaults__[0].exists():
        pytest.skip("Yerel T02 logitleri / dışa aktarım yok.")
    rng = np.random.default_rng(0)
    for eid, noise in (("A01", 0.0), ("C05", 0.3), ("C05-S43", 0.35), ("C05-S44", 0.4)):
        d = tmp_path / eid
        d.mkdir()
        dev = np.load(t02 / "logits_dev.npy") + rng.normal(0, noise, (7441, 3))
        val = np.load(t02 / "logits_validation.npy") + rng.normal(0, noise, (15949, 3))
        np.save(d / "logits_dev.npy", dev.astype(np.float32))
        np.save(d / "logits_val.npy", val.astype(np.float32))
        (d / "metrics.json").write_text(json.dumps({"experiment_id": eid, "status": "completed", "model_size_gb": 0.44,
                                                    "data": {"pilot_subset": False}}), encoding="utf-8")
    out = ri.compare(ri.local_verified(tmp_path), reps=200)
    assert out["reference"] == "A01"
    assert out["recommended"] is None and out["keep_deployed_T02"]      # gürültü eklemek iyileştirme değildir
    assert "C05" in out["seed_summary"] and not out["seed_summary"]["C05"]["seed_mean_ok"]
    assert out["test_partition_accessed"] is False
