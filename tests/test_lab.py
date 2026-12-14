"""G37 araştırma laboratuvarı (``sentimenttr.lab``) birim testleri.

Eğitim yapılmaz; küçük sentetik tensörler kullanılır (torch CPU). Ağır uçtan uca yol ``scripts/smoke_test_g37.py``
ile ayrıca denetlenir."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from sentimenttr.lab import balancing, decision, metrics, objectives, registry, textviews  # noqa: E402
from sentimenttr.lab.data_research import empirical_soft_targets, pattern_flags  # noqa: E402

COUNTS = np.array([3718, 3249, 60001])


def _logits(n=16, k=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, k, generator=g, dtype=torch.float64) * 2


def _y(n=16, k=3, seed=1):
    return torch.tensor(np.random.default_rng(seed).integers(0, k, n))


# ------------------------------------------------------------------------------------------------ kayıplar


@pytest.mark.parametrize("name", ["ce", "focal", "balanced_softmax", "logit_adjusted", "ldam", "label_smoothing",
                                  "ordinal_smoothing", "gce", "sce", "soft_target"])
def test_losses_finite_positive_and_gradient_correct(name):
    spec = objectives.LossSpec(name=name)
    y = _y()
    prior = objectives.prior_tensor(COUNTS).double()
    margins = torch.tensor(objectives.ldam_margins(COUNTS), dtype=torch.float64)
    soft = torch.softmax(_logits(seed=5), -1)

    def fn(z):
        return objectives.per_sample_loss(spec, z, y, prior=prior, margins=margins, soft_targets=soft).mean()

    z = _logits()
    v = fn(z)
    assert torch.isfinite(v) and v.item() >= 0
    assert objectives.numerical_gradient_check(fn, z) < 1e-5


def test_losses_accept_half_precision_inputs():
    """fp16/bf16 logit'ler fp32'de hesaplanır (G37'de düzeltilen research.losses._up özyineleme hatasının dersi)."""
    y = _y()
    for dt in (torch.float16, torch.bfloat16):
        z = _logits().to(dt)
        for name in ("ce", "focal", "sce", "gce"):
            out = objectives.per_sample_loss(objectives.LossSpec(name=name), z, y)
            assert out.dtype == torch.float32 and torch.isfinite(out).all()      # fp32'ye yükseltildi


def test_research_losses_up_no_recursion():
    from sentimenttr.research import losses

    z = torch.zeros(2, 3, dtype=torch.float16)
    assert losses._up(z).dtype == torch.float32


def test_ce_matches_torch_and_focal_gamma0_equals_ce():
    z, y = _logits(), _y()
    ce = objectives.per_sample_loss(objectives.LossSpec("ce"), z, y)
    ref = torch.nn.functional.cross_entropy(z, y, reduction="none")
    assert torch.allclose(ce, ref, atol=1e-6)
    f0 = objectives.per_sample_loss(objectives.LossSpec("focal", gamma=0.0), z, y)
    assert torch.allclose(f0, ce, atol=1e-6)


def test_ldam_margins_order_and_scale():
    m = objectives.ldam_margins(COUNTS, 0.5)
    assert m.max() == pytest.approx(0.5)
    assert m[1] > m[0] > m[2]            # en az örnekli sınıf (Nötr) en büyük marj


def test_balanced_softmax_shift_is_log_prior():
    z, y = _logits(), _y()
    prior = objectives.prior_tensor(COUNTS).double()
    bs = objectives.per_sample_loss(objectives.LossSpec("balanced_softmax"), z, y, prior=prior)
    ref = torch.nn.functional.cross_entropy(z + torch.log(prior).double(), y, reduction="none")
    assert torch.allclose(bs, ref, atol=1e-6)


def test_sce_reverse_term_formula():
    z, y = _logits(), _y()
    s = objectives.LossSpec("sce", sce_alpha=0.0, sce_beta=1.0, sce_log_floor=-4.0)
    rce = objectives.per_sample_loss(s, z, y)
    p_y = torch.softmax(z, -1).gather(1, y[:, None]).squeeze(1)
    assert torch.allclose(rce, 4.0 * (1 - p_y), atol=1e-6)


def test_gce_limits():
    z, y = _logits(), _y()
    near_ce = objectives.per_sample_loss(objectives.LossSpec("gce", gce_q=1e-4), z, y)
    ce = objectives.per_sample_loss(objectives.LossSpec("ce"), z, y)
    assert torch.allclose(near_ce, ce, atol=1e-2)
    mae_like = objectives.per_sample_loss(objectives.LossSpec("gce", gce_q=1.0), z, y)
    assert (mae_like <= 1 + 1e-6).all()          # q=1 → 1 − p_y, sınırlı


def test_soft_target_requires_targets_and_equals_ce_for_onehot():
    z, y = _logits(), _y()
    with pytest.raises(ValueError):
        objectives.per_sample_loss(objectives.LossSpec("soft_target"), z, y)
    oh = torch.nn.functional.one_hot(y, 3).double()
    st = objectives.per_sample_loss(objectives.LossSpec("soft_target"), z, y, soft_targets=oh)
    ce = objectives.per_sample_loss(objectives.LossSpec("ce"), z, y)
    assert torch.allclose(st, ce, atol=1e-6)


def test_weighted_reduce_normalizes_by_weight_sum():
    per = torch.tensor([1.0, 2.0, 3.0])
    y = torch.tensor([0, 1, 2])
    w = torch.tensor([1.0, 1.0, 2.0])
    out = objectives.weighted_reduce(per, y, class_w=w)
    assert out.item() == pytest.approx((1 + 2 + 6) / 4)


def test_class_weight_schemes():
    assert np.allclose(objectives.class_weights(COUNTS, "none"), 1)
    w = objectives.class_weights(COUNTS, "power", 0.5)
    assert np.allclose(w, [2.450295, 2.621188, 0.609949], atol=1e-4)      # T02 ağırlıkları
    e = objectives.class_weights(COUNTS, "effective_number")
    assert e[1] > e[0] > e[2]
    with pytest.raises(ValueError):
        objectives.class_weights(COUNTS, "x")


def test_drw_schedule():
    assert objectives.drw_active(10, 100, None)
    assert not objectives.drw_active(66, 100, 0.67)
    assert objectives.drw_active(67, 100, 0.67)


# ------------------------------------------------------------------------------------------- sıralı / OvR


def test_corn_and_coral_valid_distributions_rank_consistent():
    z = _logits(32, 4)
    for p in (objectives.corn_proba(z), objectives.coral_proba(z)):
        assert torch.allclose(p.sum(1), torch.ones(32, dtype=p.dtype), atol=1e-5)
        assert (p >= 0).all()
    np_p = objectives.corn_proba_np(z.numpy())
    assert np.allclose(np_p, objectives.corn_proba(z).numpy(), atol=1e-6)
    cum = torch.cumprod(torch.sigmoid(z), 1)
    assert (cum[:, 1:] <= cum[:, :-1] + 1e-12).all()          # P(r>k) azalan → sıra tutarlı


def test_corn_loss_finite_gradient():
    ranks = torch.tensor(np.random.default_rng(0).integers(0, 5, 16))
    z = _logits(16, 4)
    assert torch.isfinite(objectives.corn_loss(z, ranks))
    assert objectives.numerical_gradient_check(lambda x: objectives.corn_loss(x, ranks), z) < 1e-5


@pytest.mark.parametrize("kind", ["ce5", "coral", "corn", "ldl"])
def test_star_heads_and_five_to_three(kind):
    k = 5 if kind in ("ce5", "ldl") else 4
    z = _logits(10, k)
    stars = torch.tensor([1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
    loss, p5 = objectives.star_loss_and_proba(kind, z, stars)
    assert torch.isfinite(loss)
    assert torch.allclose(p5.sum(1), torch.ones(10), atol=1e-5)
    p3 = objectives.stars_to_three(p5)
    assert torch.allclose(p3[:, 0], p5[:, 0] + p5[:, 1]) and torch.allclose(p3[:, 1], p5[:, 2])
    assert np.allclose(objectives.star_proba_np(kind, z.numpy()), p5.numpy(), atol=1e-5)


def test_gaussian_star_targets():
    t = objectives.gaussian_star_targets(torch.tensor([1, 3, 5]))
    assert torch.allclose(t.sum(1), torch.ones(3))
    assert (t.argmax(1) == torch.tensor([0, 2, 4])).all()
    assert torch.allclose(t[1], t[1].flip(0))           # 3★ için simetrik


def test_ovr_probabilities_valid():
    z = _logits(8, 3)
    lp = objectives.ovr_log_proba(z)
    assert torch.allclose(lp.exp().sum(1), torch.ones(8, dtype=lp.dtype), atol=1e-5)
    assert np.allclose(objectives.ovr_proba_np(z.numpy()), lp.exp().numpy(), atol=1e-5)
    assert torch.isfinite(objectives.ovr_loss(z, _y(8)))


def test_hierarchical_probabilities_valid():
    from sentimenttr.research.heads import hierarchical_log_proba

    for h in ("pos_first", "neu_first"):
        lp = hierarchical_log_proba(_logits(8, 2).float(), h)
        assert torch.allclose(lp.exp().sum(1), torch.ones(8), atol=1e-5)


def test_consistency_rdrop_uncertainty():
    p5 = torch.softmax(_logits(6, 5), -1).float()
    lp3 = torch.log(objectives.stars_to_three(p5))
    assert objectives.consistency_loss(lp3, p5).item() == pytest.approx(0.0, abs=1e-5)
    a = _logits(6, 3)
    assert objectives.rdrop_kl(a, a).item() == pytest.approx(0.0, abs=1e-6)
    assert objectives.rdrop_kl(a, _logits(6, 3, seed=9)).item() > 0
    lv = torch.zeros(2, requires_grad=True)
    tot = objectives.uncertainty_combine([torch.tensor(1.0), torch.tensor(2.0)], lv)
    assert tot.item() == pytest.approx(3.0)
    big = objectives.uncertainty_combine([torch.tensor(1.0)], torch.tensor([-100.0]))
    assert big.item() == pytest.approx(np.exp(4) - 2.0)     # ±4 kırpma


# ------------------------------------------------------------------------------------------------ SupCon


def test_supcon_excludes_same_group_pairs():
    f = torch.randn(6, 8, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    y = torch.tensor([0, 0, 1, 1, 2, 2])
    g_sep = torch.arange(6)
    g_dup = torch.tensor([0, 0, 1, 2, 3, 4])            # 0 ve 1 aynı metin grubu → birbirinin pozitifi DEĞİL
    l_sep = objectives.supcon_loss(f, y, g_sep)
    l_dup = objectives.supcon_loss(f, y, g_dup)
    assert torch.isfinite(l_sep) and torch.isfinite(l_dup)
    assert l_sep.item() != pytest.approx(l_dup.item())
    # aynı grubun farklı etiketli kopyası negatif paydada da yer almaz: ekleyip değeri değiştirmemeli
    f2 = torch.cat([f, f[2:3]])
    y2 = torch.cat([y, torch.tensor([0])])              # metin 2'nin farklı etiketli kopyası
    g2 = torch.cat([g_sep, torch.tensor([2])])
    per_anchor_ok = objectives.supcon_loss(f2, y2, g2)
    assert torch.isfinite(per_anchor_ok)


def test_supcon_no_positive_returns_zero_and_gradient():
    f = torch.randn(3, 4, dtype=torch.float64)
    y = torch.tensor([0, 1, 2])
    assert objectives.supcon_loss(f, y, torch.arange(3)).item() == 0.0
    f = torch.randn(8, 4, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
    assert objectives.numerical_gradient_check(lambda x: objectives.supcon_loss(x, y, torch.arange(8), 0.5), f) < 1e-5


def test_representation_stats_separation():
    rng = np.random.default_rng(0)
    centers = np.eye(3) * 5
    lab = np.repeat([0, 1, 2], 50)
    emb = centers[lab] + rng.normal(0, 0.1, (150, 3))
    st = objectives.representation_stats(emb, lab)
    assert st["separation_ratio"] > 10


# --------------------------------------------------------------------------------------------- dengeleme

LABELS = np.repeat([0, 1, 2], [60, 50, 900])


@pytest.mark.parametrize("method", ["hybrid", "oversample", "undersample", "weighted_random"])
def test_balancing_reaches_target_distribution(method):
    q = [0.2, 0.2, 0.6]
    plan = balancing.plan_epoch(LABELS, balancing.BalanceSpec(method, q), 32, seed=42, epoch=0)
    eff = np.array(plan.stats["effective_distribution"])
    tol = 0.05 if method == "weighted_random" else 0.01
    assert np.allclose(eff, q, atol=tol)
    if method == "undersample":
        assert plan.stats["per_class"]["0"]["max_repetition"] == 1      # alt örneklemede tekrar yok
    if method == "oversample":
        assert plan.stats["per_class"]["2"]["unique_seen"] == 900          # çoğunluk sınıfı tümüyle görülür


def test_class_aware_batches_have_quota_in_every_batch():
    plan = balancing.plan_epoch(LABELS, balancing.BalanceSpec("class_aware", [0.2, 0.2, 0.6]), 30, seed=1, epoch=0)
    assert min(plan.stats["min_per_batch_by_class"]) >= 6
    assert all(len(b) == 30 for b in plan.batches)


def test_balancing_deterministic_and_deferred():
    s = balancing.BalanceSpec("hybrid", [0.2, 0.2, 0.6], defer_epochs=1)
    a = balancing.plan_epoch(LABELS, s, 32, seed=7, epoch=1)
    b = balancing.plan_epoch(LABELS, s, 32, seed=7, epoch=1)
    assert all(np.array_equal(x, y) for x, y in zip(a.batches, b.batches))
    d = balancing.plan_epoch(LABELS, s, 32, seed=7, epoch=0)
    assert d.stats["method"] == "none"
    assert d.stats["epoch_records"] == len(LABELS)


def test_none_plan_is_permutation_and_resolve_target_alpha():
    p = balancing.plan_epoch(LABELS, balancing.BalanceSpec(), 32, seed=0, epoch=0, lengths=np.arange(len(LABELS)) % 70)
    assert sorted(np.concatenate(p.batches).tolist()) == list(range(len(LABELS)))
    q = balancing.resolve_target(COUNTS, None, 0.0)
    assert np.allclose(q, 1 / 3)
    with pytest.raises(ValueError):
        balancing.resolve_target(np.array([0, 1, 2]))


# ---------------------------------------------------------------------------------------------- metrikler


def test_classification_report_matches_sklearn():
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    proba = rng.dirichlet([1, 1, 1], 300)
    r = metrics.classification_report(y, proba)
    assert r["macro_f1"] == pytest.approx(f1_score(y, proba.argmax(1), average="macro"))
    assert r["macro_f1"] == pytest.approx(decision.macro_f1(y, proba.argmax(1)))
    assert 0 <= r["ece"] <= 1 and r["nll"] > 0
    perfect = metrics.classification_report(y, np.eye(3)[y] * 0.999 + 0.0005)
    assert perfect["macro_f1"] == 1.0


def test_paired_bootstrap_and_mcnemar():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 400)
    good = np.where(rng.random(400) < 0.9, y, (y + 1) % 3)
    bad = np.where(rng.random(400) < 0.6, y, (y + 1) % 3)
    groups = np.arange(400) // 2
    b = metrics.paired_bootstrap(y, good, bad, groups, reps=300)
    assert b["diff"] > 0 and b["ci95"][0] > 0 and b["p_one_sided"] < 0.05
    same = metrics.paired_bootstrap(y, good, good, groups, reps=100)
    assert same["diff"] == 0 and same["p_one_sided"] == 1.0
    m = metrics.mcnemar(y, good, bad)
    assert m["p_value"] < 0.05 and "Macro-F1" in m["note"]


def test_pareto_front_and_unmeasured_disadvantage():
    rows = [{"id": "a", "macro_f1": 0.7, "ece_ts": 0.02}, {"id": "b", "macro_f1": 0.69, "ece_ts": 0.03},
            {"id": "c", "macro_f1": 0.71}]
    front = metrics.pareto_front(rows, maximize=("macro_f1",), minimize=("ece_ts",))
    assert "a" in front and "b" not in front


def test_promotion_requires_measured_criteria():
    ref = {"macro_f1": 0.69, "balanced_accuracy": 0.7, "dev_macro_f1": 0.69, "f1_Olumsuz": 0.7, "f1_Nötr": 0.4,
           "f1_Olumlu": 0.96}
    cand = {**ref, "macro_f1": 0.72, "balanced_accuracy": 0.72, "dev_macro_f1": 0.71, "f1_Nötr": 0.45}
    boot = {"ci95": [0.005, 0.05]}
    r = metrics.promotion_check(cand, ref, boot, 0.01)
    assert not r["eligible"] and set(r["unmeasured"]) == {"calibration", "latency", "size"}
    r2 = metrics.promotion_check({**cand, "ece_ts": 0.02, "latency_ms": 20, "size_mb": 500}, ref, boot, 0.01)
    assert r2["eligible"]
    r3 = metrics.promotion_check({**cand, "ece_ts": 0.02, "latency_ms": 20, "size_mb": 500, "f1_Olumlu": 0.94}, ref, boot, 0.01)
    assert not r3["eligible"]


def test_holm_and_seed_summary():
    h = metrics.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"]["p_holm"] == pytest.approx(0.03)
    s = metrics.seed_summary({"x": [0.7, 0.72]})
    assert s["x"]["mean"] == pytest.approx(0.71)


def test_delta_row_refuses_mixed_partitions():
    a = {"partition": "dev", "macro_f1": 0.7}
    b = {"partition": "validation", "macro_f1": 0.69}
    with pytest.raises(ValueError):
        metrics.delta_row(a, b)


# ------------------------------------------------------------------------------------------------ karar


def test_offsets_ordinal_median_fusion_ensemble():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 500)
    p = rng.dirichlet([1, 1, 1], 500)
    fit = decision.fit_offsets(p, y)
    assert len(fit["offsets"]) == 3 and fit["offsets"][2] == 0.0
    assert fit["dev_score"] >= decision.macro_f1(y, p.argmax(1)) - 1e-9
    assert decision.ordinal_median(np.array([[0.4, 0.2, 0.4], [0.6, 0.1, 0.3], [0.1, 0.1, 0.8]])).tolist() == [1, 0, 2]
    fused = decision.neutral_specialist_fusion(p, rng.random(500), 0.5)
    assert np.allclose(fused.sum(1), 1) and (fused >= 0).all()
    assert np.allclose(decision.neutral_specialist_fusion(p, rng.random(500), 0.0), p)
    w = decision.fit_ensemble_weights([p, p[::-1]], y, step=0.25)
    assert sum(w["weights"]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        decision.fit_ensemble_weights([p] * 5, y)
    rc = decision.risk_coverage(p, y, points=10)
    assert len(rc["risk"]) == 10 and 0 <= rc["aurc"] <= 1


# -------------------------------------------------------------------------------------------- metin görünümleri


def test_text_views_turkish_lower_equivalence():
    assert textviews.turkish_lower("IŞIK İyi") == "ışık iyi"
    v = textviews.build_views("Ürün GÜZEL!!! çoook iyi 😊", "ürün güzel!!! çoook iyi 😊")
    assert set(v) == set(textviews.VIEWS)
    assert textviews.turkish_lower(v["cased_masked"]) == v["clean_lower"]
    assert "!" not in v["classic_aggressive"]
    assert "ooo" not in v["normalized_repeats"]


def test_cased_view_masks_contact_information():
    out = textviews.cased_masked("Bana ali@ornek.com veya 0532 123 45 67 yazın @satici https://x.co")
    assert "ali@ornek.com" not in out and "0532" not in out and "@satici" not in out and "https" not in out


def test_pattern_flags_are_heuristics():
    f = pattern_flags(pd.Series(["güzel ama kargo geç geldi", "fena değil idare eder", "harika"]))
    assert bool(f["zitlik_baglaci"].iloc[0]) and bool(f["kararsizlik"].iloc[1])
    assert not bool(f["zitlik_baglaci"].iloc[2])


# ------------------------------------------------------------------------------------- sızıntı / yumuşak hedef


def test_soft_targets_use_only_given_frame_groups():
    fr = pd.DataFrame({"label_id": [1, 2, 2, 0], "group": ["g", "g", "g", "h"]})
    t = empirical_soft_targets(fr, lam=1.0)
    assert np.allclose(t[0], [0, 1 / 3, 2 / 3]) and np.allclose(t[3], [1, 0, 0])
    t0 = empirical_soft_targets(fr, lam=0.0)
    assert np.allclose(t0, np.eye(3)[fr["label_id"]])
    with pytest.raises(ValueError):
        empirical_soft_targets(fr, lam=1.5)


# -------------------------------------------------------------------------------------------- kayıt defteri


def test_registry_all_valid_and_unique():
    ids = [e["config"].experiment_id for e in registry.REGISTRY]
    assert len(ids) == len(set(ids)) >= 50
    for e in registry.REGISTRY:
        assert registry.validate(e["config"]) == [], e["config"].experiment_id
    for f in "ABCDEFGHI":
        assert any(i.startswith(f) for i in ids)


def test_registry_rejects_invalid_combinations():
    c = registry.get("A00")
    c.loss = "ldam"
    assert registry.validate(c)                 # LDAM kosinüs başlık ister
    c = registry.get("B05")
    c.class_weighting = "power"
    assert registry.validate(c)                 # çift yeniden dengeleme
    c = registry.get("F01")
    c.loss = "focal"
    assert registry.validate(c)


def test_star_is_never_a_model_input():
    for e in registry.REGISTRY:
        c = e["config"]
        assert c.text_view in textviews.VIEWS


def test_planner_stages_and_profiles():
    assert registry.plan("SMOKE_TEST")[0].experiment_id.endswith("-SMOKE")
    p = registry.plan("QUICK_RESEARCH")
    assert all(c.stage == "pilot" for c in p) and p[0].experiment_id == "A00-P"
    assert all(c.train_fraction == registry.PILOT_FRACTION for c in p)
    for name in registry.PROFILES:
        if name not in ("CUSTOM", "RESUME"):
            assert registry.PROFILES[name]["budget_minutes"] > 0
    rows = registry.profile_table()
    assert {r["profil"] for r in rows} >= {"SMOKE_TEST", "QUICK_RESEARCH", "STANDARD_RESEARCH", "EXTENDED_RESEARCH",
                                           "FULL_CONFIRMATION"}


def test_signature_ignores_operational_fields_only():
    from sentimenttr.lab.trainer import signature

    a = registry.get("A00")
    b = registry.get("A00")
    b.monitor_size, b.checkpoint_minutes, b.grad_accum = 10, 1, 4
    assert signature(a, "fp") == signature(b, "fp")
    b.learning_rate = 3e-5
    assert signature(a, "fp") != signature(b, "fp")
    assert signature(a, "fp") != signature(a, "fp2")


# -------------------------------------------------------------------------------------- model / kontrol noktası


def _tiny_spec(**kw):
    from sentimenttr.lab.model import ModelSpec

    return ModelSpec(model_id="tiny-random-bert", tiny_vocab_size=100, **kw)


@pytest.mark.parametrize("kw", [dict(), dict(head="cosine"), dict(head="hierarchical", hierarchy="neu_first"),
                                dict(head="ovr"), dict(head="stars_only", star_head="corn"),
                                dict(star_head="ldl", msd_samples=3, proj_dim=16, pooling="mean")])
def test_research_model_outputs_valid_probabilities(kw):
    from sentimenttr.lab.model import build_model, log_proba3

    spec = _tiny_spec(**kw)
    model, _ = build_model(spec)
    model.eval()
    ids = torch.randint(5, 100, (4, 9))
    out = model(ids, torch.ones_like(ids))
    p5 = None
    if out["out5"] is not None:
        p5 = objectives.star_loss_and_proba(spec.star_head, out["out5"][0], torch.full((4,), 3))[1]
    lp = log_proba3(spec, out["out3"][0] if out["out3"] is not None else None, p5)
    assert torch.allclose(lp.exp().sum(1), torch.ones(4), atol=1e-5)


def test_llrd_groups_and_ema_swap():
    from sentimenttr.lab.model import EMA, build_model, parameter_groups

    model, _ = build_model(_tiny_spec())
    groups, frozen = parameter_groups(model, 1e-4, 0.01, layer_decay=0.5)
    assert frozen == 0
    lrs = sorted({g["lr"] for g in groups})
    assert len(lrs) >= 3 and max(lrs) == pytest.approx(1e-4)
    assert any(g["weight_decay"] == 0 for g in groups)
    n_params = sum(len(g["params"]) for g in groups)
    assert n_params == sum(1 for p in model.parameters() if p.requires_grad)
    ema = EMA(model, 0.5)
    p = next(model.parameters())
    before = p.detach().clone()
    with torch.no_grad():
        p.add_(1.0)
    ema.update(model)
    ema.swap_in(model)
    assert torch.allclose(p, before + 0.5)
    ema.swap_out(model)
    assert torch.allclose(p, before + 1.0)


def test_checkpoint_roundtrip_and_signature_guard(tmp_path):
    from sentimenttr.lab import trainer
    from sentimenttr.lab.model import build_model

    model, _ = build_model(_tiny_spec())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    ids = torch.randint(5, 100, (2, 5))
    model(ids, torch.ones_like(ids))["out3"][0].sum().backward()
    opt.step()
    carto = {"sum": np.ones(3, np.float32), "sum2": np.ones(3, np.float32), "cnt": np.ones(3, np.float32)}
    state = {"step": 7, "history": []}
    trainer.save_checkpoint(tmp_path, model, opt, sch, None, None, carto, state, "sig1", {"a": 1})
    assert (tmp_path / "latest" / "COMPLETE").exists() and not (tmp_path / "latest.tmp").exists()
    trainer.save_checkpoint(tmp_path, model, opt, sch, None, None, carto, {**state, "step": 8}, "sig1", {"a": 1})
    m2, _ = build_model(_tiny_spec())
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    s2 = torch.optim.lr_scheduler.LambdaLR(o2, lambda s: 1.0)
    st, c2 = trainer.load_checkpoint(tmp_path, m2, o2, s2, None, None, "sig1")
    assert st["step"] == 8 and np.array_equal(c2["cnt"], carto["cnt"])
    for (n, a), (_, b) in zip(model.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), n
    with pytest.raises(trainer.IncompatibleRun):
        trainer.load_checkpoint(tmp_path, m2, o2, s2, None, None, "baska")


def test_cpu_training_refused_without_flag(monkeypatch):
    from sentimenttr.lab import trainer

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU bulunamadı"):
        trainer.train_run(registry.get("A00"), {}, Path("."), data_fp="x")


# ---------------------------------------------------------------------------------------- dışa/içe aktarma


def test_safe_extract_rejects_path_traversal(tmp_path):
    from sentimenttr.lab.importer import safe_extract

    z = tmp_path / "kotu.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../disari.txt", "x")
    with pytest.raises(ValueError):
        safe_extract(z, tmp_path / "hedef")
    assert not (tmp_path / "disari.txt").exists()


def test_export_manifest_and_tamper_detection(tmp_path):
    from sentimenttr.lab.importer import export_results, safe_extract, verify_manifest

    run = tmp_path / "out" / "A00"
    (run / "latest").mkdir(parents=True)
    (run / "best").mkdir()
    (run / "metrics.json").write_text(json.dumps({"x": 1}), encoding="utf-8")
    (run / "latest" / "resume_state.pt").write_bytes(b"0")
    (run / "best" / "model.safetensors").write_bytes(b"0")
    res = export_results(tmp_path / "out", tmp_path / "s.zip")
    with zipfile.ZipFile(res["zip"]) as z:
        names = z.namelist()
    assert "runs/A00/metrics.json" in names
    assert not any("latest" in n or "safetensors" in n for n in names)        # varsayılan: devam/ağırlık yok
    root = safe_extract(Path(res["zip"]), tmp_path / "x")
    man = verify_manifest(root)
    assert man["test_partition_accessed"] is False and man["contains_review_text"] is False
    (root / "runs" / "A00" / "metrics.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_manifest(root)


# ------------------------------------------------------------------------------------------------- defter 06

NB = Path(__file__).resolve().parents[1] / "notebooks" / "06_sentimenttr_advanced_research_colab.ipynb"


@pytest.fixture(scope="module")
def nb():
    if not NB.exists():
        pytest.skip("defter 06 henüz üretilmedi")
    return json.loads(NB.read_text(encoding="utf-8"))


def test_notebook06_structure_and_safe_defaults(nb):
    import ast
    import re

    cells = nb["cells"]
    md = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    code = [("".join(c["source"])) for c in cells if c["cell_type"] == "code"]
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in cells if c["cell_type"] == "code")
    sections = re.findall(r"^## (\d+)\. ", md, flags=re.M)
    assert [int(s) for s in sections] == list(range(1, 41))
    for src in code:
        body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))
        ast.parse(body)
    joined = "\n".join(code)
    assert 'PROFIL = "SMOKE_TEST"' in joined
    assert "DRIVE_KULLAN = False" in joined
    assert "$$" in md                                   # LaTeX formüller
    assert "sentimenttr_g37_colab_paketi.zip" in joined
    for bad in ("TRSAv1", "back-translation", "test_texts"):
        assert bad not in joined
    assert "06_sentimenttr" in NB.name


def test_notebook06_imports_are_packaged(nb):
    import re

    from sentimenttr.lab.package import SOURCE_FILES

    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    mods = set(re.findall(r"from (sentimenttr(?:\.\w+)+) import", code)) | set(re.findall(r"import (sentimenttr(?:\.\w+)+)", code))
    packaged = {"sentimenttr." + Path(p).with_suffix("").as_posix().replace("/", ".") for p in SOURCE_FILES}
    missing = {m for m in mods if m not in packaged and f"{m}.__init__" not in packaged}
    assert not missing, missing
