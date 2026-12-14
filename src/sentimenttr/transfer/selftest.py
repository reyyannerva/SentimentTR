"""Eğitim döngüsü bütünlük testleri — yerelde (CPU, pytest) ve Colab'da (GPU, anlamlı eğitimden önce) aynı kod.

1. ``loss_reference``      — ağırlıklı CE (+çoklu örnek dropout) bağımsız numpy hesabı ve çift duyarlıklı gradyan denetimi.
2. ``partial_accumulation`` — eksik son grup dahil birikmiş gradyan = tek partide ağırlıklı ortalama CE gradyanı.
3. ``overflow_sync``       — fp16 taşması zorlanır: optimizer adımı atlanır, zamanlayıcı İLERLEMEZ, sayaç artar ve
                              PyTorch'un ``lr_scheduler.step() before optimizer.step()`` uyarısı oluşmaz.
4. ``warmup_schedule``     — ısınma + doğrusal azalma LR eğrisi beklenen değerlerde.
5. ``resume_equivalence``  — küçük modelle 6 adım kesintisiz = 3 adım + kontrol noktasından devam + 3 adım.
6. ``lora_roundtrip``      — LoRA: yalnız bağdaştırıcı + başlık eğitilebilir, temel ağırlıklar değişmez, B güncellenir,
                              bağdaştırıcı kaydet/yükle sonrası tahminler birebir aynı.
Herhangi biri başarısızsa ``run_all(strict=True)`` hata yükseltir ve defter eğitime geçmez.
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _device(device=None):
    import torch

    return device or torch.device("cuda" if torch.cuda.is_available() else "cpu")


def loss_reference() -> dict[str, Any]:
    import torch

    from sentimenttr.transfer.trainer import weighted_loss_sum

    g = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 7, 3, generator=g, dtype=torch.float64)
    y = torch.tensor([0, 1, 2, 2, 1, 0, 2])
    w = torch.tensor([2.450295, 2.621188, 0.609949], dtype=torch.float64)
    got = float(weighted_loss_sum(logits, y, w) / w[y].sum())
    L = logits.numpy()
    lse = np.log(np.exp(L - L.max(-1, keepdims=True)).sum(-1)) + L.max(-1)
    ce = (lse - L[:, np.arange(7), y.numpy()]).mean(0)
    ref = float((w.numpy()[y.numpy()] * ce).sum() / w.numpy()[y.numpy()].sum())
    single = torch.nn.functional.cross_entropy(logits[0], y, weight=w)
    got_single = float(weighted_loss_sum(logits[:1], y, w) / w[y].sum())
    x = logits.clone().requires_grad_(True)
    grad_ok = torch.autograd.gradcheck(lambda t: weighted_loss_sum(t, y, w) / w[y].sum(), (x,), eps=1e-6, atol=1e-5)
    return {"ok": abs(got - ref) < 1e-10 and abs(got_single - float(single)) < 1e-10 and bool(grad_ok),
            "value": got, "numpy_reference": ref, "torch_ce_weighted_match": abs(got_single - float(single)) < 1e-10,
            "gradcheck": bool(grad_ok)}


def partial_accumulation() -> dict[str, Any]:
    import torch

    from sentimenttr.transfer.trainer import weighted_loss_sum

    torch.manual_seed(0)
    lin = torch.nn.Linear(5, 3).double()
    x = torch.randn(8, 5, dtype=torch.float64)
    y = torch.tensor([0, 1, 2, 2, 2, 1, 2, 0])
    w = torch.tensor([2.45, 2.62, 0.61], dtype=torch.float64)
    full = torch.nn.functional.cross_entropy(lin(x), y, weight=w)
    full.backward()
    g_full = lin.weight.grad.clone()
    lin.zero_grad()
    micro = [np.arange(0, 3), np.arange(3, 6), np.arange(6, 8)]  # son grup eksik (2 < 3)
    W = float(w[y].sum())
    for m in micro:
        (weighted_loss_sum(lin(x[m])[None], y[m], w) / W).backward()
    diff = float((lin.weight.grad - g_full).abs().max())
    return {"ok": diff < 1e-12, "max_abs_diff": diff}


def overflow_sync(device=None) -> dict[str, Any]:
    import torch
    from transformers import get_linear_schedule_with_warmup

    from sentimenttr.transfer.trainer import optimizer_step

    device = _device(device)
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 3).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)
    sched = get_linear_schedule_with_warmup(opt, 2, 10)
    scaler = torch.amp.GradScaler(device.type, init_scale=2.0 ** 16, enabled=True)
    before = {n: p.detach().clone() for n, p in lin.named_parameters()}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loss = lin(torch.randn(2, 4, device=device)).sum()
        scaler.scale(loss).backward()
        lin.weight.grad[0, 0] = float("inf")  # taşmayı zorla
        r1 = optimizer_step(opt, sched, scaler, list(lin.parameters()))
        unchanged = all(torch.equal(before[n], p.detach()) for n, p in lin.named_parameters())
        epoch_after_skip = sched.last_epoch
        loss = lin(torch.randn(2, 4, device=device)).sum()
        scaler.scale(loss).backward()
        r2 = optimizer_step(opt, sched, scaler, list(lin.parameters()))
    sched_warn = [str(c.message) for c in caught if "lr_scheduler.step()" in str(c.message)]
    ok = (not r1["applied"]) and unchanged and epoch_after_skip == 0 and r2["applied"] and sched.last_epoch == 1 \
        and not sched_warn and r1["scale"] < 2.0 ** 16
    return {"ok": bool(ok), "first_applied": r1["applied"], "params_unchanged_on_skip": unchanged,
            "scheduler_epoch_after_skip": epoch_after_skip, "second_applied": r2["applied"],
            "scheduler_epoch_after_success": sched.last_epoch, "scale_after_skip": r1["scale"],
            "scheduler_order_warnings": sched_warn, "device": device.type}


def warmup_schedule() -> dict[str, Any]:
    import torch
    from transformers import get_linear_schedule_with_warmup

    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1.0)
    sched = get_linear_schedule_with_warmup(opt, 4, 20)
    lrs = []
    for _ in range(20):
        lrs.append(sched.get_last_lr()[0])
        opt.step()
        sched.step()
    expected = [s / 4 if s < 4 else (20 - s) / 16 for s in range(20)]
    return {"ok": bool(np.allclose(lrs, expected)), "lrs_first": [round(v, 3) for v in lrs[:6]], "final_lr": sched.get_last_lr()[0]}


def _tiny_frames(n_fit: int = 96, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    words = {0: ["kötü", "berbat", "iade", "kırık"], 1: ["idare", "eder", "fena", "değil"], 2: ["güzel", "harika", "süper", "teşekkür"]}

    def make(n, split, holdout, off):
        rows = []
        for i in range(n):
            lab = int(rng.choice(3, p=[0.2, 0.2, 0.6]))
            t = " ".join(rng.choice(words[lab], 4)) + " ürün 👍"
            rows.append({"split": split, "sample_index": off + i, "text": t, "cased_masked": t.capitalize(), "label": ["Olumsuz", "Nötr", "Olumlu"][lab],
                         "label_id": lab, "rating": [1, 3, 5][lab], "group": f"g{off + i}", "dev_holdout": holdout})
        return pd.DataFrame(rows)

    return {"fit": make(n_fit, "train", 0, 0), "dev": make(48, "train", 1, 10_000), "val": make(48, "validation", 0, 20_000)}


def resume_equivalence(device=None) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file

    from sentimenttr.transfer import candidates, trainer

    cfg = candidates.smoke_configs()["S1"]
    cfg = candidates.replace(cfg, evals=2, msd_samples=2, tapt_minutes=0.0, epochs=1.0)
    frames = _tiny_frames()
    plan = {"total_steps": 6, "steps_per_epoch": 6, "planned_epochs": 1.0, "eval_every": 3, "warmup_steps": 1}
    quiet = trainer.LiveDisplay(log=lambda m: None, live=False)
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a", Path(d) / "b"
        trainer.train(cfg, frames, a, data_fp="x", plan_info=plan, max_len=24, allow_cpu=True, display=quiet)
        r = trainer.train(cfg, frames, b, data_fp="x", plan_info=plan, max_len=24, allow_cpu=True, stop_after_steps=3,
                          display=quiet)
        assert r["status"] == "durduruldu"
        trainer.train(cfg, frames, b, data_fp="x", plan_info=plan, max_len=24, allow_cpu=True, display=quiet)
        sa = load_file(str(a / cfg.run_id / "latest" / "trainable.safetensors"))
        sb = load_file(str(b / cfg.run_id / "latest" / "trainable.safetensors"))
        diff = max(float((sa[k] - sb[k]).abs().max()) for k in sa)
        la, lb = np.load(a / cfg.run_id / "logp_val.npy"), np.load(b / cfg.run_id / "logp_val.npy")
    tol = 1e-5 if _device(device).type == "cpu" else 1e-3
    return {"ok": diff < tol and float(np.abs(la - lb).max()) < tol, "max_weight_diff": diff,
            "max_logp_diff": float(np.abs(la - lb).max())}


def lora_roundtrip(device=None) -> dict[str, Any]:
    import torch

    from sentimenttr.transfer import candidates, models, trainer

    device = _device(device)
    cfg = candidates.replace(candidates.smoke_configs()["S2"], grad_checkpointing=False)
    frames = _tiny_frames()
    tok = models.load_tokenizer(cfg, frames["fit"][cfg.text_view].tolist())
    torch.manual_seed(0)
    model, info = models.build_classifier(cfg, "fp32", len(tok))
    model.to(device)
    base = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    lora_b = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_B" in n}
    names_trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    only_adapters = all(("lora_" in n) or n.startswith("head.") for n in names_trainable)
    seqs = models.encode(tok, frames["fit"][cfg.text_view].tolist()[:16], 32, cfg.kind)
    ids, mask = trainer.pad(seqs, tok.pad_token_id)
    y = torch.tensor(frames["fit"]["label_id"].to_numpy()[:16], device=device)
    w = torch.ones(3, device=device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    model.train()
    loss = trainer.weighted_loss_sum(model(ids.to(device), mask.to(device)), y, w) / 16
    loss.backward()
    flow = trainer.gradient_flow(model, cfg)
    trainer.optimizer_step(opt, sched, None, [p for p in model.parameters() if p.requires_grad])
    base_same = all(torch.equal(base[n], p.detach()) for n, p in model.named_parameters() if n in base)
    b_changed = all(not torch.equal(lora_b[n], p.detach()) for n, p in model.named_parameters() if n in lora_b)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "adapter.safetensors"
        saved = models.save_weights(model, cfg, path)
        lp1 = trainer.predict_logp(model, seqs, tok.pad_token_id, device, "fp32")
        torch.manual_seed(123)
        fresh, _ = models.build_classifier(cfg, "fp32", len(tok))
        # temel ağırlıklar aynı tohumdan gelmediği için temel durumu kopyala, sonra yalnız bağdaştırıcıyı yükle
        fresh.load_state_dict({n: t for n, t in model.state_dict().items() if n not in models.trainable_state(model)}, strict=False)
        models.load_weights(fresh, cfg, path)
        fresh.to(device)
        lp2 = trainer.predict_logp(fresh, seqs, tok.pad_token_id, device, "fp32")
    rt = float(np.abs(lp1 - lp2).max())
    ok = only_adapters and flow["ok"] and base_same and b_changed and rt < 1e-5 and info["params_trainable"] < info["params_total"]
    return {"ok": bool(ok), "only_adapters_and_head_trainable": only_adapters, "gradient_flow": flow,
            "base_unchanged": base_same, "lora_B_updated": b_changed, "roundtrip_max_diff": rt,
            "trainable": info["params_trainable"], "total": info["params_total"], "saved_tensors": saved["tensors"],
            "target_counts": info.get("lora_target_counts")}


def run_all(device=None, strict: bool = True, log=print) -> dict[str, Any]:
    res = {}
    for name, fn in (("loss_reference", loss_reference), ("partial_accumulation", partial_accumulation),
                     ("overflow_sync", lambda: overflow_sync(device)), ("warmup_schedule", warmup_schedule),
                     ("resume_equivalence", lambda: resume_equivalence(device)), ("lora_roundtrip", lambda: lora_roundtrip(device))):
        try:
            res[name] = fn()
        except Exception as exc:  # noqa: BLE001
            res[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        log(f"{'✔' if res[name]['ok'] else '✖'} bütünlük: {name}")
    res["all_ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
    if strict and not res["all_ok"]:
        bad = [k for k, v in res.items() if isinstance(v, dict) and not v["ok"]]
        raise RuntimeError(f"Kritik bütünlük denetimi başarısız: {bad} — eğitim başlatılmaz.")
    return res
