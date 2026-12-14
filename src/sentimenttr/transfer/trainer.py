r"""G57 eğitim döngüsü — doğruluk garantileri ve süre sınırlı plan.

**AMP–zamanlayıcı senkronu (G56'da doğrulanan hata).** fp16'da GradScaler, gradyanlarda inf/NaN görürse optimizer
adımını *atlar* ve ölçeği yarıya indirir. G35/G37 döngüsü zamanlayıcıyı yine ilerletiyordu (``lr_scheduler.step()
before optimizer.step()`` uyarısı). Burada ``optimizer_step`` ölçeğin düşüp düşmediğine bakar; **yalnız başarılı
güncellemeden sonra** ``scheduler.step()`` çağrılır; atlanan ve başarılı adımlar ayrı sayılır. bf16/fp32'de ölçekleyici
yoktur; sonlu olmayan gradyan normu yine güncellemeyi atlatır (aynı sayaçla).

**Gradyan birikimi (kısmi gruplar dahil).** Her optimizer adımı bir mikro-parti listesidir. Kayıp
:math:`\mathcal L = \frac{1}{W}\sum_{m}\sum_{i\in m} w_{y_i}\,\overline{CE}_i` ile normalize edilir; W, adımdaki **tüm**
mikro-partilerin ağırlık toplamıdır. Böylece birikmiş gradyan, aynı örneklerin tek partide hesaplanan sınıf ağırlıklı
ortalama CE gradyanına (``torch.nn.functional.cross_entropy(weight=w)``) eşittir — son grup eksik olsa bile.
Çoklu örnek dropout'ta :math:`\overline{CE}_i` k dropout örneğinin ortalamasıdır.

**Plan.** adım/epok = ⌈n_fit / (parti × birikim)⌉; toplam adım = min(⌈epok × adım/epok⌉, süre üst sınırına sığan adım).
Sığan adım, uygunluk aşamasında **ölçülen** sn/adım ve değerlendirme süresinden hesaplanır; ısınma ve doğrusal azalma bu
toplam adıma göre kurulur (LR gerçekten sıfıra iner). Süre yine de aşılırsa döngü güvenle durur, en iyi nokta korunur.

**Değerlendirme ve seçim.** Koşu başına sabit sayıda (``evals``) dev değerlendirmesi; seçim ölçütü çapraz uydurulmuş
ofsetli dev Macro-F1 (``evaluation``). Ayrıca dev NLL, sınıf F1'leri, Nötr kesinlik/duyarlılık, sabit 3.000'lik fit
alt kümesinde eğitim F1'i (eğitim–dev açığı), gradyan normu, LR ve güncelleme büyüklüğü kaydedilir. Validation yalnız en
iyi ağırlıklarla bir kez tahmin edilir.

**Devam.** Her değerlendirmede atomik kontrol noktası (``latest.tmp`` → ``latest``): eğitilebilir ağırlıklar,
optimizer, zamanlayıcı, ölçekleyici, RNG durumları, sayaçlar, plan ve geçmiş; imza = yapılandırma + veri parmak izi
(+ başlangıç ağırlıklarının SHA'sı). İmza uyuşmazsa devam reddedilir.
"""

from __future__ import annotations

import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from sentimenttr.transfer import evaluation, models
from sentimenttr.transfer.candidates import TrainConfig, signature
from sentimenttr.transfer.data import class_weights, dev_folds

TRAIN_MONITOR_N = 3000
STATE_FILE = "trainer_state.json"


class TrainingError(RuntimeError):
    pass


# ============================================================================================ yardımcılar


def resolve_precision(requested: str, device) -> str:
    import torch

    if device.type != "cuda":
        return "fp32"
    major, _ = torch.cuda.get_device_capability()
    native_bf16 = major >= 8 and torch.cuda.is_bf16_supported()
    if requested == "auto":
        return "bf16" if native_bf16 else "fp16"
    if requested == "bf16" and not native_bf16:
        raise TrainingError("Bu GPU'da yerel bf16 yok (ör. T4, hesaplama 7.5): 'auto' veya 'fp16' kullanın.")
    return requested


def autocast_dtype(precision: str):
    import torch

    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)


def make_scaler(precision: str, device):
    import torch

    return torch.amp.GradScaler(device.type, enabled=(precision == "fp16"))


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state() -> dict[str, Any]:
    import torch

    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state: dict[str, Any]) -> None:
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def pad(seqs: list[list[int]], pad_id: int):
    import torch

    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return ids, mask


def gpu_gb() -> float | None:
    try:
        import torch

        return round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


# ============================================================================================ kayıp + adım


def weighted_loss_sum(logits, y, w):
    """Σ_i w_{y_i} · mean_k CE(logits[k, i], y_i). ``logits``: (k, B, 3) — fp32'de hesaplanır."""
    import torch.nn.functional as F

    import torch

    k, b, c = logits.shape
    if logits.dtype not in (torch.float32, torch.float64):
        logits = logits.float()
    ce = F.cross_entropy(logits.reshape(k * b, c), y.repeat(k), reduction="none").reshape(k, b).mean(0)
    return (w[y] * ce).sum()


def optimizer_step(optimizer, scheduler, scaler, params, max_norm: float = 1.0) -> dict[str, Any]:
    """Tek optimizer güncellemesi. Döndürür: {'applied': bool, 'grad_norm': float, 'scale': float|None}.

    Zamanlayıcı **yalnız** güncelleme gerçekten uygulandıysa ilerletilir (fp16 taşmasında atlanır)."""
    import torch

    if scaler is not None and scaler.is_enabled():
        scaler.unscale_(optimizer)
        gn = torch.nn.utils.clip_grad_norm_(params, max_norm)
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        applied = scaler.get_scale() >= before
        scale = scaler.get_scale()
    else:
        gn = torch.nn.utils.clip_grad_norm_(params, max_norm)
        applied = bool(torch.isfinite(gn))
        if applied:
            optimizer.step()
        scale = None
    if applied:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return {"applied": bool(applied), "grad_norm": float(gn) if torch.isfinite(gn) else float("inf"), "scale": scale}


def build_plan(n: int, batch: int, accum: int, total_steps: int, seed: int) -> list[list[np.ndarray]]:
    """Deterministik plan: her epok için ayrı karıştırma; adımlar mikro-parti listeleri; epok sonu kısmi grup korunur."""
    plan: list[list[np.ndarray]] = []
    epoch = 0
    while len(plan) < total_steps:
        perm = np.random.default_rng(seed + 1000 * epoch).permutation(n)
        micro = [perm[i:i + batch] for i in range(0, n, batch)]
        for s in range(0, len(micro), accum):
            plan.append(micro[s:s + accum])
            if len(plan) >= total_steps:
                break
        epoch += 1
    return plan


def steps_per_epoch(n: int, batch: int, accum: int) -> int:
    return math.ceil(math.ceil(n / batch) / accum)


# ============================================================================================ tahmin


def predict_logp(model, seqs: list[list[int]], pad_id: int, device, precision: str, batch_size: int = 128) -> np.ndarray:
    import torch

    model.eval()
    order = np.argsort([len(s) for s in seqs], kind="stable")
    out = np.zeros((len(seqs), 3), dtype=np.float32)
    dtype = autocast_dtype(precision)
    with torch.inference_mode():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            ids, mask = pad([seqs[i] for i in idx], pad_id)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits = model(ids.to(device), mask.to(device))[0]
            out[idx] = torch.log_softmax(logits.float(), -1).cpu().numpy()
    if not np.isfinite(out).all():
        raise TrainingError("Tahminlerde sonlu olmayan değer (sayısal kararsızlık).")
    return out


# ============================================================================================ canlı ekran


class LiveDisplay:
    """Defterde yerinde güncellenen tek tablo + her değerlendirmede bir günlük satırı (uyarılar gizlenmez)."""

    def __init__(self, log: Callable[[str], None] = print, live: bool = True):
        self.log = log
        self.handle = None
        if live:
            try:
                from IPython import get_ipython
                from IPython.display import HTML, display

                ip = get_ipython()
                if ip is not None and "IPKernelApp" in ip.config:
                    self._html = HTML
                    self.handle = display(HTML("<i>başlıyor…</i>"), display_id=True)
            except Exception:  # noqa: BLE001
                self.handle = None

    def update(self, row: dict[str, Any]) -> None:
        if self.handle is None:
            return
        cells = "".join(f"<tr><td style='padding:1px 8px'><b>{k}</b></td><td style='padding:1px 8px'>{v}</td></tr>"
                        for k, v in row.items())
        self.handle.update(self._html(f"<table style='font-size:12px'>{cells}</table>"))


# ============================================================================================ kontrol noktası


def save_checkpoint(root: Path, model, cfg: TrainConfig, optimizer, scheduler, scaler, state: dict[str, Any]) -> None:
    import torch

    tmp, final, old = root / "latest.tmp", root / "latest", root / "latest.old"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    models.save_weights(model, cfg, tmp / "trainable.safetensors")
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None, "rng": rng_state()}, tmp / "resume_state.pt")
    (tmp / STATE_FILE).write_text(json.dumps(state, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (tmp / "COMPLETE").write_text("ok", encoding="utf-8")
    if final.exists():
        if old.exists():
            shutil.rmtree(old)
        final.rename(old)
        tmp.rename(final)
        shutil.rmtree(old)
    else:
        tmp.rename(final)


def load_checkpoint(root: Path, model, cfg: TrainConfig, optimizer, scheduler, scaler, sig: str) -> dict[str, Any] | None:
    import torch

    latest = root / "latest"
    if not (latest / "COMPLETE").exists():
        return None
    state = json.loads((latest / STATE_FILE).read_text(encoding="utf-8"))
    if state.get("signature") != sig:
        raise TrainingError("Kontrol noktası imzası bu yapılandırma/veriyle uyuşmuyor; devam reddedildi.")
    models.load_weights(model, cfg, latest / "trainable.safetensors")
    blob = torch.load(latest / "resume_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(blob["optimizer"])
    scheduler.load_state_dict(blob["scheduler"])
    if scaler is not None and blob["scaler"] is not None:
        scaler.load_state_dict(blob["scaler"])
    restore_rng(blob["rng"])
    return state


# ============================================================================================ uygunluk ölçümü


def benchmark(cfg: TrainConfig, frames: dict[str, pd.DataFrame], device, *, steps: int = 12,
              log: Callable[[str], None] = print) -> dict[str, Any]:
    """Gerçek veriyle kısa ölçüm (model sonra atılır): bellek, sn/adım, değerlendirme hızı, sonluluk, gradyan akışı,
    belirteç verimliliği. Eğitim adımları ölçüm modelinde kalır; eğitim için model yeniden kurulur."""
    import torch

    t0 = time.time()
    precision = resolve_precision(cfg.precision, device)
    fit_texts = frames["fit"][cfg.text_view].tolist()
    tok = models.load_tokenizer(cfg, fit_texts)
    sample = frames["fit"].sample(n=min(4000, len(frames["fit"])), random_state=0)
    lstats = models.length_stats(tok, sample[cfg.text_view].tolist(), cfg.kind, cfg.max_len_cap)
    max_len = cfg.max_len or lstats["chosen_max_len"]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model, info = models.build_classifier(cfg, precision, len(tok))
    model.to(device)
    load_sec = time.time() - t0
    seqs = models.encode(tok, sample[cfg.text_view].tolist(), max_len, cfg.kind)
    y_all = torch.tensor(sample["label_id"].to_numpy(), device=device)
    w = torch.tensor(class_weights(frames["fit"]["label_id"].to_numpy(), cfg.class_weight_power), dtype=torch.float32,
                     device=device)
    opt = torch.optim.AdamW(models.parameter_groups(model, cfg))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    scaler = make_scaler(precision, device)
    params = [p for p in model.parameters() if p.requires_grad]
    dtype = autocast_dtype(precision)
    times, losses, flow = [], [], {}
    applied = skipped = 0
    model.train()
    rng = np.random.default_rng(0)
    for s in range(steps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.time()
        micro = [rng.choice(len(seqs), cfg.batch_size, replace=False) for _ in range(cfg.grad_accum)]
        W = float(sum(w[y_all[m]].sum() for m in micro))
        for m in micro:
            ids, mask = pad([seqs[i] for i in m], tok.pad_token_id)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits = model(ids.to(device), mask.to(device))
            loss = weighted_loss_sum(logits, y_all[m], w) / W
            losses.append(float(loss.detach()) * W)
            (scaler.scale(loss) if scaler.is_enabled() else loss).backward()
        # G59: akış denetimi ilk *uygulanan* güncellemenin gradyanlarıyla yapılır. fp16'da ilk adımlar GradScaler
        # taşması nedeniyle (beklenen biçimde) atlanır; o adımdaki inf/NaN gradyanlar eski denetimde LoRA-B'yi
        # "sıfır" saydırıp Qwen3-1.7B'yi haksız yere eledi.
        flow_now = gradient_flow(model, cfg) if not flow.get("ok") else None
        r = optimizer_step(opt, sched, scaler, params)
        if flow_now is not None and (r["applied"] or not flow):
            flow = {**flow_now, "evaluated_at_step": s, "step_applied": bool(r["applied"])}
        applied += r["applied"]
        skipped += not r["applied"]
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - ts)
    # değerlendirme hızı
    dev_seqs = models.encode(tok, frames["dev"][cfg.text_view].head(1024).tolist(), max_len, cfg.kind)
    te = time.time()
    lp = predict_logp(model, dev_seqs, tok.pad_token_id, device, precision)
    eval_tput = len(dev_seqs) / max(1e-6, time.time() - te)
    sec_step = float(np.median(times[2:])) if len(times) > 3 else float(np.mean(times))
    res = {
        "run_id": cfg.run_id, "model_id": cfg.model_id, "precision": precision, "max_len": int(max_len),
        "length_stats": lstats, "load_sec": round(load_sec, 1), "sec_per_step": round(sec_step, 4),
        "eval_texts_per_sec": round(eval_tput, 1), "gpu_peak_gb": gpu_gb(), "params": info,
        "losses_finite": bool(np.isfinite(losses).all()), "logits_finite": bool(np.isfinite(lp).all()),
        "updates_applied": applied, "updates_skipped": skipped, "gradient_flow": flow,
        "vocab_size": len(tok),
    }
    res["ok"] = bool(res["losses_finite"] and res["logits_finite"] and flow.get("ok", False) and applied > 0)
    del model, opt
    free_gpu()
    log(f"Uygunluk {cfg.run_id}: {precision} | {sec_step:.3f} sn/adım | değerlendirme {eval_tput:.0f} metin/sn | "
        f"bellek {res['gpu_peak_gb']} GB | eğitilebilir {info['params_trainable']:,} / {info['params_total']:,} | "
        f"max_len {max_len} (kesilme %{100 * lstats['truncated_share_at_chosen']:.1f}) | sonlu: {res['losses_finite']} | "
        f"gradyan akışı: {flow.get('ok')}")
    return res


def gradient_flow(model, cfg: TrainConfig) -> dict[str, Any]:
    """İlk geri yayılımdan sonra: başlık ve (LoRA'da) B matrisleri sıfır olmayan gradyan almalı, donmuş parametreler
    hiç gradyan almamalı. (LoRA'da A'nın ilk gradyanı B = 0 olduğundan sıfırdır — bu beklenir.)"""
    head_ok = model.head.weight.grad is not None and float(model.head.weight.grad.abs().sum()) > 0
    frozen_with_grad = [n for n, p in model.named_parameters() if not p.requires_grad and p.grad is not None]
    out: dict[str, Any] = {"head": head_ok, "frozen_with_grad": len(frozen_with_grad)}
    if cfg.peft != "none":
        import torch

        bs = [(n, p) for n, p in model.named_parameters() if "lora_B" in n]
        nonfinite = sum(1 for _, p in bs if p.grad is not None and not bool(torch.isfinite(p.grad).all()))
        nz = sum(1 for _, p in bs if p.grad is not None and bool(torch.isfinite(p.grad).all())
                 and float(p.grad.abs().sum()) > 0)
        out.update({"lora_B_total": len(bs), "lora_B_nonzero": nz, "lora_B_nonfinite": nonfinite})
        out["ok"] = head_ok and not frozen_with_grad and len(bs) > 0 and nz == len(bs)
    else:
        emb = model.backbone.get_input_embeddings().weight
        out["embeddings"] = emb.grad is not None and float(emb.grad.abs().sum()) > 0
        out["ok"] = head_ok and out["embeddings"]
    return out


def plan_steps(cfg: TrainConfig, n_fit: int, bench: dict[str, Any], cap_sec: float, n_dev: int, n_val: int) -> dict[str, Any]:
    spe = steps_per_epoch(n_fit, cfg.batch_size, cfg.grad_accum)
    max_steps = math.ceil(cfg.epochs * spe)
    eval_sec = (n_dev + TRAIN_MONITOR_N) / bench["eval_texts_per_sec"] + 4.0
    final_sec = (n_dev + n_val) / bench["eval_texts_per_sec"] + 10.0
    overhead = bench["load_sec"] + cfg.evals * eval_sec + final_sec + 20.0
    feasible = int(max(0, cap_sec - overhead) / (bench["sec_per_step"] * 1.05))
    total = int(min(max_steps, feasible))
    return {"steps_per_epoch": spe, "max_steps": max_steps, "time_feasible_steps": feasible, "total_steps": total,
            "planned_epochs": round(total / spe, 3), "eval_every": max(1, total // cfg.evals),
            "warmup_steps": int(round(cfg.warmup_ratio * total)), "estimated_min": round(
                (overhead + total * bench["sec_per_step"]) / 60, 1),
            "limited_by": "süre" if feasible < max_steps else "epok"}


def free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


# ============================================================================================ eğitim


def train(cfg: TrainConfig, frames: dict[str, pd.DataFrame], out_root: Path, *, data_fp: str, plan_info: dict[str, Any],
          deadline: float | None = None, display: LiveDisplay | None = None, budget=None, stage: str = "",
          stop_after_steps: int | None = None, max_len: int | None = None, allow_cpu: bool = False,
          init_sha: str | None = None) -> dict[str, Any]:
    import torch
    from transformers import get_linear_schedule_with_warmup

    display = display or LiveDisplay(live=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not (allow_cpu or cfg.kind.startswith("tiny")):
        raise TrainingError("GPU yok: uzun CPU eğitimi başlatılmaz.")
    precision = resolve_precision(cfg.precision, device)
    out = Path(out_root) / cfg.run_id
    out.mkdir(parents=True, exist_ok=True)
    sig = signature(cfg, data_fp, {"total_steps": plan_info["total_steps"], "max_len": max_len, "init_sha": init_sha})
    if (out / "metrics.json").exists():
        done = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        if done.get("signature") == sig:
            display.log(f"{cfg.run_id}: tamamlanmış uyumlu koşu bulundu → yeniden eğitilmez.")
            return done
        raise TrainingError(f"{out} içinde farklı imzalı tamamlanmış bir koşu var; üzerine yazılmaz.")
    (out / "config.json").write_text(json.dumps({**cfg.to_dict(), "plan": plan_info, "max_len_used": max_len,
                                                 "precision": precision, "signature": sig}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    set_seed(cfg.seed)
    fit, dev, val = frames["fit"], frames["dev"], frames["val"]
    tok_dir = out / "tokenizer"
    if (tok_dir / "tokenizer_config.json").exists():  # devam: koşunun kendi belirteçleyicisi (birebir aynı kimlikler)
        tok = models.load_saved_tokenizer(tok_dir, cfg.kind)
    else:
        tok = models.load_tokenizer(cfg, fit[cfg.text_view].tolist())
        tok.save_pretrained(str(tok_dir))
    max_len = max_len or cfg.max_len
    seqs = {k: models.encode(tok, f[cfg.text_view].tolist(), max_len, cfg.kind) for k, f in frames.items()}
    y = {k: f["label_id"].to_numpy().astype(int) for k, f in frames.items()}
    folds = dev_folds(dev["group"].to_numpy())
    mon = np.random.default_rng(7).choice(len(fit), min(TRAIN_MONITOR_N, len(fit)), replace=False)
    model, info = models.build_classifier(cfg, precision, len(tok))
    model.to(device)
    w_np = class_weights(y["fit"], cfg.class_weight_power)
    w = torch.tensor(w_np, dtype=torch.float32, device=device)
    yt = torch.tensor(y["fit"], device=device)
    total = plan_info["total_steps"]
    if total < 1:
        raise TrainingError("Planlanan adım sayısı 0: süre üst sınırı yetersiz.")
    opt = torch.optim.AdamW(models.parameter_groups(model, cfg))
    sched = get_linear_schedule_with_warmup(opt, plan_info["warmup_steps"], total)
    scaler = make_scaler(precision, device)
    params = [p for p in model.parameters() if p.requires_grad]
    plan = build_plan(len(fit), cfg.batch_size, cfg.grad_accum, total, cfg.seed)
    eval_every = plan_info["eval_every"]
    # devam kontrol noktası sıklığı (değerlendirme cinsinden): PEFT küçük → her değerlendirme; tam ince ayarda
    # optimizer durumu parametrenin ≈2 katıdır (XLM-R large ≈ 7 GB) → <300M: her 2, daha büyük: her 3 değerlendirme.
    resume_every = 1 if cfg.peft != "none" else (2 if info["params_total"] < 300_000_000 else 3)
    dtype = autocast_dtype(precision)
    state: dict[str, Any] = {"signature": sig, "step": 0, "applied": 0, "skipped": 0, "best": -1.0, "best_step": None,
                             "bad_evals": 0, "history": [], "stopped": None, "train_sec": 0.0}
    resumed = load_checkpoint(out, model, cfg, opt, sched, scaler, sig)
    if resumed:
        state = resumed
        display.log(f"{cfg.run_id}: kontrol noktasından devam → adım {state['step']}/{total}")
    snap = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()
            if p.requires_grad and (n.startswith("head.") or cfg.peft != "none")}
    t_start = time.time() - state["train_sec"]
    run_loss, run_n, gnorms = 0.0, 0, []

    def evaluate(step: int) -> dict[str, Any]:
        lp_dev = predict_logp(model, seqs["dev"], tok.pad_token_id, device, precision)
        lp_mon = predict_logp(model, [seqs["fit"][i] for i in mon], tok.pad_token_id, device, precision)
        p_dev = evaluation.proba(lp_dev)
        cf = evaluation.crossfit_offset_score(p_dev, y["dev"], folds)
        rd = evaluation.short(evaluation.report(y["dev"], lp_dev, partition="dev"))
        rt = evaluation.short(evaluation.report(y["fit"][mon], lp_mon, partition="fit_izleme"))
        upd = 0.0
        if snap:
            num = sum(float((p.detach().float().cpu() - snap[n]).norm() ** 2) for n, p in model.named_parameters() if n in snap)
            den = sum(float(snap[n].norm() ** 2) for n in snap)
            upd = math.sqrt(num) / max(1e-12, math.sqrt(den))
            for n, p in model.named_parameters():
                if n in snap:
                    snap[n] = p.detach().float().cpu().clone()
        model.train()
        return {"step": step, "epoch": round(step / plan_info["steps_per_epoch"], 3),
                "train_loss": round(run_loss / max(1, run_n), 5), "dev_nll": rd["nll"], "dev_cf_f1": round(cf, 4),
                "dev_macro_f1": rd["macro_f1"], "dev_min_f1": rd["min_class_f1"], "dev_f1_Olumsuz": rd["f1_Olumsuz"],
                "dev_f1_Nötr": rd["f1_Nötr"], "dev_f1_Olumlu": rd["f1_Olumlu"], "dev_P_Nötr": rd["precision_Nötr"],
                "dev_R_Nötr": rd["recall_Nötr"], "dev_accuracy": rd["accuracy"], "train_macro_f1": rt["macro_f1"],
                "train_f1_Nötr": rt["f1_Nötr"], "gap_macro_f1": round(rt["macro_f1"] - rd["macro_f1"], 4),
                "gap_f1_Nötr": round(rt["f1_Nötr"] - rd["f1_Nötr"], 4),
                "grad_norm_mean": round(float(np.mean(gnorms)) if gnorms else float("nan"), 4),
                "lr": float(sched.get_last_lr()[-1]), "update_rel": round(upd, 6),
                "applied": state["applied"], "skipped": state["skipped"], "gpu_gb": gpu_gb(),
                "elapsed_min": round((time.time() - t_start) / 60, 2)}

    def live(row: dict[str, Any] | None, step: int) -> None:
        r = row or (state["history"][-1] if state["history"] else {})
        display.update({
            "aşama": stage, "model": f"{cfg.run_id} — {cfg.model_id}", "epok": f"{step / plan_info['steps_per_epoch']:.2f} / "
            f"{plan_info['planned_epochs']}", "adım": f"{step}/{total}", "geçen": fmt_time(time.time() - t_start),
            "kalan bütçe": f"{budget.remaining_min():.1f} dk" if budget else "—",
            "eğitilebilir parametre": f"{info['params_trainable']:,}", "GPU bellek (GB)": gpu_gb(),
            "başarılı / atlanan güncelleme": f"{state['applied']} / {state['skipped']}",
            "dev Accuracy": r.get("dev_accuracy"), "dev Macro-F1 (ham | çapraz ofset)": f"{r.get('dev_macro_f1')} | {r.get('dev_cf_f1')}",
            "en düşük sınıf F1": r.get("dev_min_f1"),
            "F1 Olumsuz / Nötr / Olumlu": f"{r.get('dev_f1_Olumsuz')} / {r.get('dev_f1_Nötr')} / {r.get('dev_f1_Olumlu')}",
            "Nötr kesinlik / duyarlılık": f"{r.get('dev_P_Nötr')} / {r.get('dev_R_Nötr')}",
            "eğitim–dev açığı (Macro | Nötr)": f"{r.get('gap_macro_f1')} | {r.get('gap_f1_Nötr')}",
            "en iyi nokta": f"adım {state['best_step']} (çapraz ofset {state['best']:.4f})" if state["best_step"] else "—"})

    model.train()
    step = state["step"]
    while step < total:
        if deadline is not None and time.time() > deadline:
            state["stopped"] = "süre üst sınırı"
            break
        micro = plan[step]
        W = float(w[yt[np.concatenate(micro)]].sum())
        for m in micro:
            ids, mask = pad([seqs["fit"][i] for i in m], tok.pad_token_id)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits = model(ids.to(device), mask.to(device))
            loss = weighted_loss_sum(logits, yt[m], w) / W
            (scaler.scale(loss) if scaler.is_enabled() else loss).backward()
            run_loss += float(loss.detach())
        run_n += 1
        r = optimizer_step(opt, sched, scaler, params)
        state["applied" if r["applied"] else "skipped"] += 1
        if math.isfinite(r["grad_norm"]):
            gnorms.append(r["grad_norm"])
        step += 1
        state["step"] = step
        if step >= 100 and state["skipped"] > max(50, 0.2 * step):
            raise TrainingError(f"{cfg.run_id}: {state['skipped']}/{step} güncelleme atlandı — fp16 sayısal kararsızlık; "
                                "koşu durduruldu (bütçe korunur, varsa yedek model denenir).")
        if step % 20 == 0:
            live(None, step)
        if step % eval_every == 0 or step == total:
            row = evaluate(step)
            run_loss, run_n, gnorms = 0.0, 0, []
            improved = row["dev_cf_f1"] > state["best"] + 1e-6
            if improved:
                state.update(best=row["dev_cf_f1"], best_step=step, bad_evals=0)
                models.save_weights(model, cfg, out / "best" / "model.safetensors")
            else:
                state["bad_evals"] += 1
            row["best"] = improved
            state["history"].append(row)
            state["train_sec"] = time.time() - t_start
            if len(state["history"]) % resume_every == 0:
                save_checkpoint(out, model, cfg, opt, sched, scaler, state)
            if budget is not None:
                budget.checkpoint()
            live(row, step)
            display.log(f"{time.strftime('%H:%M:%S')} {cfg.run_id} | adım {step}/{total} (epok {row['epoch']}) | "
                        f"dev Macro-F1 {row['dev_macro_f1']:.4f} · çapraz ofset {row['dev_cf_f1']:.4f} | Nötr F1 "
                        f"{row['dev_f1_Nötr']:.3f} (P {row['dev_P_Nötr']:.3f} R {row['dev_R_Nötr']:.3f}) | açık "
                        f"{row['gap_macro_f1']:+.3f} | atlanan {state['skipped']}{' ★' if improved else ''}")
            if state["bad_evals"] >= cfg.patience:
                state["stopped"] = f"erken durdurma ({cfg.patience} değerlendirme iyileşme yok)"
                break
        if stop_after_steps is not None and step >= stop_after_steps and step < total:
            state["train_sec"] = time.time() - t_start
            save_checkpoint(out, model, cfg, opt, sched, scaler, state)
            return {"status": "durduruldu", "step": step}
    if step > 0 and (not state["history"] or state["history"][-1]["step"] < step):
        row = evaluate(step)  # süre nedeniyle iki değerlendirme arasında durulduysa son nokta da ölçülür
        row["best"] = row["dev_cf_f1"] > state["best"] + 1e-6
        if row["best"]:
            state.update(best=row["dev_cf_f1"], best_step=step)
            models.save_weights(model, cfg, out / "best" / "model.safetensors")
        state["history"].append(row)
    state["train_sec"] = time.time() - t_start
    if state["best_step"] is None:
        raise TrainingError(f"{cfg.run_id}: hiç değerlendirme yapılamadı (süre çok kısa).")
    # en iyi ağırlıklarla son tahminler
    models.load_weights(model, cfg, out / "best" / "model.safetensors")
    lp_dev = predict_logp(model, seqs["dev"], tok.pad_token_id, device, precision)
    lp_val = predict_logp(model, seqs["val"], tok.pad_token_id, device, precision)
    np.save(out / "logp_dev.npy", lp_dev)
    np.save(out / "logp_val.npy", lp_val)
    ev = evaluation.evaluate_model(lp_dev, y["dev"], folds, lp_val, y["val"])
    pd.DataFrame(state["history"]).to_csv(out / "history.csv", index=False)
    result = {
        "run_id": cfg.run_id, "candidate": cfg.candidate, "title": cfg.title, "model_id": cfg.model_id,
        "signature": sig, "precision": precision, "max_len": max_len, "params": info, "plan": plan_info,
        "class_weights": [round(float(v), 6) for v in w_np], "steps_done": step, "updates_applied": state["applied"],
        "updates_skipped": state["skipped"], "best_step": state["best_step"],
        "best_epoch": round(state["best_step"] / plan_info["steps_per_epoch"], 3), "stopped": state["stopped"] or "plan tamamlandı",
        "train_min": round(state["train_sec"] / 60, 2), "gpu_peak_gb": gpu_gb(), "evaluation": {
            k: v for k, v in ev.items() if not k.endswith("_full")},
        "val_confusion_raw": ev["val_raw_full"]["confusion_matrix"], "val_confusion_offset": ev["val_offset_full"]["confusion_matrix"],
        "test_partition_accessed": False, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    display.log(f"✔ {cfg.run_id}: dev çapraz ofset {ev['dev_crossfit']['macro_f1']:.4f} | val ham {ev['val_raw']['macro_f1']:.4f}"
                f" · dev-ofsetli {ev['val_offset']['macro_f1']:.4f} | Nötr F1 {ev['val_offset']['f1_Nötr']:.3f} | "
                f"{result['train_min']} dk | atlanan güncelleme {state['skipped']}")
    del model, opt
    free_gpu()
    return result
