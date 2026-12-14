"""G37 eğitim döngüsü: devam ettirilebilir, bütçe farkında, canlı ilerlemeli GPU eğitimi.

Değişmezler:

* Veri yalnızca doğrulanmış G37 paketinden okunur (test bölümü pakette yoktur).
* Kontrol noktası seçimi ve erken durdurma yalnızca **dev** (train içi grup-ayrık) ile yapılır. Validation yalnızca en
  iyi ağırlıklarla bir kez tahmin edilip kaydedilir.
* Örnekleme, sınıf ağırlığı, gürültü ağırlığı ve yumuşak hedefler **yalnız fit** kayıtlarına uygulanır; önseller fit
  sayımlarından hesaplanır.
* Kontrol noktası: model, optimizer, scheduler, AMP ölçekleyici, RNG durumları, EMA gölgesi, veri haritası
  birikimleri, plan konumu (plan epoğu + parti), adım, geçmiş, yapılandırma ve veri parmak izi. Yazım atomiktir
  (``latest.tmp`` → ``latest``); imza uyuşmazsa devam reddedilir.
* GPU yoksa eğitim başlamaz (``allow_cpu`` yalnızca küçük yerel duman testi içindir).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import platform
import random
import shutil
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from sentimenttr.lab import balancing, data_research, metrics, objectives
from sentimenttr.lab.model import EMA, ModelSpec, build_model, log_proba3, parameter_groups
from sentimenttr.lab.registry import NON_SIGNATURE, RunConfig, plan, validate

TINY_MODEL = "tiny-random-bert"
VIEWS_FILE = "data/g37_text_views.csv"
PRODUCT_FILE = "data/g37_product_keys.csv"
NOISE_FILE = "data/train_noise_signals.csv"
DATA_FILE = "data/sentimenttr_colab_v1.csv"
MONITOR_SEED = 42
EMB_SAMPLE = 3000
STATE_FILE = "trainer_state.json"


class BudgetExhausted(RuntimeError):
    pass


class IncompatibleRun(RuntimeError):
    pass


# =============================================================================================== veri


def load_package(package_dir: Path, verify: bool = True) -> tuple[dict[str, pd.DataFrame], dict[str, Any], str]:
    """Paket doğrulaması (``research.runner.validate_package``: manifest SHA-256, test yokluğu, etiket eşlemesi,
    bölüm çakışması) + G37 metin görünümleri, ürün anahtarları ve OOF sinyallerinin birleştirilmesi."""
    from sentimenttr.research.runner import sha256_file, validate_package

    package_dir = Path(package_dir)
    report = validate_package(package_dir) if verify else {"rows": None}
    data = pd.read_csv(package_dir / DATA_FILE, keep_default_na=False)
    views = pd.read_csv(package_dir / VIEWS_FILE, keep_default_na=False)
    data = data.merge(views, on=["split", "sample_index"], how="left", validate="one_to_one")
    if data[["cased_masked", "classic_aggressive", "normalized_repeats"]].isna().any().any():
        raise RuntimeError("Metin görünümleri her kayıt için mevcut değil.")
    data["clean_lower"] = data["text"]
    prod = package_dir / PRODUCT_FILE
    if prod.exists():
        data = data.merge(pd.read_csv(prod), on=["split", "sample_index"], how="left", validate="one_to_one")
    frames = data_research.training_frames(data)
    noise = pd.read_csv(package_dir / NOISE_FILE)
    frames["fit"] = frames["fit"].merge(noise, on="sample_index", how="left", validate="one_to_one")
    if frames["fit"]["oof_p0"].isna().any():
        raise RuntimeError("OOF sinyalleri fit kayıtlarıyla hizalanamadı.")
    fp = hashlib.sha256((sha256_file(package_dir / DATA_FILE) + sha256_file(package_dir / VIEWS_FILE)).encode()).hexdigest()
    return frames, report, fp


def pilot_subset(fit: pd.DataFrame, fraction: float, seed: int = 42) -> pd.DataFrame:
    """Tabakalı, **sabit tohumlu** alt küme (deney tohumundan bağımsız → tüm pilotlar aynı kayıtları görür)."""
    if fraction >= 1.0:
        return fit
    parts = [g.sample(n=max(8, int(round(len(g) * fraction))), random_state=seed) for _, g in fit.groupby("label_id")]
    return pd.concat(parts).sort_values("sample_index").reset_index(drop=True)


# =============================================================================================== yardımcılar


def signature(cfg: RunConfig, data_fp: str) -> str:
    relevant = {k: v for k, v in sorted(cfg.to_dict().items()) if k not in NON_SIGNATURE}
    payload = json.dumps({"config": relevant, "data": data_fp}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def resolve_precision(requested: str, device) -> str:
    import torch

    if device.type != "cuda":
        return "fp32"
    if requested != "auto":
        if requested == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Bu GPU bf16 desteklemiyor (ör. T4); 'auto' veya 'fp16' kullanın.")
        return requested
    major, _ = torch.cuda.get_device_capability()
    return "bf16" if major >= 8 and torch.cuda.is_bf16_supported() else "fp16"


def _pad(seqs: list[list[int]], pad_id: int):
    import torch

    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


def gpu_memory_gb() -> float | None:
    try:
        import torch

        return round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================================== canlı ilerleme


class Progress:
    """Defterde tek, yerinde güncellenen HTML tablosu; defter dışında kısa metin satırları."""

    COLS = ["deney", "aşama", "model", "kayıp", "örnekleme", "tohum", "epok", "adım", "eğitim_kaybı", "dev_kaybı",
            "dev_macro_f1", "F1_Olumsuz", "F1_Nötr", "F1_Olumlu", "lr", "geçen", "kalan", "gpu_gb", "en_iyi"]

    def __init__(self, log: Callable[[str], None] = print, live: bool = True):
        self.log = log
        self.handle = None
        if live:
            try:
                from IPython import get_ipython
                from IPython.display import HTML, display

                if get_ipython() is not None and "IPKernelApp" in get_ipython().config:
                    self.handle = display(HTML("<i>eğitim başlıyor…</i>"), display_id=True)
                    self._html = HTML
            except Exception:  # noqa: BLE001
                self.handle = None

    def update(self, row: dict[str, Any]) -> None:
        if self.handle is not None:
            cells = "".join(f"<th style='padding:2px 6px'>{c}</th>" for c in self.COLS)
            vals = "".join(f"<td style='padding:2px 6px'>{row.get(c, '')}</td>" for c in self.COLS)
            self.handle.update(self._html(f"<table style='font-size:12px'><tr>{cells}</tr><tr>{vals}</tr></table>"))

    def event(self, msg: str) -> None:
        self.log(msg)


def _fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


# =============================================================================================== kontrol noktası


def save_checkpoint(root: Path, model, optimizer, scheduler, scaler, ema: EMA | None, carto: dict[str, np.ndarray],
                    state: dict[str, Any], sig: str, cfg: dict[str, Any]) -> None:
    import torch
    from safetensors.torch import save_file

    from sentimenttr.research.checkpointing import _rng_state

    tmp, final, old = root / "latest.tmp", root / "latest", root / "latest.old"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    save_file({k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}, str(tmp / "model.safetensors"))
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None, "rng": _rng_state(torch),
                "ema": None if ema is None else {k: v.cpu() for k, v in ema.shadow.items()},
                "carto": carto}, tmp / "resume_state.pt")
    (tmp / STATE_FILE).write_text(json.dumps({**state, "signature": sig, "config": cfg,
                                              "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                                             ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (tmp / "COMPLETE").write_text("ok", encoding="utf-8")
    if final.exists():
        if old.exists():
            shutil.rmtree(old)
        final.rename(old)
        tmp.rename(final)
        shutil.rmtree(old)
    else:
        tmp.rename(final)


def load_checkpoint(root: Path, model, optimizer, scheduler, scaler, ema: EMA | None, sig: str):
    import torch
    from safetensors.torch import load_file

    from sentimenttr.research.checkpointing import _restore_rng

    latest = root / "latest"
    if not (latest / "COMPLETE").exists():
        return None
    state = json.loads((latest / STATE_FILE).read_text(encoding="utf-8"))
    if state.get("signature") != sig:
        raise IncompatibleRun("Kontrol noktası imzası bu yapılandırma/veriyle uyuşmuyor; devam ettirilmedi. Deneyi "
                              "yeni bir kimlikle çalıştırın veya eski klasörü elle taşıyın.")
    missing, unexpected = model.load_state_dict(load_file(str(latest / "model.safetensors")), strict=False)
    if [m for m in missing if not m.endswith("position_ids")] or unexpected:
        raise IncompatibleRun(f"Ağırlık anahtarları uyuşmuyor: {missing[:3]} {unexpected[:3]}")
    blob = torch.load(latest / "resume_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(blob["optimizer"])
    scheduler.load_state_dict(blob["scheduler"])
    if scaler is not None and blob["scaler"] is not None:
        scaler.load_state_dict(blob["scaler"])
    if ema is not None and blob["ema"] is not None:
        dev = next(iter(ema.shadow.values())).device
        ema.shadow = {k: v.to(dev) for k, v in blob["ema"].items()}
    _restore_rng(torch, blob["rng"])
    return state, blob["carto"]


# =============================================================================================== tahmin


def predict(model, spec: ModelSpec, seqs: list[list[int]], pad_id: int, device, precision: str, batch_size: int = 128,
            want_pooled: np.ndarray | None = None) -> dict[str, np.ndarray | None]:
    import torch

    model.eval()
    order = np.argsort([len(s) for s in seqs], kind="stable")
    logp3 = np.zeros((len(seqs), 3), dtype=np.float32)
    p5 = np.zeros((len(seqs), 5), dtype=np.float32) if spec.star_head != "none" else None
    pooled = None
    pooled_rows = set(want_pooled.tolist()) if want_pooled is not None else set()
    pooled_store = {}
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    with torch.inference_mode():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            ids, mask = _pad([seqs[i] for i in idx], pad_id)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                out = model(ids.to(device), mask.to(device))
            star_p = None
            if out["out5"] is not None:
                star_p = objectives.star_loss_and_proba(spec.star_head, out["out5"][0], torch.ones(len(idx), dtype=torch.long,
                                                        device=device) * 3)[1]
                p5[idx] = star_p.float().cpu().numpy()
            o3 = out["out3"][0] if out["out3"] is not None else None
            logp3[idx] = log_proba3(spec, o3, star_p).float().cpu().numpy()
            if pooled_rows:
                for j, i in enumerate(idx):
                    if int(i) in pooled_rows:
                        pooled_store[int(i)] = out["pooled"][j].float().cpu().numpy()
    if want_pooled is not None:
        pooled = np.stack([pooled_store[int(i)] for i in want_pooled])
    return {"logp3": logp3, "p5": p5, "pooled": pooled}


# =============================================================================================== eğitim


def train_run(cfg: RunConfig, frames: dict[str, pd.DataFrame], out_root: Path, *, data_fp: str,
              deadline: float | None = None, allow_cpu: bool = False, tokenizer_path: str | None = None,
              progress: Progress | None = None) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

    progress = progress or Progress(live=False)
    errors = validate(cfg)
    if errors:
        raise ValueError(f"{cfg.experiment_id} yapılandırması geçersiz: {errors}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError("GPU bulunamadı. Uzun CPU eğitimi başlatılmaz: Çalışma zamanı → T4 GPU seçin.")
    precision = resolve_precision(cfg.precision, device)
    out = Path(out_root) / cfg.experiment_id
    out.mkdir(parents=True, exist_ok=True)
    cfg_dict = cfg.to_dict()
    sig = signature(cfg, data_fp)
    done = out / "metrics.json"
    if done.exists():
        prev = json.loads(done.read_text(encoding="utf-8"))
        if prev.get("signature") == sig:
            progress.event(f"{cfg.experiment_id}: tamamlanmış (aynı imza) — yeniden kullanıldı.")
            return {**prev, "reused": True}
        raise IncompatibleRun(f"{out} farklı bir yapılandırmayla tamamlanmış; sessizce kullanılmaz ve üzerine yazılmaz.")
    (out / "config.json").write_text(json.dumps(cfg_dict, ensure_ascii=False, indent=1), encoding="utf-8")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats()

    # ---------------------------------------------------------------- veri
    fit = pilot_subset(frames["fit"], cfg.train_fraction)
    dev, val = frames["dev"], frames["val"]
    monitor = fit.sample(n=min(cfg.monitor_size, len(fit)), random_state=MONITOR_SEED).reset_index(drop=True)
    tiny = cfg.model_id == TINY_MODEL
    if tiny:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    else:
        kw = {"revision": cfg.model_revision} if cfg.model_revision else {}
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, **kw)
    spec = ModelSpec(model_id=cfg.model_id, model_revision=cfg.model_revision, head=cfg.head, hierarchy=cfg.hierarchy,
                     star_head=cfg.star_head, pooling=cfg.pooling, dropout=cfg.dropout, head_dropout=cfg.head_dropout,
                     msd_samples=cfg.msd_samples, proj_dim=cfg.proj_dim, cosine_scale=cfg.cosine_scale,
                     uncertainty_weighting=cfg.task_weighting == "uncertainty",
                     tiny_vocab_size=len(tokenizer) if tiny else None)
    col = cfg.text_view
    enc = {k: tokenizer(df[col].tolist(), truncation=True, max_length=cfg.max_len)["input_ids"]
           for k, df in {"fit": fit, "dev": dev, "val": val, "monitor": monitor}.items()}
    lengths = np.array([len(s) for s in enc["fit"]])
    pad_id = tokenizer.pad_token_id
    y3 = fit["label_id"].to_numpy()
    stars = fit["rating"].to_numpy()
    groups_codes = pd.factorize(fit["group"])[0]
    counts = np.bincount(y3, minlength=3)

    # ---------------------------------------------------------------- kayıp bileşenleri (yalnız fit)
    lspec = objectives.LossSpec(name=cfg.loss, gamma=cfg.focal_gamma, tau=cfg.la_tau, smoothing=cfg.smoothing,
                                gce_q=cfg.gce_q, sce_alpha=cfg.sce_alpha, sce_beta=cfg.sce_beta,
                                ldam_max_margin=cfg.ldam_max_margin, ldam_scale=cfg.cosine_scale)
    cw = torch.tensor(objectives.class_weights(counts, cfg.class_weighting, cfg.class_weight_power, cfg.cb_beta),
                      dtype=torch.float32, device=device)
    prior = objectives.prior_tensor(counts).to(device)
    margins = torch.tensor(objectives.ldam_margins(counts, cfg.ldam_max_margin), dtype=torch.float32, device=device)
    w5 = torch.tensor(objectives.class_weights(np.bincount(stars - 1, minlength=5), "power", cfg.star_class_weight_power),
                      dtype=torch.float32, device=device)
    soft, base_w, curriculum = None, np.ones(len(fit), dtype=np.float32), False
    if cfg.noise_mode == "soft_group":
        soft = data_research.empirical_soft_targets(fit, lam=cfg.noise_lambda)
    elif cfg.noise_mode == "oof_soft":
        oof = fit[["oof_p0", "oof_p1", "oof_p2"]].to_numpy(np.float32)
        soft = (1 - cfg.noise_lambda) * np.eye(3, dtype=np.float32)[y3] + cfg.noise_lambda * oof
    elif cfg.noise_mode == "oof_downweight":
        base_w = np.where(fit["oof_flagged"].to_numpy() == 1, cfg.noise_weight, 1.0).astype(np.float32)
    elif cfg.noise_mode == "cartography_downweight":
        src = Path(out_root) / cfg.cartography_source / "cartography.npz"
        if not src.exists():
            raise FileNotFoundError(f"Veri haritası kaynağı yok: {src} (önce {cfg.cartography_source} koşmalı).")
        z = np.load(src)
        cmap = pd.DataFrame({"sample_index": z["sample_index"], "conf": z["confidence"], "var": z["variability"],
                             "seen": z["seen"]})
        m = fit[["sample_index"]].merge(cmap, on="sample_index", how="left")
        seen = m["seen"].fillna(0).to_numpy().astype(bool)
        regions = data_research.cartography_regions(m["conf"].fillna(1).to_numpy(), m["var"].fillna(0).to_numpy(), y3, seen)
        base_w = np.where(regions["region"].to_numpy() == "zor", cfg.noise_weight, 1.0).astype(np.float32)
    elif cfg.noise_mode == "curriculum":
        p_true = fit[["oof_p0", "oof_p1", "oof_p2"]].to_numpy()[np.arange(len(fit)), y3]
        rank = np.zeros(len(fit))
        for c in range(3):
            m = y3 == c
            rank[m] = pd.Series(-p_true[m]).rank(pct=True).to_numpy()   # 1 = en zor (sınıf içi)
        base_w = (1 - (1 - cfg.noise_weight) * rank).astype(np.float32)
        curriculum = True

    # ---------------------------------------------------------------- model ve optimizer
    model, revision = build_model(spec)
    model.to(device)
    groups, frozen = parameter_groups(model, cfg.learning_rate, cfg.weight_decay, cfg.layer_decay, cfg.head_lr_mult,
                                      freeze_layers=cfg.freeze_layers)
    optimizer = torch.optim.AdamW(groups, lr=cfg.learning_rate)
    steps_per_epoch = math.ceil(len(fit) / cfg.batch_size)
    total_steps = int(math.ceil(cfg.epochs * steps_per_epoch))
    make = get_cosine_schedule_with_warmup if cfg.scheduler == "cosine" else get_linear_schedule_with_warmup
    scheduler = make(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    ema = EMA(model, cfg.ema_decay) if cfg.ema_decay > 0 else None
    eval_every = max(1, steps_per_epoch // cfg.evals_per_epoch)
    bspec = balancing.BalanceSpec(cfg.balance_method, cfg.balance_target, cfg.balance_alpha, cfg.balance_defer_epochs)

    state = {"step": 0, "plan_epoch": 0, "batch_pos": 0, "history": [], "best": -1.0, "best_step": 0, "bad": 0,
             "elapsed": 0.0, "stopped_early": False, "sampling": [], "samples_seen": 0}
    carto = {"sum": np.zeros(len(fit), np.float32), "sum2": np.zeros(len(fit), np.float32),
             "cnt": np.zeros(len(fit), np.float32)}
    loaded = load_checkpoint(out, model, optimizer, scheduler, scaler, ema, sig)
    if loaded is not None:
        state, carto = loaded
        progress.event(f"{cfg.experiment_id}: kontrol noktasından devam (adım {state['step']}/{total_steps}).")
    started = time.time() - state["elapsed"]
    last_ckpt = time.time()
    running: list[float] = []
    micro = cfg.batch_size // cfg.grad_accum
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    model_name = cfg.model_id.split("/")[-1]

    def sample_weights(idx, step):
        if not curriculum:
            return None if cfg.noise_mode not in {"oof_downweight", "cartography_downweight"} else torch.tensor(base_w[idx], device=device)
        ramp = min(1.0, step / max(1, 0.5 * total_steps))
        return torch.tensor(base_w[idx] + (1 - base_w[idx]) * ramp, device=device)

    def head_loss(o, idx, step):
        y = torch.tensor(y3[idx], device=device)
        st = torch.tensor(stars[idx], device=device)
        cls_w = cw if objectives.drw_active(step, total_steps, cfg.drw_start) else None
        sw = sample_weights(idx, step)
        main = None
        if cfg.head != "stars_only":
            parts = []
            for s in range(o["out3"].shape[0]):
                z = o["out3"][s]
                if cfg.head == "hierarchical":
                    from sentimenttr.research.heads import hierarchical_loss

                    parts.append(hierarchical_loss(z, y, cfg.hierarchy))
                elif cfg.head == "ovr":
                    parts.append(objectives.ovr_loss(z, y))
                else:
                    st_t = torch.tensor(soft[idx], device=device) if soft is not None else None
                    per = objectives.per_sample_loss(lspec, z, y, prior=prior, margins=margins, soft_targets=st_t)
                    parts.append(objectives.weighted_reduce(per, y, cls_w, sw))
            main = torch.stack(parts).mean()
        total = main
        if o["out5"] is not None:
            pairs = [objectives.star_loss_and_proba(cfg.star_head, o["out5"][s], st, w5, cfg.ldl_sigma)
                     for s in range(o["out5"].shape[0])]
            l5 = torch.stack([p[0] for p in pairs]).mean()
            if cfg.head == "stars_only":
                total = l5
            elif cfg.task_weighting == "uncertainty":
                total = objectives.uncertainty_combine([main, l5], model.log_vars)
            else:
                total = main + cfg.aux_weight * l5
            if cfg.consistency_weight > 0 and cfg.head != "stars_only":
                total = total + cfg.consistency_weight * objectives.consistency_loss(log_proba3(spec, o["out3"][0]), pairs[0][1])
        return total

    def batch_loss(ids, mask, idx, step):
        o = model(ids, mask)
        loss = head_loss(o, idx, step)
        if cfg.supcon_weight > 0:
            scl = objectives.supcon_loss(o["proj"], torch.tensor(y3[idx], device=device),
                                         torch.tensor(groups_codes[idx], device=device), cfg.supcon_tau, cfg.supcon_far_weight)
            only = step < cfg.supcon_only_epochs * steps_per_epoch
            loss = scl if only else (1 - cfg.supcon_weight) * loss + cfg.supcon_weight * scl
        if cfg.rdrop_alpha > 0:
            o2 = model(ids, mask)
            loss = 0.5 * (loss + head_loss(o2, idx, step)) + cfg.rdrop_alpha * objectives.rdrop_kl(o["out3"][0], o2["out3"][0])
        with torch.no_grad():                                         # veri haritası birikimi (eğitim modunda)
            if cfg.head == "stars_only":                              # 5→3 bileşimden P(gerçek sınıf)
                p5b = objectives.star_loss_and_proba(cfg.star_head, o["out5"][0], torch.full((len(idx),), 3, dtype=torch.long,
                                                     device=device), None, cfg.ldl_sigma)[1]   # kayıp atılır; yalnız olasılık
                lp = log_proba3(spec, None, p5b.float())
            else:
                lp = log_proba3(spec, o["out3"][0])
            p = lp.exp()[torch.arange(len(idx), device=device), torch.tensor(y3[idx], device=device)]
            p = p.float().cpu().numpy()
            np.add.at(carto["sum"], idx, p)
            np.add.at(carto["sum2"], idx, p * p)
            np.add.at(carto["cnt"], idx, 1.0)
        return loss

    def evaluate(step):
        if ema is not None:
            ema.swap_in(model)
        d = predict(model, spec, enc["dev"], pad_id, device, precision, cfg.eval_batch_size)
        mo = predict(model, spec, enc["monitor"], pad_id, device, precision, cfg.eval_batch_size)
        dm = metrics.classification_report(dev["label_id"].to_numpy(), metrics.to_proba(d["logp3"]), partition="dev")
        mm = metrics.classification_report(monitor["label_id"].to_numpy(), metrics.to_proba(mo["logp3"]), partition="monitor")
        improved = dm["macro_f1"] > state["best"] + 1e-4
        if improved:
            from safetensors.torch import save_file

            (out / "best").mkdir(exist_ok=True)
            save_file({k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()},
                      str(out / "best" / "model.safetensors"))
        if ema is not None:
            ema.swap_out(model)
        row = {"step": step, "epoch": round(step / steps_per_epoch, 3),
               "train_running_loss": float(np.mean(running)) if running else None,
               "train_monitor_loss": mm["nll"], "train_monitor_macro_f1": mm["macro_f1"],
               **{f"train_monitor_f1_{c}": mm[f"f1_{c}"] for c in metrics.CLASSES},
               "dev_loss": dm["nll"], "dev_macro_f1": dm["macro_f1"],
               **{f"dev_f1_{c}": dm[f"f1_{c}"] for c in metrics.CLASSES},
               "lr": scheduler.get_last_lr()[0], "elapsed_seconds": round(time.time() - started, 1),
               "gpu_gb": gpu_memory_gb(), "best": improved}
        return row, improved

    def live(step, extra=None):
        el = time.time() - started
        last = state["history"][-1] if state["history"] else {}
        rate = el / max(1, step)
        progress.update({"deney": cfg.experiment_id, "aşama": cfg.stage, "model": model_name, "kayıp": cfg.loss,
                         "örnekleme": cfg.balance_method, "tohum": cfg.seed, "epok": f"{step / steps_per_epoch:.2f}",
                         "adım": f"{step}/{total_steps}", "eğitim_kaybı": f"{np.mean(running[-50:]):.4f}" if running else "",
                         "dev_kaybı": f"{last.get('dev_loss', float('nan')):.4f}" if last else "",
                         "dev_macro_f1": f"{last.get('dev_macro_f1', float('nan')):.4f}" if last else "",
                         **{f"F1_{c}": f"{last.get(f'dev_f1_{c}', float('nan')):.3f}" if last else "" for c in metrics.CLASSES},
                         "lr": f"{scheduler.get_last_lr()[0]:.2e}", "geçen": _fmt_time(el),
                         "kalan": _fmt_time(rate * (total_steps - step)), "gpu_gb": gpu_memory_gb(),
                         "en_iyi": f"{state['best']:.4f} @ {state['best_step']}"})

    stop = state["stopped_early"]
    while state["step"] < total_steps and not stop:
        plan_ = balancing.plan_epoch(y3, bspec, cfg.batch_size, cfg.seed, state["plan_epoch"], lengths)
        if len(state["sampling"]) <= state["plan_epoch"]:
            state["sampling"].append(plan_.stats)
        model.train()
        for b in range(state["batch_pos"], len(plan_.batches)):
            idx = plan_.batches[b]
            step = state["step"]
            for m0 in range(0, len(idx), micro):
                sub = idx[m0:m0 + micro]
                ids, mask = _pad([enc["fit"][i] for i in sub], pad_id)
                with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                    loss = batch_loss(ids.to(device), mask.to(device), sub, step) * (len(sub) / len(idx))
                scaler.scale(loss).backward()
                running.append(float(loss.detach()) * len(idx) / len(sub))
            if step < cfg.head_warmup_steps:
                for p in enc_params:
                    p.grad = None
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            if ema is not None:
                ema.update(model)
            state["step"] += 1
            state["batch_pos"] = b + 1
            state["samples_seen"] += len(idx)
            step = state["step"]
            if step % cfg.log_every == 0 or step == 1:
                live(step)
            if step % eval_every == 0 or step == total_steps:
                row, improved = evaluate(step)
                running.clear()
                state["history"].append(row)
                if improved:
                    state["best"], state["best_step"], state["bad"] = row["dev_macro_f1"], step, 0
                else:
                    state["bad"] += 1
                    stop = state["bad"] >= cfg.patience
                pd.DataFrame(state["history"]).to_csv(out / "history.csv", index=False)
                live(step)
                progress.event(f"{cfg.experiment_id} | adım {step}/{total_steps} | dev Macro-F1 {row['dev_macro_f1']:.4f} "
                               f"(Nötr {row['dev_f1_Nötr']:.3f}) | izleme {row['train_monitor_macro_f1']:.4f}"
                               + (" ★" if improved else ""))
                model.train()
                if stop:
                    state["stopped_early"] = True
                    progress.event(f"{cfg.experiment_id}: erken durdurma (sabır {cfg.patience}).")
                    break
            if step >= total_steps:
                break
            over = deadline is not None and time.time() > deadline
            due = cfg.checkpoint_minutes > 0 and (time.time() - last_ckpt) / 60 >= cfg.checkpoint_minutes
            if over or due:
                state["elapsed"] = time.time() - started
                save_checkpoint(out, model, optimizer, scheduler, scaler, ema, carto, state, sig, cfg_dict)
                last_ckpt = time.time()
                if over:
                    raise BudgetExhausted(f"{cfg.experiment_id}: oturum bütçesi doldu; kontrol noktası kaydedildi (adım {step}).")
        else:
            state["plan_epoch"] += 1
            state["batch_pos"] = 0
    train_seconds = time.time() - started
    return finalize(cfg, out, model, spec, revision, tokenizer, enc, frames={"fit": fit, "dev": dev, "val": val,
                    "monitor": monitor}, state=state, carto=carto, sig=sig, data_fp=data_fp, precision=precision,
                    device=device, pad_id=pad_id, train_seconds=train_seconds, total_steps=total_steps,
                    steps_per_epoch=steps_per_epoch, frozen=frozen, progress=progress)


def finalize(cfg, out, model, spec, revision, tokenizer, enc, frames, state, carto, sig, data_fp, precision, device,
             pad_id, train_seconds, total_steps, steps_per_epoch, frozen, progress) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file

    if not (out / "best" / "model.safetensors").exists():
        raise RuntimeError("En iyi kontrol noktası yok (değerlendirme hiç yapılmadı).")
    model.load_state_dict(load_file(str(out / "best" / "model.safetensors")), strict=False)
    rng = np.random.default_rng(MONITOR_SEED)
    emb_rows = np.sort(rng.choice(len(frames["val"]), size=min(EMB_SAMPLE, len(frames["val"])), replace=False))
    preds = {k: predict(model, spec, enc[k], pad_id, device, precision, cfg.eval_batch_size,
                        want_pooled=emb_rows if k == "val" else None) for k in ("dev", "val", "monitor")}
    for k, p in preds.items():
        np.save(out / f"logp3_{k}.npy", p["logp3"])
        if p["p5"] is not None:
            np.save(out / f"p5_{k}.npy", p["p5"])
    np.save(out / "emb_val.npy", preds["val"]["pooled"].astype(np.float16))
    np.save(out / "emb_val_rows.npy", emb_rows)
    t0 = time.time()
    predict(model, spec, enc["val"][:2048], pad_id, device, precision, cfg.eval_batch_size)
    throughput = 2048 / max(1e-9, time.time() - t0)
    cnt = np.maximum(carto["cnt"], 1)
    mean = carto["sum"] / cnt
    np.savez_compressed(out / "cartography.npz", sample_index=frames["fit"]["sample_index"].to_numpy(),
                        confidence=mean.astype(np.float32),
                        variability=np.sqrt(np.maximum(carto["sum2"] / cnt - mean ** 2, 0)).astype(np.float32),
                        seen=(carto["cnt"] > 0))
    m = evaluate_predictions({k: v["logp3"] for k, v in preds.items()}, {k: v["p5"] for k, v in preds.items()}, frames)
    tokenizer.save_pretrained(out / "tokenizer")
    (out / "best" / "model_spec.json").write_text(json.dumps({**spec.to_dict(), "text_view": cfg.text_view,
        "max_len": cfg.max_len, "temperature": m["temperature"], "resolved_revision": revision,
        "class_order": metrics.CLASSES}, ensure_ascii=False, indent=1), encoding="utf-8")
    import transformers

    env = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
           "device": device.type, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "precision": precision, "model_revision_resolved": revision}
    (out / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=1), encoding="utf-8")
    size_mb = (out / "best" / "model.safetensors").stat().st_size / 1e6
    seen_unique = int((carto["cnt"] > 0).sum())
    record = {
        "experiment_id": cfg.experiment_id, "status": "completed", "signature": sig, "config": cfg.to_dict(),
        "metrics": m, "best_step": state["best_step"], "best_epoch": round(state["best_step"] / steps_per_epoch, 3),
        "training": {"train_seconds": round(train_seconds, 1), "steps": state["step"], "total_steps_budget": total_steps,
                     "steps_per_epoch_equiv": steps_per_epoch, "stopped_early": state["stopped_early"],
                     "fit_records": int(len(frames["fit"])), "unique_records_seen": seen_unique,
                     "samples_seen": int(state["samples_seen"]), "frozen_parameters": int(frozen),
                     "sampling": state["sampling"][:3], "gpu_peak_memory_gb": gpu_memory_gb(),
                     "eval_throughput_texts_per_s": round(throughput, 1)},
        "model_size_mb": round(size_mb, 1),
        "parameters_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "data": {"data_fingerprint": data_fp, "test_partition_accessed": False, "pilot_subset": cfg.train_fraction < 1,
                 "text_view": cfg.text_view},
        "environment": env,
        "evaluation_label": "geliştirme sonucu (dev + daha önce görülmüş validation); bağımsız test değildir",
    }
    record["generalization_gap"] = round(m["monitor"]["macro_f1"] - m["dev"]["macro_f1"], 4)
    if not cfg.keep_weights:
        shutil.rmtree(out / "best", ignore_errors=True)
        record["weights_deleted"] = "pilot: yalnız logitler saklandı (disk)"
    files = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*"))
             if p.is_file() and "latest" not in p.parts and p.name not in ("files.sha256.json", "metrics.json")}
    (out / "files.sha256.json").write_text(json.dumps(files, indent=1), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(record, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for name in ("latest", "latest.tmp", "latest.old"):
        shutil.rmtree(out / name, ignore_errors=True)
    v = m["validation"]
    progress.event(f"✔ {cfg.experiment_id}: dev {m['dev']['macro_f1']:.4f} | val Macro-F1 {v['macro_f1']:.4f} | "
                   f"Nötr F1 {v['f1_Nötr']:.3f} | Olumsuz F1 {v['f1_Olumsuz']:.3f} | {train_seconds / 60:.1f} dk")
    return record


def evaluate_predictions(logp3: dict[str, np.ndarray], p5: dict[str, np.ndarray | None],
                         frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Her bölüm ayrı raporlanır (``partition`` alanı). Sıcaklık yalnız dev'de uydurulur, validation'da ölçülür."""
    from sentimenttr.lab import decision

    names = {"dev": "dev", "val": "validation", "monitor": "monitor"}
    out: dict[str, Any] = {}
    for k, name in names.items():
        y = frames[k]["label_id"].to_numpy()
        out[name] = metrics.classification_report(y, metrics.to_proba(logp3[k]), partition=name)
        if p5.get(k) is not None:
            out[f"stars_{name}"] = metrics.star_report(frames[k]["rating"].to_numpy(), p5[k], partition=name)
            star3 = np.stack([p5[k][:, 0] + p5[k][:, 1], p5[k][:, 2], p5[k][:, 3] + p5[k][:, 4]], 1)
            out[f"star3_{name}"] = metrics.classification_report(y, np.clip(star3, 1e-12, 1), partition=name)
            out[f"star3_{name}"]["agreement_with_head"] = float((star3.argmax(1) == logp3[k].argmax(1)).mean())
    t = decision.fit_temperature(logp3["dev"], frames["dev"]["label_id"].to_numpy())
    out["temperature"] = round(t, 4)
    yv = frames["val"]["label_id"].to_numpy()
    pv = decision.temperature_scale(logp3["val"], t)
    out["validation"]["ece_ts"] = metrics.ece(pv, yv)
    out["validation"]["nll_ts"] = float(-np.log(np.clip(pv[np.arange(len(yv)), yv], 1e-12, 1)).mean())
    return out


# =============================================================================================== profil koşucusu


def load_records(out_root: Path) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(Path(out_root).glob("*/metrics.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    for p in sorted(Path(out_root).glob("*/failure.json")):
        if not (p.parent / "metrics.json").exists():
            rows.append(json.loads(p.read_text(encoding="utf-8")))
    return rows


def free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass


def disk_free_gb(path: Path) -> float:
    return shutil.disk_usage(Path(path) if Path(path).exists() else Path(path).parent).free / 1e9


def run_profile(profile: str, frames: dict[str, pd.DataFrame], out_root: Path, *, data_fp: str,
                budget_minutes: float | None = None, custom_ids: list[str] | None = None, custom_stage: str = "pilot",
                allow_cpu: bool = False, tokenizer_path: str | None = None, overrides: dict[str, Any] | None = None,
                only: list[str] | None = None, progress: Progress | None = None, min_free_gb: float = 3.0) -> pd.DataFrame:
    """Profilin planını aşama aşama yürütür. Her koşudan sonra plan yeniden hesaplanır (sonraki aşamalar önceki
    sonuçlara bağlıdır). Tamamlanmış ve imzası aynı koşular yeniden kullanılır; başarısız koşular ``failure.json`` ile
    kaydedilir ve bağımsız koşular sürer. OOM'da mikro-parti yarıya indirilip (etkin parti aynı) en fazla 2 kez denenir."""
    from sentimenttr.lab.registry import PROFILES

    from sentimenttr.lab.registry import DEFAULT_PROFILE

    progress = progress or Progress()
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if profile == "RESUME":
        last = out_root / "last_profile.json"
        saved = json.loads(last.read_text(encoding="utf-8")) if last.exists() else {"profile": DEFAULT_PROFILE}
        profile, custom_ids, custom_stage = saved["profile"], saved.get("custom_ids"), saved.get("custom_stage", "pilot")
        progress.event(f"RESUME: '{profile}' profili kaldığı yerden sürdürülüyor.")
    (out_root / "last_profile.json").write_text(json.dumps({"profile": profile, "custom_ids": custom_ids,
                                                            "custom_stage": custom_stage}), encoding="utf-8")
    budget = budget_minutes if budget_minutes is not None else PROFILES[profile]["budget_minutes"]
    deadline = time.time() + budget * 60
    attempted: set[str] = set()
    while True:
        records = load_records(out_root)
        finished = {r["experiment_id"] for r in records}
        todo = [c for c in plan(profile, records, custom_ids, custom_stage)
                if c.experiment_id not in finished and c.experiment_id not in attempted]
        if only:
            todo = [c for c in todo if c.experiment_id.split("-")[0] in only or c.experiment_id in only]
        if not todo:
            progress.event(f"Profil {profile}: planlanan tüm koşular tamamlandı.")
            break
        if time.time() > deadline:
            progress.event(f"Bütçe doldu; kalan {len(todo)} koşu RESUME ile sürdürülebilir.")
            break
        if disk_free_gb(out_root) < min_free_gb:
            progress.event(f"Boş disk {disk_free_gb(out_root):.1f} GB < {min_free_gb} GB; güvenli olmadığı için durdu.")
            break
        cfg = todo[0]
        for k, v in (overrides or {}).items():
            setattr(cfg, k, v)
        attempted.add(cfg.experiment_id)
        progress.event(f"▶ {cfg.experiment_id} [{cfg.stage}] {cfg.description}")
        for attempt in range(3):
            try:
                train_run(cfg, frames, out_root, data_fp=data_fp, deadline=deadline, allow_cpu=allow_cpu,
                          tokenizer_path=tokenizer_path, progress=progress)
                break
            except BudgetExhausted as exc:
                progress.event(str(exc))
                return results_table(out_root)
            except Exception as exc:  # noqa: BLE001 — bağımsız koşular sürer
                oom = "out of memory" in str(exc).lower()
                free_gpu()
                if oom and attempt < 2 and cfg.batch_size // (cfg.grad_accum * 2) >= 4:
                    cfg.grad_accum *= 2
                    progress.event(f"{cfg.experiment_id}: GPU belleği yetmedi → mikro-parti {cfg.batch_size // cfg.grad_accum} "
                                   f"(etkin parti {cfg.batch_size} korunur); yeniden deneniyor.")
                    continue
                status = "failed_oom" if oom else "failed"
                rec = {"experiment_id": cfg.experiment_id, "status": status, "config": cfg.to_dict(),
                       "error": str(exc)[:800], "traceback": traceback.format_exc()[-4000:]}
                (out_root / cfg.experiment_id).mkdir(parents=True, exist_ok=True)
                (out_root / cfg.experiment_id / "failure.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1,
                                                                                      default=str), encoding="utf-8")
                progress.event(f"✖ {cfg.experiment_id}: {status} — {str(exc)[:200]}")
                break
        free_gpu()
    return results_table(out_root)


# =============================================================================================== sonuç tablosu

CLASSES = metrics.CLASSES


def results_table(out_root: Path, reference: str = "A00") -> pd.DataFrame:
    """Tek merkezi sonuç kaydı (deney başına bir satır; dev ve validation metrikleri ayrı sütun önekleriyle)."""
    rows = []
    for r in load_records(out_root):
        c = r["config"]
        if r.get("status") != "completed":
            rows.append({"deney": r["experiment_id"], "aşama": c.get("stage"), "durum": r.get("status"),
                         "hata": r.get("error", "")[:120]})
            continue
        m, t = r["metrics"], r["training"]
        row = {"deney": r["experiment_id"], "aşama": c["stage"], "durum": "completed", "aile": c["family"],
               "açıklama": c["description"], "mimari": c["model_id"].split("/")[-1], "başlık": c["head"],
               "yıldız_başlığı": c["star_head"], "ön_işleme": c["text_view"], "örnekleme": c["balance_method"],
               "hedef_dağılım": c["balance_target"], "kayıp": c["loss"], "sınıf_ağırlığı": c["class_weighting"],
               "gürültü": c["noise_mode"], "lr": c["learning_rate"], "tohum": c["seed"],
               "eğitim_kaydı": t["fit_records"], "benzersiz_görülen": t["unique_records_seen"],
               "adım": t["steps"], "en_iyi_epok": r["best_epoch"], "erken_durdu": t["stopped_early"],
               "eğitim_dk": round(t["train_seconds"] / 60, 1), "gpu_gb": t["gpu_peak_memory_gb"],
               "çıkarım_metin_sn": t["eval_throughput_texts_per_s"], "boyut_mb": r.get("model_size_mb"),
               "parametre_m": r.get("parameters_m"), "genelleme_açığı": r["generalization_gap"],
               "sıcaklık": m["temperature"]}
        for part, pre in (("dev", "dev"), ("validation", "val")):
            p = m[part]
            for k in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "macro_precision", "macro_recall",
                      "min_class_f1", "macro_pr_auc", "ece", "brier", "nll"):
                row[f"{pre}_{k}"] = round(p[k], 4)
            for cl in CLASSES:
                for k in ("precision", "recall", "f1"):
                    row[f"{pre}_{k}_{cl}"] = round(p[f"{k}_{cl}"], 4)
        row["val_ece_ts"] = round(m["validation"]["ece_ts"], 4)
        if "stars_validation" in m:
            row["val_qwk"] = round(m["stars_validation"]["qwk"], 4)
            row["val_star_mae"] = round(m["stars_validation"]["mae_most_likely"], 4)
        rows.append(row)
    table = pd.DataFrame(rows)
    if len(table) and "dev_macro_f1" in table:
        for stage in table["aşama"].dropna().unique():
            ref_id = f"{reference}-P" if stage == "pilot" else (f"{reference}-SMOKE" if stage == "smoke" else reference)
            ref = table[(table["deney"] == ref_id)]
            if len(ref):
                rr = ref.iloc[0]
                mask = table["aşama"] == stage
                for k in ("dev_macro_f1", "val_macro_f1", "val_f1_Nötr", "val_f1_Olumsuz", "val_f1_Olumlu",
                          "val_balanced_accuracy", "val_accuracy"):
                    table.loc[mask, f"Δ{k}"] = (table.loc[mask, k] - rr[k]).round(4)
        table.to_csv(Path(out_root) / "sonuc_tablosu.csv", index=False)
    return table
