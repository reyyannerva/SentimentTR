"""G35 — tek denetimli deney koşucusu (Colab GPU; yerelde yalnızca küçük duman testi).

Akış: paket doğrulama → profil yapılandırmaları → (tamamlanmışları atla) → eğit / devam ettir → değerlendir → kaydet.

* Veri yalnızca doğrulanmış Colab paketinden okunur (``data/sentimenttr_colab_v1.csv``; test bölümü yoktur).
* Kontrol noktası seçimi yalnızca train içi grup-ayrık **dev** ile yapılır; validation yalnızca raporlanır.
* Her deney ``<çıktı>/<deney_kimliği>/`` altında: ``config.json``, ``history.csv``, ``metrics.json``,
  ``logits_dev.npy``, ``logits_val.npy``, ``logits_monitor.npy`` (+ çok görevlide ``star_proba_*.npy``),
  ``best/model.safetensors``, ``tokenizer/``, ``environment.json``, ``files.sha256.json``.
* GPU kopması: ``latest/`` kontrol noktasından imza denetimiyle devam edilir (bkz. ``checkpointing``).
* Bellek taşması (OOM): bellek boşaltılır, deney bir kez gradyan kontrol noktalamasıyla (matematiksel sonucu
  değiştirmez) yeniden denenir; yine olmazsa ``failed_oom`` kaydedilir ve sıradaki bağımsız deneye geçilir.
* GPU yoksa eğitim **başlamaz** (``allow_cpu=True`` yalnızca küçük yerel duman testi içindir).
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from sentimenttr.finetune import (CLASS_ORDER, EXPECTED_ASSIGNMENT_FINGERPRINT, EXPECTED_CSV_SHA256, STAR_TO_CLASS,
                                  _bucketed_batches, _pad, softmax, star_metrics, three_class_metrics)
from sentimenttr.research import checkpointing as ckpt
from sentimenttr.research import heads, losses, sampling
from sentimenttr.research.experiments import ExpConfig, profile_configs, validate

DATA_FILE = "data/sentimenttr_colab_v1.csv"
NOISE_FILE = "data/train_noise_signals.csv"
REQUIRED_COLUMNS = {"split", "sample_index", "text", "label", "label_id", "rating", "group", "dev_holdout"}
MONITOR_SEED = 42
TINY_MODEL = "tiny-random-bert"   # yalnızca yerel duman testi: indirme yok, rastgele başlatılmış küçük BERT


class DataIntegrityError(RuntimeError):
    pass


# --------------------------------------------------------------------------- veri


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_package(package_dir: Path) -> dict[str, Any]:
    """Paket manifestindeki her dosyanın SHA-256 değerini ve veri bütünlüğünü denetler; hata varsa durur."""
    package_dir = Path(package_dir)
    manifest_path = package_dir / "manifest.json"
    if not manifest_path.exists():
        raise DataIntegrityError("manifest.json bulunamadı; paket eksik açılmış olabilir.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad = []
    for rel, digest in manifest["files"].items():
        path = package_dir / rel
        if not path.exists():
            bad.append(f"eksik: {rel}")
        elif sha256_file(path) != digest:
            bad.append(f"SHA uyuşmuyor: {rel}")
    if bad:
        raise DataIntegrityError("Paket bütünlüğü bozuk: " + "; ".join(bad[:10]))
    if manifest.get("test_records") != 0:
        raise DataIntegrityError("Pakette test kaydı olmamalı.")
    report = validate_data(package_dir)
    report["manifest_files_verified"] = len(manifest["files"])
    return report


def validate_data(package_dir: Path) -> dict[str, Any]:
    path = Path(package_dir) / DATA_FILE
    if sha256_file(path) != EXPECTED_CSV_SHA256:
        raise DataIntegrityError("Veri dosyası onaylı dışa aktarımla (SHA-256) eşleşmiyor.")
    data = pd.read_csv(path, keep_default_na=False)
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise DataIntegrityError(f"Eksik sütunlar: {sorted(missing)}")
    if set(data["split"]) != {"train", "validation"}:
        raise DataIntegrityError(f"Beklenmeyen bölümler: {sorted(set(data['split']))} (test olmamalı)")
    if (data["text"].str.len() == 0).any():
        raise DataIntegrityError("Boş metin var.")
    expected_label = STAR_TO_CLASS[data["rating"].to_numpy() - 1]
    if not (expected_label == data["label_id"].to_numpy()).all():
        raise DataIntegrityError("Etiket eşlemesi (1–2 Olumsuz, 3 Nötr, 4–5 Olumlu) bozulmuş.")
    if not (data["label"].map({c: i for i, c in enumerate(CLASS_ORDER)}) == data["label_id"]).all():
        raise DataIntegrityError("label ve label_id tutarsız.")
    train, val = data[data["split"] == "train"], data[data["split"] == "validation"]
    fit, dev = train[train["dev_holdout"] == 0], train[train["dev_holdout"] == 1]
    overlaps = {"train_validation_groups": len(set(train["group"]) & set(val["group"])),
                "fit_dev_groups": len(set(fit["group"]) & set(dev["group"])),
                "train_validation_texts": len(set(train["text"]) & set(val["text"]))}
    if any(overlaps.values()):
        raise DataIntegrityError(f"Bölümler arası çakışma: {overlaps}")
    counts = {name: {c: int((part["label"] == c).sum()) for c in CLASS_ORDER}
              for name, part in {"fit": fit, "dev": dev, "validation": val}.items()}
    expected = {"train": 74409, "validation": 15949, "dev": 7441}
    actual = {"train": len(train), "validation": len(val), "dev": len(dev)}
    if actual != expected:
        raise DataIntegrityError(f"Satır sayıları beklenenden farklı: {actual} ≠ {expected}")
    # Yakın tekrar riski (yalnızca sayım; büyük/küçük harf ve noktalama dışı anahtar)
    key = lambda s: s.str.lower().str.replace(r"[^\wçğıöşü ]", "", regex=True).str.split().str.join(" ")  # noqa: E731
    near = len(set(key(train["text"])) & set(key(val["text"])))
    return {"rows": actual, "class_counts": counts, "overlaps": overlaps, "label_mapping_ok": True,
            "near_duplicate_keys_train_validation": near,
            "near_duplicate_note": "Kısa kalıp ifadeler (ör. 'çok güzel') farklı metin gruplarında doğal olarak tekrar eder; "
                                   "kesin grup sızıntısı yoktur.",
            "csv_sha256": EXPECTED_CSV_SHA256, "assignment_fingerprint": EXPECTED_ASSIGNMENT_FINGERPRINT}


def load_frames(package_dir: Path) -> dict[str, pd.DataFrame]:
    data = pd.read_csv(Path(package_dir) / DATA_FILE, keep_default_na=False)
    train = data[data["split"] == "train"].sort_values("sample_index")
    noise_path = Path(package_dir) / NOISE_FILE
    if noise_path.exists():
        noise = pd.read_csv(noise_path)
        train = train.merge(noise, on="sample_index", how="left", validate="one_to_one")
        if train["oof_p0"].isna().any():
            raise DataIntegrityError("Gürültü sinyalleri her train satırı için mevcut değil.")
    fit = train[train["dev_holdout"] == 0].reset_index(drop=True)
    dev = train[train["dev_holdout"] == 1].reset_index(drop=True)
    val = data[data["split"] == "validation"].sort_values("sample_index").reset_index(drop=True)
    return {"fit": fit, "dev": dev, "val": val}


def pilot_subset(fit: pd.DataFrame, fraction: float, seed: int = 42) -> pd.DataFrame:
    """Tabakalı, tohumlu alt küme: her sınıftan aynı oran (önsel korunur, her sınıf temsil edilir)."""
    if fraction >= 1.0:
        return fit
    parts = [g.sample(n=max(8, int(round(len(g) * fraction))), random_state=seed) for _, g in fit.groupby("label_id")]
    return pd.concat(parts).sort_values("sample_index").reset_index(drop=True)


# --------------------------------------------------------------------------- model


def resolve_precision(requested: str, device) -> str:
    import torch

    if device.type != "cuda":
        return "fp32"
    if requested != "auto":
        if requested == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Bu GPU bf16 desteklemiyor; precision='fp16' veya 'auto' kullanın.")
        return requested
    major, _ = torch.cuda.get_device_capability()
    return "bf16" if major >= 8 and torch.cuda.is_bf16_supported() else "fp16"


def build(cfg: ExpConfig, tokenizer_path: str | None = None):
    """(model, tokenizer, çözülen_sürüm) döndürür. three_class/hierarchical: HF dizi sınıflandırıcısı (2 veya 3 çıktı);
    multitask_*: ortak kodlayıcı + 3 sınıf başlığı + yıldız başlığı (CE5 veya CORAL)."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer, BertConfig

    tiny = cfg.model_id == TINY_MODEL
    if tiny:
        if tokenizer_path is None:
            raise ValueError("Küçük duman testi yerel bir tokenizer yolu gerektirir.")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        enc_cfg = BertConfig(vocab_size=tokenizer.vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                             intermediate_size=64, max_position_embeddings=128, hidden_dropout_prob=cfg.dropout,
                             attention_probs_dropout_prob=cfg.dropout)
        revision = "yerel-rastgele"
    else:
        kw = {"revision": cfg.model_revision} if cfg.model_revision else {}
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, **kw)
        enc_cfg = AutoConfig.from_pretrained(cfg.model_id, **kw)
        revision = cfg.model_revision or _resolved_commit(cfg.model_id)
        for attr in ("hidden_dropout_prob", "attention_probs_dropout_prob"):
            if hasattr(enc_cfg, attr):
                setattr(enc_cfg, attr, cfg.dropout)
    n_out = {"three_class": 3, "hierarchical": 2}.get(cfg.head)
    if n_out is not None:
        enc_cfg.num_labels = n_out
        if hasattr(enc_cfg, "classifier_dropout"):
            enc_cfg.classifier_dropout = cfg.dropout
        if tiny:
            model = AutoModelForSequenceClassification.from_config(enc_cfg)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(cfg.model_id, config=enc_cfg, use_safetensors=None,
                                                                       **({"revision": cfg.model_revision} if cfg.model_revision else {}))
    else:
        star_head = cfg.head

        class MultiTask(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if tiny:
                    self.encoder = AutoModel.from_config(enc_cfg)
                else:
                    self.encoder = AutoModel.from_pretrained(cfg.model_id, config=enc_cfg,
                                                             **({"revision": cfg.model_revision} if cfg.model_revision else {}))
                hidden = enc_cfg.hidden_size
                self.dropout = torch.nn.Dropout(cfg.dropout)
                self.head3 = torch.nn.Linear(hidden, 3)
                self.head5 = heads.build_coral_head(hidden) if star_head == "multitask_coral" else torch.nn.Linear(hidden, 5)

            def forward(self, input_ids, attention_mask):
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                pooled = getattr(out, "pooler_output", None)
                pooled = out.last_hidden_state[:, 0] if pooled is None else pooled
                pooled = self.dropout(pooled)
                return self.head3(pooled), self.head5(pooled)

        model = MultiTask()
    if cfg.gradient_checkpointing:
        target = model.encoder if hasattr(model, "encoder") and not hasattr(model, "config") else model
        if hasattr(target, "gradient_checkpointing_enable"):
            target.gradient_checkpointing_enable()
    return model, tokenizer, revision


def _resolved_commit(model_id: str) -> str:
    try:
        from huggingface_hub import model_info

        return model_info(model_id).sha
    except Exception:  # noqa: BLE001 — çevrimdışıysa kayıt "çözülemedi" olur, eğitim yine yerel önbellekle yapılabilir
        return "çözülemedi"


def forward(model, cfg: ExpConfig, ids, mask):
    if cfg.head in ("three_class", "hierarchical"):
        return model(input_ids=ids, attention_mask=mask).logits, None
    return model(ids, mask)


def scores3(cfg: ExpConfig, out3):
    """Softmax'ı 3 sınıf olasılığını veren skor: three_class/multitask'ta ham logit, hiyerarşikte log-olasılık."""
    if cfg.head == "hierarchical":
        return heads.hierarchical_log_proba(out3, cfg.hierarchy)
    return out3


def _layer_depth(name: str, num_layers: int) -> int:
    if "embeddings" in name:
        return 0
    for token in (".layer.", ".layers."):
        if token in name:
            try:
                return int(name.split(token)[1].split(".")[0]) + 1
            except ValueError:
                pass
    return num_layers + 1   # başlık, pooler vb.


def param_groups(model, cfg: ExpConfig):
    """Ağırlık azaltımı ayrımı + katman bazlı öğrenme oranı azaltımı + başlık çarpanı + dondurma."""
    named = list(model.named_parameters())
    num_layers = max([_layer_depth(n, 10 ** 6) for n, _ in named if _layer_depth(n, 10 ** 6) < 10 ** 6] + [0])
    groups: dict[tuple[float, float], list] = {}
    frozen = 0
    for name, param in named:
        depth = _layer_depth(name, num_layers)
        if (cfg.freeze_embeddings and depth == 0) or (0 < depth <= cfg.freeze_layers):
            param.requires_grad = False
            frozen += param.numel()
            continue
        is_head = depth == num_layers + 1 and not any(k in name for k in ("embeddings", ".layer."))
        lr = cfg.learning_rate * (cfg.head_lr_multiplier if is_head else cfg.layer_decay ** (num_layers + 1 - depth))
        no_decay = name.endswith("bias") or "LayerNorm" in name or "layer_norm" in name
        key = (lr, 0.0 if no_decay else cfg.weight_decay)
        groups.setdefault(key, []).append(param)
    return [{"params": p, "lr": lr, "weight_decay": wd} for (lr, wd), p in groups.items()], frozen


def predict(model, cfg: ExpConfig, ids_list, pad_id, device, precision: str, batch_size: int = 128):
    import torch

    model.eval()
    order = np.argsort([len(x) for x in ids_list], kind="stable")
    out3 = np.zeros((len(ids_list), 3), dtype=np.float32)
    star = np.zeros((len(ids_list), 5), dtype=np.float32) if cfg.head.startswith("multitask") else None
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            ids, mask = _pad([ids_list[i] for i in idx], pad_id)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                o3, o5 = forward(model, cfg, ids.to(device), mask.to(device))
            out3[idx] = scores3(cfg, o3.float()).cpu().numpy()
            if star is not None:
                o5 = o5.float().cpu().numpy()
                star[idx] = heads.coral_proba_np(o5) if cfg.head == "multitask_coral" else softmax(o5)
    return out3, star


# --------------------------------------------------------------------------- eğitim


class BudgetExhausted(RuntimeError):
    pass


def train_one(cfg: ExpConfig, frames: dict[str, pd.DataFrame], out_root: Path, *, data_fingerprint: str,
              deadline: float | None = None, allow_cpu: bool = False, tokenizer_path: str | None = None,
              log: Callable[[str], None] = print) -> dict[str, Any]:
    import torch

    errors = validate(cfg)
    if errors:
        raise ValueError(f"{cfg.experiment_id} yapılandırması geçersiz: {errors}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError("GPU bulunamadı. Uzun CPU eğitimi başlatılmaz: Colab'da Çalışma zamanı → T4 GPU seçin.")
    precision = resolve_precision(cfg.precision, device)
    out = Path(out_root) / cfg.experiment_id
    out.mkdir(parents=True, exist_ok=True)
    cfg_dict = cfg.to_dict()
    signature = ckpt.config_signature(cfg_dict, data_fingerprint)
    done = out / "metrics.json"
    if done.exists():
        prev = json.loads(done.read_text(encoding="utf-8"))
        if prev.get("signature") == signature:
            log(f"{cfg.experiment_id}: zaten tamamlanmış (aynı imza) — atlandı.")
            return {**prev, "skipped": True}
        raise ckpt.IncompatibleCheckpoint(f"{out} farklı bir yapılandırmayla tamamlanmış; üzerine yazılmaz.")
    (out / "config.json").write_text(json.dumps(cfg_dict, ensure_ascii=False, indent=1), encoding="utf-8")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats()

    fit = pilot_subset(frames["fit"], cfg.train_fraction, seed=cfg.seed)
    dev, val = frames["dev"], frames["val"]
    monitor = fit.sample(n=min(cfg.monitor_size, len(fit)), random_state=MONITOR_SEED).reset_index(drop=True)
    model, tokenizer, revision = build(cfg, tokenizer_path)
    model.to(device)
    enc = {k: tokenizer(df["text"].tolist(), truncation=True, max_length=cfg.max_len)["input_ids"]
           for k, df in {"fit": fit, "dev": dev, "val": val, "monitor": monitor}.items()}
    pad_id = tokenizer.pad_token_id
    y3 = fit["label_id"].to_numpy()
    stars = fit["rating"].to_numpy()
    counts3 = np.bincount(y3, minlength=3)
    loss3 = losses.make_loss(cfg.loss if cfg.head != "hierarchical" else "ce", counts3,
                             class_weight_power=cfg.class_weight_power, gamma=cfg.focal_gamma, beta=cfg.cb_beta,
                             tau=cfg.la_tau, smoothing=cfg.smoothing, gce_q=cfg.gce_q, device=device)
    w3 = torch.tensor(losses.power_weights(counts3, cfg.class_weight_power if cfg.loss == "weighted_ce" else 0.0),
                      dtype=torch.float32, device=device)
    w5 = torch.tensor(losses.power_weights(np.bincount(stars - 1, minlength=5), 0.5), dtype=torch.float32, device=device)
    sample_w = np.ones(len(fit), dtype=np.float32)
    soft = None
    if cfg.noise_weighting == "downweight_flagged":
        sample_w = np.where(fit["oof_flagged"].to_numpy() == 1, cfg.noise_weight, 1.0).astype(np.float32)
    elif cfg.noise_weighting == "soft_oof":
        oof = fit[["oof_p0", "oof_p1", "oof_p2"]].to_numpy(dtype=np.float32)
        soft = (1 - cfg.noise_weight) * np.eye(3, dtype=np.float32)[y3] + cfg.noise_weight * oof

    def batch_loss(o3, o5, idx):
        y = torch.tensor(y3[idx], device=device)
        if cfg.head == "hierarchical":
            loss = heads.hierarchical_loss(o3, y, cfg.hierarchy)
        elif soft is not None:
            loss = losses.soft_target_ce(o3, torch.tensor(soft[idx], device=device))
        elif cfg.noise_weighting == "downweight_flagged":
            import torch.nn.functional as F  # noqa: N812

            per = F.cross_entropy(o3.float(), y, weight=w3, reduction="none")
            sw = torch.tensor(sample_w[idx], device=device)
            loss = (per * sw).sum() / (w3[y] * sw).sum()
        else:
            loss = loss3(o3, y)
        if cfg.head == "multitask_ce5":
            import torch.nn.functional as F  # noqa: N812

            loss = loss + cfg.aux_weight * F.cross_entropy(o5.float(), torch.tensor(stars[idx] - 1, device=device), weight=w5)
        elif cfg.head == "multitask_coral":
            loss = loss + cfg.aux_weight * heads.coral_loss(o5, torch.tensor(stars[idx], device=device))
        return loss

    groups, frozen = param_groups(model, cfg)
    optimizer = torch.optim.AdamW(groups, lr=cfg.learning_rate)
    plan0 = sampling.epoch_plan(y3, cfg.sampling, cfg.sampling_alpha, cfg.seed, 0, cfg.max_epochs, cfg.sampling_final_alpha)
    micro_per_epoch = math.ceil(len(plan0.indices) / cfg.batch_size)
    steps_per_epoch = math.ceil(micro_per_epoch / cfg.grad_accum)
    total_steps = steps_per_epoch * cfg.max_epochs
    from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

    make_sched = get_cosine_schedule_with_warmup if cfg.scheduler == "cosine" else get_linear_schedule_with_warmup
    scheduler = make_sched(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    eval_every = max(1, steps_per_epoch // cfg.evals_per_epoch)

    state = {"epoch": 0, "batch_in_epoch": 0, "step": 0, "history": [], "best": -1.0, "bad": 0, "elapsed": 0.0,
             "sampling_stats": [], "stopped_early": False}
    if ckpt.read_trainer_state(out) is not None:
        state = ckpt.load_checkpoint(out, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                                     signature=signature)
        log(f"{cfg.experiment_id}: kontrol noktasından devam (epok {state['epoch']}, parti {state['batch_in_epoch']}, "
            f"adım {state['step']}).")
    started = time.time() - state["elapsed"]
    running: list[float] = []
    stop = state["stopped_early"]

    def save_latest():
        state["elapsed"] = time.time() - started
        ckpt.save_checkpoint(out, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                             trainer_state=state, cfg=cfg_dict, signature=signature)

    while state["epoch"] < cfg.max_epochs and not stop:
        plan = sampling.epoch_plan(y3, cfg.sampling, cfg.sampling_alpha, cfg.seed, state["epoch"], cfg.max_epochs,
                                   cfg.sampling_final_alpha)
        if len(state["sampling_stats"]) <= state["epoch"]:
            state["sampling_stats"].append(plan.stats)
        lengths = np.array([len(enc["fit"][i]) for i in plan.indices])
        batches = _bucketed_batches(lengths, cfg.batch_size, np.random.default_rng([cfg.seed, state["epoch"]]))
        batches = [plan.indices[b] for b in batches]
        model.train()
        for b in range(state["batch_in_epoch"], len(batches)):
            idx = batches[b]
            ids, mask = _pad([enc["fit"][i] for i in idx], pad_id)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                o3, o5 = forward(model, cfg, ids.to(device), mask.to(device))
            loss = batch_loss(o3, o5, idx) / cfg.grad_accum
            scaler.scale(loss).backward()
            running.append(float(loss.detach()) * cfg.grad_accum)
            state["batch_in_epoch"] = b + 1
            if (b + 1) % cfg.grad_accum and b + 1 != len(batches):
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            state["step"] += 1
            step = state["step"]
            if step % cfg.log_every == 0:
                log(f"{cfg.experiment_id} adım {step}/{total_steps} kayıp {np.mean(running[-cfg.log_every:]):.4f} "
                    f"({(time.time() - started) / step:.3f} sn/adım)")
            if step % eval_every == 0 or step == total_steps:
                d3, _ = predict(model, cfg, enc["dev"], pad_id, device, precision, cfg.eval_batch_size)
                m3, _ = predict(model, cfg, enc["monitor"], pad_id, device, precision, cfg.eval_batch_size)
                dm = three_class_metrics(dev["label_id"].to_numpy(), d3)
                mm = three_class_metrics(monitor["label_id"].to_numpy(), m3)
                row = {"step": step, "epoch": round(step / steps_per_epoch, 3),
                       "train_running_loss": float(np.mean(running)) if running else None,
                       "train_monitor_loss": mm["log_loss"], "train_monitor_macro_f1": mm["macro_f1"],
                       "dev_loss": dm["log_loss"], "dev_macro_f1": dm["macro_f1"],
                       **{f"dev_f1_{c}": dm["per_class"][c]["f1"] for c in CLASS_ORDER},
                       "lr": scheduler.get_last_lr()[0], "elapsed_seconds": round(time.time() - started, 1)}
                running = []
                if dm["macro_f1"] > state["best"] + 1e-4:
                    state["best"], state["bad"] = dm["macro_f1"], 0
                    ckpt.save_weights(model, out / "best")
                    row["best"] = True
                else:
                    state["bad"] += 1
                    stop = state["bad"] >= cfg.patience
                state["history"].append(row)
                pd.DataFrame(state["history"]).to_csv(out / "history.csv", index=False)
                log(f"{cfg.experiment_id} değerlendirme: dev Macro-F1 {dm['macro_f1']:.4f} | Nötr F1 "
                    f"{dm['per_class']['Nötr']['f1']:.4f} | izleme {mm['macro_f1']:.4f}")
                model.train()
                if stop:
                    state["stopped_early"] = True
                    log(f"{cfg.experiment_id}: erken durdurma (sabır {cfg.patience}).")
                    break
            over_exp = cfg.max_minutes and (time.time() - started) / 60 > cfg.max_minutes
            if (deadline and time.time() > deadline) or over_exp:
                save_latest()
                raise BudgetExhausted(f"{cfg.experiment_id}: süre bütçesi doldu; kontrol noktası kaydedildi (adım {step}).")
            if step % cfg.checkpoint_every_steps == 0:
                save_latest()
        if not stop:
            state["epoch"] += 1
            state["batch_in_epoch"] = 0
    train_seconds = time.time() - started

    from safetensors.torch import load_file

    model.load_state_dict(load_file(str(out / "best" / "model.safetensors")), strict=False)
    results = {k: predict(model, cfg, enc[k], pad_id, device, precision, cfg.eval_batch_size) for k in ("dev", "val", "monitor")}
    for k, (s3, s5) in results.items():
        np.save(out / f"logits_{k}.npy", s3)
        if s5 is not None:
            np.save(out / f"star_proba_{k}.npy", s5)
    t0 = time.time()
    predict(model, cfg, enc["val"][:2048], pad_id, device, precision, cfg.eval_batch_size)
    throughput = 2048 / max(1e-9, time.time() - t0)
    metrics = evaluate_outputs(cfg, frames={"dev": dev, "val": val, "monitor": monitor},
                               scores={k: v[0] for k, v in results.items()},
                               stars={k: v[1] for k, v in results.items()})
    tokenizer.save_pretrained(out / "tokenizer")
    if hasattr(model, "config"):
        model.config.to_json_file(str(out / "best" / "config.json"))
    else:
        model.encoder.config.to_json_file(str(out / "best" / "encoder_config.json"))
    import transformers

    env = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
           "device": device.type, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "precision": precision, "model_revision_resolved": revision}
    (out / "environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=1), encoding="utf-8")
    size_bytes = (out / "best" / "model.safetensors").stat().st_size
    record = {
        "experiment_id": cfg.experiment_id, "status": "completed", "signature": signature, "config": cfg_dict,
        "metrics": metrics, "best_step": max(state["history"], key=lambda r: r["dev_macro_f1"])["step"],
        "training": {"train_seconds": round(train_seconds, 1), "steps": state["step"], "steps_per_epoch": steps_per_epoch,
                     "stopped_early": state["stopped_early"], "fit_records": len(fit), "frozen_parameters": int(frozen),
                     "sampling": state["sampling_stats"],
                     "gpu_peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == "cuda" else None,
                     "eval_throughput_texts_per_s": round(throughput, 1)},
        "model_size_gb": round(size_bytes / 1e9, 4),
        "data": {"csv_sha256": EXPECTED_CSV_SHA256, "assignment_fingerprint": EXPECTED_ASSIGNMENT_FINGERPRINT,
                 "data_fingerprint": data_fingerprint, "test_partition_accessed": False,
                 "pilot_subset": cfg.train_fraction < 1.0},
        "environment": env,
        "evaluation_label": "geliştirme sonucu (dev + daha önce görülmüş validation); bağımsız test değildir",
    }
    record["generalization_gap_macro_f1"] = round(metrics["monitor"]["macro_f1"] - metrics["validation"]["macro_f1"], 4)
    files = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*"))
             if p.is_file() and "latest" not in p.parts and p.name != "files.sha256.json"}
    (out / "files.sha256.json").write_text(json.dumps(files, indent=1), encoding="utf-8")
    done.write_text(json.dumps(record, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    ckpt.cleanup_latest(out)
    log(f"{cfg.experiment_id} tamamlandı: dev {metrics['dev']['macro_f1']:.4f} | validation "
        f"{metrics['validation']['macro_f1']:.4f} (Nötr F1 {metrics['validation']['per_class']['Nötr']['f1']:.4f}) | "
        f"{train_seconds / 60:.1f} dk")
    return record


def evaluate_outputs(cfg: ExpConfig, frames: dict[str, pd.DataFrame], scores: dict[str, np.ndarray],
                     stars: dict[str, np.ndarray | None]) -> dict[str, Any]:
    from sentimenttr import calibration as cal

    out: dict[str, Any] = {}
    names = {"dev": "dev", "val": "validation", "monitor": "monitor"}
    for k, frame in frames.items():
        y = frame["label_id"].to_numpy()
        m = three_class_metrics(y, scores[k])
        pred = scores[k].argmax(1)
        m["macro_precision"] = float(np.mean([m["per_class"][c]["precision"] for c in CLASS_ORDER]))
        m["macro_recall"] = float(np.mean([m["per_class"][c]["recall"] for c in CLASS_ORDER]))
        m["min_class_f1"] = float(min(m["per_class"][c]["f1"] for c in CLASS_ORDER))
        m["predicted_distribution"] = {c: int((pred == i).sum()) for i, c in enumerate(CLASS_ORDER)}
        m["calibration_raw"] = cal.evaluate(softmax(scores[k]), y)
        out[names[k]] = m
        if stars.get(k) is not None:
            out[f"stars_{names[k]}"] = star_metrics(frame["rating"].to_numpy(), stars[k])
            out[f"stars_{names[k]}"]["head_consistency_3class"] = float(
                (heads.stars_to_three_class(stars[k]).argmax(1) == pred).mean())
    t = cal.fit_temperature(scores["dev"], frames["dev"]["label_id"].to_numpy())
    out["temperature_fit_on_dev"] = round(t, 4)
    out["validation"]["calibration_temperature"] = cal.evaluate(softmax(scores["val"] / t), frames["val"]["label_id"].to_numpy())
    return out


# --------------------------------------------------------------------------- profil koşucusu


def completed_results(out_root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(Path(out_root).glob("*/metrics.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    return rows


def run_profile(profile: str, package_dir: Path, out_root: Path, *, budget_minutes: float | None = None,
                only: list[str] | None = None, allow_cpu: bool = False, tokenizer_path: str | None = None,
                config_overrides: dict[str, Any] | None = None, log: Callable[[str], None] = print) -> pd.DataFrame:
    from sentimenttr.research.experiments import PROFILES

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    report = validate_package(package_dir)
    fingerprint = hashlib.sha256(json.dumps(report["rows"], sort_keys=True).encode() + EXPECTED_CSV_SHA256.encode()).hexdigest()
    frames = load_frames(package_dir)
    if profile == "RESUME":
        last = (out_root / "last_profile.txt")
        profile = last.read_text(encoding="utf-8").strip() if last.exists() else "SMOKE_TEST"
        log(f"RESUME: son profil '{profile}' kaldığı yerden sürdürülüyor.")
    (out_root / "last_profile.txt").write_text(profile, encoding="utf-8")
    spec = PROFILES[profile]
    budget = budget_minutes if budget_minutes is not None else spec["budget_minutes"]
    deadline = time.time() + budget * 60
    configs = profile_configs(profile, completed_results(out_root))
    if only:
        configs = [c for c in configs if c.experiment_id.split("-")[0] in only or c.experiment_id in only]
    log(f"Profil {profile}: {len(configs)} deney, bütçe {budget:.0f} dk.")
    failures = []
    for cfg in configs:
        for key, value in (config_overrides or {}).items():
            setattr(cfg, key, value)
        if time.time() > deadline:
            log(f"Bütçe doldu; {cfg.experiment_id} ve sonrası koşturulmadı (RESUME ile devam edilebilir).")
            break
        attempt_cfg = cfg
        for attempt in range(2):
            try:
                train_one(attempt_cfg, frames, out_root, data_fingerprint=fingerprint, deadline=deadline,
                          allow_cpu=allow_cpu, tokenizer_path=tokenizer_path, log=log)
                break
            except BudgetExhausted as exc:
                log(str(exc))
                return results_table(out_root)
            except Exception as exc:  # noqa: BLE001 — bağımsız deneyler sürer; hata kaydedilir
                oom = "out of memory" in str(exc).lower()
                _free_gpu()
                if oom and attempt == 0 and not attempt_cfg.gradient_checkpointing:
                    log(f"{cfg.experiment_id}: GPU belleği yetmedi; gradyan kontrol noktalamasıyla yeniden deneniyor.")
                    attempt_cfg.gradient_checkpointing = True
                    continue
                status = "failed_oom" if oom else "failed"
                failures.append({"experiment_id": cfg.experiment_id, "status": status, "error": str(exc)[:500]})
                (out_root / cfg.experiment_id).mkdir(parents=True, exist_ok=True)
                (out_root / cfg.experiment_id / "failure.json").write_text(json.dumps(
                    {**failures[-1], "traceback": traceback.format_exc()[-4000:]}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
                log(f"{cfg.experiment_id}: {status} — {str(exc)[:200]}")
                break
        _free_gpu()
    return results_table(out_root)


def _free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def results_table(out_root: Path) -> pd.DataFrame:
    rows = []
    for r in completed_results(out_root):
        v, d = r["metrics"]["validation"], r["metrics"]["dev"]
        rows.append({"deney": r["experiment_id"], "aile": r["config"]["family"], "açıklama": r["config"]["description"],
                     "pilot": r["data"]["pilot_subset"], "dev_macro_f1": round(d["macro_f1"], 4),
                     "val_macro_f1": round(v["macro_f1"], 4), "val_accuracy": round(v["accuracy"], 4),
                     "val_balanced_acc": round(v["balanced_accuracy"], 4),
                     **{f"val_f1_{c}": round(v["per_class"][c]["f1"], 4) for c in CLASS_ORDER},
                     "val_ece_ts": v["calibration_temperature"]["ece_top_label"],
                     "genelleme_acigi": r["generalization_gap_macro_f1"],
                     "egitim_dk": round(r["training"]["train_seconds"] / 60, 1),
                     "gpu_bellek_gb": r["training"]["gpu_peak_memory_gb"], "boyut_gb": r["model_size_gb"]})
    for path in sorted(Path(out_root).glob("*/failure.json")):
        if not (path.parent / "metrics.json").exists():
            f = json.loads(path.read_text(encoding="utf-8"))
            rows.append({"deney": f["experiment_id"], "açıklama": f"BAŞARISIZ: {f['status']}"})
    table = pd.DataFrame(rows)
    if len(table):
        table.to_csv(Path(out_root) / "sonuc_tablosu.csv", index=False)
    return table


# --------------------------------------------------------------------------- dışa aktarım


def export_results(out_root: Path, zip_path: Path, *, include_weights: list[str] | None = None,
                   figures_dir: Path | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Tek indirilebilir ZIP: her deneyin metrik/geçmiş/yapılandırma/logit dosyaları (metin yok), isteğe bağlı olarak
    seçilen deneylerin ``best/`` ağırlıkları (safetensors) + tokenizer, şekiller ve SHA-256 sonuç manifesti.
    Devam ettirme kontrol noktaları (``latest/``) varsayılan olarak dahil edilmez (boyut)."""
    import zipfile

    out_root, zip_path = Path(out_root), Path(zip_path)
    include_weights = set(include_weights or [])
    members: dict[str, Path] = {}
    for exp_dir in sorted(p for p in out_root.iterdir() if p.is_dir()):
        for path in sorted(exp_dir.rglob("*")):
            rel = path.relative_to(exp_dir)
            if not path.is_file() or rel.parts[0] in ("latest", "latest.tmp", "latest.old"):
                continue
            heavy = rel.parts[0] in ("best", "tokenizer")
            if heavy and exp_dir.name not in include_weights:
                continue
            members[f"deneyler/{exp_dir.name}/{rel.as_posix()}"] = path
    for name in ("sonuc_tablosu.csv", "last_profile.txt", "calisma_gunlugu.txt"):
        if (out_root / name).exists():
            members[name] = out_root / name
    if figures_dir and Path(figures_dir).exists():
        for path in sorted(Path(figures_dir).glob("*.png")):
            members[f"sekiller/{path.name}"] = path
    manifest = {"files": {k: sha256_file(v) for k, v in members.items()},
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "weights_included_for": sorted(include_weights),
                "test_partition_accessed": False, "csv_sha256": EXPECTED_CSV_SHA256, **(extra or {})}
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in members.items():
            archive.write(path, name)
        archive.writestr("results_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
    return {"zip": str(zip_path), "files": len(members), "bytes": zip_path.stat().st_size,
            "sha256": sha256_file(zip_path)}


# --------------------------------------------------------------------------- GPU hız ölçümü


def benchmark(package_dir: Path, *, steps: int = 40, model_id: str | None = None, batch_size: int = 32,
              max_len: int = 72, allow_cpu: bool = False, tokenizer_path: str | None = None) -> dict[str, Any]:
    """Gerçek veriden rastgele partilerle ileri+geri adım süresini ve değerlendirme hızını ölçer; deney ve profil
    sürelerini bu ölçümden tahmin eder (varsayım değil, ölçüm). Model ağırlıkları kaydedilmez."""
    import torch

    from sentimenttr.research.experiments import PROFILES, ExpConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError("GPU yok; hız ölçümü yapılmadı.")
    cfg = ExpConfig(experiment_id="BENCH", batch_size=batch_size, max_len=max_len)
    if model_id:
        cfg.model_id, cfg.model_revision = model_id, (None if model_id == TINY_MODEL else cfg.model_revision)
    precision = resolve_precision("auto", device)
    frames = load_frames(package_dir)
    model, tok, _ = build(cfg, tokenizer_path)
    model.to(device)
    rng = np.random.default_rng(0)
    texts = frames["fit"]["text"].to_numpy()
    enc = tok(list(texts[rng.choice(len(texts), steps * batch_size + 2048, replace=False)]), truncation=True,
              max_length=max_len)["input_ids"]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    times = []
    for s in range(steps):
        ids, mask = _pad(enc[s * batch_size:(s + 1) * batch_size], tok.pad_token_id)
        y = torch.tensor(rng.integers(0, 3, len(ids)), device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits, _ = forward(model, cfg, ids.to(device), mask.to(device))
        loss = torch.nn.functional.cross_entropy(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
    sec_step = float(np.median(times[5:])) if len(times) > 10 else float(np.mean(times))
    t0 = time.time()
    predict(model, cfg, enc[-2048:], tok.pad_token_id, device, precision, 128)
    eval_rate = 2048 / (time.time() - t0)
    steps_epoch = math.ceil(len(frames["fit"]) / batch_size)
    eval_texts = len(frames["dev"]) + 5000                      # her değerlendirme: dev + izleme
    full_minutes = (3 * steps_epoch * sec_step + 6 * eval_texts / eval_rate + (len(frames["dev"]) + len(frames["val"])) / eval_rate) / 60
    estimates = {}
    for name, spec in PROFILES.items():
        n = len(spec["experiments"]) * len(spec.get("seeds", [42]))
        frac = spec.get("overrides", {}).get("train_fraction", 1.0)
        ep = spec.get("overrides", {}).get("max_epochs", 3)
        per = (ep * steps_epoch * frac * sec_step + 2 * ep * eval_texts / eval_rate) / 60 + 1.5   # +model indirme/yükleme
        estimates[name] = {"experiments": n, "minutes_per_experiment": round(per, 1), "total_minutes": round(per * n, 0)}
    return {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "precision": precision,
            "seconds_per_step": round(sec_step, 4), "eval_texts_per_second": round(eval_rate, 1),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
            "estimated_full_3_epoch_minutes": round(full_minutes, 1), "profile_estimates": estimates,
            "note": "Tahmin; ELECTRA/XLM-R ve çok görevli başlıklar farklı hızda olabilir. Ücretsiz Colab GPU türünü ve "
                    "kesintisiz süreyi garanti etmez."}
