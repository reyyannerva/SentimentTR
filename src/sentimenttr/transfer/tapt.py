"""Kısa görev-uyarlamalı ön eğitim (TAPT; Gururangan vd., 2020) — **yalnız fit metinleri**.

* Amaç: BERTurk'ün genel web metinleriyle öğrenilmiş temsilini Trendyol yorum diline yaklaştırmak. Etiket kullanılmaz;
  dev/validation metinleri **hiç** görülmez (fonksiyon fit dışı kayıt görürse durur).
* [UNK] emojiler: fit metinlerinde ≥ ``min_count`` kez geçen ve belirteçleyicide [UNK]'e düşen simge karakterleri
  (Unicode "So") sözlüğe eklenir; gömmeleri mevcut gömmelerin ortalamasıyla başlatılır ve yalnız TAPT'ta öğrenilir.
* Nesne: BERT MLM (%15 maske; 80/10/10). İzleme: fit'in sabit %2'lik iç ayrımında MLM kaybı (yalnız bilgi amaçlı —
  "MLM kaybı düştü" devam gerekçesi değildir; kararı aşağı akış dev skoru verir).
* Süre: ``minutes`` üst sınırı; adım sayısı kısa bir zaman ölçümünden planlanır; LR ısınma + doğrusal azalma.
"""

from __future__ import annotations

import json
import math
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from sentimenttr.transfer import models
from sentimenttr.transfer.candidates import TrainConfig
from sentimenttr.transfer.trainer import (autocast_dtype, free_gpu, make_scaler, optimizer_step, pad,
                                          resolve_precision, set_seed)


def unk_symbols(tok, texts: list[str], min_count: int = 5) -> dict[str, int]:
    counts = Counter(ch for t in texts for ch in t if unicodedata.category(ch) == "So")
    out = {}
    for ch, c in counts.items():
        if c < min_count:
            continue
        ids = tok(ch, add_special_tokens=False)["input_ids"]
        if tok.unk_token_id is not None and tok.unk_token_id in ids:
            out[ch] = c
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def mask_tokens(ids, special_mask, tok, prob: float, gen):
    import torch

    labels = ids.clone()
    p = torch.full(ids.shape, prob)
    p[special_mask] = 0.0
    chosen = torch.bernoulli(p, generator=gen).bool()
    labels[~chosen] = -100
    replace = torch.bernoulli(torch.full(ids.shape, 0.8), generator=gen).bool() & chosen
    ids = ids.clone()
    ids[replace] = tok.mask_token_id
    rand = torch.bernoulli(torch.full(ids.shape, 0.5), generator=gen).bool() & chosen & ~replace
    ids[rand] = torch.randint(len(tok), ids.shape, generator=gen)[rand]
    return ids, labels


def run_tapt(cfg: TrainConfig, fit: pd.DataFrame, out_dir: Path, *, minutes: float, deadline: float | None = None,
             log: Callable[[str], None] = print, lr: float = 5e-5, batch_size: int = 64, mlm_prob: float = 0.15,
             min_count: int = 5) -> dict[str, Any]:
    import torch
    from transformers import BertConfig, BertForMaskedLM, get_linear_schedule_with_warmup

    if "dev_holdout" in fit.columns and (fit["dev_holdout"] != 0).any():
        raise ValueError("TAPT yalnız fit kayıtlarıyla çalışır; dev kaydı görüldü.")
    if "split" in fit.columns and set(fit["split"]) != {"train"}:
        raise ValueError("TAPT yalnız train bölümünün fit kısmını kullanabilir.")
    out_dir = Path(out_dir)
    if (out_dir / "tapt_info.json").exists() and (out_dir / "config.json").exists():
        info = json.loads((out_dir / "tapt_info.json").read_text(encoding="utf-8"))
        log(f"TAPT: tamamlanmış çıktı bulundu ({out_dir.name}) → yeniden çalıştırılmaz.")
        return info
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = resolve_precision(cfg.precision, device)
    set_seed(cfg.seed)
    texts = fit[cfg.text_view].tolist()
    tok = models.load_tokenizer(cfg, texts)
    added = unk_symbols(tok, texts, min_count if not cfg.kind.startswith("tiny") else 1) if cfg.tapt_add_emoji else {}
    if added:
        tok.add_tokens(list(added))
    if cfg.kind.startswith("tiny"):
        model = BertForMaskedLM(BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                           intermediate_size=64, max_position_embeddings=160))
    else:
        model = BertForMaskedLM.from_pretrained(cfg.model_id, revision=cfg.revision)
        model.resize_token_embeddings(len(tok), mean_resizing=True)
    model.to(device).train()
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(texts))
    n_mon = max(8, int(0.02 * len(texts)))
    mon_idx, train_idx = order[:n_mon], order[n_mon:]
    seqs = tok([texts[i] for i in train_idx], truncation=True, max_length=cfg.max_len or 72,
               return_special_tokens_mask=True)
    mon = tok([texts[i] for i in mon_idx], truncation=True, max_length=cfg.max_len or 72, return_special_tokens_mask=True)
    dtype = autocast_dtype(precision)
    scaler = make_scaler(precision, device)
    gen = torch.Generator().manual_seed(cfg.seed)

    def batch(src, idx):
        ids, mask = pad([src["input_ids"][i] for i in idx], tok.pad_token_id)
        spec, _ = pad([src["special_tokens_mask"][i] for i in idx], 1)
        spec = spec.bool() | (mask == 0)
        mids, labels = mask_tokens(ids, spec, tok, mlm_prob, gen)
        return mids.to(device), mask.to(device), labels.to(device)

    def mlm_loss(src, n=256):
        model.eval()
        g_state = gen.get_state()
        gen.manual_seed(123)
        losses = []
        with torch.inference_mode():
            for s in range(0, min(n, len(src["input_ids"])), batch_size):
                ids, mask, labels = batch(src, list(range(s, min(s + batch_size, len(src["input_ids"])))))
                with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                    losses.append(float(model(input_ids=ids, attention_mask=mask, labels=labels).loss))
        gen.set_state(g_state)
        model.train()
        return round(float(np.mean(losses)), 4)

    before = mlm_loss(mon)
    # zaman ölçümü (güncelleme yok): plan için sn/adım
    probe = []
    for _ in range(4):
        ts = time.time()
        ids, mask, labels = batch(seqs, rng.choice(len(seqs["input_ids"]), batch_size, replace=False))
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        loss.backward()
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        probe.append(time.time() - ts)
    sec_step = float(np.median(probe[1:]))
    end = time.time() + minutes * 60 - 25
    if deadline is not None:
        end = min(end, deadline - 25)
    total = max(1, int((end - time.time()) / (sec_step * 1.05)))
    no_decay = ["bias", "LayerNorm.weight"]
    groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": 0.01},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    params = [p for p in model.parameters() if p.requires_grad]
    applied = skipped = 0
    n = len(seqs["input_ids"])
    epoch_perm, pos, epoch = rng.permutation(n), 0, 0
    step = 0
    for step in range(1, total + 1):
        if time.time() > end:
            break
        if pos + batch_size > n:
            epoch += 1
            epoch_perm, pos = rng.permutation(n), 0
        idx = epoch_perm[pos:pos + batch_size]
        pos += batch_size
        ids, mask, labels = batch(seqs, idx)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        (scaler.scale(loss) if scaler.is_enabled() else loss).backward()
        r = optimizer_step(opt, sched, scaler, params)
        applied += r["applied"]
        skipped += not r["applied"]
        if step % max(1, total // 4) == 0:
            log(f"TAPT adım {step}/{total} | MLM kaybı {float(loss):.3f} | atlanan {skipped}")
    after = mlm_loss(mon)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    info = {"model_id": cfg.model_id, "steps": step, "planned_steps": total, "epochs_seen": round(step * batch_size / n, 3),
            "sec_per_step": round(sec_step, 4), "updates_applied": applied, "updates_skipped": skipped,
            "mlm_loss_fit_monitor_before": before, "mlm_loss_fit_monitor_after": after, "added_tokens": added,
            "n_added_tokens": len(added), "texts_used": "yalnız fit (dev/val/test yok)", "lr": lr, "batch_size": batch_size,
            "minutes": round((time.time() - t0) / 60, 2)}
    (out_dir / "tapt_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"TAPT bitti: {step} adım (≈{info['epochs_seen']} epok) | izleme MLM {before} → {after} | yeni belirteç "
        f"{len(added)} | {info['minutes']} dk")
    del model, opt
    free_gpu()
    return info


def weights_sha(out_dir: Path) -> str:
    from sentimenttr.transfer.data import sha256_file

    return sha256_file(Path(out_dir) / "model.safetensors")
