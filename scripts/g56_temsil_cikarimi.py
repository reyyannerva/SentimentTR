"""G56 — Dağıtımdaki G092-T02 modelinden yalnızca ÇIKARIM ile temsil (pooler çıktısı) çıkarımı.

Eğitim yoktur; model ağırlıkları değişmez (yalnızca okunur). Özgün test bölümü okunmaz: veri, yalnızca train+validation
içeren G37 Colab paketinden gelir. Çıktılar `.tmp/audit/emb/` altına yazılır (git dışı).

Hizalama denetimi: çıkarılan logitler, kayıtlı `logits_dev.npy` / `logits_validation.npy` ile karşılaştırılır.

Kullanım:  python scripts/g56_temsil_cikarimi.py [dev val fit]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sentimenttr.lab.trainer import load_package  # noqa: E402

PKG = ROOT / ".tmp" / "audit" / "g37_paket"
OUT = ROOT / ".tmp" / "audit" / "emb"
T02 = ROOT / "artifacts" / "models" / "g092" / "T02"
MAX_LEN = 72


def main(parts: list[str]) -> None:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    frames, _, _ = load_package(PKG, verify=True)
    tok_dir = T02 / "tokenizer" if (T02 / "tokenizer").exists() else T02 / "model"
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(T02 / "model"), use_safetensors=True).eval()
    saved = {"dev": np.load(T02 / "logits_dev.npy"), "val": np.load(T02 / "logits_validation.npy")}
    report = {}
    for part in parts:
        df = frames[part]
        texts = df["text"].tolist()
        order = np.argsort([len(t) for t in texts], kind="stable")
        pooled = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
        logits = np.zeros((len(texts), 3), dtype=np.float32)
        t0 = time.time()
        with torch.inference_mode():
            for s in range(0, len(order), 128):
                idx = order[s:s + 128]
                batch = tok([texts[i] for i in idx], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
                out = model.bert(**batch)
                p = out.pooler_output
                pooled[idx] = p.numpy()
                logits[idx] = model.classifier(p).numpy()
                if s % (128 * 40) == 0:
                    print(f"{part}: {s}/{len(texts)} ({time.time() - t0:.0f} sn)", flush=True)
        np.save(OUT / f"t02_pooled_{part}.npy", pooled)
        np.save(OUT / f"t02_logits_{part}.npy", logits)
        np.save(OUT / f"labels_{part}.npy", df["label_id"].to_numpy())
        np.save(OUT / f"rating_{part}.npy", df["rating"].to_numpy())
        rec = {"records": len(texts), "seconds": round(time.time() - t0, 1)}
        if part in saved:
            rec["max_abs_logit_diff_vs_saved"] = float(np.abs(logits - saved[part]).max())
            rec["argmax_agreement_vs_saved"] = float((logits.argmax(1) == saved[part].argmax(1)).mean())
        report[part] = rec
        print(part, rec, flush=True)
    (OUT / f"cikarim_raporu_{'_'.join(parts)}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or ["dev", "val"])
