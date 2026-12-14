"""G35 — Colab kopmalarına dayanıklı kontrol noktası ve güvenli devam ettirme.

Saklama politikası (deney başına en fazla iki ağırlık kopyası):

* ``<deney>/latest/`` — devam ettirme durumu: model ağırlıkları (safetensors), optimizer, scheduler, GradScaler,
  Python/NumPy/PyTorch/CUDA rastgelelik durumları, eğitici durumu (epok, epok içi parti, adım, geçmiş, en iyi skor,
  sabır sayacı, geçen süre), yapılandırma ve uyumluluk imzası. Her kayıtta **atomik** olarak değiştirilir
  (önce ``latest.tmp`` yazılır, sonra yeniden adlandırılır); yarım yazılmış kontrol noktası okunmaz.
* ``<deney>/best/`` — yalnızca dev'de en iyi ağırlıklar (dağıtım adayı; optimizer durumu yok).
* Deney tamamlanınca ``latest/`` silinebilir (``cleanup_latest``); ``best/`` ve metrikler kalır.

Uyumluluk imzası; eğitimi etkileyen tüm yapılandırma alanlarının ve veri parmak izinin SHA-256 özetidir. İmza
uyuşmazsa devam ettirme **reddedilir** (sessizce uyumsuz bir deneye devam edilmez).
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

# İmzaya girmeyen (eğitimin sonucunu değiştirmeyen) alanlar
NON_SIGNATURE_FIELDS = frozenset({"output_dir", "resume", "max_minutes", "checkpoint_every_steps", "log_every",
                                  "eval_batch_size", "notes", "profile", "num_workers",
                                  "gradient_checkpointing"})  # gradyan kontrol noktalaması sonucu değiştirmez
STATE_FILE = "trainer_state.json"


class IncompatibleCheckpoint(RuntimeError):
    pass


def config_signature(cfg: dict[str, Any], data_fingerprint: str) -> str:
    relevant = {k: v for k, v in sorted(cfg.items()) if k not in NON_SIGNATURE_FIELDS}
    payload = json.dumps({"config": relevant, "data": data_fingerprint}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _rng_state(torch) -> dict[str, Any]:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(torch, state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_weights(model, directory: Path) -> Path:
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model.safetensors"
    save_file({k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}, str(path))
    return path


def save_checkpoint(root: Path, *, model, optimizer, scheduler, scaler, trainer_state: dict[str, Any],
                    cfg: dict[str, Any], signature: str) -> Path:
    import torch

    root = Path(root)
    tmp, final = root / "latest.tmp", root / "latest"
    if tmp.exists():
        shutil.rmtree(tmp)
    save_weights(model, tmp)
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None, "rng": _rng_state(torch)},
               tmp / "resume_state.pt")
    (tmp / STATE_FILE).write_text(json.dumps({**trainer_state, "signature": signature, "config": cfg,
                                               "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                                              ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (tmp / "COMPLETE").write_text("ok", encoding="utf-8")
    if final.exists():
        old = root / "latest.old"
        if old.exists():
            shutil.rmtree(old)
        final.rename(old)
        tmp.rename(final)
        shutil.rmtree(old)
    else:
        tmp.rename(final)
    return final


def read_trainer_state(root: Path) -> dict[str, Any] | None:
    latest = Path(root) / "latest"
    if not (latest / "COMPLETE").exists():
        return None
    return json.loads((latest / STATE_FILE).read_text(encoding="utf-8"))


def load_checkpoint(root: Path, *, model, optimizer, scheduler, scaler, signature: str) -> dict[str, Any]:
    """İmza eşleşirse tüm durumları yükler ve eğitici durumunu döndürür; aksi hâlde IncompatibleCheckpoint."""
    import torch
    from safetensors.torch import load_file

    state = read_trainer_state(root)
    if state is None:
        raise FileNotFoundError("Tamamlanmış bir 'latest' kontrol noktası yok.")
    if state.get("signature") != signature:
        raise IncompatibleCheckpoint("Kontrol noktası imzası bu yapılandırma/veriyle uyuşmuyor; devam ettirilmedi. "
                                     "Yeni bir deney kimliği kullanın veya eski klasörü elle taşıyın.")
    latest = Path(root) / "latest"
    missing, unexpected = model.load_state_dict(load_file(str(latest / "model.safetensors")), strict=False)
    if [m for m in missing if not m.endswith("position_ids")] or unexpected:
        raise IncompatibleCheckpoint(f"Ağırlık anahtarları uyuşmuyor: eksik={missing[:5]} fazla={unexpected[:5]}")
    blob = torch.load(latest / "resume_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(blob["optimizer"])
    scheduler.load_state_dict(blob["scheduler"])
    if scaler is not None and blob["scaler"] is not None:
        scaler.load_state_dict(blob["scaler"])
    _restore_rng(torch, blob["rng"])
    return state


def cleanup_latest(root: Path) -> None:
    for name in ("latest", "latest.tmp", "latest.old"):
        path = Path(root) / name
        if path.exists():
            shutil.rmtree(path)
