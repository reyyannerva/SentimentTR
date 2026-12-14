"""Kalıcılık: her önemli deneyden hemen sonra indirilebilir **ara paket** + isteğe bağlı Drive kopyası.

G37'de tek bir 1,45 GB sonuç ZIP'i çalışma zamanı sıfırlanınca kayboldu. G57'de her koşu bittiği anda
``ara_<koşu>_<zaman>.zip`` üretilir (metrikler, geçmiş, yapılandırma, dev/val log-olasılıkları, belirteçleyici ve
— seçilirse — en iyi ağırlıklar fp16 / LoRA bağdaştırıcısı), SHA-256 manifestlidir ve:

* ``download=True`` ise tarayıcıya hemen indirilir (``google.colab.files.download``);
* ``drive_dir`` verilmişse (yalnız kullanıcı Drive'ı açıkça bağladıysa) oraya kopyalanır ve SHA'sı yeniden doğrulanır.

Pakette yorum metni yoktur; test bölümüne erişim yoktur (manifestte beyan edilir ve içe aktarmada denetlenir).
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from sentimenttr.transfer.data import sha256_file

LIGHT = ("metrics.json", "history.csv", "config.json", "logp_dev.npy", "logp_val.npy", "benchmark.json", "tapt_info.json")


def _members(run_dir: Path, include_weights: bool) -> dict[str, Path]:
    run_dir = Path(run_dir)
    out = {}
    for name in LIGHT:
        if (run_dir / name).exists():
            out[f"runs/{run_dir.name}/{name}"] = run_dir / name
    tok = run_dir / "tokenizer"
    if tok.exists():
        for p in sorted(tok.rglob("*")):
            if p.is_file():
                out[f"runs/{run_dir.name}/tokenizer/{p.relative_to(tok).as_posix()}"] = p
    if include_weights and (run_dir / "best_fp16.safetensors").exists():
        out[f"runs/{run_dir.name}/best_fp16.safetensors"] = run_dir / "best_fp16.safetensors"
    return out


def write_zip(members: dict[str, Path], zip_path: Path, extra: dict[str, Any] | None = None,
              json_members: dict[str, Any] | None = None) -> dict[str, Any]:
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    blobs = {k: json.dumps(v, ensure_ascii=False, indent=1, default=str).encode("utf-8") for k, v in (json_members or {}).items()}
    import hashlib

    manifest = {"files": {**{k: sha256_file(v) for k, v in members.items()},
                          **{k: hashlib.sha256(b).hexdigest() for k, b in blobs.items()}},
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "test_partition_accessed": False,
                "contains_review_text": False, **(extra or {})}
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, p in members.items():
            z.write(p, name)
        for name, b in blobs.items():
            z.writestr(name, b)
        z.writestr("results_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
    tmp.replace(zip_path)
    return {"zip": str(zip_path), "files": len(manifest["files"]), "mb": round(zip_path.stat().st_size / 1e6, 2),
            "sha256": sha256_file(zip_path)}


def export_best_weights(run_dir: Path, cfg, model_builder: Callable | None = None) -> dict[str, Any] | None:
    """``best/model.safetensors`` → ``best_fp16.safetensors`` (yalnız dışa aktarma kopyası; eğitim fp32'den sürer)."""
    import torch
    from safetensors.torch import load_file, save_file

    src = Path(run_dir) / "best" / "model.safetensors"
    if not src.exists():
        return None
    sd = load_file(str(src))
    sd = {k: (v.to(torch.float16) if v.is_floating_point() else v).contiguous() for k, v in sd.items()}
    dst = Path(run_dir) / "best_fp16.safetensors"
    save_file(sd, str(dst), metadata={"run_id": cfg.run_id, "model_id": cfg.model_id, "peft": cfg.peft,
                                      "note": "PEFT: yalnız bağdaştırıcı+başlık; tam ince ayar: tüm ağırlıklar"})
    return {"mb": round(dst.stat().st_size / 1e6, 2), "sha256": sha256_file(dst)}


def persist(zip_info: dict[str, Any], *, drive_dir: Path | None = None, download: bool = False,
            log: Callable[[str], None] = print) -> dict[str, Any]:
    out = dict(zip_info)
    if drive_dir is not None:
        drive_dir = Path(drive_dir)
        drive_dir.mkdir(parents=True, exist_ok=True)
        dst = drive_dir / Path(zip_info["zip"]).name
        shutil.copy2(zip_info["zip"], dst)
        ok = sha256_file(dst) == zip_info["sha256"]
        out["drive_copy"] = {"path": str(dst), "sha256_ok": ok}
        log(f"Drive kopyası: {dst} | SHA-256 {'doğrulandı' if ok else 'UYUŞMUYOR'}")
    if download:
        try:
            from google.colab import files  # type: ignore

            files.download(zip_info["zip"])
            out["download_triggered"] = True
        except Exception as exc:  # noqa: BLE001
            out["download_triggered"] = False
            log(f"İndirme tetiklenemedi ({type(exc).__name__}); dosya Colab dosya panelinde: {zip_info['zip']}")
    return out


def intermediate_package(run_dir: Path, out_dir: Path, *, include_weights: bool, extra: dict[str, Any] | None = None,
                         drive_dir: Path | None = None, download: bool = False,
                         log: Callable[[str], None] = print) -> dict[str, Any]:
    run_dir = Path(run_dir)
    stamp = time.strftime("%Y%m%d_%H%M")
    zinfo = write_zip(_members(run_dir, include_weights), Path(out_dir) / f"g57_ara_{run_dir.name}_{stamp}.zip",
                      extra={"kind": "ara_paket", "run": run_dir.name, "weights_included": include_weights, **(extra or {})})
    log(f"💾 Ara paket: {zinfo['zip']} ({zinfo['mb']} MB, {zinfo['files']} dosya) SHA-256 {zinfo['sha256'][:16]}…")
    return persist(zinfo, drive_dir=drive_dir, download=download, log=log)
