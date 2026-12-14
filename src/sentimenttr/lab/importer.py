"""G37 sonuç dışa aktarma (Colab) ve yerel içe aktarma / doğrulama / güvenli çıkarım adaptörü.

* ``export_results`` (Colab): her koşunun metrik, geçmiş, yapılandırma, log-olasılık (metin yok), veri haritası
  özeti; seçilen koşuların ``best/`` safetensors ağırlıkları + tokenizer; şekiller; SHA-256 sonuç manifesti.
  Devam kontrol noktaları (``latest/``) yalnızca açıkça istenirse eklenir.
* ``import_results`` (yerel): yol geçişi korumalı çıkarma → SHA doğrulaması → metriklerin **yerel etiketlerle yeniden
  hesaplanması** (Colab'daki sayılara güvenilmez) → dağıtımdaki T02 ile eşleştirilmiş karşılaştırma → terfi ölçütleri.
  Test bölümüne hiçbir koşulda erişilmez. Dağıtımdaki model değiştirilmez.
* ``LabSentimentModel``: dışa aktarılan bir G37 modelini CPU'da yükleyen ayrı adaptör (uygulamaya bağlanmaz).
"""

from __future__ import annotations

import hashlib
import io
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

HEAVY = ("best", "tokenizer")
SKIP = ("latest", "latest.tmp", "latest.old")


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_results(out_root: Path, zip_path: Path, *, include_weights: list[str] | None = None,
                   include_resume: bool = False, figures_dir: Path | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out_root, zip_path = Path(out_root), Path(zip_path)
    include_weights = set(include_weights or [])
    members: dict[str, Path] = {}
    for d in sorted(p for p in out_root.iterdir() if p.is_dir()):
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(d)
            if rel.parts[0] in SKIP and not include_resume:
                continue
            if rel.parts[0] in HEAVY and d.name not in include_weights:
                continue
            members[f"runs/{d.name}/{rel.as_posix()}"] = p
    for name in ("sonuc_tablosu.csv", "last_profile.json", "analiz_ozeti.json", "calisma_gunlugu.txt"):
        if (out_root / name).exists():
            members[name] = out_root / name
    if figures_dir and Path(figures_dir).exists():
        for p in sorted(Path(figures_dir).rglob("*.png")):
            members[f"figures/{p.relative_to(figures_dir).as_posix()}"] = p
    manifest = {"files": {k: _sha_file(v) for k, v in members.items()}, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "weights_included_for": sorted(include_weights), "resume_checkpoints_included": include_resume,
                "test_partition_accessed": False, "contains_review_text": False, **(extra or {})}
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, p in members.items():
            z.write(p, name)
        z.writestr("results_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
    return {"zip": str(zip_path), "files": len(members), "mb": round(zip_path.stat().st_size / 1e6, 1),
            "sha256": _sha_file(zip_path)}


def safe_extract(zip_path: Path, target: Path) -> Path:
    target = Path(target).resolve()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            dest = (target / info.filename).resolve()
            if not str(dest).startswith(str(target)) or info.filename.startswith(("/", "\\")) or ".." in Path(info.filename).parts:
                raise ValueError(f"Güvensiz yol: {info.filename}")
        z.extractall(target)
    return target


def verify_manifest(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "results_manifest.json").read_text(encoding="utf-8"))
    bad = [n for n, h in manifest["files"].items() if not (root / n).exists() or _sha_file(root / n) != h]
    if bad:
        raise ValueError(f"SHA-256 uyuşmazlığı: {bad[:5]}")
    if manifest.get("test_partition_accessed"):
        raise ValueError("Sonuç paketi test erişimi bildiriyor; içe aktarılmaz.")
    return manifest


def local_frames() -> dict[str, Any]:
    """Onaylı yerel dışa aktarımdan dev/validation etiketleri ve grupları (test yok)."""
    import pandas as pd

    from sentimenttr.lab.data_research import training_frames
    from sentimenttr.research.colab_package import approved_csv

    data, _ = approved_csv()
    return training_frames(pd.read_csv(io.BytesIO(data), keep_default_na=False))


def import_results(zip_path: Path, target_root: Path | None = None, reps: int = 2000, *, include_smoke: bool = False,
                   report_path: Path | None = None) -> dict[str, Any]:
    """Colab sonuç paketini güvenle açar, SHA-256 doğrular, metrikleri YEREL etiketlerle yeniden hesaplar, T02'ye karşı
    eşleştirilmiş grup bootstrap + McNemar + Holm uygular ve terfi ölçütlerini denetler. Pilot/duman koşuları yalnız
    ``include_smoke`` ile (kod yolu denetimi için) dahil edilir; dağıtım hiçbir durumda otomatik değişmez."""
    from sentimenttr import config
    from sentimenttr.lab import metrics as M
    from sentimenttr.lab.decision import fit_temperature, temperature_scale

    target_root = Path(target_root or config.MODELS_DIR / "g37" / "colab")
    root = safe_extract(zip_path, target_root / Path(zip_path).stem)
    manifest = verify_manifest(root)
    fr = local_frames()
    y_dev, y_val = fr["dev"]["label_id"].to_numpy(), fr["val"]["label_id"].to_numpy()
    g_val = fr["val"]["group"].to_numpy()
    t02 = np.load(config.MODELS_DIR / "g092" / "T02" / "logits_validation.npy")
    t02_pred = t02.argmax(1)
    runs, pvals = {}, {}
    for mfile in sorted((root / "runs").glob("*/metrics.json")):
        rec = json.loads(mfile.read_text(encoding="utf-8"))
        d = mfile.parent
        if rec.get("status") != "completed" or (rec["config"]["stage"] in ("pilot", "smoke") and not include_smoke):
            continue
        lv, ld = np.load(d / "logp3_val.npy"), np.load(d / "logp3_dev.npy")
        if len(lv) != len(y_val) or len(ld) != len(y_dev):
            raise ValueError(f"{d.name}: logit boyutu yerel bölümlerle uyuşmuyor")
        rep = M.classification_report(y_val, M.to_proba(lv), partition="validation")
        rep["dev_macro_f1"] = M.classification_report(y_dev, M.to_proba(ld), partition="dev")["macro_f1"]
        t = fit_temperature(ld, y_dev)
        rep["ece_ts"] = M.ece(temperature_scale(lv, t), y_val)
        rep["size_mb"] = rec.get("model_size_mb")
        rep["latency_ms"] = None
        if (d / "best" / "model.safetensors").exists():
            try:
                rep["latency_ms"] = LabSentimentModel(d).cpu_latency_ms()
            except Exception as exc:  # noqa: BLE001
                rep["latency_error"] = str(exc)[:200]
        recalc_ok = abs(rep["macro_f1"] - rec["metrics"]["validation"]["macro_f1"]) < 1e-6
        boot = M.paired_bootstrap(y_val, lv.argmax(1), t02_pred, g_val, reps=reps)
        runs[d.name] = {"report": rep, "bootstrap_vs_T02": boot, "mcnemar_vs_T02": M.mcnemar(y_val, lv.argmax(1), t02_pred),
                        "colab_metrics_reproduced": recalc_ok}
        pvals[d.name] = boot["p_one_sided"]
    holm = M.holm(pvals) if pvals else {}
    t02_rep = M.classification_report(y_val, M.to_proba(t02 - t02.max(1, keepdims=True)), partition="validation")
    t02_rep["dev_macro_f1"] = M.classification_report(
        y_dev, M.to_proba(np.load(config.MODELS_DIR / "g092" / "T02" / "logits_dev.npy")), partition="dev")["macro_f1"]
    for k, r in runs.items():
        r["promotion"] = M.promotion_check(r["report"], t02_rep, r["bootstrap_vs_T02"], holm[k]["p_holm"],
                                           ref_upper_macro=max(0.6922, t02_rep["macro_f1"]))
    eligible = [k for k, r in runs.items() if r["promotion"]["eligible"]]
    out = {"imported_from": Path(zip_path).name, "manifest_created": manifest["created"], "runs": runs,
           "reference_T02_validation": t02_rep, "holm": holm, "eligible": eligible,
           "recommendation": max(eligible, key=lambda k: runs[k]["report"]["macro_f1"]) if eligible else "keep_deployed_T02",
           "test_partition_accessed": False, "deployment_changed": False,
           "note": "Validation daha önce çok kez kullanıldı → geliştirme sonucu. Dağıtım otomatik değişmez."}
    Path(report_path or config.METRICS_DIR / "g37_colab_sonuclari.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                                                 encoding="utf-8")
    return out


class LabSentimentModel:
    """Dışa aktarılmış G37 koşusunu (``best/``, ``tokenizer/``) CPU'da çalıştırır. Girdi ham yorum metnidir; modelin
    eğitildiği metin görünümü aynı kuralla uygulanır. Yıldız değeri girdi değildir."""

    def __init__(self, run_dir: Path):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        from sentimenttr.lab.model import ModelSpec, build_model

        run_dir = Path(run_dir)
        spec_d = json.loads((run_dir / "best" / "model_spec.json").read_text(encoding="utf-8"))
        self.view, self.max_len, self.temperature = spec_d.pop("text_view"), spec_d.pop("max_len"), spec_d.pop("temperature")
        for k in ("resolved_revision", "class_order"):
            spec_d.pop(k, None)
        self.spec = ModelSpec(**spec_d)
        self.tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer")
        if self.spec.tiny_vocab_size:
            self.spec.tiny_vocab_size = len(self.tokenizer)
        self.model, _ = build_model(self.spec)
        self.model.load_state_dict(load_file(str(run_dir / "best" / "model.safetensors")), strict=False)
        self.model.eval()
        self.torch = torch

    def view_text(self, raw: str) -> str:
        from sentimenttr.lab import textviews as tv
        from sentimenttr.preprocessing import preprocess_text
        from sentimenttr.transformer_integration import mask_mentions

        lower = mask_mentions(preprocess_text(raw))
        cased = tv.cased_masked(raw)
        return {"clean_lower": lower, "cased_masked": cased, "classic_aggressive": tv.classic_aggressive(lower),
                "normalized_repeats": tv.normalized_repeats(cased)}[self.view]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        from sentimenttr.lab.model import log_proba3
        from sentimenttr.lab.objectives import star_loss_and_proba

        torch = self.torch
        enc = self.tokenizer([self.view_text(t) for t in texts], truncation=True, max_length=self.max_len,
                             padding=True, return_tensors="pt")
        with torch.inference_mode():
            out = self.model(enc["input_ids"], enc["attention_mask"])
            p5 = None
            if out["out5"] is not None:
                p5 = star_loss_and_proba(self.spec.star_head, out["out5"][0], torch.full((len(texts),), 3))[1]
            logp = log_proba3(self.spec, out["out3"][0] if out["out3"] is not None else None, p5)
        z = logp.numpy() / self.temperature
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def cpu_latency_ms(self, n: int = 30) -> float:
        sample = "Ürün güzel ama kargo biraz geç geldi, fiyatına göre idare eder."
        self.predict_proba([sample])
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            self.predict_proba([sample])
            times.append((time.perf_counter() - t0) * 1000)
        return round(float(np.median(times)), 1)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="G37 Colab sonuçlarını yerelde doğrula ve karşılaştır.")
    ap.add_argument("--zip", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args(argv)
    out = import_results(Path(a.zip), reps=a.reps)
    print(json.dumps({"runs": list(out["runs"]), "eligible": out["eligible"], "recommendation": out["recommendation"]},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
