"""G20–G22 — Cihazdan bağımsız BERTurk ince ayarı (CPU veya CUDA).

`notebooks/03_berturk_gpu_egitimi.ipynb` içindeki G09.2 eğitim döngüsünün birebir taşınmış hâlidir; ek olarak önceden
kaydedilmiş (docs/g17_deney_protokolu.md) varyantları destekler:

* ``three_class``   — T02 tarifi (sınıf ağırlıklı çapraz entropi, üs 0,5). Yalnızca tohum değiştirilerek tekrar edilir.
* ``multitask``     — Ortak kodlayıcı + 3 sınıf başlığı + 5 yıldız yardımcı başlığı. Yıldız yalnızca **hedef**tir,
                      girdi değildir. Toplam kayıp = CE3 (T02 ağırlıkları) + λ · CE5 (üs 0,5 ağırlıklı).
* ``loss``          — ``weighted_ce`` (T02), ``label_smoothing`` (gürültüye dayanıklı), ``logit_adjusted``
                      (Menon vd. 2021; ağırlıksız, eğitim önselinin log'u logitlere eklenir).

Veri: yalnızca onaylı train/validation dışa aktarımı (`data/export/sentimenttr_colab_v1.zip`); test bölümü yoktur ve
doğrulanır. Kontrol noktası seçimi yalnızca train içi grup-ayrık **dev** ayrımıyla yapılır; validation yalnızca
raporlanır (geliştirme karşılaştırma kümesi). Çıktılar `artifacts/models/g21/<run_id>/` altına yazılır; mevcut
`artifacts/models/g092/` hiçbir koşulda değiştirilmez.

Kullanım:
    python -m sentimenttr.finetune --run-id G21-R43 --seed 43
    python -m sentimenttr.finetune --run-id G21-MT --head multitask --aux-weight 0.5
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import random
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from sentimenttr import config

CLASS_ORDER = ["Olumsuz", "Nötr", "Olumlu"]
STAR_TO_CLASS = np.array([0, 0, 1, 2, 2])
EXPORT_ZIP = config.PROJECT_ROOT / "data" / "export" / "sentimenttr_colab_v1.zip"
EXPECTED_CSV_SHA256 = "275733f3f1c958dfbf55af8d6f92c0b4846f5d3f2cf079d1cccfe65352588161"
EXPECTED_ASSIGNMENT_FINGERPRINT = "4aa0b26ace49a6302b1837cd9b7bd46579a6a6fc4d61797593b238081a7f7aaa"
MODEL_ID = "dbmdz/bert-base-turkish-cased"
MODEL_REVISION = "b6e1de16c983e0f2c70664591ea3f22810072608"
OUTPUT_ROOT = config.PROJECT_ROOT / "artifacts" / "models" / "g21"
MONITOR_SEED = 42  # izleme örneklemi tüm koşularda aynıdır (karşılaştırılabilirlik)


@dataclass
class RunConfig:
    run_id: str
    seed: int = 42
    head: str = "three_class"            # three_class | multitask
    loss: str = "weighted_ce"            # weighted_ce | label_smoothing | logit_adjusted
    class_weight_power: float = 0.5
    label_smoothing: float = 0.1
    aux_weight: float = 0.5
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_epochs: int = 3
    batch_size: int = 32
    eval_batch_size: int = 128
    max_grad_norm: float = 1.0
    dropout: float = 0.1
    evals_per_epoch: int = 2
    patience: int = 2
    max_len: int = 72
    monitor_size: int = 5000
    threads: int = 12
    save_model: bool = True
    notes: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- veri


def load_export(path: Path = EXPORT_ZIP) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Onaylı dışa aktarımı doğrular; (fit, dev, validation, manifest) döndürür. Test kaydı varsa hata verir."""
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        csv_bytes = archive.read(manifest["csv_file"])
    if hashlib.sha256(csv_bytes).hexdigest() != EXPECTED_CSV_SHA256 or manifest["csv_sha256"] != EXPECTED_CSV_SHA256:
        raise RuntimeError("Dışa aktarım özeti onaylı değerle eşleşmiyor.")
    if manifest["assignment_fingerprint"] != EXPECTED_ASSIGNMENT_FINGERPRINT or manifest["test_records"] != 0:
        raise RuntimeError("Bölme parmak izi uyuşmuyor veya test kaydı var.")
    data = pd.read_csv(io.BytesIO(csv_bytes), keep_default_na=False)
    if set(data["split"]) != {"train", "validation"}:
        raise RuntimeError("Beklenmeyen bölüm (test) bulundu.")
    train = data[data["split"] == "train"].sort_values("sample_index")
    fit = train[train["dev_holdout"] == 0].reset_index(drop=True)
    dev = train[train["dev_holdout"] == 1].reset_index(drop=True)
    val = data[data["split"] == "validation"].sort_values("sample_index").reset_index(drop=True)
    if set(fit["group"]) & set(dev["group"]):
        raise RuntimeError("Dev ayrımı grup-ayrık değil.")
    return fit, dev, val, manifest


# --------------------------------------------------------------------------- metrikler


def three_class_metrics(y_true: np.ndarray, logits3: np.ndarray) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    y_pred = logits3.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    z = logits3 - logits3.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "log_loss": float(-logp[np.arange(len(y_true)), y_true].mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(CLASS_ORDER)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def star_metrics(stars_true: np.ndarray, proba5: np.ndarray) -> dict:
    """1–5 yıldız tahmini metrikleri. ``stars_true`` 1–5, ``proba5`` satır toplamı 1 olan olasılıklar."""
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support

    pred = proba5.argmax(1) + 1
    expected = proba5 @ np.arange(1, 6)
    p, r, f, s = precision_recall_fscore_support(stars_true, pred, labels=[1, 2, 3, 4, 5], zero_division=0)
    return {
        "accuracy": float(accuracy_score(stars_true, pred)),
        "macro_f1": float(f1_score(stars_true, pred, average="macro", zero_division=0)),
        "mae_most_likely": float(np.abs(pred - stars_true).mean()),
        "mae_expected": float(np.abs(expected - stars_true).mean()),
        "qwk": float(cohen_kappa_score(stars_true, pred, weights="quadratic")),
        "adjacent_accuracy": float((np.abs(pred - stars_true) <= 1).mean()),
        "per_star": {str(k): {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                     for i, k in enumerate([1, 2, 3, 4, 5])},
        "confusion_matrix": confusion_matrix(stars_true, pred, labels=[1, 2, 3, 4, 5]).tolist(),
    }


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# --------------------------------------------------------------------------- eğitim


def _set_seed(torch, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _bucketed_batches(lengths: np.ndarray, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    order = rng.permutation(len(lengths))
    chunks = [order[i:i + batch_size * 50] for i in range(0, len(order), batch_size * 50)]
    batches = []
    for chunk in chunks:
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


def build_model(cfg: RunConfig, model_path: str | Path | None = None):
    """three_class: HF dizi sınıflandırıcısı (T02 ile aynı). multitask: ortak kodlayıcı + iki doğrusal başlık."""
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification

    source = str(model_path) if model_path else MODEL_ID
    kwargs = {} if model_path else {"revision": MODEL_REVISION}
    common = dict(hidden_dropout_prob=cfg.dropout, attention_probs_dropout_prob=cfg.dropout, use_safetensors=True, **kwargs)
    if cfg.head == "three_class":
        return AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=3, classifier_dropout=cfg.dropout, ignore_mismatched_sizes=True,
            id2label=dict(enumerate(CLASS_ORDER)), label2id={c: i for i, c in enumerate(CLASS_ORDER)}, **common)

    class MultiTaskClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(source, add_pooling_layer=True, **common)
            hidden = self.encoder.config.hidden_size
            self.dropout = torch.nn.Dropout(cfg.dropout)
            self.head3 = torch.nn.Linear(hidden, 3)
            self.head5 = torch.nn.Linear(hidden, 5)

        def forward(self, input_ids, attention_mask):
            pooled = self.dropout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).pooler_output)
            return self.head3(pooled), self.head5(pooled)

    return MultiTaskClassifier()


def _forward(model, head: str, ids, mask):
    if head == "three_class":
        return model(input_ids=ids, attention_mask=mask).logits, None
    return model(ids, mask)


def predict(model, head: str, ids_list: list[list[int]], pad_id: int, device, batch_size: int = 128):
    """3 sınıf logitleri ve (multitask için) 5 yıldız logitleri; giriş sırasıyla döner."""
    import torch

    model.eval()
    order = np.argsort([len(x) for x in ids_list], kind="stable")
    out3 = np.zeros((len(ids_list), 3), dtype=np.float32)
    out5 = np.zeros((len(ids_list), 5), dtype=np.float32) if head == "multitask" else None
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            ids, mask = _pad([ids_list[i] for i in idx], pad_id)
            l3, l5 = _forward(model, head, ids.to(device), mask.to(device))
            out3[idx] = l3.float().cpu().numpy()
            if out5 is not None:
                out5[idx] = l5.float().cpu().numpy()
    return out3, out5


def _pad(ids_list, pad_id):
    import torch

    width = max(len(x) for x in ids_list)
    ids = torch.full((len(ids_list), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids_list), width), dtype=torch.long)
    for i, x in enumerate(ids_list):
        ids[i, : len(x)] = torch.tensor(x)
        mask[i, : len(x)] = 1
    return ids, mask


def train(cfg: RunConfig, log=print) -> dict:
    import torch
    import transformers
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    from sentimenttr import storage_boot

    storage_boot.apply()
    torch.set_num_threads(cfg.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = OUTPUT_ROOT / cfg.run_id
    if (out_dir / "metrics.json").exists():
        raise FileExistsError(f"{out_dir} zaten tamamlanmış; üzerine yazılmaz.")
    out_dir.mkdir(parents=True, exist_ok=True)

    fit, dev, val, manifest = load_export()
    monitor = fit.sample(n=min(cfg.monitor_size, len(fit)), random_state=MONITOR_SEED).reset_index(drop=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    enc = {k: tokenizer(df["text"].tolist(), truncation=True, max_length=cfg.max_len)["input_ids"]
           for k, df in {"fit": fit, "dev": dev, "val": val, "monitor": monitor}.items()}

    _set_seed(torch, cfg.seed)
    model = build_model(cfg).to(device)
    y3 = fit["label_id"].to_numpy()
    y5 = fit["rating"].to_numpy() - 1
    counts3 = np.bincount(y3, minlength=3)
    w3 = (len(y3) / (3 * counts3)) ** cfg.class_weight_power
    w5 = (len(y5) / (5 * np.bincount(y5, minlength=5))) ** cfg.class_weight_power
    prior_log = torch.tensor(np.log(counts3 / counts3.sum()), dtype=torch.float32, device=device)
    if cfg.loss == "weighted_ce":
        ce3 = torch.nn.CrossEntropyLoss(weight=torch.tensor(w3, dtype=torch.float32, device=device))
    elif cfg.loss == "label_smoothing":
        ce3 = torch.nn.CrossEntropyLoss(weight=torch.tensor(w3, dtype=torch.float32, device=device),
                                        label_smoothing=cfg.label_smoothing)
    elif cfg.loss == "logit_adjusted":
        base = torch.nn.CrossEntropyLoss()
        ce3 = lambda logits, y: base(logits + prior_log, y)  # noqa: E731 — çıkarımda ham logit kullanılır
    else:
        raise ValueError(cfg.loss)
    ce5 = torch.nn.CrossEntropyLoss(weight=torch.tensor(w5, dtype=torch.float32, device=device))

    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=cfg.learning_rate)
    steps_per_epoch = math.ceil(len(fit) / cfg.batch_size)
    total_steps = steps_per_epoch * cfg.max_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    lengths = np.array([len(x) for x in enc["fit"]])
    eval_every = max(1, steps_per_epoch // cfg.evals_per_epoch)
    rng = np.random.default_rng(cfg.seed)
    history, best, best_state, bad, step, running, stop = [], -1.0, None, 0, 0, [], False
    started = time.time()
    pad_id = tokenizer.pad_token_id
    for _epoch in range(cfg.max_epochs):
        for batch_idx in _bucketed_batches(lengths, cfg.batch_size, rng):
            model.train()
            ids, mask = _pad([enc["fit"][i] for i in batch_idx], pad_id)
            ids, mask = ids.to(device), mask.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                l3, l5 = _forward(model, cfg.head, ids, mask)
            loss = ce3(l3.float(), torch.tensor(y3[batch_idx], device=device))
            if cfg.head == "multitask":
                loss = loss + cfg.aux_weight * ce5(l5.float(), torch.tensor(y5[batch_idx], device=device))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running.append(float(loss.detach()))
            step += 1
            if step % 100 == 0:
                log(f"{cfg.run_id} adım {step}/{total_steps} kayıp {np.mean(running[-100:]):.4f} "
                    f"({(time.time() - started) / step:.2f} sn/adım)")
            if step % eval_every == 0 or step == total_steps:
                dev_l3, _ = predict(model, cfg.head, enc["dev"], pad_id, device, cfg.eval_batch_size)
                mon_l3, _ = predict(model, cfg.head, enc["monitor"], pad_id, device, cfg.eval_batch_size)
                dm = three_class_metrics(dev["label_id"].to_numpy(), dev_l3)
                mm = three_class_metrics(monitor["label_id"].to_numpy(), mon_l3)
                row = {"step": step, "epoch": round(step / steps_per_epoch, 3), "train_running_loss": float(np.mean(running)),
                       "train_monitor_loss": mm["log_loss"], "train_monitor_macro_f1": mm["macro_f1"],
                       "dev_loss": dm["log_loss"], "dev_macro_f1": dm["macro_f1"],
                       **{f"dev_f1_{c}": dm["per_class"][c]["f1"] for c in CLASS_ORDER},
                       "elapsed_seconds": round(time.time() - started, 1)}
                running = []
                if dm["macro_f1"] > best + 1e-4:
                    best, bad = dm["macro_f1"], 0
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                    row["best"] = True
                else:
                    bad += 1
                    stop = bad >= cfg.patience
                history.append(row)
                pd.DataFrame(history).to_csv(out_dir / "learning_curves.csv", index=False)
                log(f"{cfg.run_id} değerlendirme {json.dumps(row, ensure_ascii=False)}")
                if stop:
                    log(f"{cfg.run_id} erken durdurma (sabır {cfg.patience}).")
                    break
        if stop:
            break
    train_seconds = time.time() - started
    model.load_state_dict(best_state)
    logits = {k: predict(model, cfg.head, enc[k], pad_id, device, cfg.eval_batch_size) for k in ("dev", "val", "monitor")}
    for k, (l3, l5) in logits.items():
        np.save(out_dir / f"logits_{k}.npy", l3)
        if l5 is not None:
            np.save(out_dir / f"logits5_{k}.npy", l5)
    result = {
        "run_id": cfg.run_id, "config": asdict(cfg), "device": device.type,
        "best_step": max(history, key=lambda r: r["dev_macro_f1"])["step"],
        "dev_holdout": three_class_metrics(dev["label_id"].to_numpy(), logits["dev"][0]),
        "validation": three_class_metrics(val["label_id"].to_numpy(), logits["val"][0]),
        "train_sample": three_class_metrics(monitor["label_id"].to_numpy(), logits["monitor"][0]),
        "training": {"train_seconds": round(train_seconds, 1), "steps": step, "steps_per_epoch": steps_per_epoch,
                     "stopped_early": stop, "class_weights_3": w3.round(6).tolist(),
                     "class_weights_5": w5.round(6).tolist() if cfg.head == "multitask" else None},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "device": device.type, "threads": cfg.threads},
        "data": {"export_csv_sha256": EXPECTED_CSV_SHA256, "assignment_fingerprint": EXPECTED_ASSIGNMENT_FINGERPRINT,
                 "fit": len(fit), "dev": len(dev), "validation": len(val), "monitor": len(monitor),
                 "test_partition_accessed": False},
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
    }
    result["generalization_gap_macro_f1"] = result["train_sample"]["macro_f1"] - result["validation"]["macro_f1"]
    if cfg.head == "multitask":
        result["stars_dev"] = star_metrics(dev["rating"].to_numpy(), softmax(logits["dev"][1]))
        result["stars_validation"] = star_metrics(val["rating"].to_numpy(), softmax(logits["val"][1]))
    if cfg.save_model:
        from safetensors.torch import save_file

        (out_dir / "model").mkdir(exist_ok=True)
        if cfg.head == "three_class":
            model.save_pretrained(out_dir / "model", safe_serialization=True)
        else:
            save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out_dir / "model" / "multitask.safetensors"))
            model.encoder.config.to_json_file(str(out_dir / "model" / "encoder_config.json"))
        tokenizer.save_pretrained(out_dir / "tokenizer")
    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"{cfg.run_id} tamamlandı: dev Macro-F1 {result['dev_holdout']['macro_f1']:.4f} | "
        f"validation Macro-F1 {result['validation']['macro_f1']:.4f} | {train_seconds / 60:.1f} dk")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--head", default="three_class", choices=["three_class", "multitask"])
    parser.add_argument("--loss", default="weighted_ce", choices=["weighted_ce", "label_smoothing", "logit_adjusted"])
    parser.add_argument("--aux-weight", type=float, default=0.5)
    parser.add_argument("--max-epochs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--max-steps-debug", type=int, default=0, help="Yalnızca duman testi: veriyi küçültür.")
    args = parser.parse_args(argv)
    cfg = RunConfig(run_id=args.run_id, seed=args.seed, head=args.head, loss=args.loss, aux_weight=args.aux_weight,
                    max_epochs=args.max_epochs, threads=args.threads)
    log_path = config.PROJECT_ROOT / ".tmp" / "logs" / f"finetune_{args.run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    if args.max_steps_debug:
        global load_export
        original = load_export

        def small_export(path: Path = EXPORT_ZIP):
            fit, dev, val, manifest = original(path)
            n = args.max_steps_debug
            return fit.head(n * cfg.batch_size), dev.head(64), val.head(64), manifest

        load_export = small_export
        cfg.monitor_size, cfg.evals_per_epoch, cfg.save_model = 64, 1, True
    train(cfg, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
