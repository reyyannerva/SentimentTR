"""Sınıflandırıcı oluşturma: kodlayıcı (tam ince ayar) ve kod çözücü (LoRA / QLoRA), tek ortak başlık.

* **Başlık:** havuzlanmış temsil (kodlayıcı: [CLS]/<s>; kod çözücü: son *gerçek* belirteç — sağ dolgu + maske ile
  bulunur) → dropout → doğrusal (3 sınıf). Başlık her zaman fp32 ve eğitilebilirdir. Eğitimde çoklu örnek dropout
  (k maske; kayıp k örneğin ortalaması, Inoue 2019 / G37-E03); değerlendirmede dropout kapalıdır.
* **LoRA:** ``peft`` ile hedef doğrusal katmanlara düşük ranklı güncelleme ΔW = (α/r)·B·A; B sıfırla başlar
  (başlangıçta model = ön eğitimli model). Her hedef modülün mimaride gerçekten bulunduğu doğrulanır. Eğitilebilir
  LoRA parametreleri fp32'ye çevrilir (GradScaler fp16 gradyanları ölçekten çıkaramaz).
* **QLoRA:** yalnız OOM yedeği — 4-bit NF4 (bitsandbytes) + fp16 hesap + ``prepare_model_for_kbit_training``.
* **Katman bazlı LR azaltımı:** katman i (0 tabanlı, L katman) için lr·γ^(L−1−i); gömmeler lr·γ^L; başlık head_lr.
  Bias/LayerNorm ağırlıklarına ağırlık çürümesi uygulanmaz.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from sentimenttr.transfer.candidates import TrainConfig

TINY_VOCAB = 1200
TINY_EOS = "<|endoftext|>"


# ============================================================================================ belirteçleyici


_TINY_CACHE: dict[tuple[str, str], Any] = {}


def train_tiny_tokenizer(texts: list[str], kind: str):
    """İndirmesiz yerel duman testi için küçük belirteçleyici (yalnız fit metinlerinden). ``tokenizers`` eğitimi
    eşit frekanslarda kimlik sırasını deterministik vermez; aynı metinler için süreç içi önbellekten kopya döner."""
    import copy
    import hashlib

    key = (kind, hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest())
    if key not in _TINY_CACHE:
        _TINY_CACHE[key] = _train_tiny_tokenizer(texts, kind)
    return copy.deepcopy(_TINY_CACHE[key])


def _train_tiny_tokenizer(texts: list[str], kind: str):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    if kind == "tiny-encoder":
        tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tok.normalizer = normalizers.NFC()
        tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        tok.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=TINY_VOCAB, special_tokens=special))
        from tokenizers.processors import TemplateProcessing

        tok.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
        return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                       sep_token="[SEP]", mask_token="[MASK]")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    from tokenizers import decoders

    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=TINY_VOCAB, special_tokens=[TINY_EOS],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=TINY_EOS, pad_token=TINY_EOS)


def load_tokenizer(cfg: TrainConfig, fit_texts: list[str] | None = None):
    if cfg.kind.startswith("tiny"):
        if cfg.init_from and (Path(cfg.init_from) / "tokenizer.json").exists():
            from transformers import PreTrainedTokenizerFast

            return PreTrainedTokenizerFast.from_pretrained(cfg.init_from)
        if fit_texts is None:
            raise ValueError("Küçük belirteçleyici için fit metinleri gerekli.")
        return train_tiny_tokenizer(fit_texts, cfg.kind)
    from transformers import AutoTokenizer

    src = cfg.init_from or cfg.model_id
    tok = AutoTokenizer.from_pretrained(src, revision=None if cfg.init_from else cfg.revision)
    if cfg.kind == "decoder":
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
    return tok


def load_saved_tokenizer(path: Path, kind: str):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if kind.startswith("tiny"):
        return PreTrainedTokenizerFast.from_pretrained(str(path))
    tok = AutoTokenizer.from_pretrained(str(path))
    if kind == "decoder":
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
    return tok


def encode(tok, texts: list[str], max_len: int, kind: str) -> list[list[int]]:
    """Kod çözücüde her diziye EOS eklenir (son belirteç havuzlaması için tutarlı bir özet konumu)."""
    if kind in ("decoder", "tiny-decoder"):
        ids = tok(list(texts), add_special_tokens=False, truncation=True, max_length=max_len - 1)["input_ids"]
        return [s + [tok.eos_token_id] for s in ids]
    return tok(list(texts), truncation=True, max_length=max_len)["input_ids"]


def length_stats(tok, texts: list[str], kind: str, cap: int) -> dict[str, Any]:
    import numpy as np

    lens = np.array([len(s) for s in encode(tok, texts, 4096, kind)])
    words = np.array([max(1, len(t.split())) for t in texts])
    p99 = int(np.percentile(lens, 99))
    chosen = int(min(cap, max(16, int(np.ceil(p99 / 8.0) * 8))))
    return {"tokens_per_word": round(float(lens.sum() / words.sum()), 3), "p50": int(np.percentile(lens, 50)),
            "p95": int(np.percentile(lens, 95)), "p99": p99, "max": int(lens.max()), "chosen_max_len": chosen,
            "truncated_share_at_chosen": round(float((lens > chosen).mean()), 4)}


# ============================================================================================ model


class Classifier:  # pragma: no cover - yalnız tür ipucu; gerçek sınıf build_classifier içinde (torch tembel yüklenir)
    pass


def _torch_classes():
    import torch
    from torch import nn

    class _Classifier(nn.Module):
        def __init__(self, backbone, hidden: int, pooling: str, msd_samples: int, dropout: float):
            super().__init__()
            self.backbone = backbone
            self.pooling = pooling
            self.msd_samples = max(1, int(msd_samples))
            self.dropout = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 3)

        def pool(self, h, mask):
            if self.pooling == "last":
                last = mask.long().sum(1) - 1
                return h[torch.arange(h.size(0), device=h.device), last]
            return h[:, 0]

        def forward(self, ids, mask):
            out = self.backbone(input_ids=ids, attention_mask=mask)
            pooled = self.pool(out.last_hidden_state, mask).float()
            head_dtype = self.head.weight.dtype
            if self.training and self.msd_samples > 1:
                return torch.stack([self.head(self.dropout(pooled).to(head_dtype)) for _ in range(self.msd_samples)])
            return self.head(self.dropout(pooled).to(head_dtype))[None]

        def features(self, ids, mask):
            out = self.backbone(input_ids=ids, attention_mask=mask)
            return self.pool(out.last_hidden_state, mask).float()

    return _Classifier


def _tiny_backbone(kind: str, vocab: int):
    if kind == "tiny-encoder":
        from transformers import BertConfig, BertModel

        return BertModel(BertConfig(vocab_size=vocab, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                    intermediate_size=64, max_position_embeddings=160), add_pooling_layer=False)
    from transformers import Qwen3Config, Qwen3Model

    return Qwen3Model(Qwen3Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                  num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
                                  tie_word_embeddings=False))


def _load_backbone(cfg: TrainConfig, precision: str, vocab_size: int):
    import torch

    if cfg.kind.startswith("tiny"):
        if cfg.init_from:
            from transformers import AutoModel

            return AutoModel.from_pretrained(cfg.init_from, add_pooling_layer=False)
        return _tiny_backbone(cfg.kind, vocab_size)
    from transformers import AutoModel

    src = cfg.init_from or cfg.model_id
    rev = None if cfg.init_from else cfg.revision
    if cfg.kind == "encoder":
        bb = AutoModel.from_pretrained(src, revision=rev, add_pooling_layer=False)
        if bb.get_input_embeddings().num_embeddings < vocab_size:
            bb.resize_token_embeddings(vocab_size)
        return bb
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision, torch.float32)
    import transformers
    from packaging.version import Version

    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    kwargs: dict[str, Any] = {"revision": rev, dtype_key: dtype}
    if cfg.peft == "qlora":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    bb = AutoModel.from_pretrained(src, **kwargs)
    bb.config.use_cache = False
    return bb


def lora_module_check(backbone, targets) -> dict[str, int]:
    names = [n for n, _ in backbone.named_modules()]
    found = {t: sum(1 for n in names if n.split(".")[-1] == t) for t in targets}
    missing = [t for t, c in found.items() if c == 0]
    if missing:
        raise ValueError(f"LoRA hedef modülleri bu mimaride yok: {missing}")
    return found


def build_classifier(cfg: TrainConfig, precision: str, vocab_size: int):
    """Döndürür: (model, bilgi). Model CPU'dadır; çağıran cihaza taşır."""
    import torch

    backbone = _load_backbone(cfg, precision, vocab_size)
    hidden = backbone.config.hidden_size
    info: dict[str, Any] = {"model_id": cfg.model_id, "kind": cfg.kind, "peft": cfg.peft}
    if cfg.peft in ("lora", "qlora"):
        from peft import LoraConfig, get_peft_model

        info["lora_target_counts"] = lora_module_check(backbone, cfg.lora_targets)
        if cfg.peft == "qlora":
            from peft import prepare_model_for_kbit_training

            backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=cfg.grad_checkpointing)
        lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                          target_modules=list(cfg.lora_targets), bias="none")
        backbone = get_peft_model(backbone, lcfg)
        for n, p in backbone.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
        info["lora_scaling"] = cfg.lora_alpha / cfg.lora_r
    if cfg.grad_checkpointing:
        target = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone
        target.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(target, "config"):
            target.config.use_cache = False
    model = _torch_classes()(backbone, hidden, cfg.pooling, cfg.msd_samples, cfg.head_dropout)
    model.head.float()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info.update({"params_total": int(total), "params_trainable": int(trainable),
                 "trainable_share": round(trainable / max(1, total), 6), "hidden": int(hidden)})
    bad_dtype = [n for n, p in model.named_parameters() if p.requires_grad and p.dtype != torch.float32]
    if bad_dtype:
        raise ValueError(f"Eğitilebilir parametreler fp32 değil (GradScaler ile uyumsuz): {bad_dtype[:3]}")
    return model, info


# ============================================================================================ optimizer grupları


def _depth(name: str, n_layers: int) -> int:
    if "embeddings" in name or "embed_tokens" in name:
        return 0
    m = re.search(r"\.(?:layer|layers)\.(\d+)\.", name)
    if m:
        return int(m.group(1)) + 1
    return n_layers


def parameter_groups(model, cfg: TrainConfig) -> list[dict[str, Any]]:
    n_layers = int(getattr(model.backbone.config, "num_hidden_layers", 0) or 0)
    groups: dict[tuple[float, float], list] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name.startswith("head.")
        no_decay = p.ndim < 2 or "norm" in name.lower() or name.endswith(".bias")
        if is_head:
            lr = cfg.head_lr
        elif cfg.peft == "none" and cfg.layer_decay < 1.0 and n_layers:
            lr = cfg.lr * cfg.layer_decay ** (n_layers - _depth(name, n_layers))
        else:
            lr = cfg.lr
        wd = 0.0 if no_decay else cfg.weight_decay
        groups.setdefault((lr, wd), []).append(p)
    return [{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in sorted(groups.items())]


# ============================================================================================ kaydetme / yükleme


def trainable_state(model) -> dict[str, Any]:
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {n: t for n, t in model.state_dict().items() if n in names}


def save_weights(model, cfg: TrainConfig, path: Path, half: bool = False) -> dict[str, Any]:
    """PEFT: yalnız bağdaştırıcı + başlık; tam ince ayar: tüm durum sözlüğü. ``half`` yalnız dışa aktarma içindir."""
    import torch
    from safetensors.torch import save_file

    state = trainable_state(model) if cfg.peft != "none" else model.state_dict()
    out = {}
    for k, v in state.items():
        v = v.detach().contiguous().cpu()
        if half and v.is_floating_point():
            v = v.to(torch.float16)
        out[k] = v
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file(out, str(tmp))
    tmp.replace(path)
    return {"tensors": len(out), "params": int(sum(v.numel() for v in out.values())), "mb": round(path.stat().st_size / 1e6, 2)}


def load_weights(model, cfg: TrainConfig, path: Path) -> None:
    from safetensors.torch import load_file

    sd = load_file(str(path))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise ValueError(f"Beklenmeyen ağırlık anahtarları: {unexpected[:3]}")
    if cfg.peft == "none":
        real_missing = [m for m in missing if not m.endswith("position_ids")]
        if real_missing:
            raise ValueError(f"Eksik ağırlık anahtarları: {real_missing[:3]}")
    else:
        need = {n for n, p in model.named_parameters() if p.requires_grad}
        lost = need - set(sd)
        if lost:
            raise ValueError(f"Bağdaştırıcı/başlık ağırlıkları eksik: {sorted(lost)[:3]}")
