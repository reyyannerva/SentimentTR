r"""Tek kodlayıcı + yapılandırılabilir başlıklar.

Havuzlama (``pooling``):

* ``pooler`` — BERT ``pooler_output`` (tanh(W·h_[CLS])). ``BertForSequenceClassification`` (T02) ile aynıdır;
  kodlayıcıda havuzlayıcı yoksa (ELECTRA, ModernBERT) otomatik olarak ``cls``'ye düşer ve bu kaydedilir.
* ``cls`` — son katman [CLS] gizli durumu; ``mean`` — maske ağırlıklı ortalama.

Duygu başlığı (``head``):

| Başlık | Çıktı | 3 sınıf log-olasılığı |
|---|---|---|
| ``three_class`` | 3 logit | log softmax |
| ``cosine`` | :math:`s\cdot\cos(h, W_c)` (LDAM için) | log softmax |
| ``hierarchical`` | 2 aşama logiti | ``research.heads.hierarchical_log_proba`` (yumuşak birleşim) |
| ``ovr`` | 3 bağımsız ikili uzman | :math:`\log \sigma(z_c) - \log\sum_k \sigma(z_k)` |
| ``stars_only`` | yalnız 5 yıldız başlığı | :math:`\log[P(1)+P(2),\ P(3),\ P(4)+P(5)]` |

Yardımcı başlıklar: yıldız (``star_head``: ce5 | coral | corn | ldl), karşıtsal izdüşüm (``proj_dim``), belirsizlik
tabanlı görev ağırlığı parametreleri (``uncertainty_weighting``). Çoklu örnek dropout (``msd_samples``, Inoue 2019):
eğitimde başlık S farklı dropout maskesiyle uygulanır ve kayıplar ortalanır; çıkarımda tek, dropout'suz geçiş.
**Yıldız değeri hiçbir koşulda girdi değildir** — yalnızca eğitim hedefidir.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

HEADS = ("three_class", "cosine", "hierarchical", "ovr", "stars_only")
POOLINGS = ("pooler", "cls", "mean")


@dataclass
class ModelSpec:
    model_id: str
    model_revision: str | None = None
    head: str = "three_class"
    hierarchy: str = "pos_first"
    star_head: str = "none"
    pooling: str = "pooler"
    dropout: float = 0.1
    head_dropout: float | None = None
    msd_samples: int = 1
    proj_dim: int = 0
    cosine_scale: float = 30.0
    uncertainty_weighting: bool = False
    tiny_vocab_size: int | None = None      # yalnız yerel duman testi: indirmesiz küçük rastgele BERT

    def to_dict(self):
        return asdict(self)


def build_encoder(spec: ModelSpec):
    from transformers import AutoConfig, AutoModel, BertConfig, BertModel

    if spec.tiny_vocab_size:
        cfg = BertConfig(vocab_size=spec.tiny_vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=160, hidden_dropout_prob=spec.dropout,
                         attention_probs_dropout_prob=spec.dropout)
        return BertModel(cfg), "yerel-rastgele"
    kw = {"revision": spec.model_revision} if spec.model_revision else {}
    cfg = AutoConfig.from_pretrained(spec.model_id, **kw)
    for attr in ("hidden_dropout_prob", "attention_probs_dropout_prob"):
        if hasattr(cfg, attr):
            setattr(cfg, attr, spec.dropout)
    # ModernBERT (TabiBERT) dropout adları farklıdır (embedding/mlp/attention_dropout); varsayılanlar korunur,
    # başlık dropout'u ``head_dropout``/``dropout`` ile ayrıca uygulanır.
    enc = AutoModel.from_pretrained(spec.model_id, config=cfg, **kw)
    revision = spec.model_revision or getattr(cfg, "_commit_hash", None) or "çözülemedi"
    return enc, revision


def build_model(spec: ModelSpec):
    """(model, çözülen sürüm) döndürür."""
    import torch
    from torch import nn

    from sentimenttr.research.heads import build_coral_head

    if spec.head not in HEADS:
        raise ValueError(f"Bilinmeyen başlık {spec.head}")
    if spec.head == "stars_only" and spec.star_head == "none":
        raise ValueError("stars_only bir yıldız başlığı (ce5/coral/corn/ldl) gerektirir")
    encoder, revision = build_encoder(spec)

    class CosineHead(nn.Module):
        def __init__(self, hidden, k, scale):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(k, hidden).normal_(0, 0.02))
            self.scale = scale

        def forward(self, x):
            return self.scale * nn.functional.normalize(x.float(), dim=-1) @ nn.functional.normalize(self.weight.float(), dim=-1).T

    class ResearchModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.spec = spec
            self.encoder = encoder
            hidden = encoder.config.hidden_size
            self.has_pooler = getattr(encoder, "pooler", None) is not None
            self.pooling = spec.pooling if (spec.pooling != "pooler" or self.has_pooler) else "cls"
            self.dropout = nn.Dropout(spec.head_dropout if spec.head_dropout is not None else spec.dropout)
            n3 = {"three_class": 3, "cosine": 3, "hierarchical": 2, "ovr": 3, "stars_only": 0}[spec.head]
            if spec.head == "cosine":
                self.head3 = CosineHead(hidden, 3, spec.cosine_scale)
            elif n3:
                self.head3 = nn.Linear(hidden, n3)
            else:
                self.head3 = None
            self.head5 = None
            if spec.star_head in ("ce5", "ldl"):
                self.head5 = nn.Linear(hidden, 5)
            elif spec.star_head == "corn":
                self.head5 = nn.Linear(hidden, 4)
            elif spec.star_head == "coral":
                self.head5 = build_coral_head(hidden)
            self.proj = (nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, spec.proj_dim))
                         if spec.proj_dim else None)
            self.log_vars = nn.Parameter(torch.zeros(2)) if spec.uncertainty_weighting else None
            for m in [self.head3, self.head5, self.proj]:
                if m is None:
                    continue
                for sub in m.modules():
                    if isinstance(sub, nn.Linear):       # BERT ile aynı başlatma (N(0, 0,02), yanlılık 0)
                        nn.init.normal_(sub.weight, 0.0, 0.02)
                        if sub.bias is not None:
                            nn.init.zeros_(sub.bias)

        def pool(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            if self.pooling == "pooler":
                return out.pooler_output
            h = out.last_hidden_state
            if self.pooling == "cls":
                return h[:, 0]
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            return (h * m).sum(1) / m.sum(1).clamp_min(1.0)

        def forward(self, input_ids, attention_mask):
            """dict: out3 (S×B×K3 veya None), out5 (S×B×K5 veya None), pooled (B×H), proj (B×P veya None).
            S = eğitimde ``msd_samples``, değerlendirmede 1."""
            pooled = self.pool(input_ids, attention_mask)
            s = spec.msd_samples if self.training else 1
            drops = [self.dropout(pooled) for _ in range(s)]
            out3 = torch.stack([self.head3(d) for d in drops]) if self.head3 is not None else None
            out5 = torch.stack([self.head5(d) for d in drops]) if self.head5 is not None else None
            proj = self.proj(pooled) if self.proj is not None else None
            return {"out3": out3, "out5": out5, "pooled": pooled, "proj": proj}

    return ResearchModel(), revision


def log_proba3(spec: ModelSpec, out3, p5=None):
    """Başlık çıktısından geçerli 3 sınıf log-olasılığı (torch)."""
    import torch
    import torch.nn.functional as F  # noqa: N812

    from sentimenttr.lab.objectives import ovr_log_proba, stars_to_three
    from sentimenttr.research.heads import hierarchical_log_proba

    if spec.head == "stars_only":
        return torch.log(stars_to_three(p5).clamp_min(1e-12))
    if spec.head == "hierarchical":
        return hierarchical_log_proba(out3, spec.hierarchy)
    if spec.head == "ovr":
        return ovr_log_proba(out3)
    return F.log_softmax(out3.float(), -1)


def parameter_groups(model, lr: float, weight_decay: float, layer_decay: float = 1.0, head_lr_mult: float = 1.0,
                     freeze_embeddings: bool = False, freeze_layers: int = 0):
    """AdamW grupları: ağırlık azaltımı ayrımı (bias/LayerNorm hariç), katman bazlı LR azaltımı (LLRD;
    Sun vd. 2019), başlık LR çarpanı, isteğe bağlı gömme/alt katman dondurma."""
    import re

    layer_re = re.compile(r"\.layers?\.(\d+)\.")
    named = list(model.named_parameters())
    depths = [int(m.group(1)) for n, _ in named if (m := layer_re.search(n)) and n.startswith("encoder.")]
    n_layers = (max(depths) + 1) if depths else 0
    groups: dict[tuple[float, float], list] = {}
    frozen = 0
    for name, p in named:
        if name.startswith("encoder."):
            m = layer_re.search(name)
            if m:
                depth = int(m.group(1)) + 1
            elif "embed" in name:
                depth = 0
            else:
                depth = n_layers + 1           # havuzlayıcı / son norm
            if (freeze_embeddings and depth == 0) or (0 < depth <= freeze_layers):
                p.requires_grad = False
                frozen += p.numel()
                continue
            group_lr = lr * layer_decay ** (n_layers + 1 - depth)
        else:
            group_lr = lr * head_lr_mult
        no_decay = name.endswith("bias") or "norm" in name.lower() or name.endswith("log_vars")
        key = (group_lr, 0.0 if no_decay else weight_decay)
        groups.setdefault(key, []).append(p)
    return [{"params": ps, "lr": l, "weight_decay": wd} for (l, wd), ps in groups.items()], frozen


class EMA:
    """Ağırlıkların üstel hareketli ortalaması (yalnız eğitilebilir parametreler; değerlendirmede takas edilir)."""

    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadow = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad}
        self.backup = None

    def update(self, model):
        import torch

        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in self.shadow:
                    self.shadow[n].mul_(self.decay).add_(p.detach().float(), alpha=1 - self.decay)

    def swap_in(self, model):
        self.backup = {n: p.detach().clone() for n, p in model.named_parameters() if n in self.shadow}
        for n, p in model.named_parameters():
            if n in self.shadow:
                p.data.copy_(self.shadow[n].to(p.dtype))

    def swap_out(self, model):
        for n, p in model.named_parameters():
            if self.backup and n in self.backup:
                p.data.copy_(self.backup[n])
        self.backup = None
