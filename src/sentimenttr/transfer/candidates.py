"""G57 aday kayıt defteri: **en çok üç birincil aday** + koşullu tek doğrulama koşusu.

Seçim, kurtarılan G37 sonuçlarına (11 tam + 54 pilot koşu; hiçbiri T02'yi güvenilir biçimde geçmedi) ve G56 kök neden
analizine dayanır: kayıp/örnekleme/eşik ailesi tükenmiştir; kalan kaldıraçlar (i) **farklı ve daha büyük ön eğitim
bilgisi** ve (ii) **alan/görev uyarlaması** ve (iii) T02 ile **hata çeşitliliği** üzerinden füzyondur.

Tüm adaylarda ortak (kontrollü) tarif: T02 sınıf ağırlıklı CE (p = 0,5, yalnız fit sayımları) + çoklu örnek dropout
başlığı (G37-E03: tam eğitimde en yüksek val Macro-F1 ve Nötr F1 kazancı; maliyeti yalnız başlıkta) + çapraz uydurulmuş
ofsetli dev skoruyla kontrol noktası seçimi (G56 §14.0).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any

LORA_TARGETS_QWEN = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LICENSES_OK = {"apache-2.0", "mit"}


@dataclass(frozen=True)
class TrainConfig:
    run_id: str
    candidate: str
    title: str
    model_id: str
    kind: str                       # encoder | decoder | tiny-encoder | tiny-decoder
    text_view: str = "text"         # text (küçük harf, T02 ile aynı) | cased_masked (özgün harf düzeni)
    max_len: int = 72               # 0 → uygunluk aşamasında fit'in %99 yüzdeliğinden (≤ max_len_cap)
    max_len_cap: int = 128
    batch_size: int = 32
    grad_accum: int = 1             # mikro-parti sayısı; etkin parti = batch_size × grad_accum
    lr: float = 2e-5
    head_lr: float = 1e-4
    weight_decay: float = 0.01
    layer_decay: float = 1.0        # katman bazlı LR azaltımı (yalnız tam ince ayarlı kodlayıcı)
    warmup_ratio: float = 0.06
    epochs: float = 3.0             # üst sınır; süre üst sınırı adım sayısını ayrıca kısıtlar
    evals: int = 6                  # koşu başına sabit değerlendirme sayısı (karşılaştırılabilirlik)
    patience: int = 3               # değerlendirme cinsinden
    class_weight_power: float = 0.5
    msd_samples: int = 5
    head_dropout: float = 0.3
    pooling: str = "cls"            # cls | last (kod çözücü: son gerçek belirteç)
    peft: str = "none"              # none | lora | qlora
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = ()
    grad_checkpointing: bool = False
    precision: str = "auto"         # auto | fp16 | bf16 | fp32
    init_from: str | None = None    # TAPT çıktısı gibi yerel başlangıç ağırlıkları
    seed: int = 42
    time_cap_min: float = 30.0
    tapt_minutes: float = 0.0       # > 0 ise ince ayardan önce yalnız-fit TAPT
    tapt_add_emoji: bool = True
    revision: str | None = None     # indirme anında çözülen commit SHA'sı kaydedilir

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["lora_targets"] = list(self.lora_targets)
        return d


# imzaya girmeyen alanlar (süre üst sınırı yalnız planı etkiler; plan kontrol noktasında saklanır)
NON_SIGNATURE = {"time_cap_min", "title", "tapt_minutes"}


def signature(cfg: TrainConfig, data_fp: str, extra: dict[str, Any] | None = None) -> str:
    relevant = {k: v for k, v in sorted(cfg.to_dict().items()) if k not in NON_SIGNATURE}
    payload = json.dumps({"config": relevant, "data": data_fp, **(extra or {})}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


# --------------------------------------------------------------------------------------------- birincil adaylar

K1 = TrainConfig(
    run_id="K1", candidate="K1", title="Qwen3-1.7B-Base + LoRA (kod çözücü, son belirteç havuzlama)",
    model_id="Qwen/Qwen3-1.7B-Base", kind="decoder", text_view="cased_masked", max_len=0, max_len_cap=128,
    batch_size=16, grad_accum=2, lr=2e-4, head_lr=2e-4, weight_decay=0.0, warmup_ratio=0.06, epochs=2.0,
    pooling="last", peft="lora", lora_r=16, lora_alpha=32, lora_dropout=0.05, lora_targets=tuple(LORA_TARGETS_QWEN),
    grad_checkpointing=True, time_cap_min=50.0)
K1_FALLBACK = replace(K1, run_id="K1b", candidate="K1", model_id="Qwen/Qwen3-0.6B-Base",
                      title="Qwen3-0.6B-Base + LoRA (K1 yedeği: 1.7B uygunsuzsa)", batch_size=32, grad_accum=1,
                      time_cap_min=35.0)
K2 = TrainConfig(
    run_id="K2", candidate="K2", title="BERTurk + yalnız-fit TAPT (+[UNK] emoji belirteçleri) → T02 tarifi",
    model_id="dbmdz/bert-base-turkish-cased", kind="encoder", text_view="text", max_len=72, batch_size=32,
    lr=2e-5, head_lr=1e-4, warmup_ratio=0.06, epochs=3.0, pooling="cls", time_cap_min=22.0, tapt_minutes=8.0)
K3 = TrainConfig(
    run_id="K3", candidate="K3", title="XLM-RoBERTa large tam ince ayar + katman bazlı LR azaltımı 0,9",
    model_id="FacebookAI/xlm-roberta-large", kind="encoder", text_view="cased_masked", max_len=0, max_len_cap=128,
    batch_size=32, lr=1e-5, head_lr=1e-4, layer_decay=0.9, warmup_ratio=0.10, epochs=2.0, pooling="cls",
    time_cap_min=45.0)

PRIMARY = {"K1": K1, "K2": K2, "K3": K3}
FALLBACKS = {"K1": [K1_FALLBACK]}

# --------------------------------------------------------------------------------------------- profiller

PROFILES: dict[str, dict[str, Any]] = {
    "SMOKE_TEST": {"order": ["S1", "S2"], "confirm": False,
                   "aciklama": "Boru hattı denetimi (küçük rastgele modeller; skorlar anlamsız)."},
    "FAST_RESEARCH": {"order": ["K1", "K2"], "confirm": False, "caps": {"K1": 40.0, "K2": 20.0},
                      "tapt": {"K2": 6.0},
                      "aciklama": "90 dk: kod çözücü LoRA + TAPT'li BERTurk; füzyon; doğrulama koşusu yok."},
    "FINAL_RESEARCH": {"order": ["K1", "K2", "K3"], "confirm": True,
                       "aciklama": "180 dk: üç birincil aday + koşullu tek doğrulama tohumu + füzyon."},
}

CONTINUE_RULE = {
    "dev_gain_vs_t02": 0.010,
    "aciklama": ("Doğrulama (ikinci tohum) koşusu yalnız: adayın çapraz uydurulmuş ofsetli dev Macro-F1'i T02'ninkinden "
                 "≥ +0,010 yüksekse VEYA T02 ile dev füzyonu ≥ +0,010 kazandırıyorsa VE kalan bütçe adayın ölçülmüş "
                 "süresini + rezervi karşılıyorsa. +0,010 eşiği G56'da ölçülen eşleştirilmiş dev SH'sinin (≈0,007) "
                 "yaklaşık 1,5 katıdır; daha küçük farklar gürültüden ayrılamaz."),
}


def smoke_configs() -> dict[str, TrainConfig]:
    """İndirmesiz küçük rastgele modeller (yalnız boru hattı denetimi)."""
    s1 = TrainConfig(run_id="S1", candidate="S1", title="duman: küçük kodlayıcı + TAPT", model_id="tiny-bert",
                     kind="tiny-encoder", max_len=32, batch_size=8, grad_accum=2, lr=1e-3, head_lr=1e-3, epochs=1.0,
                     evals=3, time_cap_min=3.0, tapt_minutes=0.3)
    s2 = TrainConfig(run_id="S2", candidate="S2", title="duman: küçük kod çözücü + LoRA", model_id="tiny-qwen3",
                     kind="tiny-decoder", text_view="cased_masked", max_len=0, max_len_cap=40, batch_size=8,
                     grad_accum=2, lr=1e-3, head_lr=1e-3, epochs=1.0, evals=3, pooling="last", peft="lora", lora_r=4,
                     lora_alpha=8, lora_targets=tuple(LORA_TARGETS_QWEN), grad_checkpointing=True, time_cap_min=3.0)
    return {"S1": s1, "S2": s2}


def config_for(profile: str, cid: str) -> TrainConfig:
    if profile == "SMOKE_TEST":
        return smoke_configs()[cid]
    cfg = PRIMARY[cid]
    p = PROFILES.get(profile, {})
    if cid in p.get("caps", {}):
        cfg = replace(cfg, time_cap_min=p["caps"][cid])
    if cid in p.get("tapt", {}):
        cfg = replace(cfg, tapt_minutes=p["tapt"][cid])
    return cfg


# --------------------------------------------------------------------------------------------- gerekçeler

RATIONALE = {
    "K1": ("Tek gerçekten denenmemiş bilgi kaynağı: 36T belirteç, 119 dil (Türkçe dahil) ön eğitimli kod çözücü. G37'de "
           "altı farklı ~110M kodlayıcı (BERTurk 32k/128k, ELECTRA, TabiBERT, Cosmos, XLM-R base) gürültü bandında kaldı; "
           "G56'da hataların %70–77'si modeller arasında ortaktı. LoRA burada bellek değil **olanak** sağlar: 1,7B modeli "
           "T4'te eğitilebilir kılar. Sınıflandırma serbest metin üretimiyle değil, son belirteç temsili üzerindeki "
           "doğrusal başlıkla yapılır. Lisans Apache-2.0. Uygunsuzsa (fp16 kararsızlığı / düşük verim) 0.6B'ye düşülür."),
    "K2": ("Gururangan vd. (2020): görev metinleriyle kısa MLM (TAPT) küçük görev verisinde tutarlı kazanç verir. Mevcut "
           "T02 tarifini korur → T02/A00 ile temiz ablasyon. G56'da 253 emojiden 190'ının (👎 😡 😐 dahil) [UNK] olduğu "
           "ölçüldü; yeni belirteçlerin gömmeleri yalnız TAPT'ta öğrenilebilir. En ucuz aday (≈20 dk)."),
    "K3": ("Doğrulanmış en güçlü çok dilli kodlayıcı (CC-100, 560M, MIT). Literatürde Türkçede BERTurk ile yaklaşık "
           "başabaş (SindBERT/OffensEval-TR); beklenen kazanç **füzyon çeşitliliğidir**, tek başına üstünlük değil. "
           "Yalnız FINAL_RESEARCH'te ve bütçe yeterliyse."),
}

REJECTED = [
    ("Kayıp/örnekleme/eşik varyantları (focal, LDAM, CB, SCE, GCE, Balanced Softmax, DRW, 50/25/25…tam denge)",
     "G37'de 54 pilot + 11 tam koşu; hiçbiri T02'yi güvenilir geçmedi (Holm p = 1,0)."),
    ("Agresif azınlık çoğaltma", "Nötr bilgi miktarını artırmaz; aynı 3.249 kayıt 12–21× tekrarlanır (G56 §4)."),
    ("SupCon / iki aşamalı temsil öğrenimi (H01–H04)", "G37 pilotlarında kazanç yok; G56'da Nötr siluet val'de −0,20."),
    ("Donmuş temsil üzerinde cRT, kNN, Nötr uzmanı, güvenilirlik ağırlığı", "G56'da 9 yöntem T02'yi geçemedi."),
    ("Çok sınıflı-prototip başlıklar", "Donmuş temsil analizinde (G56) yerel komşuluk zaten Olumlu baskın; ek kanıt yok."),
    ("R3F/SMART/R-Drop/SAM", "≈2× ileri geçiş; G37-E04 R-Drop +0,003 (GA 0'ı içeriyor). Bütçe başına getirisi düşük."),
    ("Serbest metin üreterek sınıflandırma / istemle LLM", "Karakaş & Şimşek (2026): Türkçe 3 sınıfta istemle LLM'ler "
     "ince ayarlı BERTurk'ün gerisinde, Nötr'ü kutuplara itiyor. Yalnız sınıflandırma başlıklı LoRA kullanılır."),
    ("3B+ kod çözücüler / QLoRA zorunlu kullanım", "T4'te 3B için ölçülen verim 180 dk'da < 1 epok olur; QLoRA bellek "
     "kazandırır ama T4'te yavaşlatır. 1.7B fp16 LoRA belleğe sığdığından QLoRA yalnız OOM yedeğidir."),
    ("Uzun DAPT / sıfırdan dil modeli", "Bütçe dışı; TAPT 6–8 dk ile sınırlıdır."),
    ("Dış etiketli veri, sentetik/geri çeviri, LLM etiketleri, yeniden etiketleme", "Bilimsel bütünlük ve proje kuralları."),
]
