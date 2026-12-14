"""G37 deney kayıt defteri, çalışma profilleri ve aşama planlayıcısı.

Her deney, kontrollü referans **A00**'dan (T02 tarifi, G37 eğiticisinde) yalnızca açıkça yazılan alanlarda farklıdır;
böylece her adayın tek değişen faktörü tablodan okunur. Aşamalar:

1. **pilot** — tabakalı %35 fit alt kümesi (tohumdan bağımsız, sabit), tüm pilotlarda **aynı optimizer adım sayısı**
   (2 alt-küme epoğu eşdeğeri). Pilot skorları yalnızca pilotlar arasında sıralanır; tam eğitimle karşılaştırılmaz.
2. **full** — pilotta dev Macro-F1'e göre ilk k aday (aile başına en çok 2) + A00, tam fit, 3 epok eşdeğeri adım.
3. **combo** (ablasyon / kontrollü birleşim) — tam eğitimde A00'ı dev'de ≥ +0,005 geçen ve hiçbir sınıfta dev F1'i
   0,02'den fazla düşürmeyen **farklı faktör** kazananlarının artımlı birleşimi.
4. **seed** — en iyi aday ve A00 için ek tohumlar (eşleştirilmiş).

Seçim, terfi ve aşama kararları yalnızca **dev** ile verilir; validation yalnızca raporlanır ve önceden kayıtlı
ölçütlerle (``metrics.promotion_check``) en sonda bir kez kullanılır.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any

BERTURK = "dbmdz/bert-base-turkish-cased"
BERTURK_REV = "b6e1de16c983e0f2c70664591ea3f22810072608"
FIT_RECORDS = 66968
PILOT_FRACTION = 0.35


@dataclass
class RunConfig:
    experiment_id: str
    family: str = "A"
    description: str = ""
    hypothesis: str = ""
    # veri ve girdi
    text_view: str = "clean_lower"
    max_len: int = 72
    train_fraction: float = 1.0
    epochs: float = 3.0                 # adım bütçesi = epochs × ceil(N_fit / batch)
    # kodlayıcı ve başlık
    model_id: str = BERTURK
    model_revision: str | None = BERTURK_REV
    head: str = "three_class"
    hierarchy: str = "pos_first"
    star_head: str = "none"
    pooling: str = "pooler"
    dropout: float = 0.1
    head_dropout: float | None = None
    msd_samples: int = 1
    cosine_scale: float = 30.0
    # sınıflandırma kaybı
    loss: str = "ce"
    focal_gamma: float = 2.0
    la_tau: float = 1.0
    smoothing: float = 0.1
    gce_q: float = 0.7
    sce_alpha: float = 1.0
    sce_beta: float = 0.5
    ldam_max_margin: float = 0.5
    class_weighting: str = "power"       # none | power | effective_number
    class_weight_power: float = 0.5
    cb_beta: float = 0.9999
    drw_start: float | None = None       # sınıf ağırlıkları bu adım oranından sonra açılır (DRW)
    # dengeleme (yalnız fit)
    balance_method: str = "none"
    balance_target: list | None = None
    balance_alpha: float = 1.0
    balance_defer_epochs: int = 0
    # yıldız / çok görevli
    aux_weight: float = 0.5
    task_weighting: str = "fixed"        # fixed | uncertainty
    consistency_weight: float = 0.0
    ldl_sigma: float = 0.75
    star_class_weight_power: float = 0.5
    # karşıtsal
    supcon_weight: float = 0.0
    supcon_tau: float = 0.1
    supcon_far_weight: float = 1.0
    supcon_only_epochs: float = 0.0
    proj_dim: int = 0
    # gürültü
    noise_mode: str = "none"             # none | soft_group | oof_downweight | oof_soft | cartography_downweight | curriculum
    noise_weight: float = 0.5
    noise_lambda: float = 1.0
    cartography_source: str = "A00"
    # düzenlileştirme ve optimizasyon
    rdrop_alpha: float = 0.0
    learning_rate: float = 2e-5
    head_lr_mult: float = 1.0
    layer_decay: float = 1.0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    scheduler: str = "linear"
    batch_size: int = 32
    grad_accum: int = 1
    max_grad_norm: float = 1.0
    ema_decay: float = 0.0
    head_warmup_steps: int = 0
    freeze_layers: int = 0
    evals_per_epoch: int = 2
    patience: int = 2
    seed: int = 42
    precision: str = "auto"
    # imzaya girmeyenler
    stage: str = "full"
    profile: str = ""
    keep_weights: bool = True
    monitor_size: int = 5000
    eval_batch_size: int = 128
    checkpoint_minutes: float = 15.0
    log_every: int = 100
    notes: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunConfig":
        known = {f.name for f in fields(cls)}
        bad = set(d) - known
        if bad:
            raise ValueError(f"Bilinmeyen alanlar: {sorted(bad)}")
        return cls(**d)


NON_SIGNATURE = frozenset({"stage", "profile", "keep_weights", "monitor_size", "eval_batch_size", "checkpoint_minutes",
                           "log_every", "notes", "description", "hypothesis", "family", "grad_accum"})
# grad_accum imzada değildir: partiler etkin parti boyuyla kurulur, mikro-partilere bölünür (OOM kurtarması sonucu
# yalnızca sayısal yuvarlama düzeyinde değiştirir).

VALID = {
    "text_view": {"clean_lower", "cased_masked", "classic_aggressive", "normalized_repeats"},
    "head": {"three_class", "cosine", "hierarchical", "ovr", "stars_only"},
    "hierarchy": {"pos_first", "neu_first"},
    "star_head": {"none", "ce5", "coral", "corn", "ldl"},
    "pooling": {"pooler", "cls", "mean"},
    "loss": {"ce", "focal", "balanced_softmax", "logit_adjusted", "ldam", "label_smoothing", "ordinal_smoothing", "gce",
             "sce", "soft_target"},
    "class_weighting": {"none", "power", "effective_number"},
    "balance_method": {"none", "hybrid", "oversample", "undersample", "weighted_random", "class_aware"},
    "task_weighting": {"fixed", "uncertainty"},
    "noise_mode": {"none", "soft_group", "oof_downweight", "oof_soft", "cartography_downweight", "curriculum"},
    "scheduler": {"linear", "cosine"},
    "precision": {"auto", "fp16", "bf16", "fp32"},
    "stage": {"pilot", "full", "combo", "seed", "smoke", "custom"},
}


def validate(c: RunConfig) -> list[str]:
    e = [f"{k}='{getattr(c, k)}' geçersiz" for k, ok in VALID.items() if getattr(c, k) not in ok]
    if not 0 < c.train_fraction <= 1:
        e.append("train_fraction (0,1]")
    if c.loss == "ldam" and c.head != "cosine":
        e.append("LDAM kosinüs başlık ister (head='cosine')")
    if c.head == "cosine" and c.loss not in {"ldam", "ce"}:
        e.append("kosinüs başlık yalnız ldam/ce ile")
    if c.head in {"hierarchical", "ovr"} and (c.loss != "ce" or c.noise_mode != "none" or c.class_weighting != "none"):
        e.append("hiyerarşik/OvR başlık kendi (ağırlıksız) ikili kaybını kullanır: loss='ce', class_weighting='none', "
                 "gürültü modu yok — aksi hâlde ayar sessizce yok sayılırdı")
    if c.head == "stars_only" and c.star_head == "none":
        e.append("stars_only bir yıldız başlığı ister")
    if c.task_weighting == "uncertainty" and c.star_head == "none":
        e.append("belirsizlik ağırlığı yardımcı görev ister")
    if c.consistency_weight > 0 and (c.star_head == "none" or c.head == "stars_only"):
        e.append("tutarlılık kaybı hem duygu hem yıldız başlığı ister")
    if c.supcon_weight > 0 and c.proj_dim <= 0:
        e.append("SupCon için proj_dim > 0")
    if c.loss == "soft_target" and c.noise_mode not in {"soft_group", "oof_soft"}:
        e.append("soft_target kaybı soft_group/oof_soft gürültü modu ister")
    if c.noise_mode in {"soft_group", "oof_soft"} and c.loss != "soft_target":
        e.append("yumuşak hedef modları loss='soft_target' ister")
    strong = c.balance_method != "none" and (
        (c.balance_target is not None and min(c.balance_target) / max(c.balance_target) > 0.2) or c.balance_alpha < 0.75)
    reweighted = c.class_weighting != "none" or c.loss in {"balanced_softmax", "logit_adjusted", "ldam"}
    if strong and reweighted and not c.notes.get("allow_double_rebalancing"):
        e.append("güçlü örnekleme + sınıf ağırlığı/önsel düzeltmesi aşırı düzeltme yaratır")
    if c.batch_size % c.grad_accum:
        e.append("batch_size, grad_accum'a tam bölünmeli")
    if c.max_len > 512 or c.max_len < 8:
        e.append("max_len aralık dışı")
    return e


# ------------------------------------------------------------------------------------------------------ kayıt defteri

ENC = {
    "berturk128k": ("dbmdz/bert-base-turkish-128k-cased", None),
    "electra": ("dbmdz/electra-base-turkish-cased-discriminator", None),
    "tabibert": ("boun-tabilab/TabiBERT", None),
    "cosmos": ("ytu-ce-cosmos/turkish-base-bert-uncased", None),
    "xlmr": ("FacebookAI/xlm-roberta-base", None),
}

ENCODER_CARDS = [
    {"aday": "BERTurk 32k cased (T02)", "hf": BERTURK, "param_m": 110, "sözlük": 32000, "lisans": "MIT",
     "ön_eğitim": "35 GB Türkçe (OSCAR, Wikipedia, OPUS vb.)", "not": "Referans; sürüm sabit"},
    {"aday": "BERTurk 128k cased", "hf": ENC["berturk128k"][0], "param_m": 184, "sözlük": 128000, "lisans": "MIT",
     "ön_eğitim": "aynı korpus, daha büyük sözlük", "not": "Daha az alt sözcük bölünmesi; gömme katmanı büyük"},
    {"aday": "Türkçe ELECTRA base", "hf": ENC["electra"][0], "param_m": 110, "sözlük": 32000, "lisans": "MIT",
     "ön_eğitim": "ELECTRA ayırt edici (replaced token detection)", "not": "Farklı ön eğitim hedefi → topluluk çeşitliliği"},
    {"aday": "TabiBERT (ModernBERT)", "hf": ENC["tabibert"][0], "param_m": 149, "sözlük": 50176, "lisans": "Apache-2.0",
     "ön_eğitim": "1T token, 86,6 milyar tokenlık çok alanlı Türkçe korpus; 8192 bağlam", "not": "transformers ≥ 4.48; RoPE, GeGLU"},
    {"aday": "YTÜ Cosmos BERT base uncased", "hf": ENC["cosmos"][0], "param_m": 110, "sözlük": 32000, "lisans": "MIT (model kartı)",
     "ön_eğitim": "taranmış Türkçe veri (Kesgin vd. 2023)", "not": "Uncased: clean_lower girdisiyle doğal uyum"},
    {"aday": "XLM-RoBERTa base", "hf": ENC["xlmr"][0], "param_m": 278, "sözlük": 250002, "lisans": "MIT",
     "ön_eğitim": "CC-100, 100 dil", "not": "Çok dilli; yavaş, büyük; düşük öncelik"},
]


def _e(eid: str, family: str, priority: int, description: str, hypothesis: str = "", **kw) -> dict[str, Any]:
    cfg = RunConfig(experiment_id=eid, family=family, description=description, hypothesis=hypothesis, **kw)
    return {"config": cfg, "priority": priority}


SOFT = dict(class_weighting="none", loss="ce")   # örnekleme deneylerinde çift düzeltme yok

REGISTRY: list[dict[str, Any]] = [
    _e("A00", "A", 1, "Kontrollü referans: T02 tarifi (BERTurk cased, ağırlıklı CE p=0,5, 72 token, 3 epok)", "Referans"),
    # P — ön işleme ablasyonu
    _e("P01", "P", 1, "Girdi: özgün harf düzeni (cased_masked)", "H1", text_view="cased_masked"),
    _e("P02", "P", 3, "Girdi: klasik agresif temizlik (noktalama/emoji/rakam yok)", "H1", text_view="classic_aggressive"),
    _e("P03", "P", 3, "Girdi: cased + karakter tekrarı normalizasyonu", "H1", text_view="normalized_repeats"),
    # B — eğitim-içi dengeleme (sınıf ağırlığı kapalı)
    _e("B01", "B", 2, "Hibrit örnekleme 70/15/15 (≈ karekök)", "H2", balance_method="hybrid", balance_target=[0.15, 0.15, 0.70], **SOFT),
    _e("B02", "B", 2, "Hibrit örnekleme 60/20/20", "H2", balance_method="hybrid", balance_target=[0.20, 0.20, 0.60], **SOFT),
    _e("B03", "B", 3, "Hibrit örnekleme 50/25/25", "H2", balance_method="hybrid", balance_target=[0.25, 0.25, 0.50], **SOFT),
    _e("B04", "B", 4, "Hibrit tam denge (keşif)", "H2", balance_method="hybrid", balance_target=[1, 1, 1], **SOFT),
    _e("B05", "B", 2, "Sınıf-farkında parti 60/20/20", "H2", balance_method="class_aware", balance_target=[0.20, 0.20, 0.60], **SOFT),
    _e("B06", "B", 3, "Ertelenmiş örnekleme (DRS): 1. epok özgün, sonra 60/20/20", "H2",
       balance_method="hybrid", balance_target=[0.20, 0.20, 0.60], balance_defer_epochs=1, **SOFT),
    _e("B07", "B", 4, "Dönen alt örnekleme 60/20/20 (her epok farklı çoğunluk alt kümesi)", "H2",
       balance_method="undersample", balance_target=[0.20, 0.20, 0.60], **SOFT),
    _e("B08", "B", 4, "Azınlık çoğaltma 70/15/15", "H2", balance_method="oversample", balance_target=[0.15, 0.15, 0.70], **SOFT),
    _e("B09", "B", 4, "WeightedRandomSampler 70/15/15", "H2", balance_method="weighted_random", balance_target=[0.15, 0.15, 0.70], **SOFT),
    # C — kayıplar
    _e("C01", "C", 3, "Ağırlıksız CE (T01 tarifi; ağırlığın etkisi)", "H3", class_weighting="none"),
    _e("C02", "C", 1, "Balanced Softmax (önsel düzeltmeli, ağırlıksız)", "H3", loss="balanced_softmax", class_weighting="none"),
    _e("C03", "C", 1, "LDAM-DRW (kosinüs başlık, s=30, m_max=0,5; ağırlık %67 adımdan sonra)", "H3",
       loss="ldam", head="cosine", class_weighting="effective_number", drw_start=0.67),
    _e("C04", "C", 2, "Focal γ=1 + T02 ağırlıkları", "H3", loss="focal", focal_gamma=1.0),
    _e("C05", "C", 3, "Class-Balanced CE β=0,9999", "H3", class_weighting="effective_number"),
    _e("C06", "C", 2, "Etiket yumuşatma ε=0,1 + T02 ağırlıkları", "H4", loss="label_smoothing"),
    _e("C07", "C", 3, "Ordinal komşu yumuşatma ε=0,1 + T02 ağırlıkları", "H4", loss="ordinal_smoothing"),
    _e("C08", "C", 2, "Symmetric CE (α=1, β=0,5) + T02 ağırlıkları", "H4", loss="sce"),
    _e("C09", "C", 4, "Generalized CE q=0,7 + T02 ağırlıkları", "H4", loss="gce"),
    _e("C10", "C", 3, "Ertelenmiş yeniden ağırlıklandırma (DRW): CE, ağırlıklar %67 adımdan sonra", "H3", drw_start=0.67),
    # D — kodlayıcılar
    _e("D01", "D", 2, "BERTurk 128k cased", "H5", model_id=ENC["berturk128k"][0], model_revision=None),
    _e("D02", "D", 2, "Türkçe ELECTRA base (LR 5e-5)", "H5", model_id=ENC["electra"][0], model_revision=None,
       learning_rate=5e-5, pooling="cls"),
    _e("D03", "D", 1, "TabiBERT (ModernBERT, Apache-2.0; LR 3e-5)", "H5", model_id=ENC["tabibert"][0], model_revision=None,
       learning_rate=3e-5, pooling="cls"),
    _e("D04", "D", 3, "YTÜ Cosmos BERT base uncased", "H5", model_id=ENC["cosmos"][0], model_revision=None),
    _e("D05", "D", 5, "XLM-RoBERTa base (çok dilli)", "H5", model_id=ENC["xlmr"][0], model_revision=None, pooling="cls"),
    # E — ince ayar ve düzenlileştirme
    _e("E01", "E", 2, "Katman bazlı LR azaltımı 0,9 + LR 3e-5", "H6", layer_decay=0.9, learning_rate=3e-5),
    _e("E02", "E", 2, "EMA (0,999) ağırlıklarla değerlendirme", "H6", ema_decay=0.999),
    _e("E03", "E", 3, "Çoklu örnek dropout ×5 (başlık dropout 0,3)", "H6", msd_samples=5, head_dropout=0.3),
    _e("E04", "E", 3, "R-Drop α=1 (≈2× hesap)", "H6", rdrop_alpha=1.0),
    _e("E05", "E", 3, "Dizi uzunluğu 128 (kesilme %0,7 → %0)", "H6", max_len=128),
    _e("E06", "E", 3, "LP-FT: ilk 300 adım yalnız başlık eğitilir", "H6", head_warmup_steps=300),
    _e("E07", "E", 2, "4 epok eşdeğeri + kosinüs (T02 dev F1 son adımda hâlâ en iyiydi)", "H6", epochs=4.0, scheduler="cosine"),
    _e("E08", "E", 4, "Dropout 0,2 + ağırlık azaltımı 0,05", "H6", dropout=0.2, weight_decay=0.05),
    # F — hiyerarşik ve uzman
    _e("F01", "F", 2, "Hiyerarşik yumuşak: Olumlu/değil → Olumsuz/Nötr (ağırlıksız ikili kayıplar)", "H7", head="hierarchical", hierarchy="pos_first", loss="ce", class_weighting="none"),
    _e("F02", "F", 3, "Hiyerarşik yumuşak: Nötr/değil → Olumlu/Olumsuz (Nötr uzmanı; ağırlıksız)", "H7", head="hierarchical", hierarchy="neu_first", loss="ce", class_weighting="none"),
    _e("F03", "F", 3, "Bire-karşı-hepsi uzmanlar (ortak kodlayıcı, 3 ikili başlık; ağırlıksız)", "H7", head="ovr", loss="ce", class_weighting="none"),
    # G — ordinal / çok görevli
    _e("G01", "G", 1, "Çok görevli CORN yıldız (λ=0,5)", "H8", star_head="corn"),
    _e("G02", "G", 2, "Çok görevli yıldız dağılımı öğrenmesi (Gauss σ=0,75)", "H8", star_head="ldl"),
    _e("G03", "G", 2, "Çok görevli CE5 + duygu–yıldız tutarlılığı (0,2) + belirsizlik ağırlığı", "H8",
       star_head="ce5", consistency_weight=0.2, task_weighting="uncertainty"),
    _e("G04", "G", 2, "Yalnız 5 yıldız (CE5) → 3 sınıf olasılık birleşimi", "H8", head="stars_only", star_head="ce5"),
    _e("G05", "G", 3, "Çok görevli CORAL (λ=0,5)", "H8", star_head="coral"),
    _e("G06", "G", 3, "Yalnız CORN yıldız → 3 sınıf birleşimi", "H8", head="stars_only", star_head="corn"),
    # H — denetimli karşıtsal
    _e("H01", "H", 2, "CE(ağırlıklı) + 0,1·SupCon (τ=0,1, grup-farkında)", "H9", supcon_weight=0.1, proj_dim=128),
    _e("H02", "H", 2, "SupCon + sınıf-farkında parti 60/20/20 (ağırlıksız CE)", "H9", supcon_weight=0.1, proj_dim=128,
       balance_method="class_aware", balance_target=[0.20, 0.20, 0.60], class_weighting="none"),
    _e("H03", "H", 3, "SupCon sıralı farkında (Olumsuz↔Olumlu negatif ağırlığı 2)", "H9", supcon_weight=0.1, proj_dim=128,
       supcon_far_weight=2.0),
    _e("H04", "H", 4, "İki aşamalı: 1. epok yalnız SupCon, sonra CE + SupCon", "H9", supcon_weight=0.1, proj_dim=128,
       supcon_only_epochs=1.0),
    # I — gürültüye dayanıklı (etiket değişmez, kayıt silinmez)
    _e("I01", "I", 1, "Ampirik grup yumuşak hedefi (λ=1; yalnız fit gruplarından)", "H10", noise_mode="soft_group", loss="soft_target"),
    _e("I02", "I", 3, "OOF şüpheli örnek ağırlığı 0,5 (sınıf içi)", "H10", noise_mode="oof_downweight", noise_weight=0.5),
    _e("I03", "I", 4, "OOF yumuşak hedef 0,8·özgün + 0,2·OOF", "H10", noise_mode="oof_soft", noise_lambda=0.2, loss="soft_target"),
    _e("I04", "I", 2, "Veri haritası: A00'ın 'zor' bölgesi ağırlık 0,5 (sınıf içi yüzdelik)", "H10",
       noise_mode="cartography_downweight", noise_weight=0.5),
    _e("I05", "I", 3, "Müfredat: OOF zorluğuna göre sınıf içi sıralı ağırlık 0,3→1 (ilk 1,5 epok)", "H10", noise_mode="curriculum",
       noise_weight=0.3),
]

PREVIOUS = [
    {"id": "G092-T01", "what": "BERTurk ağırlıksız CE", "result": "validation Macro-F1 0,671", "g37": "C01 kontrollü tekrarı"},
    {"id": "G092-T02", "what": "BERTurk ağırlıklı CE p=0,5 (dağıtımda)", "result": "val 0,6922 · test 0,6773", "g37": "A00 = aynı tarif"},
    {"id": "G092-T04", "what": "T02 + sözlüksel füzyon", "result": "seçilmedi", "g37": "J ailesinde klasik füzyon farklı (TF-IDF LR)"},
    {"id": "G21-R43/R44", "what": "T02 tarifi tohum 43/44 (CPU)", "result": "0,6918 / 0,6838; ort. 0,6893 ± 0,0047", "g37": "tekrar edilmez"},
    {"id": "G21-MT", "what": "CE3 + 0,5·CE5", "result": "0,6950; QWK 0,775", "g37": "tekrar edilmez; G01–G06 farklı ordinal kayıplar"},
    {"id": "G21-ENS", "what": "3 tohum ortalaması", "result": "0,6949 (GA 0'ı içeriyor)", "g37": "J ailesinde çeşitli kodlayıcılar"},
    {"id": "G21-PH / G32-C07", "what": "Sonradan ofset / logit ayarı", "result": "kazanç yok", "g37": "K ailesinde yeni adaylara ayrı varyant"},
    {"id": "G32-KAL", "what": "Sıcaklık / vektör / izotonik", "result": "yalnız sıcaklık önerildi", "g37": "tüm adaylara sıcaklık"},
    {"id": "G34 (A01–J03)", "what": "05 defteri kayıt defteri", "result": "UYGULANDI-ÇALIŞTIRILMADI", "g37": "06 defteri yerine geçer"},
]

REJECTED = [
    {"id": "R-COTEACH", "what": "Co-teaching", "reason": "İki eşzamanlı kodlayıcı (≈2× GPU/bellek); veri haritası ve OOF ağırlığı daha ucuz sinyal verir."},
    {"id": "R-OHEM", "what": "Kayba göre zor örnek madenciliği", "reason": "Yıldız kaynaklı gürültüde en yüksek kayıplı örnekler büyük ölçüde çelişkili/yanlış etiketlidir (veri haritası 'zor' bölgesi); gürültüyü büyütür. Focal (C04) yumuşak sürümüdür."},
    {"id": "R-STACK-OOF", "what": "Transformer OOF yığınlama", "reason": "K kat ek eğitim (≈5× GPU). Dev'de üst-öğrenici (J) sınırlı alternatiftir."},
    {"id": "R-LORA", "what": "LoRA / PEFT", "reason": "Amaç bellek tasarrufu değil en yüksek başarım; 110–150M kodlayıcı T4'te tam ince ayara sığıyor. Literatürde LoRA'nın tam ince ayarı aşması beklenmez."},
    {"id": "R-SWA", "what": "SWA", "reason": "EMA (E02) aynı ağırlık ortalaması fikrini tek koşuda sağlar; SWA ek LR çizelgesi ve BN gerektirmez ama 3 epokluk ince ayarda örnek az."},
    {"id": "R-LARGE", "what": "Büyük kodlayıcılar (XLM-R large vb.)", "reason": "T4 belleği ve 4–6 saat bütçe; düşük öncelikli XLM-R base bile 2,5× parametre."},
    {"id": "R-SENTFT", "what": "Duyguya ince ayarlı dış modeller", "reason": "Eğitim verisi ve örtüşme belirsiz (ör. TRSAv1); dolaylı dış denetim — veri kısıtı."},
    {"id": "R-DATA", "what": "Dış veri, sentetik yorum, geri çeviri, LLM etiketi, yeniden etiketleme, kayıt silme", "reason": "Veri kısıtı; bilimsel bütünlük."},
    {"id": "R-OPTUNA", "what": "Sınırsız Optuna araması", "reason": "Validation çoklu karşılaştırma riski; yerine dev'de küçük, önceden tanımlı ızgara (Bölüm 27)."},
]

HYPOTHESES = [
    ("H1", "Ön işleme", "T02 *cased* BERTurk'e küçük harfli metin veriyor; özgün harf düzeni (P01) ön eğitim dağılımına uyar ve bilgi kazandırabilir. Klasik agresif temizlik (P02) ünlem/emoji/olumsuzlama ipuçlarını sileceği için zarar beklenir.", "Ön eğitim–ince ayar dağılım uyumu; Türkçe büyük harf/özel ad bilgisi"),
    ("H2", "Dengeleme", "Ilımlı eğitim örneklemesi (70/15/15–60/20/20) Nötr duyarlılığını artırır; tam denge Olumlu kesinliğini ve doğruluğu bozar. Ertelenmiş örnekleme temsil öğrenimini korur.", "Cao vd. 2019 (DRW/DRS); Teke vd. 2025 (alt örnekleme doğruluğu düşürdü)"),
    ("H3", "Kayıp / dengesizlik", "Önsel düzeltmeli kayıplar (Balanced Softmax, LDAM-DRW) sınıf ağırlığından farklı bir karar sınırı öğrenir; azınlık marjını büyütür.", "Ren vd. 2020; Menon vd. 2021; Cao vd. 2019"),
    ("H4", "Gürültü / kayıp", "Gürültüye dayanıklı kayıplar (SCE, yumuşatma) çelişkili yıldız etiketlerinin ezberlenmesini azaltır (izleme–dev açığı ≈0,15).", "Wang vd. 2019; Zhang & Sabuncu 2018; Müller vd. 2019"),
    ("H5", "Kodlayıcı", "Daha yeni/büyük ön eğitimli Türkçe kodlayıcı (TabiBERT) veya farklı ön eğitim hedefi (ELECTRA) temsil sınırını yükseltir ve topluluk çeşitliliği sağlar.", "TabiBERT (arXiv 2512.23065): TabiBench'te BERTurk +1,62"),
    ("H6", "İnce ayar", "T02'nin dev F1'i son adımda hâlâ en iyiydi; daha uzun/kosinüs eğitim, EMA veya LLRD kazanç verebilir. Ezberleme açığı düzenlileştirme ister.", "Mosbach vd. 2021; Sun vd. 2019"),
    ("H7", "Hiyerarşi", "Nötr ↔ Olumlu karışıklığı baskın; ayrı karar aşamaları Nötr sınırını netleştirebilir (yumuşak birleşim hata yayılımını sınırlar).", "Hiyerarşik sınıflandırma; Nötr'ün ara sınıf olması"),
    ("H8", "Ordinal", "1–5★ sıralı denetim (CORN, dağılım öğrenmesi) 3★ sınırını komşu yıldızlarla birlikte öğretir; G21-MT'deki CE5'ten farklı olarak sıra tutarlıdır.", "Shi vd. 2023; Gao vd. 2017; G21-MT QWK 0,775"),
    ("H9", "Karşıtsal", "Grup-farkında SupCon sınıf içi sıkılık/sınıflar arası ayrım sağlar; aynı metnin farklı etiketli kopyalarını negatif yapmamak gürültü zararını sınırlar.", "Khosla vd. 2020; Gunel vd. 2021"),
    ("H10", "Gürültü / veri merkezli", "Aynı metnin ampirik etiket dağılımı (yumuşak hedef) çelişkili grupların zararını azaltır; veri haritasının sınıf içi 'zor' bölgesinin hafif ağırlıklandırılması Nötr'ü bastırmadan gürültüyü azaltır.", "Swayamdipta vd. 2020; Northcutt vd. 2021"),
    ("H11", "Topluluk / karar", "Farklı kodlayıcı ve başlıklardan gelen tamamlayıcı hatalar topluluk kazancı yaratır; ordinal Bayes kuralı Olumsuz↔Olumlu atlamalarını azaltır.", "G21-ENS (aynı tarif, düşük çeşitlilik → kazanç yok)"),
]


def get(eid: str) -> RunConfig:
    for e in REGISTRY:
        if e["config"].experiment_id == eid:
            return copy.deepcopy(e["config"])
    raise KeyError(eid)


def priority(eid: str) -> int:
    return next(e["priority"] for e in REGISTRY if e["config"].experiment_id == eid)


DEFAULTS = RunConfig(experiment_id="_")
FACTOR_FIELDS = {
    "P": ["text_view"],
    "B": ["balance_method", "balance_target", "balance_alpha", "balance_defer_epochs", "class_weighting", "loss"],
    "C": ["loss", "head", "class_weighting", "class_weight_power", "cb_beta", "drw_start", "focal_gamma", "la_tau",
          "smoothing", "gce_q", "sce_alpha", "sce_beta", "ldam_max_margin"],
    "D": ["model_id", "model_revision", "learning_rate", "pooling"],
    "E": ["layer_decay", "learning_rate", "ema_decay", "msd_samples", "head_dropout", "rdrop_alpha", "max_len",
          "head_warmup_steps", "epochs", "scheduler", "dropout", "weight_decay"],
    "F": ["head", "hierarchy", "loss"],
    "G": ["head", "star_head", "consistency_weight", "task_weighting", "aux_weight"],
    "H": ["supcon_weight", "proj_dim", "supcon_far_weight", "supcon_only_epochs", "balance_method", "balance_target",
          "class_weighting"],
    "I": ["noise_mode", "noise_weight", "noise_lambda", "loss"],
}
# Birleşimde aynı "eksen"i değiştiren iki faktör aynı anda alınmaz.
AXES = {"P": "input", "D": "encoder", "B": "rebalance", "C": "loss", "H": "loss_aux", "I": "noise", "E": "optim",
        "F": "head", "G": "head"}


def delta(cfg: RunConfig) -> dict[str, Any]:
    """A00'dan farklı alanlar (yalnız ailesinin faktör alanları)."""
    base = get("A00")
    return {k: getattr(cfg, k) for k in FACTOR_FIELDS.get(cfg.family, []) if getattr(cfg, k) != getattr(base, k)}


# ------------------------------------------------------------------------------------------------------ profiller

SMOKE_OVERRIDES = {"train_fraction": 0.02, "epochs": 1.0, "max_len": 48, "monitor_size": 128, "evals_per_epoch": 1,
                   "checkpoint_minutes": 0.0}
PILOT_OVERRIDES = {"train_fraction": PILOT_FRACTION, "epochs": 2.0, "monitor_size": 2000, "keep_weights": False}

PROFILES: dict[str, dict[str, Any]] = {
    "SMOKE_TEST": {
        "description": "Boru hattı denetimi: her kod yolu (başlıklar, kayıplar, örnekleme, SupCon, gürültü, devam) küçük "
                       "alt kümede 1 kısa koşu. Skorlar anlamsızdır.",
        "pilot": ["A00", "P01", "B05", "C03", "F01", "G01", "G04", "H01", "I01", "E02"], "full_top_k": 0, "combos": 0,
        "seeds": [], "budget_minutes": 25, "est_minutes": (10, 20), "est_disk_gb": 1.5},
    "QUICK_RESEARCH": {
        "description": "Öncelik 1–2 adaylarının pilotu (24 aday + A00) + en iyi 3 adayın ve A00'ın tam eğitimi.",
        "pilot": "priority<=2", "full_top_k": 3, "combos": 0, "seeds": [],
        "budget_minutes": 220, "est_minutes": (145, 215), "est_disk_gb": 4},
    "STANDARD_RESEARCH": {
        "description": "Öncelik 1–3 pilotu (44 aday + A00), en iyi 6 + A00 tam eğitim, 2 kontrollü birleşim (ablasyon).",
        "pilot": "priority<=3", "full_top_k": 6, "combos": 2, "seeds": [],
        "budget_minutes": 420, "est_minutes": (280, 420), "est_disk_gb": 7},
    "EXTENDED_RESEARCH": {
        "description": "Tüm adayların pilotu (53 aday + A00), en iyi 10 + A00 tam eğitim, 3 birleşim, en iyi aday ve A00 için tohum 43/44.",
        "pilot": "all", "full_top_k": 10, "combos": 3, "seeds": [43, 44],
        "budget_minutes": 720, "est_minutes": (420, 625), "est_disk_gb": 12},
    "FULL_CONFIRMATION": {
        "description": "Yalnız doğrulama: dev'de en iyi aday ve A00 için tohum 43, 44, 45 (eşleştirilmiş). Önce bir "
                       "araştırma profili tamamlanmış olmalı.",
        "pilot": [], "full_top_k": 0, "combos": 0, "seeds": [43, 44, 45], "confirmation_only": True,
        "budget_minutes": 120, "est_minutes": (67, 100), "est_disk_gb": 4},
    "CUSTOM": {
        "description": "Kullanıcının seçtiği deney kimlikleri ve aşama (pilot/full).", "pilot": [], "full_top_k": 0,
        "combos": 0, "seeds": [], "budget_minutes": 120, "est_minutes": None, "est_disk_gb": None},
    "RESUME": {"description": "Son profili, uyumlu kontrol noktaları ve tamamlanmış koşuları yeniden kullanarak sürdürür.",
               "pilot": [], "full_top_k": 0, "combos": 0, "seeds": [], "budget_minutes": 300, "est_minutes": None,
               "est_disk_gb": None},
}
DEFAULT_PROFILE = "SMOKE_TEST"

COST_FACTOR = {ENC["berturk128k"][0]: 1.05, ENC["tabibert"][0]: 1.1, ENC["xlmr"][0]: 1.6, ENC["electra"][0]: 1.0}


def pilot_ids(profile: str) -> list[str]:
    spec = PROFILES[profile]["pilot"]
    if isinstance(spec, list):
        return list(spec)
    ids = [e["config"].experiment_id for e in REGISTRY]
    if spec == "all":
        return ids
    limit = int(spec.split("<=")[1])
    return [i for i in ids if priority(i) <= limit]


def steps_for(cfg: RunConfig, fit_records: int = FIT_RECORDS) -> int:
    n = max(8, int(round(fit_records * cfg.train_fraction)))
    return int(math.ceil(cfg.epochs * math.ceil(n / cfg.batch_size)))


def cost_factor(cfg: RunConfig) -> float:
    f = COST_FACTOR.get(cfg.model_id, 1.0)
    f *= 1.9 if cfg.rdrop_alpha > 0 else 1.0
    f *= 1.05 if cfg.supcon_weight > 0 else 1.0
    f *= 1.25 if cfg.max_len > 72 else 1.0
    return f


def estimate_minutes(cfgs: list[RunConfig], sec_per_step: float = 0.09, eval_texts_per_s: float = 900.0,
                     load_minutes: float = 1.0) -> float:
    """Tahmin (varsayılan T4 hızları ÖLÇÜLMEMİŞTİR; defterdeki benchmark gerçek değerleri yazar)."""
    total = 0.0
    for c in cfgs:
        steps = steps_for(c)
        evals = max(1, int(round(c.epochs * c.evals_per_epoch)))
        eval_s = evals * (7441 + c.monitor_size) / eval_texts_per_s + (7441 + 15949 + c.monitor_size) / eval_texts_per_s
        total += (steps * sec_per_step * cost_factor(c) + eval_s) / 60 + load_minutes
    return round(total, 1)


def with_stage(cfg: RunConfig, stage: str, profile: str) -> RunConfig:
    c = copy.deepcopy(cfg)
    c.stage, c.profile = stage, profile
    if stage == "pilot":
        for k, v in PILOT_OVERRIDES.items():
            setattr(c, k, v)
        c.experiment_id = f"{cfg.experiment_id}-P"
    elif stage == "smoke":
        for k, v in SMOKE_OVERRIDES.items():
            setattr(c, k, v)
        c.experiment_id = f"{cfg.experiment_id}-SMOKE"
    elif stage == "seed":
        c.experiment_id = f"{cfg.experiment_id}-S{cfg.seed}"
    if c.noise_mode == "cartography_downweight":
        suffix = {"pilot": "-P", "smoke": "-SMOKE"}.get(stage, "")
        c.cartography_source = f"{c.cartography_source}{suffix}"
    return c


def _dev(r: dict[str, Any]) -> float:
    return r["metrics"]["dev"]["macro_f1"]


def rank_pilots(records: list[dict[str, Any]], top_k: int, max_per_family: int = 2) -> list[str]:
    """Pilot dev Macro-F1 sıralaması (eşitlikte dev en düşük sınıf F1). A00 her zaman dahildir (ayrıca)."""
    pilots = [r for r in records if r.get("status") == "completed" and r["config"]["stage"] == "pilot"
              and not r["experiment_id"].startswith("A00")]
    pilots.sort(key=lambda r: (_dev(r), r["metrics"]["dev"]["min_class_f1"]), reverse=True)
    chosen, per_fam = [], {}
    for r in pilots:
        fam = r["config"]["family"]
        if per_fam.get(fam, 0) >= max_per_family:
            continue
        chosen.append(r["experiment_id"].removesuffix("-P"))
        per_fam[fam] = per_fam.get(fam, 0) + 1
        if len(chosen) >= top_k:
            break
    return chosen


def factor_winners(records: list[dict[str, Any]], min_gain: float = 0.005, max_class_drop: float = 0.02) -> list[dict[str, Any]]:
    full = {r["experiment_id"]: r for r in records if r.get("status") == "completed" and r["config"]["stage"] == "full"}
    ref = full.get("A00")
    if ref is None:
        return []
    out = []
    for eid, r in full.items():
        if eid == "A00" or r["config"]["family"] not in AXES:
            continue
        gain = _dev(r) - _dev(ref)
        drops = [ref["metrics"]["dev"][f"f1_{c}"] - r["metrics"]["dev"][f"f1_{c}"] for c in ("Olumsuz", "Nötr", "Olumlu")]
        if gain >= min_gain and max(drops) <= max_class_drop:
            out.append({"id": eid, "family": r["config"]["family"], "gain": gain})
    return sorted(out, key=lambda x: -x["gain"])


def build_combos(winners: list[dict[str, Any]], n: int) -> list[RunConfig]:
    """Artımlı birleşim: L01 = A00 + en iyi iki farklı eksen; L0k = L0(k−1) + sonraki eksen. Geçersiz birleşim atlanır."""
    combos, used_axes, cur = [], set(), get("A00")
    parts: list[str] = []
    for w in winners:
        axis = AXES[w["family"]]
        if axis in used_axes or (axis == "head" and {"head"} & used_axes):
            continue
        trial = copy.deepcopy(cur)
        for k, v in delta(get(w["id"])).items():
            setattr(trial, k, v)
        if validate(trial):
            continue
        cur, parts = trial, parts + [w["id"]]
        used_axes.add(axis)
        if len(parts) >= 2:
            c = copy.deepcopy(cur)
            c.experiment_id = f"L{len(combos) + 1:02d}"
            c.family = "L"
            c.description = "Birleşim: A00 + " + " + ".join(parts)
            c.hypothesis = "Ablasyon"
            combos.append(c)
            if len(combos) >= n:
                break
    return combos


def plan(profile: str, records: list[dict[str, Any]] | None = None, custom_ids: list[str] | None = None,
         custom_stage: str = "pilot") -> list[RunConfig]:
    """Profilin **şu anki** koşu listesini üretir (tamamlananlar eğitici tarafından atlanır). Sonraki aşamalar
    önceki aşamaların tamamlanmış kayıtlarına bağlıdır; planlayıcı her çağrıda yeniden hesaplanır."""
    records = records or []
    spec = PROFILES[profile]
    out: list[RunConfig] = []
    if profile == "SMOKE_TEST":
        return [with_stage(get(i), "smoke", profile) for i in spec["pilot"]]
    if profile == "CUSTOM":
        return [with_stage(get(i), custom_stage, profile) for i in (custom_ids or [])]
    if not spec.get("confirmation_only"):
        pilots = pilot_ids(profile)
        if "A00" not in pilots:
            pilots = ["A00"] + pilots
        out += [with_stage(get(i), "pilot", profile) for i in pilots]
        finished = {"completed", "failed", "failed_oom"}      # başarısız koşu sonraki aşamayı kilitlemez
        done_pilots = {r["experiment_id"] for r in records if r.get("status") in finished}
        if all(c.experiment_id in done_pilots for c in out) and spec["full_top_k"]:
            top = rank_pilots(records, spec["full_top_k"])
            out += [with_stage(get(i), "full", profile) for i in ["A00"] + top]
            done_full = {r["experiment_id"] for r in records if r.get("status") in finished}
            if spec["combos"] and all(i in done_full for i in ["A00"] + top):
                out += [with_stage(c, "full", profile) for c in build_combos(factor_winners(records), spec["combos"])]
    if spec["seeds"]:
        best = best_candidate(records)
        if best is not None:
            for s in spec["seeds"]:
                for base in (best, get("A00")):
                    c = copy.deepcopy(base)
                    c.seed = s
                    out.append(with_stage(c, "seed", profile))
    return out


def best_candidate(records: list[dict[str, Any]]) -> RunConfig | None:
    full = [r for r in records if r.get("status") == "completed" and r["config"]["stage"] == "full"
            and not r["experiment_id"].startswith("A00")]
    if not full:
        return None
    best = max(full, key=_dev)
    c = RunConfig.from_dict(best["config"])
    c.experiment_id = best["experiment_id"]
    return c


def profile_table(sec_per_step: float = 0.09) -> list[dict[str, Any]]:
    rows = []
    for name, spec in PROFILES.items():
        if name in ("CUSTOM", "RESUME"):
            rows.append({"profil": name, "açıklama": spec["description"], "pilot": "—", "tam_eğitim": "—", "tohum": "—",
                         "tahmini_dk": "seçime bağlı", "disk_gb": "—"})
            continue
        if name == "SMOKE_TEST":
            n_p, est = len(spec["pilot"]), spec["est_minutes"]
        else:
            ids = pilot_ids(name) if not spec.get("confirmation_only") else []
            n_p = len(set(ids) | ({"A00"} if ids else set()))
            pilots = [with_stage(get(i), "pilot", name) for i in set(ids) | ({"A00"} if ids else set())]
            fulls = [get("A00")] * (spec["full_top_k"] + 1 + spec["combos"]) if spec["full_top_k"] else []
            seeds = [get("A00")] * (2 * len(spec["seeds"]))
            m = estimate_minutes(pilots + fulls + seeds, sec_per_step)
            est = (round(m * 0.9), round(m * 1.35))
        rows.append({"profil": name, "açıklama": spec["description"], "pilot": n_p, "tam_eğitim": spec["full_top_k"] +
                     (1 if spec["full_top_k"] else 0) + spec["combos"], "tohum": len(spec["seeds"]) * 2,
                     "tahmini_dk": f"{est[0]}–{est[1]}", "disk_gb": spec["est_disk_gb"]})
    return rows
