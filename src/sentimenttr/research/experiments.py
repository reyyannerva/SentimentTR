"""G34 — deney yapılandırması, öncelikli deney kayıt defteri ve Colab profilleri.

Her deney ``ExpConfig`` alanlarının T02 tarifinden (Aile A) **yalnızca belirtilen** sapmalarıdır; böylece her
adayın referanstan farkı tek bakışta görülür. Kayıt defterindeki ``status`` alanı, önceki aşamalarda ne yapıldığını
dürüstçe kaydeder (``previous`` = zaten koşturuldu, tekrar edilmez; ``planned`` = uygulandı, henüz koşturulmadı;
``rejected`` = gerekçeli olarak koşturulmayacak).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields
from typing import Any

BERTURK_ID = "dbmdz/bert-base-turkish-cased"
BERTURK_REVISION = "b6e1de16c983e0f2c70664591ea3f22810072608"   # T02 ile aynı, sabitlenmiş


@dataclass
class ExpConfig:
    experiment_id: str
    family: str = "A"
    description: str = ""
    model_id: str = BERTURK_ID
    model_revision: str | None = BERTURK_REVISION    # None → çalıştırma anında çözülen commit kaydedilir
    head: str = "three_class"        # three_class | hierarchical | multitask_ce5 | multitask_coral
    hierarchy: str = "pos_first"     # hierarchical için: pos_first | neu_first
    loss: str = "weighted_ce"
    class_weight_power: float = 0.5
    focal_gamma: float = 2.0
    cb_beta: float = 0.9999
    la_tau: float = 1.0
    smoothing: float = 0.1
    gce_q: float = 0.7
    aux_weight: float = 0.5
    sampling: str = "none"
    sampling_alpha: float = 1.0
    sampling_final_alpha: float = 0.5
    noise_weighting: str = "none"    # none | downweight_flagged | soft_oof
    noise_weight: float = 0.5        # downweight_flagged: işaretli örnek ağırlığı; soft_oof: OOF karışım payı
    seed: int = 42
    learning_rate: float = 2e-5
    head_lr_multiplier: float = 1.0
    layer_decay: float = 1.0         # 1.0 = katman bazlı öğrenme oranı azaltımı yok
    freeze_embeddings: bool = False
    freeze_layers: int = 0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    scheduler: str = "linear"        # linear | cosine
    max_epochs: int = 3
    batch_size: int = 32
    grad_accum: int = 1
    max_len: int = 72
    dropout: float = 0.1
    max_grad_norm: float = 1.0
    evals_per_epoch: int = 2
    patience: int = 2
    train_fraction: float = 1.0      # <1: tabakalı, tohumlu pilot alt kümesi (pilot skorları tam veriyle kıyaslanmaz)
    gradient_checkpointing: bool = False
    precision: str = "auto"          # auto | fp16 | bf16 | fp32
    monitor_size: int = 5000
    eval_batch_size: int = 128
    max_minutes: float = 0.0         # 0 = sınırsız (profil bütçesi ayrıca uygulanır)
    checkpoint_every_steps: int = 500
    log_every: int = 100
    profile: str = ""
    notes: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExpConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Bilinmeyen yapılandırma alanları: {sorted(unknown)}")
        return cls(**data)


VALID = {
    "head": {"three_class", "hierarchical", "multitask_ce5", "multitask_coral"},
    "hierarchy": {"pos_first", "neu_first"},
    "loss": {"weighted_ce", "focal", "class_balanced", "cb_focal", "balanced_softmax", "logit_adjusted",
             "label_smoothing", "ordinal_smoothing", "gce", "ce"},
    "sampling": {"none", "weighted_random", "oversample", "undersample", "hybrid", "dynamic"},
    "noise_weighting": {"none", "downweight_flagged", "soft_oof"},
    "scheduler": {"linear", "cosine"},
    "precision": {"auto", "fp16", "bf16", "fp32"},
}


def validate(cfg: ExpConfig) -> list[str]:
    """Yapılandırma hatalarını ve bilimsel uyarıları döndürür (boş liste = geçerli)."""
    errors = [f"{k}='{getattr(cfg, k)}' geçersiz" for k, allowed in VALID.items() if getattr(cfg, k) not in allowed]
    if not 0 < cfg.train_fraction <= 1:
        errors.append("train_fraction (0, 1] olmalı")
    if not 0 <= cfg.sampling_alpha <= 1:
        errors.append("sampling_alpha [0, 1] olmalı")
    if cfg.head == "hierarchical" and cfg.loss not in {"weighted_ce", "ce"}:
        errors.append("hierarchical başlık kendi ikili kaybını kullanır; loss yalnızca weighted_ce/ce olabilir")
    if cfg.sampling in {"hybrid", "oversample", "weighted_random", "dynamic"} and cfg.sampling_alpha < 0.75 \
            and cfg.loss in {"weighted_ce", "class_balanced", "cb_focal", "balanced_softmax"} and cfg.class_weight_power > 0 \
            and not cfg.notes.get("allow_double_rebalancing"):
        errors.append("güçlü örnekleme + sınıf ağırlıklı/önsel düzeltmeli kayıp aşırı düzeltme riski taşır "
                      "(notes.allow_double_rebalancing ile bilinçli olarak açılabilir)")
    if cfg.noise_weighting == "downweight_flagged" and cfg.loss not in {"weighted_ce", "ce"}:
        errors.append("downweight_flagged yalnızca weighted_ce/ce ile tanımlıdır")
    if cfg.noise_weighting == "soft_oof" and cfg.loss != "ce":
        errors.append("soft_oof yumuşak hedefli CE kullanır; loss='ce' olmalı")
    if cfg.head == "hierarchical" and cfg.noise_weighting != "none":
        errors.append("hiyerarşik başlıkla gürültü ağırlıklandırması birleştirilmez")
    if cfg.batch_size * cfg.grad_accum < 8:
        errors.append("etkin parti boyu çok küçük")
    return errors


def _exp(eid: str, family: str, description: str, priority: int, status: str = "planned", **overrides) -> dict[str, Any]:
    cfg = ExpConfig(experiment_id=eid, family=family, description=description, **overrides)
    return {"config": cfg, "priority": priority, "status": status}


# Önceki aşamalarda koşturulmuş deneyler (tekrar edilmez); kanıt: reports/metrics/g21_model_gelistirme.json
PREVIOUS = [
    {"id": "G092-T01", "what": "BERTurk ağırlıksız CE (Colab T4)", "status": "previous", "result": "validation Macro-F1 0,671"},
    {"id": "G092-T02", "what": "BERTurk ağırlıklı CE p=0,5 (Colab T4) — dağıtımdaki model", "status": "previous",
     "result": "validation 0,6922; özgün test 0,6773"},
    {"id": "G21-R43/R44", "what": "T02 tarifi, tohum 43/44 (CPU)", "status": "previous", "result": "0,6918 / 0,6838"},
    {"id": "G21-MT", "what": "Çok görevli CE3 + 0,5·CE5 (CPU)", "status": "previous", "result": "0,6950; yükseltme ölçütü karşılanmadı"},
    {"id": "G21-ENS", "what": "3 tohum logit ortalaması", "status": "previous", "result": "0,6949; CI sıfırı içeriyor"},
    {"id": "G21-PH", "what": "Sonradan sınıf ofseti (dev'de seçildi)", "status": "previous", "result": "0,6938; CI sıfırı içeriyor"},
    {"id": "G21-LS / G21-LA", "what": "Etiket yumuşatma / logit ayarı", "status": "implemented_not_executed",
     "result": "CPU kuyruğuna alınmadı; bu kayıt defterinde C08 / C05 olarak yer alır"},
    {"id": "G08–G09 klasik", "what": "TF-IDF + LR/NB/SVM, kelime/karakter (K2)", "status": "previous", "result": "bkz. k2_kelime_karakter.md"},
]

REGISTRY: list[dict[str, Any]] = [
    # Aile A — denetimli referans (yeni koşucuyla aynı boru hattı; adil karşılaştırma için)
    _exp("A01", "A", "T02 tarifi, yeni koşucu, tohum 42 (referans)", 1),
    # Aile B — eğitim içi örnekleme (sınıf ağırlığı kapalı: çift düzeltme yok)
    _exp("B01", "B", "WeightedRandomSampler α=0,5, ağırlıksız CE", 3, sampling="weighted_random", sampling_alpha=0.5, loss="ce"),
    _exp("B02", "B", "Azınlık çoğaltma α=0,5, ağırlıksız CE", 4, sampling="oversample", sampling_alpha=0.5, loss="ce"),
    _exp("B03", "B", "Çoğunluk azaltma α=0,5, ağırlıksız CE", 4, sampling="undersample", sampling_alpha=0.5, loss="ce"),
    _exp("B04", "B", "Hibrit α=0,75 + hafif ağırlık p=0,25", 4, sampling="hybrid", sampling_alpha=0.75, class_weight_power=0.25),
    _exp("B05", "B", "Hibrit ılımlı denge α=0,5, ağırlıksız CE", 2, sampling="hybrid", sampling_alpha=0.5, loss="ce"),
    _exp("B06", "B", "Hibrit tam denge α=0 (keşif), ağırlıksız CE", 3, sampling="hybrid", sampling_alpha=0.0, loss="ce"),
    _exp("B07", "B", "Dinamik α 1→0,5, ağırlıksız CE", 4, sampling="dynamic", sampling_final_alpha=0.5, loss="ce"),
    # Aile C — kayıplar
    _exp("C02", "C", "Focal γ=2 (α yok)", 2, loss="focal"),
    _exp("C03", "C", "Class-Balanced CE β=0,9999", 2, loss="class_balanced"),
    _exp("C04", "C", "CB-Focal β=0,9999 γ=2", 3, loss="cb_focal"),
    _exp("C05", "C", "Balanced Softmax (≡ logit-ayarlı τ=1)", 1, loss="balanced_softmax"),
    _exp("C06", "C", "Logit-ayarlı kayıp τ=0,5 (C05'ten farklı tek τ)", 4, loss="logit_adjusted", la_tau=0.5),
    _exp("C08", "C", "Etiket yumuşatma ε=0,1 + T02 ağırlıkları", 2, loss="label_smoothing"),
    _exp("C09", "C", "Ordinal komşu yumuşatma ε=0,1", 3, loss="ordinal_smoothing"),
    _exp("C10", "C", "Generalized CE q=0,7 (gürültüye dayanıklı)", 4, loss="gce"),
    # Aile D — düzenlileştirme / optimizasyon
    _exp("D01", "D", "Katman bazlı LR azaltımı 0,9, LR 3e-5", 3, layer_decay=0.9, learning_rate=3e-5),
    _exp("D02", "D", "Kosinüs zamanlayıcı, LR 3e-5, 4 epok", 4, scheduler="cosine", learning_rate=3e-5, max_epochs=4),
    _exp("D03", "D", "Dizi uzunluğu 128 (G32: yalnızca %0,7 kesiliyor — düşük beklenen değer)", 5, max_len=128),
    _exp("D04", "D", "Dropout 0,2 + ağırlık azaltımı 0,05", 4, dropout=0.2, weight_decay=0.05),
    # Aile E — alternatif kodlayıcılar (lisans: MIT, model kartları G31'de kontrol edildi)
    _exp("E01", "E", "BERTurk 128k sözlük", 1, model_id="dbmdz/bert-base-turkish-128k-cased", model_revision=None),
    _exp("E02", "E", "Türkçe ELECTRA base (ayırt edici)", 2, model_id="dbmdz/electra-base-turkish-cased-discriminator",
         model_revision=None, learning_rate=5e-5),
    _exp("E03", "E", "XLM-RoBERTa base (çok dilli)", 5, model_id="FacebookAI/xlm-roberta-base", model_revision=None,
         learning_rate=2e-5),
    # Aile F — hiyerarşik
    _exp("F01", "F", "Hiyerarşik: Olumlu / değil → Olumsuz / Nötr", 2, head="hierarchical", hierarchy="pos_first"),
    _exp("F02", "F", "Hiyerarşik: Nötr / değil → Olumlu / Olumsuz", 3, head="hierarchical", hierarchy="neu_first"),
    # Aile G — ordinal / çok görevli (G21-MT CE5'ten farklı)
    _exp("G01", "G", "Çok görevli CORAL (5 yıldız ordinal yardımcı) λ=0,5", 1, head="multitask_coral", aux_weight=0.5),
    _exp("G02", "G", "Çok görevli CORAL λ=1,0", 4, head="multitask_coral", aux_weight=1.0),
    # Aile I — veri merkezli (etiketler değişmez; yalnızca eğitim ağırlığı / yumuşak hedef)
    _exp("I01", "I", "OOF şüpheli örneklerin ağırlığı 0,5", 3, noise_weighting="downweight_flagged", noise_weight=0.5),
    _exp("I02", "I", "Yumuşak hedef: 0,8·özgün + 0,2·OOF olasılığı", 4, noise_weighting="soft_oof", noise_weight=0.2,
         loss="ce"),
]

REJECTED = [
    {"id": "H-STACK", "what": "Transformer OOF yığınlama", "reason": "Eğitim kümesinde OOF transformer tahmini K kat "
     "ek eğitim ister (≈5× GPU süresi); ücretsiz Colab bütçesini aşar. Ağırlıklı ortalama dev'de seçilir."},
    {"id": "E-COSMOS", "what": "ytu-ce-cosmos Türkçe BERT", "reason": "Lisans ve sürüm bu oturumda doğrulanmadı; doğrulanmadan indirilmez."},
    {"id": "SYNTH", "what": "Sentetik / LLM ile üretilmiş yorum ve etiket", "reason": "Veri kısıtı (§2) gereği yasak."},
    {"id": "EXT-DATA", "what": "TRSAv1 vb. dış veriyle ön eğitim / ince ayar", "reason": "Veri kısıtı (§2) gereği yasak."},
    {"id": "RELABEL", "what": "Model tahminine göre etiket değiştirme / zor örnek silme", "reason": "Bilimsel bütünlük; yasak."},
]

PILOT_FRACTION = 0.35

PROFILES: dict[str, dict[str, Any]] = {
    "SMOKE_TEST": {
        "description": "Boru hattı denetimi (~5 dk): 3 başlık türü, küçük alt küme, 1 epok. Skorlar anlamsızdır.",
        "experiments": ["A01", "F01", "G01"],
        "overrides": {"train_fraction": 0.02, "max_epochs": 1, "max_len": 48, "monitor_size": 256,
                      "evals_per_epoch": 1, "checkpoint_every_steps": 20},
        "budget_minutes": 15, "suffix": "-SMOKE",
    },
    "QUICK_PILOT": {
        "description": "Kısa pilot: %35 tabakalı alt küme, 2 epok; yalnızca pilotlar arası sıralama içindir.",
        "experiments": ["A01", "C05", "B05", "C02", "C03", "C08", "F01", "G01", "E01", "E02", "B06", "C09"],
        "overrides": {"train_fraction": PILOT_FRACTION, "max_epochs": 2},
        "budget_minutes": 120, "suffix": "-P",
    },
    "PRIORITY_EXPERIMENTS": {
        "description": "Tam veri, 3 epok, öncelik 1–2 deneyleri (pilot sonucuna bakmadan da anlamlı çekirdek küme).",
        "experiments": ["A01", "C05", "E01", "G01", "B05", "C02", "C03", "C08", "F01", "E02"],
        "overrides": {},
        "budget_minutes": 300, "suffix": "",
    },
    "FULL_TRAINING": {
        "description": "Aile J: pilot/öncelik sonuçlarından en iyi kodlayıcı + en iyi kayıp/örnekleme birleşimleri.",
        "experiments": ["J01", "J02", "J03"],
        "overrides": {},
        "budget_minutes": 120, "suffix": "",
    },
    "CONFIRMATION": {
        "description": "En iyi aday ve referans A01 için tohum 43 ve 44 (eşleştirilmiş karşılaştırma).",
        "experiments": ["@BEST", "A01"],
        "seeds": [43, 44],
        "overrides": {},
        "budget_minutes": 120, "suffix": "",
    },
    "RESUME": {
        "description": "Son seçilen profili, uyumlu kontrol noktalarından devam ettirerek yeniden çalıştırır.",
        "experiments": [], "overrides": {}, "budget_minutes": 300, "suffix": "",
    },
}
DEFAULT_PROFILE = "SMOKE_TEST"


def get(experiment_id: str) -> ExpConfig:
    for entry in REGISTRY:
        if entry["config"].experiment_id == experiment_id:
            return copy.deepcopy(entry["config"])
    raise KeyError(f"Kayıt defterinde yok: {experiment_id}")


def resolve_combinations(results: list[dict[str, Any]]) -> list[ExpConfig]:
    """Aile J: tamamlanmış sonuçlardan (yalnızca dev Macro-F1) en iyi kodlayıcı, kayıp ve örnekleme adaylarını birleştirir.

    Kural: her ailede referans A01'i dev'de en az +0,005 geçen en iyi deney seçilir; hiçbiri geçmezse o ailenin
    bileşimi oluşturulmaz (zayıf yöntemler körlemesine birleştirilmez).
    """
    def dev_f1(r):
        return r["metrics"]["dev"]["macro_f1"]

    by_id = {r["experiment_id"].split("-")[0]: r for r in results if r.get("status") == "completed"}
    ref = by_id.get("A01")
    if ref is None:
        return []
    floor = dev_f1(ref) + 0.005

    def best_of(prefix: str):
        cands = [r for k, r in by_id.items() if k.startswith(prefix) and dev_f1(r) >= floor]
        return get(max(cands, key=dev_f1)["experiment_id"].split("-")[0]) if cands else None

    encoder, loss, sampling, head = best_of("E"), best_of("C"), best_of("B"), best_of("G")
    base = encoder or get("A01")
    combos = []
    if loss is not None:
        c = copy.deepcopy(base)
        c.experiment_id, c.family = "J01", "J"
        c.loss, c.la_tau, c.focal_gamma, c.cb_beta, c.smoothing = loss.loss, loss.la_tau, loss.focal_gamma, loss.cb_beta, loss.smoothing
        c.description = f"{base.model_id} + {loss.experiment_id} kaybı"
        combos.append(c)
    if sampling is not None:
        c = copy.deepcopy(base)
        c.experiment_id, c.family = "J02", "J"
        c.sampling, c.sampling_alpha, c.loss = sampling.sampling, sampling.sampling_alpha, sampling.loss
        c.description = f"{base.model_id} + {sampling.experiment_id} örneklemesi"
        combos.append(c)
    if head is not None and loss is not None and loss.loss in {"balanced_softmax", "logit_adjusted", "weighted_ce", "focal"}:
        c = copy.deepcopy(base)
        c.experiment_id, c.family = "J03", "J"
        c.head, c.aux_weight = head.head, head.aux_weight
        c.loss, c.la_tau, c.focal_gamma = loss.loss, loss.la_tau, loss.focal_gamma
        c.description = f"{base.model_id} + {head.experiment_id} + {loss.experiment_id}"
        combos.append(c)
    return combos


def profile_configs(profile: str, completed: list[dict[str, Any]] | None = None) -> list[ExpConfig]:
    """Profilin koşturulacak yapılandırmalarını üretir (ID'ye profil soneki ve tohum eklenir)."""
    spec = PROFILES[profile]
    configs: list[ExpConfig] = []
    ids = list(spec["experiments"])
    if profile == "FULL_TRAINING":
        configs = resolve_combinations(completed or [])
    else:
        for eid in ids:
            if eid == "@BEST":
                from sentimenttr.research.selection import best_development_candidate

                best = best_development_candidate(completed or [])
                if best is None:
                    continue
                eid = best.split("-")[0]
            configs.append(get(eid))
    out = []
    for cfg in configs:
        for key, value in spec.get("overrides", {}).items():
            setattr(cfg, key, value)
        cfg.profile = profile
        for seed in spec.get("seeds", [cfg.seed]):
            c = copy.deepcopy(cfg)
            c.seed = seed
            c.experiment_id = f"{cfg.experiment_id}{spec.get('suffix', '')}" + (f"-S{seed}" if seed != 42 else "")
            out.append(c)
    return out
