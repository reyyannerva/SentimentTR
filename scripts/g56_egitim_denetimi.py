"""G56 — Eğitim sistemi denetimi (A bölümü): mekanik doğrulamalar ve kayıtlı logitler üzerinde ölçümler.

Eğitim yoktur. Model ağırlıkları, veri, etiketler ve test bölümü değişmez; özgün test okunmaz.
Veri: yalnızca train+validation içeren G37 Colab paketi (`.tmp/audit/g37_paket`, dışa aktarımdan açılmış kopya).
Çıktı: `reports/metrics/g56_egitim_denetimi.json`.
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentimenttr.lab import balancing, decision, objectives, registry  # noqa: E402
from sentimenttr.lab.trainer import load_package, pilot_subset  # noqa: E402

PKG = ROOT / ".tmp" / "audit" / "g37_paket"
OUT = ROOT / "reports" / "metrics" / "g56_egitim_denetimi.json"
M = ROOT / "artifacts" / "models"
RUNS = {
    "G092-T01": (M / "g092" / "T01" / "logits_dev.npy", M / "g092" / "T01" / "logits_validation.npy"),
    "G092-T02": (M / "g092" / "T02" / "logits_dev.npy", M / "g092" / "T02" / "logits_validation.npy"),
    "G21-R43": (M / "g21" / "G21-R43" / "logits_dev.npy", M / "g21" / "G21-R43" / "logits_val.npy"),
    "G21-R44": (M / "g21" / "G21-R44" / "logits_dev.npy", M / "g21" / "G21-R44" / "logits_val.npy"),
    "G21-MT": (M / "g21" / "G21-MT" / "logits_dev.npy", M / "g21" / "G21-MT" / "logits_val.npy"),
}
CLASSES = ["Olumsuz", "Nötr", "Olumlu"]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def prf(y, p):
    out = {}
    for c, name in enumerate(CLASSES):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        out[name] = {"precision": round(pr, 4), "recall": round(rc, 4),
                     "f1": round(2 * pr * rc / max(1e-12, pr + rc), 4), "support": int((y == c).sum())}
    out["macro_f1"] = round(float(np.mean([out[c]["f1"] for c in CLASSES])), 4)
    return out


def cm(y, p):
    m = np.zeros((3, 3), int)
    np.add.at(m, (y, p), 1)
    return m.tolist()


# ------------------------------------------------------------------------------------------------ 1. zamanlayıcı uyarısı


def scheduler_warning_demo() -> dict:
    """GradScaler, gradyanda inf/NaN bulduğunda optimizer.step()'i atlar; ardından çağrılan scheduler.step()
    PyTorch'un 'lr_scheduler.step() before optimizer.step()' uyarısını üretir. CPU'da birebir yeniden üretilir."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    sched = get_linear_schedule_with_warmup(opt, 3, 20)
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0 ** 16)
    log = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for step in range(4):
            x = torch.randn(8, 4)
            # İlk adımda taşma (ölçekli kayıp fp16 aralığını aşar) → inf gradyan; sonra normal adımlar.
            loss = model(x).pow(2).mean() * (1e35 if step == 0 else 1.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = [q.detach().clone() for q in model.parameters()]
            scaler.step(opt)
            skipped = all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
            scaler.update()
            sched.step()
            log.append({"adim": step, "optimizer_step_atlandi": skipped, "olcek": float(scaler.get_scale()),
                        "lr": sched.get_last_lr()[0]})
    msgs = sorted({str(w.message)[:160] for w in caught if "lr_scheduler.step()" in str(w.message)})
    return {"uyari_yeniden_uretildi": bool(msgs), "uyari_metni": msgs, "adimlar": log,
            "not": "Atlanan her adımda zamanlayıcı yine ilerler; k atlama, LR eğrisini k adım öne kaydırır. "
                   "bf16'da (L4/A100) GradScaler kapalıdır → uyarı oluşmaz; yalnızca fp16 (T4) yolunda görülür."}


def lr_shift_effect(total_steps=6279, warmup_ratio=0.06, skipped=(1, 3, 5, 10, 20)) -> dict:
    w = int(warmup_ratio * total_steps)

    def lr(s):
        return s / max(1, w) if s < w else max(0.0, (total_steps - s) / max(1, total_steps - w))

    out = {}
    for k in skipped:
        # k atlanan güncelleme: gerçekleşen güncelleme sayısı total-k; her güncellemenin gördüğü LR bir kaydırma.
        effective = sum(lr(s) for s in range(k, total_steps)) / sum(lr(s) for s in range(total_steps))
        out[str(k)] = {"kayip_guncelleme_payi": round(k / total_steps, 5), "toplam_lr_kutlesi_orani": round(effective, 5)}
    return {"toplam_adim": total_steps, "isinma_adimi": w, "atlama_senaryolari": out}


# ------------------------------------------------------------------------------------------------ 2. ağırlık / kayıp


def loss_weight_checks(fit_counts) -> dict:
    import torch
    import torch.nn.functional as F

    w = objectives.class_weights(fit_counts, "power", 0.5)
    t02_cfg = json.loads((M / "g092" / "T02" / "training_config.json").read_text(encoding="utf-8"))
    torch.manual_seed(1)
    z = torch.randn(64, 3)
    y = torch.tensor(np.r_[np.zeros(4), np.ones(3), np.full(57, 2)].astype(int))
    wt = torch.tensor(w, dtype=torch.float32)
    ref = F.cross_entropy(z, y, weight=wt).item()
    ours = objectives.weighted_reduce(objectives.per_sample_loss(objectives.LossSpec("ce"), z, y), y, wt).item()
    # Beklenen gradyan payı: sınıf c'nin toplam kayıp ağırlığındaki payı ∝ n_c · w_c.
    share_w = fit_counts * w / (fit_counts * w).sum()
    share_u = fit_counts / fit_counts.sum()
    # research.losses (05 defteri) — G38 düzeltmesinden sonraki weighted_ce
    from sentimenttr.research import losses as rl

    f05 = rl.make_loss("weighted_ce", fit_counts, class_weight_power=0.5, device="cpu")
    r05 = f05(z.half(), y).item()
    return {
        "fit_sinif_sayilari": dict(zip(CLASSES, map(int, fit_counts))),
        "g37_A00_agirliklari": [round(float(v), 6) for v in w],
        "t02_egitim_agirliklari": t02_cfg["class_weights"],
        "agirliklar_esit": bool(np.allclose(w, t02_cfg["class_weights"], atol=1e-5)),
        "weighted_reduce_vs_torch_ce": {"torch": round(ref, 6), "lab": round(ours, 6), "esit": abs(ref - ours) < 1e-6},
        "nb05_weighted_ce_fp16_girdi": {"deger": round(r05, 5), "torch_ile_fark": round(abs(r05 - ref), 5)},
        "kayip_kutlesi_payi_agirliksiz": dict(zip(CLASSES, np.round(share_u, 4).tolist())),
        "kayip_kutlesi_payi_t02": dict(zip(CLASSES, np.round(share_w, 4).tolist())),
        "not": "T02 ağırlıkları azınlıkların kayıp kütlesini ≈%10,4'ten ≈%31,8'e çıkarır; Olumlu yine kütlenin ≈%68'i.",
    }


# ------------------------------------------------------------------------------------------------ 3. adım / benzersiz örnek


def simulate_run(y, cfg) -> dict:
    """trainer.train_run ile aynı adım mantığı: total = ceil(epochs·ceil(N/B)); plan epokları adım dolana kadar."""
    n = len(y)
    spe = math.ceil(n / cfg.batch_size)
    total = int(math.ceil(cfg.epochs * spe))
    spec = balancing.BalanceSpec(cfg.balance_method, cfg.balance_target, cfg.balance_alpha, cfg.balance_defer_epochs)
    reps = np.zeros(n, int)
    step, ep = 0, 0
    while step < total:
        plan = balancing.plan_epoch(y, spec, cfg.batch_size, cfg.seed, ep, None)
        for b in plan.batches:
            np.add.at(reps, b, 1)
            step += 1
            if step >= total:
                break
        ep += 1
    eval_every = max(1, spe // cfg.evals_per_epoch)
    per = {}
    for c, name in enumerate(CLASSES):
        r = reps[y == c]
        per[name] = {"kayit": int((y == c).sum()), "gorulen_benzersiz": int((r > 0).sum()),
                     "benzersiz_pay": round(float((r > 0).mean()), 4), "toplam_gosterim": int(r.sum()),
                     "ort_tekrar_gorulende": round(float(r[r > 0].mean()), 2) if (r > 0).any() else 0.0}
    return {"fit_kaydi": n, "adim_epok_basina": spe, "toplam_adim": total, "plan_epoku": ep,
            "degerlendirme_araligi_adim": eval_every, "degerlendirme_sayisi": total // eval_every + (total % eval_every > 0),
            "sabir": cfg.patience, "sabir_epok_karsiligi": round(cfg.patience * eval_every / spe, 2),
            "isinma_adimi": int(cfg.warmup_ratio * total), "sinif": per,
            "gorulen_benzersiz_toplam": int((reps > 0).sum())}


def step_tables(frames) -> dict:
    fit = frames["fit"]
    pil = pilot_subset(fit, registry.PILOT_FRACTION)
    out = {}
    for eid in ["A00", "B01", "B02", "B04", "B05", "B06", "B07", "B08", "B09"]:
        base = registry.get(eid)
        for stage, df in (("pilot", pil), ("full", fit)):
            cfg = registry.with_stage(base, stage, "STANDARD_RESEARCH")
            out[f"{eid}-{stage}"] = {"balance": f"{cfg.balance_method} {cfg.balance_target}", **simulate_run(df["label_id"].to_numpy(), cfg)}
    return out


# ------------------------------------------------------------------------------------------------ 4. seçim gürültüsü


def group_bootstrap(y, groups, preds: dict, reps=2000, seed=56) -> dict:
    codes, uniq = np.unique(groups, return_inverse=True)[1], None
    members = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    names = list(preds)
    scores = {k: [] for k in names}
    neu = {k: [] for k in names}
    for _ in range(reps):
        s = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        for k in names:
            r = prf(y[s], preds[k][s])
            scores[k].append(r["macro_f1"])
            neu[k].append(r["Nötr"]["f1"])
    res = {k: {"macro_f1_ort": round(float(np.mean(v)), 4), "macro_f1_sh": round(float(np.std(v)), 4),
               "macro_f1_ga95": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)],
               "notr_f1_sh": round(float(np.std(neu[k])), 4)} for k, v in scores.items()}
    ref = np.array(scores["G092-T02"])
    pair = {}
    for k in names:
        if k == "G092-T02":
            continue
        d = np.array(scores[k]) - ref
        pair[f"{k} − T02"] = {"fark_ort": round(float(d.mean()), 4), "fark_sh": round(float(d.std()), 4),
                              "ga95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                              "siralama_tersine_doner_payi": round(float(np.mean(np.sign(d) != np.sign(d.mean()))), 3)}
    return {"tekil": res, "eslestirilmis": pair, "tekrar": reps}


# ------------------------------------------------------------------------------------------------ 5. karar sınırı ↔ temsil


def threshold_vs_representation(runs, y_dev, y_val, g_dev) -> dict:
    out = {}
    for k, (ld, lv) in runs.items():
        pd_, pv = softmax(ld), softmax(lv)
        fit = decision.fit_offsets(pd_, y_dev)
        pred = decision.apply_offsets(pv, np.array(fit["offsets"]))
        # Oracle (yalnız üst sınır göstergesi, seçimde KULLANILMAZ): validation üzerinde en iyi ofset.
        orc = decision.fit_offsets(pv, y_val)
        out[k] = {"val_ham": prf(y_val, lv.argmax(1))["macro_f1"],
                  "dev_ofset": fit["offsets"], "val_dev_ofsetli": prf(y_val, pred)["macro_f1"],
                  "val_notr_f1_dev_ofsetli": prf(y_val, pred)["Nötr"]["f1"],
                  "val_oracle_ofset_UST_SINIR": orc["dev_score"], "oracle_ofset": orc["offsets"]}
    return out


# ------------------------------------------------------------------------------------------------ 6. yıldız düzeyi


def star_level(y, rating, logits) -> dict:
    pred = logits.argmax(1)
    rows = {}
    for s in range(1, 6):
        m = rating == s
        dist = np.bincount(pred[m], minlength=3)
        rows[f"{s}★"] = {"kayit": int(m.sum()), "tahmin": dict(zip(CLASSES, dist.tolist())),
                         "tahmin_pay": dict(zip(CLASSES, np.round(dist / max(1, m.sum()), 4).tolist()))}
    fn = pred == 1
    origin = {f"{s}★": int((fn & (rating == s)).sum()) for s in range(1, 6)}
    p = softmax(logits)
    return {"yildiza_gore_tahmin": rows, "notr_tahminlerinin_yildiz_kaynagi": origin,
            "ortalama_P_notr_yildiza_gore": {f"{s}★": round(float(p[rating == s, 1].mean()), 4) for s in range(1, 6)}}


def neutral_pr_frontier(y, logits) -> dict:
    """Yalnızca Nötr ofseti değiştirilerek validation'da ulaşılabilecek Nötr F1 sınırı (oracle; teşhis amaçlı)."""
    lp = np.log(np.clip(softmax(logits), 1e-12, 1))
    best = None
    pts = []
    for b in np.round(np.arange(-3, 3.01, 0.1), 2):
        pred = (lp + np.array([0, b, 0])).argmax(1)
        r = prf(y, pred)
        pts.append({"b_notr": float(b), "P": r["Nötr"]["precision"], "R": r["Nötr"]["recall"], "F1": r["Nötr"]["f1"],
                    "macro": r["macro_f1"]})
        if best is None or r["Nötr"]["f1"] > best["F1"]:
            best = pts[-1]
    return {"en_iyi_notr_f1_oracle": best, "egri": pts[::5]}


# ------------------------------------------------------------------------------------------------ 7. ön işleme bilgi kaybı


def preprocessing_info(frames) -> dict:
    import re

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(M / "g092" / "T02" / "tokenizer"))
    fit = frames["fit"]
    y = fit["label_id"].to_numpy()
    cased = fit["cased_masked"].astype(str)
    lower = fit["text"].astype(str)
    has_upper = cased.str.contains(r"[A-ZÇĞİÖŞÜ]", regex=True).to_numpy()
    caps_word = cased.str.contains(r"\b[A-ZÇĞİÖŞÜ]{3,}\b", regex=True).to_numpy()
    emoji_re = re.compile("[\U0001F300-\U0001FAFF☀-➿⭐❤]")
    has_emoji = lower.str.contains(emoji_re).to_numpy()
    rng = np.random.default_rng(0)
    sample = rng.choice(len(fit), size=min(20000, len(fit)), replace=False)
    unk = tok.unk_token_id

    def tok_stats(texts):
        ids = tok(texts, add_special_tokens=False)["input_ids"]
        n_tok = np.array([len(i) for i in ids])
        n_unk = np.array([sum(t == unk for t in i) for i in ids])
        n_w = np.array([max(1, len(t.split())) for t in texts])
        return n_tok, n_unk, n_w

    lt, lu, lw = tok_stats(lower.iloc[sample].tolist())
    ct, cu, cw = tok_stats(cased.iloc[sample].tolist())
    emo_texts = [t for t in lower.tolist() if emoji_re.search(t)]
    emo_chars = [ch for t in emo_texts for ch in t if emoji_re.match(ch)]
    emo_unk = sum(tok.convert_tokens_to_ids(tok.tokenize(ch))[0] == unk if tok.tokenize(ch) else True for ch in set(emo_chars))
    unk_emoji = {ch for ch in set(emo_chars) if not tok.tokenize(ch) or tok.convert_tokens_to_ids(tok.tokenize(ch))[0] == unk}
    has_unk_emoji = lower.map(lambda t: any(ch in unk_emoji for ch in t)).to_numpy()
    from collections import Counter

    emo_by_class = {name: Counter() for name in CLASSES}
    for t, c in zip(lower.tolist(), y):
        for ch in set(ch for ch in t if emoji_re.match(ch)):
            emo_by_class[CLASSES[c]][ch] += 1
    top = Counter()
    for cn in emo_by_class.values():
        top.update(cn)
    emoji_table = [{"emoji": e, "unk": e in unk_emoji, **{n: emo_by_class[n][e] for n in CLASSES}} for e, _ in top.most_common(25)]
    by_class = {}
    for c, name in enumerate(CLASSES):
        m = y == c
        by_class[name] = {"buyuk_harf_iceren": round(float(has_upper[m].mean()), 4),
                          "tamami_buyuk_sozcuk_iceren": round(float(caps_word[m].mean()), 4),
                          "emoji_iceren": round(float(has_emoji[m].mean()), 4),
                          "unk_emoji_iceren": round(float(has_unk_emoji[m].mean()), 4),
                          "unk_emoji_iceren_kayit": int(has_unk_emoji[m].sum())}
    return {
        "uygulanan_donusumler": ["NFC", "Türkçe I→ı / İ→i", "küçük harfe çevirme", "kontrol karakteri → boşluk",
                                 "boşluk sadeleştirme", "e-posta/URL/telefon maskesi", "@kullanıcı maskesi"],
        "korunanlar": ["noktalama", "ünlem/soru işareti", "emoji", "rakamlar", "karakter tekrarları", "olumsuzlama ekleri"],
        "sinifa_gore": by_class,
        "belirtec_orneklem": {"kayit": int(len(sample)),
                              "kucuk_harf_belirtec_sozcuk": round(float(lt.sum() / lw.sum()), 4),
                              "ozgun_harf_belirtec_sozcuk": round(float(ct.sum() / cw.sum()), 4),
                              "kucuk_harf_unk_pay": round(float(lu.sum() / lt.sum()), 5),
                              "ozgun_harf_unk_pay": round(float(cu.sum() / ct.sum()), 5)},
        "emoji": {"farkli_emoji": len(set(emo_chars)), "unk_olan_farkli_emoji": int(emo_unk),
                  "en_sik_25_emoji_sinif_sayilari": emoji_table},
    }


def main() -> None:
    frames, _, _ = load_package(PKG, verify=True)
    y_dev, y_val = frames["dev"]["label_id"].to_numpy(), frames["val"]["label_id"].to_numpy()
    g_dev = frames["dev"]["group"].to_numpy()
    runs = {k: (np.load(a), np.load(b)) for k, (a, b) in RUNS.items()}
    align = {k: {"dev_macro_f1": prf(y_dev, d.argmax(1))["macro_f1"], "val_macro_f1": prf(y_val, v.argmax(1))["macro_f1"]}
             for k, (d, v) in runs.items()}
    for a in align.values():   # dev'de seçilen kontrol noktası → dev skoru iyimser (kazananın laneti)
        a["dev_eksi_val"] = round(a["dev_macro_f1"] - a["val_macro_f1"], 4)
    fit_counts = np.bincount(frames["fit"]["label_id"].to_numpy(), minlength=3)
    ens = (softmax(runs["G092-T02"][0]) + softmax(runs["G21-R43"][0]) + softmax(runs["G21-R44"][0])) / 3
    dev_preds = {k: d.argmax(1) for k, (d, _) in runs.items()}
    dev_preds["ENS-3tohum"] = ens.argmax(1)
    t02d, t02v = runs["G092-T02"]
    result = {
        "kapsam": "G56 eğitim denetimi A: mekanik + kayıtlı logitler. Eğitim yok; test okunmadı; veri/etiket değişmedi.",
        "hizalama_denetimi": align,
        "zamanlayici_uyarisi": scheduler_warning_demo(),
        "lr_kaydirma_etkisi": lr_shift_effect(),
        "agirlik_ve_kayip": loss_weight_checks(fit_counts),
        "adim_ve_benzersiz_ornek": step_tables(frames),
        "dev_secim_gurultusu": group_bootstrap(y_dev, g_dev, dev_preds),
        "karar_siniri_mi_temsil_mi": threshold_vs_representation(runs, y_dev, y_val, g_dev),
        "notr_t02_validation": {"prf": prf(y_val, t02v.argmax(1)), "karisiklik": cm(y_val, t02v.argmax(1)),
                                **star_level(y_val, frames["val"]["rating"].to_numpy(), t02v),
                                "notr_pr_siniri": neutral_pr_frontier(y_val, t02v)},
        "on_isleme": preprocessing_info(frames),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1)[:200])


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


# ------------------------------------------------------------------------------------------------ 8. ek: çeşitlilik ve yıldız kodlaması


def diversity_and_star_decoding() -> dict:
    """Mevcut modellerin hata çeşitliliği (topluluk potansiyeli) ve G21-MT 5 yıldız olasılıklarından 3 sınıf kodlaması."""
    frames, _, _ = load_package(PKG, verify=False)
    y_dev, y_val = frames["dev"]["label_id"].to_numpy(), frames["val"]["label_id"].to_numpy()
    runs = {k: (softmax(np.load(a)), softmax(np.load(b))) for k, (a, b) in RUNS.items() if k != "G092-T01"}
    names = list(runs)
    pv = {k: v[1].argmax(1) for k, v in runs.items()}
    pair = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both_wrong = ((pv[a] != y_val) & (pv[b] != y_val)).sum() / max(1, ((pv[a] != y_val) | (pv[b] != y_val)).sum())
            pair[f"{a}|{b}"] = {"anlasmazlik": round(float((pv[a] != pv[b]).mean()), 4),
                                "hatalarin_ortak_payi": round(float(both_wrong), 4)}
    any_ok = np.zeros(len(y_val), bool)
    for k in names:
        any_ok |= pv[k] == y_val
    neu = y_val == 1
    # dev'de eşit ağırlık + ofset topluluğu
    pd_ = np.mean([v[0] for v in runs.values()], 0)
    pvv = np.mean([v[1] for v in runs.values()], 0)
    fit = decision.fit_offsets(pd_, y_dev)
    ens = prf(y_val, decision.apply_offsets(pvv, np.array(fit["offsets"])))
    # G21-MT yıldız başlığı → 3 sınıf (1–2 / 3 / 4–5 toplamı), dev ofseti
    l5d = np.load(M / "g21" / "G21-MT" / "logits5_dev.npy")
    l5v = np.load(M / "g21" / "G21-MT" / "logits5_val.npy")
    def to3(l5):
        p = softmax(l5)
        return np.stack([p[:, 0] + p[:, 1], p[:, 2], p[:, 3] + p[:, 4]], 1)
    s_fit = decision.fit_offsets(to3(l5d), y_dev)
    star3 = prf(y_val, decision.apply_offsets(to3(l5v), np.array(s_fit["offsets"])))
    mix_d = 0.5 * runs["G21-MT"][0] + 0.5 * to3(l5d)
    mix_v = 0.5 * runs["G21-MT"][1] + 0.5 * to3(l5v)
    m_fit = decision.fit_offsets(mix_d, y_dev)
    mix = prf(y_val, decision.apply_offsets(mix_v, np.array(m_fit["offsets"])))
    return {"ikili": pair,
            "herhangi_biri_dogru_oracle": {"tum": round(float(any_ok.mean()), 4), "notr_duyarlilik": round(float(any_ok[neu].mean()), 4)},
            "topluluk_4model_dev_ofsetli_val": {"macro_f1": ens["macro_f1"], "notr_f1": ens["Nötr"]["f1"], "ofset": fit["offsets"]},
            "mt_yildiz_basligi_3sinif_val": {"ham": prf(y_val, to3(l5v).argmax(1))["macro_f1"], "dev_ofsetli": star3["macro_f1"],
                                             "notr_f1": star3["Nötr"]["f1"]},
            "mt_3sinif_ve_yildiz_ortalamasi_val": {"macro_f1": mix["macro_f1"], "notr_f1": mix["Nötr"]["f1"]}}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "ek":
    r = json.loads(OUT.read_text(encoding="utf-8"))
    r["cesitlilik_ve_yildiz_kodlamasi"] = diversity_and_star_decoding()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r["cesitlilik_ve_yildiz_kodlamasi"], ensure_ascii=False, indent=1))
