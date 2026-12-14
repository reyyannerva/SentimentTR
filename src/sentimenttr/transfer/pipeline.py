"""G57 orkestrasyonu: bütünlük → (aday başına) lisans + TAPT + uygunluk + plan + eğitim + ara paket → koşullu doğrulama
→ füzyon + istatistik → hafif son paket. Her aşama bütçeyi sorar; adaylar sabit sırayla ve süre üst sınırıyla koşar.

Kararlar kanıta bağlıdır ve günlüğe yazılır: uygunsuz model (sonlu olmayan kayıp, gradyan akışı yok, < 0,5 epok
sığıyor) eğitime alınmaz; doğrulama koşusu yalnız ``CONTINUE_RULE`` sağlanırsa yapılır.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from sentimenttr.transfer import candidates as C
from sentimenttr.transfer import evaluation, persist, selftest, trainer
from sentimenttr.transfer.budget import Budget
from sentimenttr.transfer.data import dev_folds, load_frames, subsample

MIN_EPOCHS_FEASIBLE = 0.5
MIN_CANDIDATE_MIN = 10.0


@dataclass
class Settings:
    profile: str
    package_dir: Path
    out_root: Path
    drive_dir: Path | None = None           # yalnız kullanıcı Drive'ı açıkça bağladıysa
    download: bool = True                   # her ara paketi tarayıcıya indir
    include_weights: dict[str, bool] = field(default_factory=lambda: {"K1": True, "K2": True, "K3": True})
    final_weights: bool = False
    extension_min: float = 0.0
    extension_approved: bool = False
    resume: bool = False
    live: bool = True
    smoke_sizes: dict[str, int] | None = None   # yalnız SMOKE_TEST
    run_selftest: bool = True


class Log:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        print(msg, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")


# ============================================================================================ yardımcılar


def model_card(model_id: str, log: Callable[[str], None]) -> dict[str, Any]:
    """Hugging Face kimliği, lisans ve commit SHA'sı (sabitleme için). Yalnız Apache-2.0 / MIT kabul edilir."""
    if model_id.startswith("tiny"):
        return {"model_id": model_id, "license": "yerel-rastgele", "sha": None, "ok": True}
    from huggingface_hub import model_info

    info = model_info(model_id)
    lic = (getattr(info, "card_data", None) or {}).get("license") if getattr(info, "card_data", None) else None
    lic = lic or next((t.split(":", 1)[1] for t in (info.tags or []) if t.startswith("license:")), None)
    ok = (lic or "").lower() in C.LICENSES_OK
    log(f"Model kartı {model_id}: lisans {lic} | commit {info.sha[:12]} | {'kabul' if ok else 'RET'}")
    return {"model_id": model_id, "license": lic, "sha": info.sha, "ok": ok}


def reference_t02(package_dir: Path, frames: dict[str, pd.DataFrame], folds: np.ndarray) -> dict[str, Any]:
    lp_dev = np.load(Path(package_dir) / "reference" / "t02_logp3_dev.npy")
    lp_val = np.load(Path(package_dir) / "reference" / "t02_logp3_val.npy")
    if len(lp_dev) != len(frames["dev"]) or len(lp_val) != len(frames["val"]):
        raise RuntimeError("T02 referans log-olasılıkları dev/val ile hizalı değil.")
    ev = evaluation.evaluate_model(lp_dev, frames["dev"]["label_id"].to_numpy(), folds, lp_val,
                                   frames["val"]["label_id"].to_numpy())
    return {"logp_dev": lp_dev, "logp_val": lp_val, "eval": ev}


def _cap(budget: Budget, wanted: float, remaining_ids: list[str]) -> float:
    protect = MIN_CANDIDATE_MIN * len(remaining_ids)
    return max(0.0, min(wanted, budget.usable_min() - protect))


# ============================================================================================ aday koşusu


def run_candidate(cfg: C.TrainConfig, frames, s: Settings, budget: Budget, data_fp: str, log: Log,
                  display: trainer.LiveDisplay, cap_min: float, stage: str) -> dict[str, Any]:
    out = s.out_root / "runs"
    if (out / cfg.run_id / "metrics.json").exists():
        done = json.loads((out / cfg.run_id / "metrics.json").read_text(encoding="utf-8"))
        log(f"{cfg.run_id}: önceden tamamlanmış (RESUME) → yeniden eğitilmez.")
        return {"status": "tamamlandı", "metrics": done, "config": cfg}
    t_stage = time.time()
    card = model_card(cfg.model_id, log)
    if not card["ok"]:
        return {"status": "reddedildi", "reason": f"lisans {card['license']}", "config": cfg}
    cfg = replace(cfg, revision=card["sha"])
    init_sha = None
    if cfg.tapt_minutes > 0:
        from sentimenttr.transfer import tapt

        tdir = s.out_root / "tapt" / cfg.run_id
        # TAPT, ince ayar + ölçüm + dışa aktarma için 13 dk ayrıldıktan sonra kalan süreyle sınırlıdır
        reserve_ft = 13.0 if not cfg.kind.startswith("tiny") else cap_min * 0.6
        tcap = min(cfg.tapt_minutes, max(0.3, cap_min - reserve_ft))
        budget.log("tapt_basladi", {"run": cfg.run_id, "cap_min": tcap})
        tinfo = tapt.run_tapt(cfg, frames["fit"], tdir, minutes=tcap, deadline=budget.deadline(tcap), log=log)
        cfg = replace(cfg, init_from=str(tdir))
        init_sha = tapt.weights_sha(tdir)
        (out / cfg.run_id).mkdir(parents=True, exist_ok=True)
        (out / cfg.run_id / "tapt_info.json").write_text(json.dumps(tinfo, ensure_ascii=False, indent=1), encoding="utf-8")
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        bench = trainer.benchmark(cfg, frames, device, steps=12 if not cfg.kind.startswith("tiny") else 4, log=log)
    except torch.cuda.OutOfMemoryError:
        trainer.free_gpu()
        if cfg.peft == "lora":
            log(f"{cfg.run_id}: OOM → QLoRA (4-bit NF4) yedeğiyle yeniden ölçülüyor.")
            cfg = replace(cfg, peft="qlora", run_id=cfg.run_id + "q")
        else:
            log(f"{cfg.run_id}: OOM → yarım mikro-parti + gradyan denetim noktası (etkin parti aynı).")
            cfg = replace(cfg, batch_size=cfg.batch_size // 2, grad_accum=cfg.grad_accum * 2, grad_checkpointing=True)
        bench = trainer.benchmark(cfg, frames, device, steps=12, log=log)
    bench["model_card"] = card
    remaining_cap = cap_min - (time.time() - t_stage) / 60
    plan = trainer.plan_steps(cfg, len(frames["fit"]), bench, remaining_cap * 60, len(frames["dev"]), len(frames["val"]))
    bench["plan"] = plan
    (out / cfg.run_id).mkdir(parents=True, exist_ok=True)
    (out / cfg.run_id / "benchmark.json").write_text(json.dumps(bench, ensure_ascii=False, indent=1, default=str),
                                                    encoding="utf-8")
    min_ep = MIN_EPOCHS_FEASIBLE if not cfg.kind.startswith("tiny") else 0.0
    if not bench["ok"] or plan["planned_epochs"] < min_ep or plan["total_steps"] < cfg.evals:
        reason = ("sayısal/gradyan denetimi başarısız" if not bench["ok"] else
                  f"süre üst sınırında yalnız {plan['planned_epochs']} epok sığıyor (< {MIN_EPOCHS_FEASIBLE})")
        log(f"✖ {cfg.run_id} uygunsuz: {reason}")
        return {"status": "uygunsuz", "reason": reason, "benchmark": bench, "config": cfg}
    log(f"Plan {cfg.run_id}: {plan['total_steps']} adım ≈ {plan['planned_epochs']} epok ({plan['limited_by']} sınırlı) | "
        f"değerlendirme her {plan['eval_every']} adım | ısınma {plan['warmup_steps']} | tahmini {plan['estimated_min']} dk")
    budget.log("egitim_basladi", {"run": cfg.run_id, "plan": plan})
    res = trainer.train(cfg, frames, out, data_fp=data_fp, plan_info=plan, deadline=budget.deadline(remaining_cap),
                        display=display, budget=budget, stage=stage, max_len=bench["max_len"],
                        allow_cpu=cfg.kind.startswith("tiny"), init_sha=init_sha)
    persist.export_best_weights(out / cfg.run_id, cfg)
    budget.log("egitim_bitti", {"run": cfg.run_id, "train_min": res["train_min"]})
    pk = persist.intermediate_package(out / cfg.run_id, s.out_root / "paketler",
                                      include_weights=s.include_weights.get(cfg.candidate, True),
                                      extra={"profile": s.profile, "data_fingerprint": data_fp},
                                      drive_dir=s.drive_dir, download=s.download, log=log)
    return {"status": "tamamlandı", "metrics": res, "config": cfg, "package": pk}


# ============================================================================================ füzyon ve özet


def compare(results: dict[str, dict], ref: dict[str, Any], frames, folds, log: Log) -> dict[str, Any]:
    y_dev, y_val = frames["dev"]["label_id"].to_numpy(), frames["val"]["label_id"].to_numpy()
    groups_val = frames["val"]["group"].to_numpy()
    out_root_runs = {k: Path(v["dir"]) for k, v in results.items()}
    logps = {"T02": (ref["logp_dev"], ref["logp_val"])}
    for k, d in out_root_runs.items():
        logps[k] = (np.load(d / "logp_dev.npy"), np.load(d / "logp_val.npy"))
    rows, preds = [], {}
    t02_off = np.array(ref["eval"]["offsets"])
    t02_pred = evaluation.decision.apply_offsets(evaluation.proba(ref["logp_val"]), t02_off)
    for name, (ld, lv) in logps.items():
        ev = ref["eval"] if name == "T02" else results[name]["metrics"]["evaluation"]
        b = np.array(ev["offsets"])
        pv = evaluation.decision.apply_offsets(evaluation.proba(lv), b)
        preds[name] = pv
        rows.append({"model": name, "tür": "tek model", "dev_cf_macro_f1": ev["dev_crossfit"]["macro_f1"],
                     **{f"val_{k}": v for k, v in evaluation.short(evaluation.report(y_val, lv, pred=pv, partition="val")).items()},
                     "val_ham_macro_f1": evaluation.short(evaluation.report(y_val, lv, partition="val"))["macro_f1"]})
    fusion = None
    members = [k for k in logps if k != "T02" and results[k].get("fusion_member", True)]
    if members:
        sel = ["T02"] + members[:3]
        fusion = evaluation.fit_fusion({k: logps[k][0] for k in sel}, y_dev, folds)
        mix, pv = evaluation.apply_fusion(fusion, {k: logps[k][1] for k in sel})
        preds["FÜZYON"] = pv
        rows.append({"model": "FÜZYON", "tür": "+".join(sel), "dev_cf_macro_f1": fusion["dev_crossfit_macro_f1"],
                     **{f"val_{k}": v for k, v in evaluation.short(evaluation.report(y_val, np.log(np.clip(mix, 1e-12, 1)),
                                                                                    pred=pv, partition="val")).items()},
                     "val_ham_macro_f1": None})
        log(f"Füzyon üyeleri {sel} | ağırlıklar {fusion['weights']} | dev çapraz {fusion['dev_crossfit_macro_f1']}")
    cand = {k: v for k, v in preds.items() if k != "T02"}
    boots = evaluation.compare_to_reference(y_val, groups_val, cand, t02_pred) if cand else {}
    table = pd.DataFrame(rows)
    ref_row = table[table["model"] == "T02"].iloc[0]
    ref_val = {c.replace("val_", ""): ref_row[c] for c in table.columns if c.startswith("val_")}
    promo, div = {}, {}
    for k, b in boots.items():
        r = table[table["model"] == k].iloc[0]
        cv = {c.replace("val_", ""): r[c] for c in table.columns if c.startswith("val_")}
        promo[k] = evaluation.promotion(cv, ref_val, b, r["dev_cf_macro_f1"], ref_row["dev_cf_macro_f1"])
        div[k] = evaluation.diversity(preds[k], t02_pred, y_val)
    table["Δval_macro_f1"] = (table["val_macro_f1"] - ref_row["val_macro_f1"]).round(4)
    table["GA95"] = table["model"].map(lambda m: [round(v, 4) for v in boots[m]["ci95"]] if m in boots else None)
    table["p_holm"] = table["model"].map(lambda m: round(boots[m]["p_holm"], 4) if m in boots else None)
    table["terfi_uygun"] = table["model"].map(lambda m: promo[m]["eligible"] if m in promo else None)
    return {"table": table, "bootstrap": boots, "promotion": promo, "diversity_vs_t02": div, "fusion": fusion}


def seed_average(results: dict[str, dict], a: str, b: str, runs_dir: Path, frames, folds) -> str:
    """İki tohumun olasılık ortalamasını AYRI bir girdi olarak ekler (``<a>-ORT``).

    G57 hatası: ortalama, ``results[a]``'nın dizinini ve metriklerini sessizce değiştiriyordu. Böylece tablo "K2" adıyla
    tohum ortalamasını gösterdi ve geçmiş dosyası olmayan ``K2-ORT`` dizini grafik aşamasını ``FileNotFoundError`` ile
    çökertti. Artık tekil koşular aynen korunur; ortalama ``history=False`` ve ``members`` bilgisiyle eklenir, tekil
    tohumlar füzyon üyeliğinden çıkarılır (aynı modelin iki kez sayılmaması için)."""
    avg_id = f"{a}-ORT"
    avg = Path(runs_dir) / avg_id
    avg.mkdir(parents=True, exist_ok=True)
    d1, d2 = Path(results[a]["dir"]), Path(results[b]["dir"])
    for f in ("logp_dev.npy", "logp_val.npy"):
        p1, p2 = np.load(d1 / f), np.load(d2 / f)
        if p1.shape != p2.shape:
            raise ValueError(f"{f}: tohum tahmin boyutları uyuşmuyor {p1.shape} ≠ {p2.shape}")
        p = (evaluation.proba(p1) + evaluation.proba(p2)) / 2
        np.save(avg / f, np.log(np.clip(p, 1e-12, 1)).astype(np.float32))
    ev = evaluation.evaluate_model(np.load(avg / "logp_dev.npy"), frames["dev"]["label_id"].to_numpy(), folds,
                                   np.load(avg / "logp_val.npy"), frames["val"]["label_id"].to_numpy())
    ev = {k: v for k, v in ev.items() if not k.endswith("_full")}
    meta = {"run_id": avg_id, "kind": "tohum_ortalamasi", "members": [a, b], "history": False, "evaluation": ev}
    (avg / "metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    results[a]["fusion_member"] = False
    results[b]["fusion_member"] = False
    results[avg_id] = {"dir": str(avg), "metrics": meta, "config": results[a].get("config"), "history": False,
                       "fusion_member": True}
    return avg_id


def figures(out_root: Path, results: dict[str, dict], table: pd.DataFrame | None,
            log: Callable[[str], None] = print) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fdir = Path(out_root) / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    made = []
    for k, v in results.items():
        hpath = Path(v["dir"]) / "history.csv"
        if v.get("history") is False or not hpath.exists():
            log(f"{k}: eğitim geçmişi yok (tohum ortalaması/füzyon) → eğri grafiği atlandı.")
            continue
        h = pd.read_csv(hpath)
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
        ax[0].plot(h["epoch"], h["dev_macro_f1"], "o-", label="dev ham")
        ax[0].plot(h["epoch"], h["dev_cf_f1"], "s-", label="dev çapraz ofset")
        ax[0].plot(h["epoch"], h["train_macro_f1"], "^--", label="fit izleme")
        ax[0].set_title(f"{k}: Macro-F1"), ax[0].legend(fontsize=8), ax[0].set_xlabel("epok")
        ax[1].plot(h["epoch"], h["dev_f1_Nötr"], "o-", label="Nötr F1")
        ax[1].plot(h["epoch"], h["dev_P_Nötr"], "s--", label="Nötr kesinlik")
        ax[1].plot(h["epoch"], h["dev_R_Nötr"], "^--", label="Nötr duyarlılık")
        ax[1].set_title("dev Nötr"), ax[1].legend(fontsize=8), ax[1].set_xlabel("epok")
        ax[2].plot(h["epoch"], h["train_loss"], "o-", label="eğitim kaybı (ağırlıklı)")
        ax[2].plot(h["epoch"], h["dev_nll"], "s-", label="dev NLL")
        ax[2].set_title("kayıp"), ax[2].legend(fontsize=8), ax[2].set_xlabel("epok")
        fig.tight_layout()
        p = fdir / f"egri_{k}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        made.append(str(p))
    if table is not None and len(table):
        fig, ax = plt.subplots(figsize=(9, 3.6))
        x = np.arange(len(table))
        for i, (c, lab) in enumerate((("val_macro_f1", "Macro-F1"), ("val_f1_Nötr", "Nötr F1"), ("val_min_class_f1", "en düşük sınıf F1"))):
            ax.bar(x + (i - 1) * 0.27, table[c], 0.27, label=lab)
        ax.set_xticks(x, table["model"]), ax.set_ylim(0, 1), ax.legend(fontsize=8)
        ax.set_title("Validation (dev'de uydurulan karar kuralıyla; daha önce incelenmiş geliştirme verisi)")
        fig.tight_layout()
        p = fdir / "karsilastirma.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        made.append(str(p))
    return made


# ============================================================================================ ana akış


def run(s: Settings) -> dict[str, Any]:
    s.out_root = Path(s.out_root)
    s.out_root.mkdir(parents=True, exist_ok=True)
    log = Log(s.out_root / "calisma_gunlugu.txt")
    budget = Budget.create(s.profile if not s.resume else "RESUME", s.out_root, extension_min=s.extension_min,
                           extension_approved=s.extension_approved, resume=s.resume,
                           base_profile=None if s.resume else s.profile,
                           reserve_min=8.0 if s.profile != "SMOKE_TEST" else 1.0)
    profile = budget.profile
    log(budget.summary())
    frames, manifest, data_fp = load_frames(s.package_dir)
    if profile == "SMOKE_TEST":
        frames = subsample(frames, s.smoke_sizes or {"fit": 600, "dev": 300, "val": 300})
    log(f"Veri: fit {len(frames['fit'])} | dev {len(frames['dev'])} | val {len(frames['val'])} | parmak izi {data_fp[:12]}")
    folds = dev_folds(frames["dev"]["group"].to_numpy())
    if profile == "SMOKE_TEST":
        ref = {"logp_dev": None}
        rng = np.random.default_rng(0)
        lp = lambda n: np.log(rng.dirichlet(np.ones(3), n)).astype(np.float32)  # noqa: E731
        ref = {"logp_dev": lp(len(frames["dev"])), "logp_val": lp(len(frames["val"]))}
        ref["eval"] = evaluation.evaluate_model(ref["logp_dev"], frames["dev"]["label_id"].to_numpy(), folds,
                                                ref["logp_val"], frames["val"]["label_id"].to_numpy())
        log("SMOKE_TEST: T02 yerine rastgele referans (skorlar anlamsız).")
    else:
        ref = reference_t02(s.package_dir, frames, folds)
        log(f"T02 referansı | dev ham {ref['eval']['dev_raw']['macro_f1']} · çapraz ofset "
            f"{ref['eval']['dev_crossfit']['macro_f1']} | val ham {ref['eval']['val_raw']['macro_f1']} · dev-ofsetli "
            f"{ref['eval']['val_offset']['macro_f1']} (Nötr F1 {ref['eval']['val_offset']['f1_Nötr']})")
    if s.run_selftest:
        import torch

        st = selftest.run_all(torch.device("cuda" if torch.cuda.is_available() else "cpu"), strict=True, log=log)
        (s.out_root / "butunluk_testi.json").write_text(json.dumps(st, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        budget.log("butunluk_tamam")
    display = trainer.LiveDisplay(log=log, live=s.live)
    order = C.PROFILES[profile]["order"]
    results: dict[str, dict] = {}
    outcomes: dict[str, Any] = {}
    for i, cid in enumerate(order):
        remaining = order[i + 1:]
        cfg = C.config_for(profile, cid)
        cap = _cap(budget, cfg.time_cap_min, remaining) if profile != "SMOKE_TEST" else min(cfg.time_cap_min, budget.usable_min())
        need = MIN_CANDIDATE_MIN if profile != "SMOKE_TEST" else 0.2
        if cap < need:
            outcomes[cid] = {"status": "atlandı", "reason": f"bütçe yetersiz (kullanılabilir {budget.usable_min():.1f} dk)"}
            log(f"⏭ {cid} atlandı: {outcomes[cid]['reason']}")
            continue
        log(f"\n━━━ Aşama {i + 2}: {cid} — {cfg.title} | üst sınır {cap:.1f} dk | {budget.summary()}")
        tried = [cfg] + C.FALLBACKS.get(cid, []) if profile != "SMOKE_TEST" else [cfg]
        for cand in tried:
            try:
                r = run_candidate(replace(cand, time_cap_min=cap), frames, s, budget, data_fp, log, display, cap,
                                  stage=f"{i + 2}/{len(order) + 2} {cid}")
            except Exception as exc:  # noqa: BLE001 — bir adayın hatası diğerlerini durdurmaz; tam iz günlüğe yazılır
                import traceback

                log(f"✖ {cand.run_id} hata: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
                trainer.free_gpu()
                r = {"status": "hata", "reason": f"{type(exc).__name__}: {exc}", "config": cand}
            outcomes[cand.run_id] = {k: v for k, v in r.items() if k not in ("metrics", "config")}
            if r["status"] == "tamamlandı":
                results[r["config"].run_id] = {"dir": str(s.out_root / "runs" / r["config"].run_id), "metrics": r["metrics"],
                                               "config": r["config"]}
                break
            cap = _cap(budget, cfg.time_cap_min, remaining) if profile != "SMOKE_TEST" else cap
            if cap < need:
                break
    # ---------------------------------------------------------------- koşullu doğrulama (ikinci tohum)
    confirm = None
    if C.PROFILES[profile].get("confirm") and results:
        y_dev = frames["dev"]["label_id"].to_numpy()
        best = max(results, key=lambda k: results[k]["metrics"]["evaluation"]["dev_crossfit"]["macro_f1"])
        gain = results[best]["metrics"]["evaluation"]["dev_crossfit"]["macro_f1"] - ref["eval"]["dev_crossfit"]["macro_f1"]
        fz = evaluation.fit_fusion({"T02": ref["logp_dev"], best: np.load(Path(results[best]["dir"]) / "logp_dev.npy")}, y_dev, folds)
        fgain = fz["dev_crossfit_macro_f1"] - ref["eval"]["dev_crossfit"]["macro_f1"]
        need_min = results[best]["metrics"]["train_min"] + 4
        ok_rule = max(gain, fgain) >= C.CONTINUE_RULE["dev_gain_vs_t02"]
        confirm = {"best": best, "dev_gain": round(gain, 4), "fusion_dev_gain": round(fgain, 4), "rule_met": ok_rule,
                   "need_min": round(need_min, 1), "usable_min": round(budget.usable_min(), 1)}
        if ok_rule and budget.can_start(need_min):
            cfg2 = replace(results[best]["config"], run_id=f"{best}-S43", seed=43, tapt_minutes=0.0)
            log(f"\n━━━ Doğrulama: {cfg2.run_id} (ölçüt sağlandı: dev +{gain:.4f}, füzyon +{fgain:.4f})")
            try:
                r = run_candidate(cfg2, frames, s, budget, data_fp, log, display, need_min, stage="doğrulama")
                if r["status"] == "tamamlandı":
                    confirm["result"] = r["metrics"]["evaluation"]
                    results[cfg2.run_id] = {"dir": str(s.out_root / "runs" / cfg2.run_id), "metrics": r["metrics"],
                                            "config": r["config"], "fusion_member": False}
                    avg_id = seed_average(results, best, cfg2.run_id, s.out_root / "runs", frames, folds)
                    confirm["seed_average_id"] = avg_id
                    confirm["note"] = (f"{best} ve {cfg2.run_id} ayrı satırlar olarak korunur; {avg_id} fiziksel eğitim "
                                       "geçmişi olmayan olasılık ortalamasıdır (G59 düzeltmesi).")
            except Exception as exc:  # noqa: BLE001
                log(f"✖ doğrulama hata: {exc}")
                confirm["error"] = str(exc)
        else:
            log(f"Doğrulama koşusu yapılmadı: ölçüt {'sağlandı' if ok_rule else 'sağlanmadı'} | gereken {need_min:.1f} dk, "
                f"kullanılabilir {budget.usable_min():.1f} dk")
    # ---------------------------------------------------------------- füzyon + istatistik
    cmp = compare(results, ref, frames, folds, log) if results else None
    if cmp is not None:
        cmp["table"].to_csv(s.out_root / "sonuc_tablosu.csv", index=False)
        log("\n" + cmp["table"].to_string(index=False))
    try:  # G59: grafik hatası özetin ve son paketin yazılmasını engellememeli
        figs = figures(s.out_root, results, cmp["table"] if cmp else None, log=log) if results else []
    except Exception as exc:  # noqa: BLE001
        log(f"✖ grafik üretimi başarısız (özet ve paket yine yazılır): {type(exc).__name__}: {exc}")
        figs = []
    summary = {
        "profile": profile, "data_fingerprint": data_fp, "budget": json.loads((s.out_root / "butce.json").read_text(encoding="utf-8")),
        "outcomes": outcomes, "confirmation": confirm, "reference_t02": {k: v for k, v in ref["eval"].items() if not k.endswith("_full")},
        "fusion": cmp["fusion"] if cmp else None, "bootstrap": cmp["bootstrap"] if cmp else {},
        "promotion": cmp["promotion"] if cmp else {}, "diversity_vs_t02": cmp["diversity_vs_t02"] if cmp else {},
        "promotion_rule": evaluation.PROMOTION, "continue_rule": C.CONTINUE_RULE, "test_partition_accessed": False,
        "note": "Validation daha önce defalarca incelenmiştir; bağımsız test değildir. Test yalnız sahibinin onayıyla.",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (s.out_root / "g57_ozet.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    budget.log("dis_aktarma")
    final = export_final(s, results, figs, log)
    summary["final_package"] = final
    log(budget.summary())
    return summary


def export_final(s: Settings, results: dict[str, dict], figs: list[str], log: Log) -> dict[str, Any]:
    members: dict[str, Path] = {}
    for d in sorted((s.out_root / "runs").glob("*")) if (s.out_root / "runs").exists() else []:
        if d.is_dir():
            members.update(persist._members(d, include_weights=s.final_weights))
    for name in ("g57_ozet.json", "sonuc_tablosu.csv", "butce.json", "butunluk_testi.json", "calisma_gunlugu.txt"):
        if (s.out_root / name).exists():
            members[name] = s.out_root / name
    for f in figs:
        members[f"figures/{Path(f).name}"] = Path(f)
    stamp = time.strftime("%Y%m%d_%H%M")
    z = persist.write_zip(members, s.out_root / "paketler" / f"g57_sonuclar_{s.profile}_{stamp}.zip",
                          extra={"kind": "son_paket", "profile": s.profile, "weights_included": s.final_weights})
    log(f"📦 Son paket: {z['zip']} ({z['mb']} MB) SHA-256 {z['sha256']}")
    return persist.persist(z, drive_dir=s.drive_dir, download=s.download, log=log)
