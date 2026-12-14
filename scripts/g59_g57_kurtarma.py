"""G59 — G57 FINAL_RESEARCH sonuçlarının yerel ara paketlerden kurtarılması ve raporlama hatasının yeniden üretimi.

Kaynak: ``D:\\g57_ara_*.zip`` (SHA-256 manifestleri doğrulanarak ``artifacts/evaluation/g57/import`` altına açıldı).
Kayıp: son paket (``g57_sonuclar_FINAL_RESEARCH_*.zip``), ``g57_ozet.json``, ``calisma_gunlugu.txt``, K1 (Qwen3-1.7B)
uygunluk ölçümü — oturum grafik aşamasında çöktüğü için hiç yazılmadı.

Bu betik Colab'daki eski (hatalı) akışın tablo sayılarını kurtarılan dizilerden birebir yeniden hesaplar:
- "K2" satırı = K2 ile K2-S43'ün olasılık ortalaması (eski kod ``results['K2']``'yi ortalamayla değiştiriyordu)
- 4 üyeli füzyon = T02 + [K1b, K2(ortalama), K3]
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from sentimenttr import config
from sentimenttr.datacentric.veri import load_research_frames
from sentimenttr.transfer import evaluation as E
from sentimenttr.transfer.data import dev_folds
from sentimenttr.transfer.importer import t02_logp

IMP = config.PROJECT_ROOT / "artifacts" / "evaluation" / "g57" / "import"
OUT = config.PROJECT_ROOT / "reports" / "data_centric_research" / "g59_g57_kurtarma.json"


def main() -> dict:
    F = load_research_frames()
    y_dev, y_val = F["dev"]["label_id"].to_numpy(), F["val"]["label_id"].to_numpy()
    folds = dev_folds(F["dev"]["group"].to_numpy())
    runs = {}
    for r in ("K1b", "K2", "K2-S43", "K3"):
        d = Path(glob.glob(str(IMP / "*" / "runs" / r))[0])
        runs[r] = {"dev": np.load(d / "logp_dev.npy"), "val": np.load(d / "logp_val.npy"),
                   "metrics": json.loads((d / "metrics.json").read_text(encoding="utf-8")),
                   "history_rows": sum(1 for _ in open(d / "history.csv", encoding="utf-8")) - 1}
    t02_dev, t02_val = t02_logp()
    avg = {s: np.log(np.clip((E.proba(runs["K2"][s]) + E.proba(runs["K2-S43"][s])) / 2, 1e-12, 1)) for s in ("dev", "val")}
    ev_avg = E.evaluate_model(avg["dev"], y_dev, folds, avg["val"], y_val)
    sel = {"T02": t02_dev, "K1b": runs["K1b"]["dev"], "K2(ORT)": avg["dev"], "K3": runs["K3"]["dev"]}
    fus = E.fit_fusion(sel, y_dev, folds)
    mix, pv = E.apply_fusion(fus, {"T02": t02_val, "K1b": runs["K1b"]["val"], "K2(ORT)": avg["val"], "K3": runs["K3"]["val"]})
    fus_val = E.short(E.report(y_val, np.log(np.clip(mix, 1e-12, 1)), pred=pv, partition="val"))
    t02 = E.evaluate_model(t02_dev, y_dev, folds, t02_val, y_val)
    table = {"T02": t02["val_offset"]}
    for r, v in runs.items():
        table[r] = v["metrics"]["evaluation"]["val_offset"]
    table["K2-ORT (tohum ortalaması)"] = ev_avg["val_offset"]
    table["FÜZYON (T02+K1b+K2-ORT+K3)"] = fus_val
    out = {
        "kurtarılan": {r: {"kaynak_zip": glob.glob(str(IMP / f"*{r}_*"))[0].split("\\")[-1].split("/")[-1],
                           "eğitim_dk": v["metrics"]["train_min"], "durma": v["metrics"]["stopped"],
                           "en_iyi_adım": v["metrics"]["best_step"], "atlanan_güncelleme": v["metrics"]["updates_skipped"],
                           "geçmiş_satırı": v["history_rows"], "ağırlık": "best_fp16.safetensors (mevcut)"}
                      for r, v in runs.items()},
        "kayıp": ["son paket g57_sonuclar_FINAL_RESEARCH_*.zip (hiç oluşturulmadı: oturum grafik aşamasında çöktü)",
                  "g57_ozet.json, sonuc_tablosu.csv, calisma_gunlugu.txt, butce.json",
                  "K1 (Qwen3-1.7B) uygunluk ölçümü: aday elendiği için ara paketi yok; elenme nedeni günlükte kaldı"],
        "val_offset_tablosu": table,
        "kullanıcının_bildirdiği": {"T02": 0.6938, "K1b": 0.6481, "K2": 0.6945, "K3": 0.6815, "füzyon": 0.6949},
        "yeniden_üretim": {
            "K2_satırı_aslında_tohum_ortalaması": round(ev_avg["val_offset"]["macro_f1"], 4),
            "tek_tohum_K2": runs["K2"]["metrics"]["evaluation"]["val_offset"]["macro_f1"],
            "füzyon": fus_val["macro_f1"], "füzyon_ağırlıkları": fus["weights"],
        },
        "hata_kök_nedenleri": [
            "pipeline.run: doğrulama koşusundan sonra results['K2'] dizini ve metrikleri K2-ORT ile değiştirildi "
            "→ tablo 'K2' adıyla tohum ortalamasını gösterdi (ara paketteki 0,6892 ile tablodaki 0,6945 farkı).",
            "K2-ORT dizini yalnız logp_*.npy içeriyordu; figures() her sonuç için history.csv okuyordu → FileNotFoundError. "
            "Grafik adımı g57_ozet.json ve son paketten ÖNCE çalıştığı için hiçbiri yazılmadı.",
            "K2-S43 aynı TAPT ağırlıklarından (init_from=/content/g57_sonuclar/tapt/K2) yalnız ince ayar tohumu "
            "değiştirilerek eğitildi (tapt_minutes=0); bu bir hata değil ama doğrulama yalnız ince ayar varyansını ölçer.",
            "Qwen3-1.7B gradyan akışı denetimi: fp16 GradScaler'ın ilk (2^16 ölçekli) geri yayılımında inf/NaN gradyan "
            "beklenir; eski denetim bunu adım 0'da yapıp NaN içeren LoRA-B'yi 'sıfır gradyan' saydı. K1b'de (0,6B) bile "
            "12 ölçüm adımının 5'i atlandı. 1,7B'nin günlüğü kayıp olduğu için bu en olası mekanizmadır, doğrulanmış değil.",
        ],
        "düzeltmeler": ["pipeline.seed_average: tekil koşular korunur; ortalama ayrı 'K2-ORT' girdisi, history=False, "
                        "füzyonda tekil tohumlar yerine ortalama kullanılır",
                        "figures(): geçmişi olmayan girdiler atlanır; grafik hatası özet ve son paketi engellemez",
                        "benchmark(): akış denetimi ilk uygulanan güncellemede yapılır; inf/NaN ayrı sayılır",
                        "tests/test_transfer.py: 3 regresyon testi"],
        "kimlik_hizalaması": "4 koşunun dev/val boyutları yerel dev (7.441) / val (15.949) ile birebir; yerel yeniden "
                             "hesaplama Colab metrikleriyle uyuşmazlık göstermedi (importer recompute_mismatch=False).",
        "kontrol_noktası_seçimi": "Her koşu dev çapraz-ofsetli Macro-F1 ile seçildi; seçim + ofset + devam kuralı aynı dev'i "
                                  "kullandı. K2 dev'de T02'den +0,024 iyi görünürken validation'da −0,005: dev iyimserliği "
                                  "(kazananın laneti) bir kez daha ölçüldü.",
        "test_partition_accessed": False,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out["yeniden_üretim"], ensure_ascii=False))
    return out


if __name__ == "__main__":
    main()
