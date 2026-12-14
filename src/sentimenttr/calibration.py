"""G23 — Olasılık kalibrasyonu ve güven düzeyi eşikleri (yalnızca dev ile fit, validation ile seçim).

Kök neden (eski güvenilirlik = 0 sorunu): G09.2'deki izotonik regresyon, *en yüksek softmax olasılığını* "tahmin
doğru mu" ikili değişkenine eşliyordu. Dev ayrımında en yüksek olasılığı en düşük olan az sayıdaki örneğin hepsi
yanlış olduğu için izotonik fonksiyonun ilk basamağı 0'a oturdu. Bu, örneklem seyrekliğinden gelen ve üç sınıflı bir
problemde anlamsız bir değerdir (en olası sınıfın doğruluk olasılığı pratikte 1/3'ün altına düşmez). Ayrıca çıktı bir
sınıf olasılık dağılımı değildi.

Çözüm: Sınıf olasılıklarının kendisini kalibre eden, normalize ve sonlu olan yöntemler (sıcaklık ve vektör ölçekleme)
dev üzerinde NLL ile fit edilir. Önceden kayıtlı kurala göre validation'da seçilir: en düşük NLL; ancak ECE değeri
izotonik yöntemin ECE değerinden en fazla 0,005 kötü olabilir. Seçilen dönüşüm JSON olarak saklanır (pickle yok)
ve model dosyasının SHA-256 değerine bağlanır.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from sentimenttr import config

RESOURCE_DIR = Path(__file__).resolve().parent / "resources"
CALIBRATION_FILE = RESOURCE_DIR / "calibration_G092-T02.json"
REPORT_JSON = config.METRICS_DIR / "g23_kalibrasyon.json"
TARGET_HIGH, TARGET_MEDIUM = 0.95, 0.80


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(proba: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, None)).mean())


def brier(proba: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(proba.shape[1])[y]
    return float(((proba - onehot) ** 2).sum(1).mean())


def ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            total += mask.mean() * abs(confidence[mask].mean() - correct[mask].mean())
    return float(total)


def classwise_ece(proba: np.ndarray, y: np.ndarray, bins: int = 15) -> list[float]:
    return [ece(proba[:, k], (y == k).astype(float), bins) for k in range(proba.shape[1])]


def aurc(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Risk–kapsam eğrisi altındaki alan (düşük daha iyi)."""
    order = np.argsort(-confidence, kind="stable")
    risk = np.cumsum(1 - correct[order]) / np.arange(1, len(order) + 1)
    return float(risk.mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    result = minimize_scalar(lambda t: nll(softmax(logits / t), y), bounds=(0.05, 10.0), method="bounded")
    return float(result.x)


def fit_vector_scaling(logits: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.optimize import minimize

    k = logits.shape[1]

    def loss(params):
        w, b = params[:k], params[k:]
        return nll(softmax(logits * w + b), y) + 1e-4 * float(((w - 1) ** 2).sum() + (b ** 2).sum())

    result = minimize(loss, np.concatenate([np.ones(k), np.zeros(k)]), method="L-BFGS-B")
    return result.x[:k], result.x[k:]


def apply_calibration(logits: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """Seçilmiş dönüşümü uygular; çıktı satır toplamı 1, sonlu olasılıklardır."""
    if spec["method"] == "temperature":
        return softmax(logits / spec["temperature"])
    if spec["method"] == "vector":
        return softmax(logits * np.array(spec["weights"]) + np.array(spec["biases"]))
    if spec["method"] == "none":
        return softmax(logits)
    raise ValueError(f"Bilinmeyen kalibrasyon yöntemi: {spec['method']}")


def confidence_thresholds(confidence: np.ndarray, correct: np.ndarray, high: float = TARGET_HIGH,
                          medium: float = TARGET_MEDIUM) -> tuple[float, float]:
    """Dev üzerinde **yerel** doğruluğa göre eşikler: güven → doğruluk ilişkisi monoton (izotonik) olarak tahmin edilir;
    Yüksek eşiği yerel doğruluğun ≥ ``high``, Orta eşiği ≥ ``medium`` olduğu en düşük güven değeridir. (Kümülatif
    doğruluk kullanılmaz: çok yüksek güvenli kütle düşük güvenli dilimin hatalarını gizlerdi.) İzotonik eğri yalnızca
    eşik türetmek için kullanılır; kullanıcıya gösterilmez."""
    from sklearn.isotonic import IsotonicRegression

    grid = np.round(np.arange(0.34, 1.0, 0.01), 2)
    local = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(confidence, correct).predict(grid)
    t_high = next((float(t) for t, a in zip(grid, local) if a >= high), 0.99)
    t_medium = next((float(t) for t, a in zip(grid, local) if a >= medium), t_high)
    return t_high, min(t_medium, t_high)


def level_of(confidence: float, spec: dict[str, Any]) -> str:
    if confidence >= spec["thresholds"]["high"]:
        return "Yüksek"
    if confidence >= spec["thresholds"]["medium"]:
        return "Orta"
    return "Düşük"


def evaluate(proba: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    conf, correct = proba.max(1), (proba.argmax(1) == y).astype(float)
    return {"ece_top_label": round(ece(conf, correct), 4), "brier": round(brier(proba, y), 4), "nll": round(nll(proba, y), 4),
            "classwise_ece": [round(v, 4) for v in classwise_ece(proba, y)], "aurc": round(aurc(conf, correct), 4),
            "min_confidence": round(float(conf.min()), 4), "rows_sum_to_one": bool(np.allclose(proba.sum(1), 1)),
            "all_finite": bool(np.isfinite(proba).all())}


def reliability_bins(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> list[dict[str, Any]]:
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            out.append({"bin": [round(lo, 1), round(hi, 1)], "n": int(mask.sum()),
                        "mean_confidence": round(float(confidence[mask].mean()), 4), "accuracy": round(float(correct[mask].mean()), 4)})
    return out


def run(progress=print) -> dict[str, Any]:
    import joblib

    from sentimenttr.finetune import load_export
    from sentimenttr.transformer_integration import _sha256_file

    bundle = config.MODELS_DIR / "g092" / "T02"
    _, dev, val, _ = load_export()
    y_dev, y_val = dev["label_id"].to_numpy(), val["label_id"].to_numpy()
    l_dev, l_val = np.load(bundle / "logits_dev.npy"), np.load(bundle / "logits_validation.npy")
    if len(l_dev) != len(y_dev) or len(l_val) != len(y_val):
        raise RuntimeError("Logit ve etiket uzunlukları uyuşmuyor.")
    temperature = fit_temperature(l_dev, y_dev)
    weights, biases = fit_vector_scaling(l_dev, y_dev)
    specs = {"none": {"method": "none"}, "temperature": {"method": "temperature", "temperature": round(temperature, 6)},
             "vector": {"method": "vector", "weights": weights.round(6).tolist(), "biases": biases.round(6).tolist()}}
    results = {name: {"dev": evaluate(apply_calibration(l_dev, s), y_dev), "validation": evaluate(apply_calibration(l_val, s), y_val)}
               for name, s in specs.items()}
    # Eski izotonik güvenilirlik (karşılaştırma için; sınıf olasılığı üretmez)
    iso = joblib.load(bundle / "reliability_calibrator.joblib")
    p_val = softmax(l_val)
    rel_val = iso.predict(p_val.max(1))
    correct_val = (p_val.argmax(1) == y_val).astype(float)
    results["isotonic_legacy"] = {"validation": {"ece_top_label": round(ece(rel_val, correct_val), 4),
                                                 "aurc": round(aurc(rel_val, correct_val), 4),
                                                 "share_exact_zero": round(float((rel_val == 0).mean()), 5),
                                                 "min_value": round(float(rel_val.min()), 4),
                                                 "distinct_values": int(len(np.unique(rel_val))),
                                                 "note": "Sınıf olasılığı değil; NLL/Brier tanımsız."}}
    from sklearn.metrics import f1_score

    base_val = l_val.argmax(1)
    for name, s in specs.items():
        decided = apply_calibration(l_val, s).argmax(1)
        results[name]["validation"]["decision_change_share"] = round(float((decided != base_val).mean()), 4)
        results[name]["validation"]["macro_f1_after"] = round(float(f1_score(y_val, decided, average="macro")), 4)
    iso_ece = results["isotonic_legacy"]["validation"]["ece_top_label"]
    # Protokol değişikliği (belgelenmiş): kalibrasyon dondurulmuş modelin sınıf kararlarını değiştirmemelidir;
    # aksi hâlde test edilmemiş yeni bir sınıflandırıcı olur. Bu koşulu sağlayanlar arasında en düşük NLL seçilir.
    preserving = [n for n in ("none", "temperature", "vector") if results[n]["validation"]["decision_change_share"] == 0]
    within_ece = [n for n in preserving if results[n]["validation"]["ece_top_label"] <= iso_ece + 0.005]
    chosen = min(within_ece or preserving, key=lambda n: results[n]["validation"]["nll"])
    ece_rule_met = bool(within_ece)
    spec = dict(specs[chosen])
    p_dev = apply_calibration(l_dev, spec)
    t_high, t_medium = confidence_thresholds(p_dev.max(1), (p_dev.argmax(1) == y_dev).astype(float))
    spec["thresholds"] = {"high": t_high, "medium": t_medium}
    p_cal_val = apply_calibration(l_val, spec)
    conf_val, corr_val = p_cal_val.max(1), (p_cal_val.argmax(1) == y_val).astype(float)
    levels = np.array([level_of(c, spec) for c in conf_val])
    coverage = {lvl: {"share": round(float((levels == lvl).mean()), 4),
                      "accuracy": round(float(corr_val[levels == lvl].mean()), 4) if (levels == lvl).any() else None}
                for lvl in ("Yüksek", "Orta", "Düşük")}
    model_sha = _sha256_file(bundle / "model" / "model.safetensors")
    calibration = {
        "model_id": "G092-T02", "model_sha256": model_sha, "version": 2, **spec,
        "fitted_on": "train içi grup-ayrık dev ayrımı (7.441)", "selected_on": "validation (önceden kayıtlı kural)",
        "targets": {"high_accuracy": TARGET_HIGH, "medium_accuracy": TARGET_MEDIUM},
        "validation_levels": coverage,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": "Olasılıklar kalibre edilmiş sınıf olasılıklarıdır; güven = en olası sınıfın kalibre olasılığı. "
                "Test kümesinde değerlendirilmemiştir.",
    }
    RESOURCE_DIR.mkdir(exist_ok=True)
    CALIBRATION_FILE.write_text(json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {"stage": "G23 kalibrasyon karşılaştırması", "fit_split": "dev", "selection_split": "validation",
              "test_partition_accessed": False, "methods": results, "selection_rule": "Önceden kayıtlı: en düşük validation NLL, ECE ≤ izotonik + 0,005. Belgelenmiş değişiklik: aday, "
                                "dondurulmuş modelin sınıf kararlarını değiştirmemelidir (karar değişim payı = 0).",
              "ece_rule_met": ece_rule_met,
              "chosen": chosen, "calibration": calibration, "validation_levels": coverage,
              "validation_reliability_bins": reliability_bins(conf_val, corr_val),
              "root_cause_zero_reliability": __doc__.split("Çözüm:")[0].split("sorunu):")[1].strip(),
              "original_test_ece_note": "final_test_evaluation.json içindeki test ECE değerleri (0,0297 → 0,0123) eski izotonik "
                                        "güvenilirliğe aittir; yeni kalibrasyon test kümesinde değerlendirilmemiştir."}
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def load_calibration(path: Path = CALIBRATION_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("method") not in {"temperature", "vector", "none"} or "thresholds" not in spec:
        raise ValueError("Kalibrasyon dosyası geçersiz.")
    return spec


def main() -> int:
    report = run()
    for name, r in report["methods"].items():
        print(name, r["validation"])
    print("seçilen:", report["chosen"], report["calibration"].get("temperature"), report["calibration"]["thresholds"])
    print(report["validation_levels"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
