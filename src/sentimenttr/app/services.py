"""SentimentTR uygulama servisleri: model yükleme, çıkarım, veritabanı sorguları ve rapor verileri.

Streamlit'e bağımlı olmayan saf fonksiyonlar burada bulunur; önbellekleme sayfa katmanında yapılır.
Günlüklere hiçbir zaman yorum metni yazılmaz.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import sqlite3
import time
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sentimenttr import config
from sentimenttr.evaluation import CLASS_ORDER

MAX_INPUT_CHARS = 5000
BATCH_MAX_BYTES = 5 * 1024 * 1024
BATCH_MAX_ROWS = 2000
BATCH_CHUNK = 64
ENCODINGS = ("utf-8-sig", "utf-8", "cp1254", "iso-8859-9")
TEXT_COLUMN_HINTS = ("yorum", "review", "metin", "text", "comment", "icerik", "içerik", "body")
MAX_COMPARE_PRODUCTS = 4
AGREEMENT_SAMPLE = 150

LOG_PATH = config.LOCAL_TMP_DIR / "logs" / "sentimenttr_app.log"


def get_logger() -> logging.Logger:
    logger = logging.getLogger("sentimenttr.app")
    if not logger.handlers:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def log_event(event: str, **fields: Any) -> None:
    """Yapılandırılmış olay günlüğü; metin içeriği kabul etmez."""
    safe = {k: v for k, v in fields.items() if not isinstance(v, str) or len(v) <= 64}
    get_logger().info(json.dumps({"event": event, **safe}, ensure_ascii=False))


# --------------------------------------------------------------------------- model


@dataclass
class ActiveModel:
    kind: str                      # "transformer" | "lexical"
    model_id: str
    display_name: str
    model: Any
    load_seconds: float
    provides_probabilities: bool
    notes: list[str] = field(default_factory=list)
    validation_macro_f1: float | None = None
    test_macro_f1: float | None = None
    trust: str = ""                       # güven düzeyi (dondurulmuş / yerel kayıtlı / hafif yedek)
    calibration: dict | None = None       # etkin kalibrasyon tanımı (yoksa olasılıklar kalibre değildir)
    validation_metrics: dict | None = None
    evaluation_note: str = ""


@dataclass
class ModelDiagnostics:
    active: ActiveModel | None
    messages: list[tuple[str, str]]  # (düzey, mesaj)


def _test_macro_f1() -> float | None:
    path = config.METRICS_DIR / "final_test_evaluation.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["final_model"]["macro_f1"]
    return None


def _matching_calibration(model_sha: str, messages: list[tuple[str, str]]) -> dict | None:
    from sentimenttr.calibration import load_calibration

    try:
        spec = load_calibration()
    except ValueError:
        messages.append(("warning", "Kalibrasyon dosyası geçersiz; olasılıklar kalibre edilmeden gösterilir."))
        return None
    if spec is None:
        messages.append(("warning", "Kalibrasyon dosyası yok; olasılıklar kalibre edilmeden gösterilir."))
        return None
    if spec.get("model_sha256") != model_sha:
        messages.append(("warning", "Kalibrasyon dosyası bu model dosyasına ait değil; olasılıklar kalibre edilmeden gösterilir."))
        return None
    return spec


def _load_local(model_id: str, messages: list[tuple[str, str]]) -> ActiveModel | None:
    from sentimenttr.model_registry import TrustError, load_local_registry, verify_entry
    from sentimenttr.transformer_integration import TransformerSentimentModel

    entry = load_local_registry()["models"].get(model_id)
    if entry is None:
        messages.append(("warning", f"İstenen yerel model kayıtlı değil: {model_id}. Dondurulmuş model denenecek."))
        return None
    try:
        started = time.perf_counter()
        bundle = verify_entry(entry)
        model = TransformerSentimentModel(bundle, threads=8, calibration=entry.get("calibration"), max_length=entry["max_length"])
    except (TrustError, OSError) as error:
        messages.append(("error", f"Yerel model doğrulanamadı: {error}"))
        return None
    val = entry.get("validation_metrics") or {}
    messages.append(("warning", f"Yerel kayıtlı model etkin: {model_id}. Bağımsız test değerlendirmesi yoktur."))
    log_event("model_loaded", model_id=model_id, kind="transformer_local")
    return ActiveModel(kind="transformer", model_id=model_id, display_name=f"Yerel kayıtlı BERTurk ({model_id})", model=model,
                       load_seconds=time.perf_counter() - started, provides_probabilities=True,
                       validation_macro_f1=val.get("macro_f1"), test_macro_f1=None, trust=entry["trust"],
                       calibration=entry.get("calibration"), validation_metrics=val,
                       evaluation_note="Validation metrikleri geliştirme kümesine aittir; test değerlendirmesi yapılmamıştır.",
                       notes=["Yerel kayıttaki SHA-256 özetleri doğrulandı."])


MISSING_MODEL_HINT = ("Model dosyaları boyut nedeniyle Git deposunda bulunmaz; yeni bir klonda bu beklenen bir durumdur. "
                      "docs/model_dosyalari.md belgesine göre artifacts/models/g092/T02/ (nihai model) veya "
                      "artifacts/models/g091/ (hafif model) yerleştirilmelidir. Rapor ve araştırma sayfaları modelsiz de çalışır.")


def load_active_model() -> ModelDiagnostics:
    """Etkin modeli güven sırasına göre yükler: (istenirse) yerel kayıtlı → dondurulmuş G092-T02 → hafif G091-010."""
    from sentimenttr.model_registry import requested_model_id

    messages: list[tuple[str, str]] = []
    registry = None
    wanted = requested_model_id()
    if wanted != "G092-T02":
        local = _load_local(wanted, messages)
        if local is not None:
            return ModelDiagnostics(local, messages)
    try:
        from sentimenttr.final_selection import load_registry, verify_frozen_artifacts

        registry = load_registry()
        started = time.perf_counter()
        bundle = verify_frozen_artifacts(registry)
        from sentimenttr.transformer_integration import TransformerSentimentModel

        calibration = _matching_calibration(registry["artifact_sha256"]["model/model.safetensors"], messages)
        model = TransformerSentimentModel(bundle, threads=8, calibration=calibration)
        active = ActiveModel(
            kind="transformer", model_id=registry["selected_model_id"], display_name=registry["display_name"],
            model=model, load_seconds=time.perf_counter() - started, provides_probabilities=True,
            validation_macro_f1=registry["validation_metrics"]["macro_f1"], test_macro_f1=_test_macro_f1(),
            trust="orijinal dondurulmuş (depodaki kayıtla doğrulandı)", calibration=calibration,
            validation_metrics=registry["validation_metrics"],
            evaluation_note="Test sonuçları G10'da bir kez ölçülmüş orijinal dondurulmuş değerlendirmedir.",
            notes=["Artefakt SHA-256 özetleri doğrulandı.", "Çıkarım yerel CPU'da yapılır; internet gerekmez."],
        )
        messages.append(("ok", f"Nihai model yüklendi: {active.model_id} ({str(round(active.load_seconds, 1)).replace(".", ",")} sn)."))
        log_event("model_loaded", model_id=active.model_id, kind="transformer", seconds=round(active.load_seconds, 2))
        return ModelDiagnostics(active, messages)
    except FileNotFoundError as error:
        messages.append(("warning", f"Nihai model bulunamadı: {error}. {MISSING_MODEL_HINT}"))
    except ImportError:
        messages.append(("warning", "PyTorch/Transformers kurulu değil; nihai BERTurk modeli çalıştırılamıyor."))
    except RuntimeError as error:
        messages.append(("error", f"Nihai model doğrulanamadı: {error}"))
    except Exception as error:  # noqa: BLE001 - tanılama için tüm yükleme hataları raporlanır
        messages.append(("error", f"Nihai model yüklenemedi: {type(error).__name__}"))

    try:
        from sentimenttr.final_selection import G091_MODEL_PATH, load_registry
        from sentimenttr.inference import SentimentModel
        from sentimenttr.transformer_integration import _sha256_file

        started = time.perf_counter()
        expected = (registry or load_registry())["lightweight_alternative"]["artifact_sha256"]
        if _sha256_file(G091_MODEL_PATH) != expected:  # joblib (pickle) yalnızca doğrulanmış özetle yüklenir
            raise RuntimeError("Hafif model özeti kayıtla uyuşmuyor.")
        model = SentimentModel.load(G091_MODEL_PATH)
        active = ActiveModel(
            kind="lexical", model_id="G091-010", display_name="SentimentTR Hafif Model (TF-IDF + LR/SVC)",
            model=model, load_seconds=time.perf_counter() - started, provides_probabilities=False,
            validation_macro_f1=0.657076, test_macro_f1=0.652187, trust="hafif yedek (kayıttaki özetle doğrulandı)",
            evaluation_note="G091-010'un validation ve G10 test sonuçları; olasılık değil, karar marjı ve izotonik güvenilirlik üretir.",
            notes=["Hafif alternatif model etkin. Nihai modele göre Macro-F1 yaklaşık 0,025 (test) daha düşüktür."],
        )
        messages.append(("warning", "Belgelenmiş hafif alternatif model (G091-010) kullanılıyor."))
        log_event("model_loaded", model_id="G091-010", kind="lexical", seconds=round(active.load_seconds, 2))
        return ModelDiagnostics(active, messages)
    except Exception as error:  # noqa: BLE001
        messages.append(("error", f"Hafif model de yüklenemedi ({type(error).__name__}). {MISSING_MODEL_HINT}"))
        log_event("model_unavailable")
        return ModelDiagnostics(None, messages)


def predict(active: ActiveModel, texts: list[object]) -> tuple[list[dict[str, Any]], float]:
    """Ortak girdi kalitesi kapısı + etkin modelle çıkarım. Geçersiz/desteklenmeyen girdiler modele gönderilmez;
    uyarılı girdilerde güven düzeyi en fazla 'Düşük' gösterilir. Hiçbir satır sessizce atılmaz."""
    from sentimenttr.inference import _invalid
    from sentimenttr.input_quality import assess

    started = time.perf_counter()
    checks = [assess(t) for t in texts]
    send = [i for i, c in enumerate(checks) if c["status"] in ("ok", "warning")]
    model_results = active.model.predict([texts[i] for i in send]) if send else []
    results: list[dict[str, Any]] = []
    by_index = dict(zip(send, model_results))
    for i, check in enumerate(checks):
        if i not in by_index:
            result = _invalid(check["message"])
        else:
            result = dict(by_index[i])
            if result["valid"] and check["status"] == "warning":
                result["confidence_level"] = "Düşük"
                result["message"] = check["message"]
        result["input_status"] = check["status"] if result.get("valid") or check["status"] != "ok" else "invalid"
        results.append(result)
    seconds = time.perf_counter() - started
    log_event("predict", model_id=active.model_id, n=len(texts), ms=round(seconds * 1000, 1),
              valid=sum(1 for r in results if r["valid"]),
              unsupported=sum(1 for c in checks if c["status"] == "unsupported"))
    return results, seconds


def explain(active: ActiveModel, text: str) -> dict[str, Any] | None:
    from sentimenttr.features import prepare_inference_texts

    clean = prepare_inference_texts([text])[0]
    if not clean.strip():
        return None
    if active.kind == "transformer":
        from sentimenttr.explain import occlusion_importance
        from sentimenttr.transformer_integration import mask_mentions

        return {"method": "occlusion", **occlusion_importance(active.model, mask_mentions(clean))}
    from sentimenttr.explain import lexical_contributions

    return {"method": "linear", **lexical_contributions(active.model, clean)}


# --------------------------------------------------------------------------- toplu analiz


class BatchInputError(ValueError):
    pass


def read_uploaded_csv(raw: bytes) -> tuple[pd.DataFrame, str]:
    if len(raw) > BATCH_MAX_BYTES:
        raise BatchInputError(f"Dosya boyutu {len(raw) / 2**20:.1f} MB; üst sınır {BATCH_MAX_BYTES // 2**20} MB.".replace(".", ",", 1))
    if not raw.strip():
        raise BatchInputError("Dosya boş.")
    text, used = None, None
    for encoding in ENCODINGS:
        try:
            text, used = raw.decode(encoding), encoding
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise BatchInputError("Karakter kodlaması çözülemedi. Dosyayı UTF-8 olarak kaydedin.")
    frame = None
    # Ayırıcı yalnızca yaygın CSV ayırıcıları arasından algılanır (boşluk asla ayırıcı sayılmaz); algılanamazsa virgül.
    try:
        sep = csv.Sniffer().sniff(text[:20000], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    try:
        frame = pd.read_csv(io.StringIO(text), sep=sep, engine="python", dtype=str, keep_default_na=False,
                            nrows=BATCH_MAX_ROWS + 1)
    except (pd.errors.ParserError, ValueError, UnicodeError) as error:
        last_error = error
    if frame is None:
        raise BatchInputError(f"CSV okunamadı ({last_error.__class__.__name__}). Ayırıcıyı ve tırnak işaretlerini kontrol edin.")
    if frame.empty or frame.shape[1] == 0:
        raise BatchInputError("CSV dosyasında veri satırı bulunamadı.")
    if len(frame) > BATCH_MAX_ROWS:
        raise BatchInputError(f"Satır sayısı {BATCH_MAX_ROWS:,} sınırını aşıyor. Dosyayı bölerek yükleyin.".replace(",", "."))
    frame.columns = [str(c).strip() or f"sutun_{i + 1}" for i, c in enumerate(frame.columns)]
    return frame, used


def guess_text_column(frame: pd.DataFrame) -> int:
    """Adı ipucu içeren sütunlardan ortalama metin uzunluğu en büyük olanı; yoksa en uzun metinli sütunu seçer."""
    columns = list(frame.columns)
    lengths = [frame[c].astype(str).str.len().mean() for c in columns]
    hinted = [i for i, c in enumerate(columns) if any(h in c.lower() for h in TEXT_COLUMN_HINTS)]
    pool = hinted or list(range(len(columns)))
    return max(pool, key=lambda i: lengths[i])


STATUS_TR = {"ok": "Uygun", "warning": "Uyarılı", "unsupported": "Desteklenmeyen", "invalid": "Geçersiz"}


def confidence_column(active: ActiveModel) -> str:
    """Güven sütununun adı: kalibrasyon varsa kalibre edilmiş olasılık, yoksa (hafif model) tahmini güvenilirlik."""
    return "Kalibre edilmiş güven" if active.calibration else "Tahmini güvenilirlik"


def level_accuracy(active: ActiveModel) -> dict[str, dict[str, float]] | None:
    """Güven düzeylerinin validation kümesindeki doğruluğu (yalnızca kalibrasyon dosyasında kayıtlıysa)."""
    return (active.calibration or {}).get("validation_levels")


def star_to_class(star: object) -> str | None:
    """1–2★ → Olumsuz, 3★ → Nötr, 4–5★ → Olumlu; geçersiz puanlar için None (uydurma yok)."""
    try:
        value = float(str(star).replace(",", "."))
    except (TypeError, ValueError):
        return None
    if value != int(value) or not 1 <= value <= 5:
        return None
    return "Olumsuz" if value <= 2 else "Nötr" if value == 3 else "Olumlu"


def rating_text_disagreement(label: str | None, star: object) -> str:
    """Model tahmini ile yıldızdan türetilen sınıf karşılaştırması: 'Uyumlu', 'Uyumsuz', 'Ters yön' veya ''."""
    expected = star_to_class(star)
    if label is None or expected is None:
        return ""
    if label == expected:
        return "Uyumlu"
    if {label, expected} == {"Olumlu", "Olumsuz"}:
        return "Ters yön"
    return "Uyumsuz"


def star_model_status() -> dict[str, Any]:
    """Deneysel yıldız modelinin manifest bilgisi ve yerelde kullanılabilirliği (model yüklenmez)."""
    from sentimenttr import star_model

    manifest = star_model.load_manifest()
    return {"manifest": manifest, "available": star_model.available()}


def load_star_model():
    """Hash doğrulamalı deneysel yıldız modelini yükler; başarısızlıkta (None, gerekçe) döner."""
    from sentimenttr import star_model

    try:
        model = star_model.StarModel()
    except Exception as exc:  # noqa: BLE001 — arayüzde gerekçe gösterilir, uygulama çökmez
        log_event("star_model_unavailable", reason=type(exc).__name__)
        return None, str(exc)
    log_event("star_model_loaded", model_id=star_model.STAR_MODEL_ID)
    return model, ""


def star_head_agreement(label: str | None, star_result: dict[str, Any]) -> str:
    """Etkin 3 sınıf tahmini ile yıldız başlığının en olası yıldızının duygu grubu karşılaştırması."""
    return rating_text_disagreement(label, star_result["most_likely_star"])


def results_frame(source: pd.DataFrame, column: str, results: list[dict[str, Any]], probabilities: bool,
                  confidence_name: str = "Tahmini güvenilirlik", rating_column: str | None = None) -> pd.DataFrame:
    """Toplu sonuç tablosu. Hiçbir satır atlanmaz; geçersiz/desteklenmeyen satırlar işaretlenir."""
    out = source.copy()
    out["Tahmin"] = [r["label"] if r["valid"] else "Geçersiz" for r in results]
    out["Girdi durumu"] = [STATUS_TR.get(r.get("input_status", "ok" if r["valid"] else "invalid"), "") for r in results]
    out["Güven düzeyi"] = [r["confidence_level"] if r["valid"] else "" for r in results]
    out[confidence_name] = [r["estimated_reliability"] if r["valid"] else None for r in results]
    if probabilities:
        for c in CLASS_ORDER:
            out[f"Olasılık {c}"] = [r["decision_scores"][c] if r["valid"] else None for r in results]
    if any("normalized_entropy" in r for r in results):
        out["Belirsizlik (entropi)"] = [r.get("normalized_entropy") if r["valid"] else None for r in results]
    normalized = source[column].astype(str).str.strip().str.casefold()
    out["Dosyada tekrar"] = normalized.duplicated(keep=False) & normalized.ne("")
    if rating_column:
        out["Puan–metin"] = [rating_text_disagreement(r["label"] if r["valid"] else None, star)
                             for r, star in zip(results, source[rating_column])]
    out["Not"] = [r.get("message") or "" for r in results]
    return out


FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def safe_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Sonuçları Excel uyumlu (UTF-8 BOM) CSV'ye yazar; formül enjeksiyonuna karşı metin hücrelerini etkisizleştirir.

    '=', '+', '-', '@', sekme veya satır başı ile başlayan metin hücrelerinin başına tek tırnak eklenir (OWASP önerisi).
    Sayısal sütunlara dokunulmaz.
    """
    out = frame.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(lambda v: "'" + v if isinstance(v, str) and v.startswith(FORMULA_PREFIXES) else v)
    return out.to_csv(index=False).encode("utf-8-sig")


# --------------------------------------------------------------------------- veritabanı


def connect_readonly() -> sqlite3.Connection:
    if not config.DB_PATH.exists():
        raise FileNotFoundError("SQLite veritabanı bulunamadı (data/database/reviews.db).")
    uri = f"file:{config.DB_PATH.as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


def dataset_overview(connection: sqlite3.Connection) -> dict[str, Any]:
    totals = pd.read_sql_query(
        "SELECT COUNT(*) AS reviews, COUNT(DISTINCT product_name) AS products, AVG(review_rating) AS avg_rating "
        "FROM gold_model_ready", connection).iloc[0]
    sentiment = pd.read_sql_query(
        "SELECT sentiment_label AS sinif, COUNT(*) AS yorum FROM gold_model_ready GROUP BY sentiment_label", connection)
    rating = pd.read_sql_query(
        "SELECT review_rating AS yildiz, COUNT(*) AS yorum FROM gold_model_ready GROUP BY review_rating ORDER BY review_rating",
        connection)
    raw_total = pd.read_sql_query("SELECT COUNT(*) AS n FROM bronze_reviews", connection).iloc[0]["n"]
    split = pd.read_sql_query("SELECT split AS bolum, COUNT(*) AS yorum FROM gold_model_ready GROUP BY split", connection)
    sentiment["sira"] = sentiment["sinif"].map({c: i for i, c in enumerate(CLASS_ORDER)})
    return {"reviews": int(totals["reviews"]), "products": int(totals["products"]), "avg_rating": float(totals["avg_rating"]),
            "raw_reviews": int(raw_total), "sentiment": sentiment.sort_values("sira").drop(columns="sira"),
            "rating": rating, "split": split}


def product_table(connection: sqlite3.Connection, min_reviews: int) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT product_name AS urun, COUNT(*) AS yorum, ROUND(AVG(review_rating), 3) AS ort_yildiz, "
        "SUM(sentiment_label = 'Olumlu') AS olumlu, SUM(sentiment_label = 'Nötr') AS notr, "
        "SUM(sentiment_label = 'Olumsuz') AS olumsuz "
        "FROM gold_model_ready GROUP BY product_name HAVING COUNT(*) >= ? ORDER BY yorum DESC",
        connection, params=[int(min_reviews)])


def product_ratings(connection: sqlite3.Connection, products: list[str]) -> pd.DataFrame:
    if not products:
        return pd.DataFrame(columns=["urun", "yildiz", "yorum"])
    products = products[:MAX_COMPARE_PRODUCTS]
    placeholders = ",".join("?" for _ in products)
    return pd.read_sql_query(
        f"SELECT product_name AS urun, review_rating AS yildiz, COUNT(*) AS yorum FROM gold_model_ready "
        f"WHERE product_name IN ({placeholders}) GROUP BY product_name, review_rating", connection, params=products)


def product_unseen_texts(connection: sqlite3.Connection, product: str, limit: int = AGREEMENT_SAMPLE) -> pd.DataFrame:
    """Modelin eğitimde görmediği (validation/test) yorumlardan deterministik örneklem."""
    return pd.read_sql_query(
        "SELECT clean_text, sentiment_label FROM gold_model_ready WHERE product_name = ? "
        "AND split IN ('validation', 'test') ORDER BY review_id LIMIT ?", connection, params=[product, int(limit)])


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Bir oran için Wilson %95 güven aralığı (küçük örneklemde normal yaklaşımdan daha güvenilir)."""
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * ((p * (1 - p) / total + z**2 / (4 * total**2)) ** 0.5) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


# Doğrulanmamış anahtar kelime sözlüğü: konu keşfi içindir, denetimli bir yön (aspect) modeli değildir.
TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Kargo ve teslimat": ("kargo", "teslim", "geç geldi", "geldi geç", "kurye"),
    "Beden ve kalıp": ("beden", "kalıp", "dar", "bol", "küçük geldi", "büyük geldi", "numara"),
    "Kumaş ve malzeme": ("kumaş", "malzeme", "ince", "kalın", "terletiyor", "tüylen"),
    "Kalite ve dayanıklılık": ("kalite", "kalitesiz", "yırtıl", "söküldü", "dikiş", "boyası", "rengi attı", "çekti"),
    "Renk ve görünüm": ("renk", "rengi", "görseldeki", "fotoğraftaki", "resimdeki"),
    "Fiyat ve değer": ("fiyat", "pahalı", "ucuz", "fiyatına göre", "parasına"),
    "Paketleme": ("paket", "ambalaj", "kutu"),
    "İade ve satıcı": ("iade", "satıcı", "müşteri hizmet", "değişim", "eksik"),
}


def topic_mentions(texts: list[str]) -> dict[str, int]:
    """Her konu için en az bir anahtar kelime geçen yorum sayısı (yorum başına bir kez sayılır)."""
    lowered = [str(t).casefold() for t in texts]
    return {topic: sum(any(k in t for k in keys) for t in lowered) for topic, keys in TOPIC_KEYWORDS.items()}


def product_texts_by_group(connection: sqlite3.Connection, product: str) -> pd.DataFrame:
    """Ürünün tüm işlenmiş yorumları ve yıldız puanları (anahtar kelime keşfi için; model kullanılmaz)."""
    return pd.read_sql_query("SELECT clean_text, review_rating FROM gold_model_ready WHERE product_name = ?",
                             connection, params=[product])


# --------------------------------------------------------------------------- raporlar


def read_json(name: str) -> dict[str, Any] | None:
    path = config.METRICS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_csv(name: str) -> pd.DataFrame | None:
    path = config.METRICS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def figure_path(relative: str) -> Path | None:
    path = config.FIGURES_DIR / relative
    return path if path.exists() else None


# --------------------------------------------------------------------------- nihai kanıt paketi (G79–G83)

EVIDENCE_DIR = config.REPORTS_DIR / "final_evidence"
APP_EVIDENCE = EVIDENCE_DIR / "uygulama"

# Envanterdeki ayrıntılı aileler → arayüzde gösterilen yöntem ailesi (G83). Eşlenmeyen aile adıyla gösterilir.
FAMILY_GROUPS = {
    "klasik (TF-IDF / sözlük)": "Klasik ML (TF-IDF kelime/karakter, sözlük)",
    "tarama": "Klasik ML (TF-IDF kelime/karakter, sözlük)",
    "ön işleme": "Türkçe ön işleme ve metin görünümleri",
    "metin görünümü": "Türkçe ön işleme ve metin görünümleri",
    "transformer ince ayar": "Transformer ince ayarı (BERTurk)",
    "transformer ince ayar (tohum)": "Transformer ince ayarı (BERTurk)",
    "referans": "Transformer ince ayarı (BERTurk)",
    "ince ayar tekniği": "Transformer ince ayarı (BERTurk)",
    "kodlayıcı": "Farklı kodlayıcılar ve transfer öğrenme",
    "transfer öğrenme": "Farklı kodlayıcılar ve transfer öğrenme",
    "dengeleme": "Sınıf dengeleme",
    "kayıp fonksiyonu": "Gelişmiş kayıp fonksiyonları",
    "sıralı / çok görevli": "Sıralı (ordinal) ve çok görevli öğrenme",
    "transformer çok görevli": "Sıralı (ordinal) ve çok görevli öğrenme",
    "hiyerarşik": "Sıralı (ordinal) ve çok görevli öğrenme",
    "karşıtlıklı öğrenme": "Karşıtlıklı (contrastive) öğrenme",
    "topluluk / karar kuralı": "Topluluk, füzyon ve yığınlama",
    "füzyon": "Topluluk, füzyon ve yığınlama",
    "birleştirme": "Topluluk, füzyon ve yığınlama",
    "üst-düzey": "Topluluk, füzyon ve yığınlama",
    "gürültü / veri merkezli": "Veri merkezli: etiket gürültüsü ve kalitesi",
    "etiket kalitesi": "Veri merkezli: etiket gürültüsü ve kalitesi",
    "donmuş temsil üzerinde yeniden öğrenme": "Donmuş temsil üzerinde yeniden öğrenme",
    "bilgi damıtma (donmuş T02 temsili)": "Bilgi damıtma (G82)",
    "parça düzeyi duygu birleştirme": "Cümle / karşıtlık parçası düzeyi (G82)",
}


def read_evidence_json(name: str) -> dict[str, Any] | None:
    path = EVIDENCE_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_evidence_csv(name: str) -> pd.DataFrame | None:
    path = EVIDENCE_DIR / name
    return pd.read_csv(path) if path.exists() else None


def report_figure(relative: str) -> Path | None:
    """reports/ altındaki kayıtlı bir grafik (ör. figures/final_g81/...); yoksa None."""
    path = config.REPORTS_DIR / relative
    return path if path.exists() else None


def experiment_inventory() -> pd.DataFrame | None:
    """Tüm deney envanteri (G79 betiğinin ürettiği CSV). ``sayılır`` sütunu gerçek deneyleri işaretler."""
    frame = read_evidence_csv("tum_deneyler_envanteri.csv")
    if frame is None:
        return None
    frame = frame.copy()
    frame["sayılır"] = frame["sayılır"].astype(str).str.lower().eq("true")
    frame["yöntem_ailesi"] = frame["aile"].map(FAMILY_GROUPS).fillna(frame["aile"])
    return frame


def family_summary(inventory: pd.DataFrame) -> pd.DataFrame:
    """Yöntem ailesi başına gerçek deney sayısı ve en iyi Macro-F1 — ölçüldüğü küme ile birlikte (kümeler karıştırılmaz)."""
    real = inventory[inventory["sayılır"]].copy()
    real["macro_f1"] = pd.to_numeric(real["macro_f1"], errors="coerce")
    rows = []
    for fam, part in real.groupby("yöntem_ailesi"):
        scored = part.dropna(subset=["macro_f1"])
        best = scored.loc[scored["macro_f1"].idxmax()] if len(scored) else None
        rows.append({"Yöntem ailesi": fam, "Gerçek deney": len(part),
                     "En iyi Macro-F1": float(best["macro_f1"]) if best is not None else None,
                     "En iyi deney": str(best["kimlik"]) if best is not None else "—",
                     "Ölçüldüğü küme": str(best["değerlendirme_kümesi"]) if best is not None else "—",
                     "Aşamalar": ", ".join(sorted(part["aşama"].astype(str).str.split(" ").str[0].unique()))})
    return pd.DataFrame(rows).sort_values("Gerçek deney", ascending=False).reset_index(drop=True)


def verify_protected_hashes() -> dict[str, Any]:
    """G80 korunan artefakt listesindeki dosyaların SHA-256 özetini yeniden hesaplar (yalnız okuma).
    Eksik dosya 'eksik' olarak raporlanır (ör. model ağırlıkları olmayan yeni bir klon)."""
    import hashlib

    record = read_evidence_json("g80_korunan_hashler.json")
    if not record:
        return {"available": False, "rows": [], "matched": 0, "total": 0, "missing": 0}
    rows = []
    for item in record["dosyalar"]:
        path = config.PROJECT_ROOT / item["dosya"]
        if not path.exists():
            status = "eksik"
        else:
            h = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    h.update(block)
            status = "eşleşiyor" if h.hexdigest() == item["sha256"] else "UYUŞMUYOR"
        rows.append({"Dosya": item["dosya"], "Durum": status, "Kayıtlı özet": item["sha256"][:16] + "…"})
    return {"available": True, "rows": rows, "matched": sum(r["Durum"] == "eşleşiyor" for r in rows),
            "total": len(rows), "missing": sum(r["Durum"] == "eksik" for r in rows)}


def acceptance_record() -> dict[str, Any] | None:
    """G83 kabul kaydı: ölçülmüş test sayısı, bütünlük denetimi ve tarayıcı kabulü (scripts/g83_kabul_kaydi.py)."""
    path = APP_EVIDENCE / "g83_kabul_kaydi.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def runtime_versions() -> dict[str, str]:
    import platform

    import sklearn
    import streamlit

    versions = {"Python": platform.python_version(), "Streamlit": streamlit.__version__, "scikit-learn": sklearn.__version__,
                "NumPy": np.__version__, "pandas": pd.__version__}
    try:
        import torch
        import transformers

        versions.update({"PyTorch": torch.__version__, "Transformers": transformers.__version__})
    except ImportError:
        versions["PyTorch"] = "kurulu değil"
    return versions
