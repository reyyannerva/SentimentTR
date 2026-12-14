"""G23 — Girdi kalitesi denetimi (tekil ve toplu analiz için ortak).

Bu denetim sezgiseldir; genel bir alan dışı (OOD) tespiti **değildir**. Amaç, G16 davranış testinde görülen açık
hataları (rastgele klavye girdisi, yalnızca rakam/noktalama, yalnızca emoji) modele göndermeden yakalamaktır.

Durumlar:
* ``invalid``      — boş, yalnızca boşluk, sınırı aşan, harf ve emoji içermeyen (yalnızca rakam/noktalama) metin.
* ``unsupported``  — hiçbir sözcüğü eğitim sözlüğüyle eşleşmeyen metin (rastgele dizi, büyük olasılıkla Türkçe dışı).
                     Duygu etiketi gösterilmez.
* ``warning``      — yalnızca emoji (eğitimde çok nadir ve neredeyse tamamı olumlu: dev+validation'da 35 kayıt, 34'ü
                     Olumlu; olumsuz emoji yorumlama kanıtı yok) ya da sözcüklerin yarıdan azı tanınıyor (≥ 3 sözcük).
                     Tahmin gösterilir; güven düzeyi en fazla "Düşük".

Sözcük eşleştirme Türkçenin eklemeli yapısını gözetir: tam eşleşme, Türkçe karakter katlanmış eşleşme, harf tekrarı
sadeleştirilmiş eşleşme, sözlükteki ≥ 4 harfli bir kökle başlama (ör. "verimsizdi") veya sözlüğe yakın yazım
(difflib benzerliği ≥ 0,8; ör. "mükemmmeeele"). Yanlış ret oranı validation'da ölçülür (g23_kalibrasyon.json değil,
g23_girdi_kalitesi.json).
* ``ok``           — modele gönderilir.

Sözlük, yalnızca **train** bölümünün ``clean_text`` sözcüklerinden (en az 3 belgede geçen) yerel olarak üretilir ve Git
dışında tutulur (``artifacts/models/lexicon/train_unigrams.txt``). Türkçe karakter katlanmış biçimler de eklenir;
böylece "cok guzel" gibi yazımlar reddedilmez. Sözlük yoksa yalnızca yapısal kurallar uygulanır.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

from sentimenttr import config

MAX_INPUT_CHARS = 5000
LEXICON_PATH = config.MODELS_DIR / "lexicon" / "train_unigrams.txt"
FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")
KNOWN_RATIO_WARNING = 0.5


def _lower_tr(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("I", "ı").replace("İ", "i").lower()


def _squeeze(word: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1", word)


@lru_cache(maxsize=1)
def _prefixes(lexicon: frozenset[str]) -> frozenset[str]:
    return frozenset(w for w in lexicon if len(w) >= 4)


@lru_cache(maxsize=1)
def _folded(lexicon: frozenset[str]) -> frozenset[str]:
    """Aksansız (katlanmış) sözlük: 'urun' gibi Türkçe karaktersiz yazımlar 'ürün' ile eşleşir."""
    return frozenset(w.translate(FOLD) for w in lexicon)


def is_known(word: str, lexicon: frozenset[str]) -> bool:
    """Sözlükle eşleşme: tam, katlanmış, tekrar sadeleştirilmiş, ≥4 harfli kökle başlama veya yakın yazım."""
    import difflib

    variants = {word, word.translate(FOLD), re.sub(r"(.)\1+", r"\1", word), re.sub(r"(.)\1+", r"\1", word.translate(FOLD))}
    if variants & lexicon or {v.translate(FOLD) for v in variants} & _folded(lexicon):
        return True
    roots = _prefixes(lexicon)
    for v in variants:
        if any(v[:n] in roots for n in range(4, len(v))):
            return True
    if len(word) >= 4:
        folded = word.translate(FOLD)
        pool = [w for w in _folded(lexicon) if w[:1] == folded[:1] and abs(len(w) - len(folded)) <= 3]
        return bool(difflib.get_close_matches(folded, pool, n=1, cutoff=0.8))
    return False


@lru_cache(maxsize=1)
def load_lexicon(path: Path = LEXICON_PATH) -> frozenset[str] | None:
    if not path.exists():
        return None
    return frozenset(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def build_lexicon(min_docs: int = 3, path: Path = LEXICON_PATH) -> int:
    """Yalnızca train bölümünden sözlük üretir (validation/test kullanılmaz)."""
    import sqlite3
    from collections import Counter

    connection = sqlite3.connect(f"file:{config.DB_PATH.as_posix()}?mode=ro", uri=True)
    counts: Counter[str] = Counter()
    for (text,) in connection.execute("SELECT clean_text FROM silver_reviews WHERE split = 'train'"):
        words = {_squeeze(w) for w in WORD.findall(_lower_tr(text)) if len(w) >= 2}
        counts.update(words | {w.translate(FOLD) for w in words})
    vocab = sorted(w for w, n in counts.items() if n >= min_docs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(vocab), encoding="utf-8")
    load_lexicon.cache_clear()
    return len(vocab)


def assess(text: object, lexicon: frozenset[str] | None | bool = True) -> dict[str, Any]:
    """Bir girdinin kalitesini değerlendirir. ``lexicon=True`` varsayılan yerel sözlüğü yükler."""
    if lexicon is True:
        lexicon = load_lexicon()
    if not isinstance(text, str):
        return {"status": "invalid", "message": "Metin bekleniyordu.", "known_ratio": None, "words": 0}
    if not text.strip():
        return {"status": "invalid", "message": "Metin boş veya yalnızca boşluk içeriyor.", "known_ratio": None, "words": 0}
    if len(text) > MAX_INPUT_CHARS:
        return {"status": "invalid", "message": f"Metin {MAX_INPUT_CHARS} karakter sınırını aşıyor.", "known_ratio": None, "words": 0}
    words = [_squeeze(w) for w in WORD.findall(_lower_tr(text))]
    has_emoji = bool(EMOJI.search(text))
    if not words and not has_emoji:
        return {"status": "invalid", "message": "Metin harf içermiyor (yalnızca rakam, noktalama veya sembol). "
                                                 "Lütfen bir müşteri yorumu yazın.", "known_ratio": None, "words": 0}
    if not words:
        return {"status": "warning", "message": "Yorum yalnızca emoji içeriyor. Bu tür yorumlar eğitim verisinde çok nadir ve "
                                                 "neredeyse tamamı olumlu; model olumsuz emojileri güvenilir yorumlayamayabilir. "
                                                 "Güven düzeyi en fazla 'Düşük' olarak gösterilir.",
                "known_ratio": None, "words": 0, "emoji_only": True}
    if lexicon is None:
        return {"status": "ok", "message": "", "known_ratio": None, "words": len(words), "lexicon": False}
    candidates = [w for w in words if len(w) >= 2] or words
    known = [is_known(w, lexicon) for w in candidates]
    ratio = sum(known) / len(known)
    if ratio == 0:
        return {"status": "unsupported", "message": "Metindeki sözcüklerin hiçbiri eğitim verisinde görülmedi (rastgele "
                                                     "karakterler veya Türkçe dışı metin olabilir). Duygu tahmini gösterilmiyor.",
                "known_ratio": 0.0, "words": len(words)}
    if ratio < KNOWN_RATIO_WARNING and len(candidates) >= 3:
        return {"status": "warning", "message": f"Sözcüklerin yalnızca %{round(ratio * 100)} kadarı eğitim verisinde "
                                                 "görüldü; metin Türkçe dışı veya ürün yorumu dışı olabilir. Güven düzeyi "
                                                 "en fazla 'Düşük' olarak gösterilir.",
                "known_ratio": round(ratio, 3), "words": len(words)}
    return {"status": "ok", "message": "", "known_ratio": round(ratio, 3), "words": len(words)}


REPORT_JSON = config.METRICS_DIR / "g23_girdi_kalitesi.json"
PROBES = ["İyi.", "Kötü.", "Süper", "Berbat", "Eh", "cok guzel urun", "Çoook güzeeel", "mükemmmeeele", "verimsizdi",
          "asdfgh qwerty zxcvb", "sdfsdf", "1234567890", "...", "!!!???", "👎", "😍😍😍", "Çok güzel 😍",
          "The product is great, I love it.", "Das Produkt ist schlecht.", "   "]


def false_rejection_report() -> dict:
    """Validation'daki gerçek yorumlarda durum dağılımı (yanlış ret ölçümü) ve sentetik yoklama sonuçları."""
    import json
    import sqlite3
    import time

    connection = sqlite3.connect(f"file:{config.DB_PATH.as_posix()}?mode=ro", uri=True)
    texts = [t for (t,) in connection.execute("SELECT review_body FROM silver_reviews WHERE split = 'validation'")]
    started = time.time()
    statuses = [assess(t)["status"] for t in texts]
    counts = {k: statuses.count(k) for k in ("ok", "warning", "unsupported", "invalid")}
    report = {"stage": "G23 girdi kalitesi", "lexicon": {"source": "train clean_text, en az 3 belge", "size": len(load_lexicon() or [])},
              "validation_records": len(texts), "validation_status_counts": counts,
              "validation_rejection_share": round((counts["invalid"] + counts["unsupported"]) / len(texts), 5),
              "validation_warning_share": round(counts["warning"] / len(texts), 5),
              "ms_per_text": round((time.time() - started) * 1000 / len(texts), 2),
              "probes": {t: assess(t)["status"] for t in PROBES},
              "note": "Reddedilen 2 validation kaydı yalnızca noktalardan oluşur. Sezgisel denetimdir; genel OOD tespiti değildir."}
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    n = build_lexicon()
    print(f"Sözlük oluşturuldu: {LEXICON_PATH} ({n} sözcük, yalnızca train bölümü)")
    report = false_rejection_report()
    print(report["validation_status_counts"], report["validation_rejection_share"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
