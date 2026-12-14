"""Ön işleme ablasyonu için metin görünümleri (aynı kayıtlar, aynı etiketler, yalnızca model girdisi farklı).

| Görünüm | Tanım | Hipotez |
|---|---|---|
| ``clean_lower`` | Mevcut G04 ``clean_text`` + @kullanıcı maskesi (NFC, Türkçe küçük harf, kontrol karakteri, boşluk, e-posta/URL/telefon maskesi). **T02 girdisi.** | Referans |
| ``cased_masked`` | Aynı maskeler, ancak **özgün büyük/küçük harf korunur**. | T02 *cased* BERTurk'tür; ön eğitim dağılımına uygun girdi bilgi kazandırabilir |
| ``classic_aggressive`` | ``clean_lower`` + noktalama, emoji ve rakamların silinmesi (klasik NLP boru hattı). | Aşırı temizlik transformer için bilgi kaybıdır (ünlem, emoji, "!" ve "?" duygu ipucudur) |
| ``normalized_repeats`` | ``cased_masked`` + 3+ kez yinelenen karakterlerin 2'ye indirilmesi ("çoooook" → "çook", "!!!!" → "!!"). | Alt sözcük bölünmesini azaltır, vurgu bilgisini (tekrar var/yok) korur |

Kurallar: kayıt sayısı ve sırası değişmez; boş kalan metin silinmez (tokenizer yalnızca [CLS][SEP] görür); gizlilik
maskeleri her görünümde aynıdır. ``cased_masked`` görünümünün Türkçe küçük harfe çevrilmiş hâli ``clean_lower`` ile
bire bir aynı olmalıdır — paket oluşturulurken bu eşitlik her satır için doğrulanır.
"""

from __future__ import annotations

import re
import unicodedata

VIEWS = ("clean_lower", "cased_masked", "classic_aggressive", "normalized_repeats")
DEFAULT_VIEW = "clean_lower"

TURKISH_LOWER = str.maketrans({"I": "ı", "İ": "i"})
CONTROL = re.compile(r"[\x00-\x1f\x7f]")
SPACE = re.compile(r"\s+")
REPEAT = re.compile(r"(.)\1{2,}", re.DOTALL)
MASK_TOKEN = re.compile(r"<(?:email|url|phone|mention)>")
# Türkçe harfler + Latin harfler dışındaki her şey (noktalama, emoji, rakam) klasik görünümde silinir.
NON_LETTER = re.compile(r"[^a-zçğıöşüâîû\s]")


def turkish_lower(text: str) -> str:
    return text.translate(TURKISH_LOWER).lower()


def base_normalize(text: str) -> str:
    """Büyük/küçük harf DIŞINDA G04 ile aynı normalizasyon: NFC, kontrol karakteri → boşluk, boşluk sıkıştırma."""
    text = unicodedata.normalize("NFC", str(text))
    text = CONTROL.sub(" ", text)
    return SPACE.sub(" ", text).strip()


def cased_masked(review_body: str) -> str:
    """Özgün harf düzeniyle, G04 + @kullanıcı maskeleri uygulanmış metin.

    Maskeler G04 ile **aynı** düzenli ifadelerle uygulanır (``preprocessing`` ve ``transformer_integration`` modülleri;
    büyük/küçük harfe duyarsız). Böylece ``turkish_lower(cased_masked(x)) == clean_lower(x)`` olur.
    """
    from sentimenttr.preprocessing import (EMAIL_PATTERN, EMAIL_TOKEN, PHONE_PATTERN, PHONE_TOKEN, URL_PATTERN,
                                           _mask_url)
    from sentimenttr.transformer_integration import mask_mentions

    text = base_normalize(review_body)
    text = EMAIL_PATTERN.sub(EMAIL_TOKEN, text)
    text = URL_PATTERN.sub(_mask_url, text)
    text = PHONE_PATTERN.sub(PHONE_TOKEN, text)
    text = SPACE.sub(" ", text).strip()
    return mask_mentions(text)


def classic_aggressive(clean_lower_text: str) -> str:
    """Maske belirteçleri, noktalama, emoji ve rakamlar silinir; yalnızca harfler ve tek boşluk kalır."""
    text = MASK_TOKEN.sub(" ", clean_lower_text)
    text = NON_LETTER.sub(" ", text)
    return SPACE.sub(" ", text).strip()


def normalized_repeats(cased_text: str) -> str:
    """3+ tekrar → 2 tekrar. Maske belirteçleri (``<url>`` vb.) tekrar içermediği için korunur."""
    return SPACE.sub(" ", REPEAT.sub(r"\1\1", cased_text)).strip()


def build_views(review_body: str, clean_lower_text: str) -> dict[str, str]:
    cased = cased_masked(review_body)
    return {"clean_lower": clean_lower_text, "cased_masked": cased,
            "classic_aggressive": classic_aggressive(clean_lower_text), "normalized_repeats": normalized_repeats(cased)}


def view_change_summary(views: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    """Her görünüm için referansa (``clean_lower``) göre değişen kayıt payı ve ortalama karakter uzunluğu."""
    ref = views["clean_lower"]
    out = {}
    for name, texts in views.items():
        changed = sum(a != b for a, b in zip(texts, ref))
        out[name] = {"changed_share": round(changed / max(1, len(ref)), 6),
                     "mean_chars": round(sum(map(len, texts)) / max(1, len(texts)), 3),
                     "empty_records": int(sum(1 for t in texts if not t.strip()))}
    return out
