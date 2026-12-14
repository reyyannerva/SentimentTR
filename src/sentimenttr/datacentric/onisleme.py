"""G62 — Türkçe ön işleme laboratuvarı: ayrı, yeniden üretilebilir metin görünümleri.

Her görünüm özgün metinden türetilir; özgün metin ve diğer görünümler değişmez. Görünümler yalnızca araştırma
deneylerinde kullanılır (T02 ve uygulama etkilenmez).

P0  özgün maskeli metin (harf korunmuş, ``cased_masked``)                — en az müdahale
P1  P0 + NFC + görünmez karakter / boşluk onarımı
P2  P1 + Türkçe-bilinçli küçük harf (I→ı, İ→i)                          — T02'nin gördüğü biçime denk
P3  P1 + yalnız güvenli karakter onarımı (harf korunur; ``ﬁ`` vb. NFKC uyumluluk karakterleri)
P4  P2 + denetimli gayriresmî yazım normalizasyonu (küçük, açık bir sözlük; anlam değiştiren eşleme yok)
P5  P2 + harf tekrarı sadeleştirme + yoğunluk belirteci (``çoook`` → ``çok <UZAT>``)
P6  P2 + emoji → Türkçe ad belirteci (``👎`` → `` emj_basparmak_asagi ``); [UNK] kaybını önler
P7  P2 + noktalama sinyali belirteçleri (``!!!`` → `` <UNLEM3> ``, ``??`` → `` <SORU2> ``, ``...`` → `` <UCNOKTA> ``)
P8  P2 + olumsuzlama belirteçleri (değil/yok/hiç/asla/olmaz ve -mA- olumsuzluk eki işaretlenir; kapsam 3 sözcük)
P9  P2 + biçimbilim yardımcı görünümü: her sözcüğe kaba kök (ilk 5 harf) eklenir (tam çözümleyici değildir)
P10 P2 + yan cümle farkındalığı: karşıtlık bağlacından sonraki bölüm ``<KARSIT>`` ile işaretlenir ve tekrarlanır
P11 P5 + P6 + P7 + P8 + P10 (yalnızca bireysel kanıtı olanlar birleştirilmelidir; burada tanı amaçlı tümü)

Kök bulma, durak sözcük atma ve yazım düzeltme bilinçli olarak YOKTUR: duygu taşıyan ekleri (-mA-, -sIz) ve
"değil/hiç" gibi durak listelerinde yer alan sözcükleri yok ederler (bkz. rapor §6).
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

CONTRAST = ("ama", "fakat", "ancak", "lakin", "yalnız", "sadece", "ne var ki", "buna rağmen", "yine de", "oysa")
NEGATORS = ("değil", "degil", "yok", "hiç", "hic", "asla", "olmaz", "olmadı", "olmadi", "yoktu", "değildi", "degildi")

# Denetimli, anlamı koruyan gayriresmî yazım eşlemeleri (yalnız tek anlamlı, sık biçimler)
INFORMAL = {
    "cok": "çok", "çk": "çok", "gzl": "güzel", "guzel": "güzel", "tşk": "teşekkür", "tsk": "teşekkür",
    "tesekkur": "teşekkür", "teşekkürler": "teşekkür", "slm": "selam", "mrb": "merhaba", "bi": "bir",
    "birşey": "bir şey", "herşey": "her şey", "hersey": "her şey", "kotu": "kötü", "begendim": "beğendim",
    "beyendim": "beğendim", "begenmedim": "beğenmedim", "urun": "ürün", "ürünü": "ürünü", "kargo": "kargo",
    "tavsiye": "tavsiye", "ederim": "ederim", "gercekten": "gerçekten", "kesinlikle": "kesinlikle",
    "yanlız": "yalnız", "yalniz": "yalnız", "degil": "değil", "hic": "hiç", "boyle": "böyle", "oyle": "öyle",
    "geldi": "geldi", "iade": "iade", "fiyat": "fiyat", "kalite": "kalite", "kaliteli": "kaliteli",
    "kalitesiz": "kalitesiz", "sorunsuz": "sorunsuz", "mukemmel": "mükemmel", "muhtesem": "muhteşem",
    "harika": "harika", "berbat": "berbat", "idare": "idare", "eder": "eder", "fena": "fena", "orta": "orta",
}

EMOJI_NAMES = {
    "👍": "basparmak_yukari", "👎": "basparmak_asagi", "😊": "gulumseme", "🙂": "hafif_gulumseme",
    "😍": "kalp_goz", "🥰": "kalpli_gulumseme", "🤩": "yildiz_goz", "❤": "kalp", "💯": "yuz_puan",
    "😡": "kizgin", "😠": "ofkeli", "😞": "uzgun", "😔": "dusunceli_uzgun", "😢": "aglama", "😭": "hickira",
    "😐": "notr_yuz", "😑": "ifadesiz", "🙄": "goz_devirme", "🤮": "kusma", "🤢": "mide_bulantisi",
    "😒": "memnuniyetsiz", "☹": "kaslari_catik", "🙁": "hafif_uzgun", "😕": "saskin", "🤔": "dusunen",
    "😂": "gulmekten_aglama", "🤣": "kahkaha", "😁": "sirits", "😀": "genis_gulumseme", "😃": "mutlu",
    "🙏": "dua", "👌": "tamam", "✨": "parilti", "💕": "iki_kalp", "💖": "parlayan_kalp", "🫶": "kalp_eller",
    "🤍": "beyaz_kalp", "🖤": "siyah_kalp", "💔": "kirik_kalp", "😤": "burnundan_soluma", "🥲": "buruk_gulumseme",
    "😌": "rahatlamis", "🥺": "yalvaran", "😏": "alayci", "🙃": "ters_gulumseme", "🫠": "eriyen",
}
_EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF☀-➿⭐❤]")
_ZERO_WIDTH = re.compile(r"[​-‏⁠﻿️]")
_WS = re.compile(r"\s+")
_REPEAT = re.compile(r"([a-zçğıöşü])\1{2,}", re.IGNORECASE)
_WORD = re.compile(r"\w+", re.UNICODE)
# -mA- olumsuzluk eki (fiil + ma/me + zaman/kişi eki): beğenmedim, olmamış, gelmedi, yaramıyor, sevmezsiniz
_NEG_SUFFIX = re.compile(r"^\w{2,}?(m[ae]d[iıuü]|m[ae]m[iıuü]ş|m[ıiuü]yor|m[ae]z|m[ae]y[ae]c[ae]k|m[ae]s[iı]n)\w*$")


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def p1(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = _ZERO_WIDTH.sub("", s)
    return _WS.sub(" ", s).strip()


def p3(s: str) -> str:
    out = []
    for ch in p1(s):
        if _EMOJI_RE.match(ch) or ch.isspace():
            out.append(ch)
            continue
        k = unicodedata.normalize("NFKC", ch)
        out.append(k if len(k) == 1 or k.isalpha() else ch)
    return "".join(out)


def p2(s: str) -> str:
    return tr_lower(p1(s))


def p4(s: str) -> str:
    return " ".join(INFORMAL.get(w, w) for w in p2(s).split(" "))


def _rep(t: str) -> str:
    def one(w: str) -> str:
        return _REPEAT.sub(lambda m: m.group(1), w) + " <UZAT>" if _REPEAT.search(w) else w
    return " ".join(one(w) for w in t.split(" "))


def _emo(t: str) -> str:
    return _WS.sub(" ", _EMOJI_RE.sub(lambda m: f" emj_{EMOJI_NAMES.get(m.group(0), 'diger')} ", t)).strip()


def _punc(t: str) -> str:
    t = re.sub(r"!{2,}", lambda m: f" <UNLEM{min(len(m.group(0)), 3)}> ", t)
    t = re.sub(r"\?{2,}", lambda m: f" <SORU{min(len(m.group(0)), 3)}> ", t)
    t = re.sub(r"\.{3,}|…", " <UCNOKTA> ", t)
    return _WS.sub(" ", t).strip()


def _neg(t: str, scope: int = 3) -> str:
    out: list[str] = []
    for w in t.split(" "):
        bare = re.sub(r"\W", "", w)
        if bare in NEGATORS:
            # "değil/yok" genelde önceki sözcükleri olumsuzlar: kapsamdaki öncekileri işaretle
            for j in range(max(0, len(out) - scope), len(out)):
                if not out[j].endswith("_NEG") and "<" not in out[j]:
                    out[j] = out[j] + "_NEG"
            out.append(w + " <OLUMSUZ>")
        elif _NEG_SUFFIX.match(bare):
            out.append(w + " <OLUMSUZ_EK>")
        else:
            out.append(w)
    return " ".join(out)


def _stem5(w: str) -> str:
    return re.sub(r"\W", "", w)[:5]


def _morph(t: str) -> str:
    return " ".join(w + (f" kok_{_stem5(w)}" if len(_stem5(w)) >= 5 and len(w) > 5 else "") for w in t.split(" "))


def _clause(t: str) -> str:
    low = f" {t} "
    pos = max(low.rfind(f" {c} ") for c in CONTRAST)
    return t if pos < 0 else f"{t} <KARSIT> {low[pos:].strip()}"


def p5(s: str) -> str:
    return _rep(p2(s))


def p6(s: str) -> str:
    return _emo(p2(s))


def p7(s: str) -> str:
    return _punc(p2(s))


def p8(s: str) -> str:
    return _neg(p2(s))


def p9(s: str) -> str:
    return _morph(p2(s))


def p10(s: str) -> str:
    return _clause(p2(s))


def p11(s: str) -> str:
    return _clause(_neg(_punc(_emo(_rep(p2(s))))))


VIEWS = {"P0": lambda s: s, "P1": p1, "P2": p2, "P3": p3, "P4": p4, "P5": p5, "P6": p6, "P7": p7, "P8": p8,
         "P9": p9, "P10": p10, "P11": p11}


def make_view(texts: pd.Series, name: str) -> pd.Series:
    """``texts``: harf düzeni korunmuş maskeli metin (``cased_masked``)."""
    return texts.map(VIEWS[name])


def linguistic_features(texts: pd.Series) -> pd.DataFrame:
    """G65 dilsel özellikleri (etiket/yıldız kullanmaz): uzunluk, sözcük çeşitliliği, olumsuzlama, karşıtlık,
    emoji, noktalama, harf tekrarı, büyük harf payı."""
    rows = []
    for s in texts:
        low = tr_lower(s)
        words = _WORD.findall(low)
        n = max(1, len(words))
        rows.append({
            "len_char": len(s), "len_word": len(words), "ttr": len(set(words)) / n,
            "neg_word": sum(w in NEGATORS for w in words), "neg_suffix": sum(bool(_NEG_SUFFIX.match(w)) for w in words),
            "contrast": sum(f" {c} " in f" {low} " for c in CONTRAST), "emoji": len(_EMOJI_RE.findall(s)),
            "exclaim": s.count("!"), "question": s.count("?"), "ellipsis": s.count("...") + s.count("…"),
            "repeat": len(_REPEAT.findall(low)), "upper_share": sum(c.isupper() for c in s) / max(1, len(s)),
            "no_tr_char": int(not re.search(r"[çğıöşüÇĞİÖŞÜ]", s) and len(words) >= 3),
        })
    return pd.DataFrame(rows)
