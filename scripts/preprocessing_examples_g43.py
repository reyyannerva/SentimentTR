"""G43 — Türkçe ön işlemenin önce/sonra örnekleri (SENTETİK girdiler; gerçek ön işleme fonksiyonlarıyla).

Kullanım:  python scripts/preprocessing_examples_g43.py
Çıktı:     reports/final_evidence/eda_on_isleme/g43_on_isleme_ornekleri.md
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentimenttr.features import prepare_inference_texts  # noqa: E402
from sentimenttr.preprocessing import preprocess_text  # noqa: E402
from sentimenttr.transformer_integration import mask_mentions  # noqa: E402

EXAMPLES = [
    ("Türkçe I/İ", "IŞIK ÇOK İYİ, İADE ETMEDİM"),
    ("Unicode birleşik karakter (NFD → NFC)", "Gu\u0308zel u\u0308ru\u0308n"),
    ("E-posta maskeleme", "Satıcıya ornek.kisi@ornek.com adresinden yazdım, cevap yok"),
    ("URL maskeleme", "Aynısını https://ornek.invalid/urun?id=5 adresinde daha ucuza gördüm."),
    ("Telefon maskeleme", "Kargo 0532 123 45 67 numarasından aradı, çok ilgiliydi"),
    ("Kontrol karakteri ve fazla boşluk", "Çok\tgüzel\n\n   ürün   "),
    ("Emoji ve noktalama korunur", "Süper!!! 😍 hızlı kargo 👍"),
    ("Tekrarlı harf (dokunulmaz)", "Süperrrr ya bayıldımmm"),
    ("Olumsuzlama eki (dokunulmaz)", "Beğenmedim, hiç kaliteli değil"),
    ("@kullanıcı (yalnız Transformer girdisinde)", "@magaza_destek teşekkürler, çok iyi"),
]


def main() -> int:
    lines = ["# G43 — Ön işleme önce/sonra örnekleri", "",
             "Girdiler sentetiktir. 'clean_text' = `preprocessing.preprocess_text` (eğitim verisine uygulanan kural); "
             "'çıkarım girdisi' = `features.prepare_inference_texts` (uygulamada kullanılan); 'Transformer girdisi' = "
             "çıkarım girdisi + `mask_mentions`. Kök bulma, durak sözcük silme ve noktalama/emoji silme YAPILMAZ "
             "(olumsuzlama ekleri ve duygu ipuçları korunur).", "",
             "| Durum | Ham | clean_text | Transformer girdisi | Eğitim = çıkarım? |", "|---|---|---|---|---|"]
    for name, raw in EXAMPLES:
        clean = preprocess_text(raw)
        inf = prepare_inference_texts([raw])[0]
        trf = mask_mentions(inf)
        esc = lambda s: s.replace("|", "/").replace("\n", "\\n").replace("\t", "\\t")  # noqa: E731
        lines.append(f"| {name} | `{esc(raw)}` | `{esc(clean)}` | `{esc(trf)}` | {'evet' if clean == inf else 'HAYIR'} |")
    lines += ["", "## Büyük/küçük harf hipotezi (H1) — ölçülmemiş", "",
              "T02, *cased* bir BERTurk modelidir (dbmdz/bert-base-turkish-cased) ancak küçük harfe çevrilmiş `clean_text` ile "
              "ince ayarlanmıştır. Özgün harf düzeninin Nötr/Olumsuz başarımını değiştirip değiştirmediği **ölçülmemiştir**; "
              "G37 Colab deneyi P01 (text_view=cased_masked) bunu sınamak için tasarlanmıştır (docs/g37_deney_envanteri.md). "
              "Sonuç gelmeden 'küçük harf dönüşümü zarar verdi/yararlı oldu' denmemelidir. Uygulamada girdi her zaman küçük "
              "harfe çevrildiği için 'ÜRÜN ÇOK GÜZEL' ile 'ürün çok güzel' aynı olasılıkları üretir (G49 tanılama #36/#37) — "
              "bu tutarlılık kanıtıdır, H1 hakkında kanıt değildir."]
    out = ROOT / "reports" / "final_evidence" / "eda_on_isleme" / "g43_on_isleme_ornekleri.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
