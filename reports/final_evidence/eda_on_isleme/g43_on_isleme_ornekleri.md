# G43 — Ön işleme önce/sonra örnekleri

Girdiler sentetiktir. 'clean_text' = `preprocessing.preprocess_text` (eğitim verisine uygulanan kural); 'çıkarım girdisi' = `features.prepare_inference_texts` (uygulamada kullanılan); 'Transformer girdisi' = çıkarım girdisi + `mask_mentions`. Kök bulma, durak sözcük silme ve noktalama/emoji silme YAPILMAZ (olumsuzlama ekleri ve duygu ipuçları korunur).

| Durum | Ham | clean_text | Transformer girdisi | Eğitim = çıkarım? |
|---|---|---|---|---|
| Türkçe I/İ | `IŞIK ÇOK İYİ, İADE ETMEDİM` | `ışık çok iyi, iade etmedim` | `ışık çok iyi, iade etmedim` | evet |
| Unicode birleşik karakter (NFD → NFC) | `Güzel ürün` | `güzel ürün` | `güzel ürün` | evet |
| E-posta maskeleme | `Satıcıya ornek.kisi@ornek.com adresinden yazdım, cevap yok` | `satıcıya <email> adresinden yazdım, cevap yok` | `satıcıya <email> adresinden yazdım, cevap yok` | evet |
| URL maskeleme | `Aynısını https://ornek.invalid/urun?id=5 adresinde daha ucuza gördüm.` | `aynısını <url> adresinde daha ucuza gördüm.` | `aynısını <url> adresinde daha ucuza gördüm.` | evet |
| Telefon maskeleme | `Kargo 0532 123 45 67 numarasından aradı, çok ilgiliydi` | `kargo <phone> numarasından aradı, çok ilgiliydi` | `kargo <phone> numarasından aradı, çok ilgiliydi` | evet |
| Kontrol karakteri ve fazla boşluk | `Çok\tgüzel\n\n   ürün   ` | `çok güzel ürün` | `çok güzel ürün` | evet |
| Emoji ve noktalama korunur | `Süper!!! 😍 hızlı kargo 👍` | `süper!!! 😍 hızlı kargo 👍` | `süper!!! 😍 hızlı kargo 👍` | evet |
| Tekrarlı harf (dokunulmaz) | `Süperrrr ya bayıldımmm` | `süperrrr ya bayıldımmm` | `süperrrr ya bayıldımmm` | evet |
| Olumsuzlama eki (dokunulmaz) | `Beğenmedim, hiç kaliteli değil` | `beğenmedim, hiç kaliteli değil` | `beğenmedim, hiç kaliteli değil` | evet |
| @kullanıcı (yalnız Transformer girdisinde) | `@magaza_destek teşekkürler, çok iyi` | `@magaza_destek teşekkürler, çok iyi` | `<mention> teşekkürler, çok iyi` | evet |

## Büyük/küçük harf hipotezi (H1) — ölçülmemiş

T02, *cased* bir BERTurk modelidir (dbmdz/bert-base-turkish-cased) ancak küçük harfe çevrilmiş `clean_text` ile ince ayarlanmıştır. Özgün harf düzeninin Nötr/Olumsuz başarımını değiştirip değiştirmediği **ölçülmemiştir**; G37 Colab deneyi P01 (text_view=cased_masked) bunu sınamak için tasarlanmıştır (docs/g37_deney_envanteri.md). Sonuç gelmeden 'küçük harf dönüşümü zarar verdi/yararlı oldu' denmemelidir. Uygulamada girdi her zaman küçük harfe çevrildiği için 'ÜRÜN ÇOK GÜZEL' ile 'ürün çok güzel' aynı olasılıkları üretir (G49 tanılama #36/#37) — bu tutarlılık kanıtıdır, H1 hakkında kanıt değildir.
