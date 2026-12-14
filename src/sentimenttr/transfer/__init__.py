"""G57 — SentimentTR son, süre kısıtlı transfer öğrenme ve PEFT araştırması (notebook 07).

G37 laboratuvarından (``sentimenttr.lab``) **bağımsız** ve onu değiştirmeyen küçük bir alt paket. G37 paketi, defteri
ve sözleşmeleri dondurulmuştur; buradan yalnızca saf numpy yardımcıları (``lab.metrics``, ``lab.decision``) içe aktarılır.

Alt modüller:

* ``data``       — doğrulanmış G57 paketinden fit/dev/val çerçeveleri (test yoktur), sınıf ağırlıkları, parmak izi.
* ``budget``     — oturumlar arası birikimli GPU dakika bütçesi (90/180 dk, onaylı +60 dk uzatma).
* ``candidates`` — en çok üç birincil aday + koşullu doğrulama koşusu, reddedilen yöntemler ve gerekçeleri.
* ``models``     — kodlayıcı (tam ince ayar + katman bazlı LR azaltımı) ve kod çözücü (LoRA/QLoRA) sınıflandırıcıları.
* ``trainer``    — AMP-zamanlayıcı senkronlu, kısmi birikim doğru, süre sınırlı, devam ettirilebilir eğitim döngüsü.
* ``tapt``       — yalnız fit metinleriyle kısa görev-uyarlamalı ön eğitim (MLM) + [UNK] emoji belirteçleri.
* ``evaluation`` — çapraz uydurulmuş ofsetli dev skoru, dev'de uydurulan karar/füzyon, grup bootstrap + Holm.
* ``persist``    — her deneyden sonra ara paket (ZIP + SHA-256), isteğe bağlı Drive kopyası ve indirme.
* ``pipeline``   — profil orkestrasyonu (bütünlük → uygunluk → adaylar → füzyon → dışa aktarma).
* ``selftest``   — GPU'da da çalıştırılan eğitim döngüsü bütünlük testleri.
* ``package`` / ``importer`` — Colab paketi ve sonuçların yerel, güvenli içe aktarımı.
"""

TRANSFER_VERSION = "g57-1"
