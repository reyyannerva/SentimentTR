"""G58–G70 veri odaklı araştırma katmanı (yalıtılmış).

Bu paket özgün ETL'yi, bölümlemeyi, T02'yi ve uygulamayı DEĞİŞTİRMEZ. Yalnızca okur:

- G57 Colab paketi (fit/dev/val atamaları; test bölümü pakette yoktur),
- ``data/processed/reviews_cleaned.csv`` (yalnız train+validation satırları, ``product_name`` için),
- kayıtlı log-olasılıklar (T02, G21, G57).

Test bölümü hiçbir fonksiyonda yüklenmez; ``load_research_frames`` test satırlarını okuma aşamasında atar.
"""

DATACENTRIC_VERSION = "g58-1"
