# K1 / R15 — İnsan İncelemesi Yönergesi (60 kayıt)

**Amaç:** Yıldızdan türetilen etiketlerin metinle ne kadar uyuştuğunu **gerçek insan değerlendirmesiyle** ölçmek.

- Yapay zekâ bu etiketleri sizin yerinize üretmez.
- Etiketleme yapılmadan R15 tamamlandı sayılmaz.

## Başlatma

1. Proje klasöründe `start_insan_inceleme.bat` dosyasına çift tıklayın. Tarayıcıda <http://localhost:8502> açılır.
   Araç yalnızca bu bilgisayarda çalışır.
2. Sol panelde kısa bir **inceleyen adı** yazın (ör. `inceleyen1`).
   - Etiketleriniz `artifacts/evaluation/g19/<ad>.csv` dosyasına kaydedilir.
   - İkinci bir kişi kendi adıyla ayrı dosyaya etiketlerse uyum (Cohen κ) da hesaplanır.

## Kör etiketleme kuralları

- Ekranda **yalnızca yorum metni** görünür. Yıldız, yıldızdan türetilen etiket, model tahmini, güven puanı ve otomatik
  kategori bu aşamada gizlidir. Bunu `blind_view` işlevi ve `tests/test_human_review.py` sağlar.
- Her yorum için **yalnızca metne bakarak** genel duyguyu seçin:

| Etiket | Ne zaman |
|---|---|
| **Olumsuz** | Memnuniyetsizlik baskın (iade, bozuk, kötü, pişmanlık...) |
| **Nötr** | Ne olumlu ne olumsuz; çekinceli, dengeli veya yalnızca bilgi veren |
| **Olumlu** | Memnuniyet baskın |
| **Belirsiz** | Metinden karar verilemiyor (çok kısa, anlamsız, bağlam gerekli) |

- Hem olumlu hem olumsuz görüş varsa ayrıca **"Karışık duygu"** kutusunu işaretleyin. Baskın duyguyu yine seçin.
- Kargo veya satıcı şikâyeti ile ürün memnuniyeti birlikteyse, yorumun **ürünle ilgili genel tonunu** seçin ve not alanına
  "kargo" yazın.
- İroni veya alay sezerseniz kastedilen duyguyu seçin ve not alanına "ironi" yazın.
- Emin değilseniz **tahmin etmeyin**: "Belirsiz" seçin.

## İlerleme, düzeltme ve dışa aktarma

- **Kaydet ve sonrakine geç** her kayıtta etiketi diske atomik olarak yazar. Pencereyi kapatıp yeniden açtığınızda ilk
  etiketlenmemiş kayıttan devam edersiniz.
- Önceki bir kaydı düzeltmek için **Kayda git** alanını kullanın. Düzeltme sayısı kaydedilir; çift kayıt oluşmaz.
- 60 kaydın tamamı bitince **2. Karşılaştırma** aşaması açılır ve şunları gösterir:
  - insan ↔ yıldız etiketi uyumu;
  - insan ↔ model uyumu;
  - otomatik kategoriye göre sonuçlar.
- Özet `reports/metrics/g19_insan_inceleme.json` dosyasına **metin içermeden** yazılır. Komut satırından:
  `.venv\Scripts\python.exe -m sentimenttr.human_review --summary`.

## Süre ve dürüstlük

- Tahmini süre 60–90 dakika. Ara verebilirsiniz.
- Etiketler modele **otomatik eklenmez**; eğitim veya değerlendirme etiketlerini değiştirmez.
- Raporda yalnızca gerçekten etiketlenen kayıt sayısı ve inceleyen sayısı belirtilir.

## Doğrulanan teknik özellikler (G30)

| Özellik | Durum | Kanıt |
|---|---|---|
| Kör görünüm: yıldız, model tahmini, güven ve kategori gizli | Doğrulandı | `human_review.HIDDEN_COLUMNS`, `blind_view`; test `test_blind_view_hides_rating_prediction_and_category` |
| Karşılaştırma yalnızca 60/60 sonrası açılır | Doğrulandı | `review_main.py` 2. aşama koşulu |
| Atomik kayıt, devam, düzeltme, çift kayıt reddi | Doğrulandı | `save_annotation`, `_atomic_write_csv`; `test_save_correct_and_no_duplicates` |
| Kuyruk–review_id bütünlüğü | Doğrulandı | `validate_annotations`; `test_validation_rejects_mismatched_review_id_and_duplicates` |
| Çok inceleyenli κ | Doğrulandı | `test_inter_annotator_agreement` |
| Metin içermeyen özet dışa aktarımı | Doğrulandı | `write_summary` |
| **Gerçek insan etiketi** | **0 / 60. Bekliyor** | Kullanıcı eylemi gerekli |
