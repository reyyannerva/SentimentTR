# G09.2 Sonuçları ve Nihai Model Seçimi

> Bu belgedeki tüm sayılar **validation** (15.949 kayıt) veya **train içi dev ayrımı** (7.441 kayıt)
> sonuçlarıdır. Bağımsız test bölümü seçim dondurulana kadar açılmamıştır.

## 1. Colab paketlerinin doğrulanması

İki paket (`T01`, `T02`) de eksiksiz indirildi:

- Her biri ≈ 444 MB.
- ZIP CRC denetimi hatasız.
- Paket içindeki 13 dosyanın SHA-256 özetleri Colab manifestiyle birebir aynı.
- Bölme fingerprint'i (`4aa0b26a…`) ve dışa aktarım CSV özeti (`275733f3…`) onaylı değerlerle eşleşiyor.
- Ağırlıklar yalnızca safetensors biçiminde; pickle dosyası yok.
- Eğitim Tesla T4 GPU'da, torch 2.14.1 ve transformers 4.57.6 ile yapıldı. BERTurk revizyonu `b6e1de16`.

Colab çalışma zamanına artık gerek yoktur.

## 2. Bağımsız yerel doğrulama

- Validation metrikleri Colab raporuna güvenilmeden, logit'ler ve yerel etiketlerle yeniden hesaplandı;
  Colab'ın raporladığı değerlerle tutarlı çıktı.
- **Tam validation CPU eşitliği (T02):**
  - 15.949 metnin 15.948'inde etiket aynı (%99,994).
  - En büyük logit farkı 0,011; en büyük olasılık farkı 0,002. Bu farklar GPU fp16 ile CPU fp32 hesaplama
    farkından kaynaklanır.
  - CPU üzerinden hesaplanan Macro-F1 0,6921; Colab logit'leriyle 0,6922.
- G091-010 modeli yeniden yüklenip validation tahminleri üretildi. Raporlanan Macro-F1 (0,657076) birebir
  yeniden üretildi.

## 3. Validation sonuçları

| Model | Accuracy | Macro-P | Macro-R | **Macro-F1** | Weighted-F1 | F1 Olumsuz | F1 Nötr | F1 Olumlu | Macro-F1 %95 GA* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| G091-010 (TF-IDF LR+SVC) | 0,9083 | 0,6406 | 0,6764 | 0,6571 | 0,9121 | 0,681 | 0,332 | 0,958 | 0,641–0,672 |
| G091-019 (TF-IDF + e5 füzyon) | 0,9095 | – | – | 0,6568 | 0,9126 | 0,680 | 0,332 | 0,959 | CV 0,6544 ± 0,0015 |
| T01 BERTurk | **0,9242** | 0,6647 | 0,6473 | 0,6513 | 0,9192 | 0,698 | 0,288 | 0,967 | 0,635–0,667 |
| **T02 BERTurk, sınıf ağırlıklı** | 0,9216 | 0,6809 | **0,7065** | **0,6922** | **0,9250** | 0,719 | **0,391** | 0,967 | 0,678–0,707 |
| T04 T02 + G091-010 füzyon | 0,9219 | 0,6820 | 0,7053 | 0,6925 | 0,9249 | **0,722** | 0,389 | 0,967 | 0,677–0,707 |

\* Grup düzeyinde eşleştirilmiş bootstrap: 2.000 yineleme, seed 42.

**Eşleştirilmiş farklar** (T02 eksi diğer model, %95 güven aralığı):

| Karşılaştırma | Macro-F1 farkı | Nötr+Olumsuz F1 toplam farkı |
|---|---:|---:|
| T02 − G091-010 | +0,035 [0,023; 0,049] | +0,097 [0,059; 0,137] |
| T02 − T01 | +0,041 [0,024; 0,060] | +0,123 [0,073; 0,178] |
| T02 − T04 | −0,000 [−0,006; 0,006] | −0,001 [−0,019; 0,017] |

T02'nin klasik en iyi modele (G091-010) üstünlüğü istatistiksel olarak belirgindir. T02 ile T04 arasında
ölçülebilir bir fark yoktur.

**T02 karışıklık matrisi** (satır = gerçek, sütun = tahmin; sırası Olumsuz / Nötr / Olumlu):

| Gerçek \ Tahmin | Olumsuz | Nötr | Olumlu |
|---|---:|---:|---:|
| Olumsuz | 641 | 171 | 75 |
| Nötr | 134 | 338 | 302 |
| Olumlu | 120 | 448 | 13.720 |

## 4. Eğitim geçmişi ve aşırı öğrenme

| | T01 | T02 |
|---|---|---|
| En iyi kontrol noktası | 1.046. adım (0,5 epoch) | 6.276. adım (3,0 epoch) |
| Erken durdurma | Evet, 1,5 epoch'ta | Hayır, 3 epoch sınırına ulaştı |
| Dev Macro-F1 seyri | 0,634 → 0,615 → 0,630 | 0,672 → 0,679 → 0,674 → 0,691 → 0,690 → 0,694 |
| Dev kaybı seyri | En düşük 1,0 epoch'ta (0,197) | En düşük 2,0 epoch'ta (0,217), sonra 0,227'ye yükseldi |
| Eğitim örneklemi Macro-F1 | 0,695 | 0,841 |
| Açık (eğitim örneklemi − validation) | 0,043 | 0,149 |

**Yorum:**

- **T01'in küçük açığı iyi genelleme değildir.** Ağırlıksız kayıp, dengesiz veride Nötr sınıfını neredeyse hiç
  öğrenmemiştir: eğitim örnekleminde bile Nötr F1 0,36, validation'da 0,29. Bu, azınlık sınıflarında eksik
  öğrenmedir (underfitting). Açık bu yüzden küçük görünür.
- **T02 sınıf ağırlıklarıyla azınlık sınıflarını öğrenmiştir.** Validation Nötr recall 0,24'ten 0,44'e çıktı.
  Ancak 2. epoch'tan sonra dev kaybı yükselirken eğitim kaybı düşmeye devam etmiştir; bu, aşırı öğrenmenin
  başladığını gösterir. Dev Macro-F1 son epoch'ta yalnızca +0,003 artmıştır, bu da ölçüm gürültüsü
  düzeyindedir.
- T02'nin açığı (0,149), G091-010'un açığından (0,165) biraz küçüktür. Buna karşın validation Macro-F1
  0,035 daha yüksektir; yani BERTurk aynı veriden daha iyi genelleyen bir karar sınırı öğrenmiştir. Açık
  0,05 hedefinin altına **inmemiştir**; aşırı öğrenme çözülmüş değildir.
- Dev (0,694) ile validation (0,692) Macro-F1 değerleri birbirine çok yakındır. Bu, dev'e dayalı kontrol
  noktası seçiminin belirgin bir iyimserlik yaratmadığını gösterir.

**Hedeflere göre durum:**

| Hedef | Gerçekleşen | Sonuç |
|---|---|---|
| Macro-F1 ≥ 0,70 | 0,692 | Karşılanmadı |
| Accuracy ≥ 0,92 | 0,922 | Karşılandı |
| Olumsuz F1 ≥ 0,70 | 0,719 | Karşılandı |
| Nötr F1 ≥ 0,40 | 0,391 | Karşılanmadı (yaklaşık) |

Nötr sınıfının zorluğu büyük ölçüde etiket tanımından kaynaklanır. 3 yıldızlı yorumların bir kısmı metin
olarak açıkça olumlu ya da olumsuzdur (bkz. G09.1 etiket gürültüsü analizi). Etiketler yıldızdan türetilmiş
zayıf etiketlerdir; bu sonuçlar "yıldız sınıfı tahmini" başarısını ölçer, insan tarafından doğrulanmış
anlamsal duygu başarısını değil.

## 5. T04 sözcüksel–bağlamsal füzyon

Sızıntıyı önlemek için şu kurallar uygulandı:

- G091-010 yapılandırması, dev ayrımı **hariç** train verisiyle yeniden eğitildi. Böylece iki model de dev
  kayıtlarını görmedi.
- Skorlar dev ayrımında standartlaştırıldı.
- Doğrusal skor ağırlığı dev ayrımında seçildi (w_BERTurk = 0,6).
- Validation bir kez ölçüldü.

SVC marjları olasılık olarak yorumlanmadı; yalnızca standartlaştırılmış karar skorları birleştirildi.

Füzyon dev ayrımında +0,010 kazanç gösterdi, ancak validation'da kazanç +0,0003 ile sınırlı kaldı. Dev
kazancının bir kısmı ağırlık seçiminin dev'e uyumundan kaynaklanır. Ek GPU eğitimi veya ek füzyon araması
yapılmadı; model geliştirme aşaması burada kapatıldı.

## 6. Nihai seçim: **G092-T02**

Onaylı politikanın uygulanışı:

1. En yüksek validation Macro-F1 T04'tür (0,6925). T02 (0,6922) 0,005 eşitlik aralığı içindedir.
2. Politikanın ilk eşitlik bozucusu Nötr+Olumsuz F1 toplamıdır. Bu ölçüt T04'ü 0,0011 farkla önde gösterir;
   ancak bu farkın bootstrap aralığı [−0,019; 0,017] sıfırı içerir, yani fark ölçüm çözünürlüğünün
   altındadır.
3. Bu nedenle bir sonraki ölçüt olan karmaşıklık ve çıkarım maliyeti uygulandı. T02 tek bir model ve tek bir
   ön işleme yolu kullanır; T04 buna ek bir TF-IDF modeli ekler ve ölçülebilir bir kazanç sağlamaz.

Bu ayrılık açıkça kayda geçirilmiştir (`reports/metrics/final_model_selection.json`).

**Hafif alternatif: G091-010.** 9,1 MB, torch gerektirmez, ≈6 ms/metin. Düşük kaynaklı ortamlar için
belgelenmiştir; validation Macro-F1 değeri 0,035 daha düşüktür.

**Çalışma maliyeti (T02, CPU, 8 iş parçacığı):**

| Ölçüt | Değer |
|---|---|
| Disk | 424 MB |
| Yükleme süresi | ≈3–4 sn |
| Model belleği | ≈260 MB |
| Süreç belleği | ≈0,87 GB |
| Tek yorum | ≈29 ms (medyan) |
| Toplu işleme | ≈49 metin/sn (uzunluğa göre sıralı toplu işleme) |

**Güvenilirlik kalibrasyonu:**

- İzotonik regresyon, yalnızca dev ayrımı üzerinde fit edildi. "Tahminin doğru olma olasılığı"nı tahmin eder.
- Validation ECE: ham değer 0,026, kalibrasyon sonrası 0,007.

Seçim ve dondurulmuş artefakt özetleri `reports/metrics/final_model_registry.json` dosyasındadır. G10, bu
özetleri doğrulamadan çalışmaz.
