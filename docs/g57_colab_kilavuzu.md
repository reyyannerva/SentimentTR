# G57 Colab Çalıştırma Kılavuzu — 07 Transfer Öğrenme ve PEFT Defteri

Bu kılavuz, `notebooks/07_sentimenttr_final_transfer_learning_colab.ipynb` defterini Google Colab'da çalıştırmak
içindir. Teknik gerekçeler `docs/g57_transfer_teknik_rapor.md` dosyasındadır.

## 1. Gerekenler

| Dosya | Konum (bilgisayarınızda) | SHA-256 |
|---|---|---|
| Defter | `notebooks/07_sentimenttr_final_transfer_learning_colab.ipynb` | — |
| Paket | `data/export/sentimenttr_g57_colab_paketi.zip` (≈7,5 MB) | `data/export/sentimenttr_g57_colab_paketi.manifest.json` → `zip_sha256` (defterde gömülü) |

Paket yeniden üretilirse (`python -m sentimenttr.transfer.package`) defter de yeniden üretilmelidir
(`python scripts/build_notebook_07.py`). Aksi hâlde defter SHA uyuşmazlığıyla durur.

## 2. Adımlar

1. colab.research.google.com → Dosya → Not defteri yükle → 07 defteri.
2. `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU`. L4 veya A100 varsa onları seçin: bf16 kullanılır, daha
   hızlıdır ve GradScaler gerekmez.
3. **İlk kez:** Bölüm 8'de `PROFIL = "SMOKE_TEST"` → `Tümünü çalıştır`. Yaklaşık 5 dk sürer. Paket yükleme, GPU
   bütünlük testi, iki küçük aday, ara paketler ve son paket uçtan uca denenir. Skorlar anlamsızdır.
4. **Asıl araştırma:** `PROFIL = "FINAL_RESEARCH"` (180 dk) veya `"FAST_RESEARCH"` (90 dk) → `Tümünü çalıştır`.
5. Bölüm 9 paket ZIP'ini ister → bilgisayarınızdaki `sentimenttr_g57_colab_paketi.zip`'i seçin.
6. Tarayıcı "bu site birden çok dosya indirmek istiyor" diye sorarsa **İzin ver** deyin. Her aday bittiğinde bir ara
   paket iner.
7. Bölüm 12 bitince Bölüm 13–14 sonuç tablosunu, eğrileri ve kurala dayalı yorumu gösterir. Son paket
   (`g57_sonuclar_*.zip`) de iner.

## 3. Ayarlar (Bölüm 8)

| Ayar | Varsayılan | Açıklama |
|---|---|---|
| `PROFIL` | `FINAL_RESEARCH` | `SMOKE_TEST` / `FAST_RESEARCH` / `FINAL_RESEARCH` / `RESUME` |
| `EK_SURE_DK`, `EK_SURE_ONAY` | 0, False | En çok +60 dk. Onay `True` olmadan eklenmez. |
| `DRIVE_KULLAN` | False | True: tüm çıktı ve kontrol noktaları `MyDrive/sentimenttr_g57/` altına. Colab izin ister. RESUME için gerekir. |
| `OTOMATIK_INDIR` | True | Her ara paketi ve son paketi tarayıcıya indirir. |
| `AGIRLIK_ARA_PAKETTE` | hepsi True | fp16 ağırlıklar: K1 ≈35 MB bağdaştırıcı, K2 ≈0,22 GB, K3 ≈1,1 GB |
| `SON_PAKETE_AGIRLIK` | False | Son paket hafif kalır; ağırlıklar ara paketlerdedir. |

## 4. Ne olacak? (FINAL_RESEARCH, T4)

| Aşama | Ne yapar | Süre üst sınırı |
|---|---|---|
| Bütünlük | kayıp ve gradyan denetimi, kısmi birikim, fp16 taşmasında zamanlayıcı senkronu, ısınma, devam eşdeğerliği, LoRA. **Biri başarısızsa eğitim başlamaz.** | ≈1 dk |
| K1 Qwen3-1.7B + LoRA | model kartı (lisans + commit) → uygunluk ölçümü → plan → eğitim → ara paket. Uygunsuzsa 0.6B yedeği. | 50 dk |
| K2 BERTurk + TAPT | yalnız fit metinleriyle MLM (≤8 dk) → T02 tarifiyle ince ayar → ara paket | 22 dk |
| K3 XLM-R large | uygunluk → plan (≤2 epok) → eğitim → ara paket | 45 dk |
| Doğrulama | yalnız devam ölçütü sağlanırsa en iyi adayın 2. tohumu | kalan |
| Füzyon + istatistik | T02 + adaylar; bootstrap + Holm; terfi denetimi | ≈1–2 dk |
| Dışa aktarma | son paket (ağırlıksız, birkaç MB) | rezerv 8 dk |

Canlı tablo şunları gösterir:

* aşama, model, epok, geçen süre ve kalan bütçe;
* eğitilebilir parametre, GPU belleği, başarılı/atlanan güncelleme;
* Accuracy, Macro-F1 (ham ve çapraz ofset), en düşük sınıf F1, sınıf F1'leri, Nötr kesinlik ve duyarlılık;
* eğitim–dev açığı ve en iyi nokta.

Her değerlendirmede bir günlük satırı da yazılır.

## 5. Bağlantı koparsa

* **Drive açıksa:** aynı defterde `PROFIL = "RESUME"` → `Tümünü çalıştır`.
  * Tamamlanan adaylar yeniden eğitilmez.
  * Yarım kalan aday son kontrol noktasından sürer.
  * Bütçe `butce.json`'dan devam eder; yeni oturum harcanan süreyi sıfırlamaz.
* **Drive kapalıysa:** `/content` silinmiştir. İndirilmiş ara paketler güvendedir.
  * Kalan adayları yeni bir klasörde çalıştırmak bilinçli bir karardır, çünkü bütçe yeniden başlar.
  * Tamamlanan adayları yeniden eğitmeyin.

## 6. Sorun giderme

| Belirti | Neden / çözüm |
|---|---|
| `SHA-256 uyuşmazlığı` | Yanlış veya eski paket. Defteri ve paketi birlikte yeniden üretin. |
| `Kritik bütünlük denetimi başarısız` | Ortam uyumsuzluğu, örneğin Colab'ın transformers sürümü. Hata metni günlükte. Eğitim başlamaz; çıktıyı saklayın. |
| `K1 uygunsuz: sayısal/gradyan denetimi` | fp16'da Qwen3 kararsız. Otomatik olarak 0.6B denenir, sonra K2. |
| `… güncelleme atlandı — fp16 sayısal kararsızlık` | Koşu güvenle durdu. Yedek varsa denenir, yoksa sonraki aday çalışır. |
| `OOM → QLoRA` / `OOM → yarım mikro-parti` | Bellek yetmedi. Otomatik yedek: QLoRA ya da etkin partiyi koruyarak gradyan denetim noktası. QLoRA için `bitsandbytes` gerekir; kurulu değilse `!pip install bitsandbytes` çalıştırıp RESUME ile devam edin. |
| Aday "atlandı: bütçe yetersiz" | Önceki aşamalar beklenenden uzun sürdü. Kural gereği atlandı; ek süre ancak onayla eklenir. |
| İndirme olmadı | Tarayıcı izni verilmedi. Dosyalar `g57_sonuclar/paketler/` altında; Bölüm 16'daki hücre listeler. |

## 7. Yerelde içe aktarma

```bash
.venv\Scripts\python -m sentimenttr.transfer.importer --zip g57_sonuclar_FINAL_RESEARCH_*.zip --zip g57_ara_K1_*.zip
```

İçe aktarıcı şunları yapar:

* Yol geçişine karşı korumalı çıkarma.
* SHA-256 doğrulaması.
* Metrikleri **yerel etiketlerle** yeniden hesaplar ve Colab değeriyle karşılaştırır; fark > 0,001 ise uyarır.
* Yerel T02 ile aynı prosedürle bootstrap + Holm ve terfi denetimi yapar.
* Sonucu `reports/metrics/g57_ice_aktarma.json` dosyasına yazar.

İçe aktarıcının **dokunmadıkları:** dağıtımdaki model, uygulama ve test bölümü.

## 8. Yapılmayacaklar

* Test kümesiyle değerlendirme. Ancak tüm tahmin prosedürü kilitlendikten sonra, proje sahibinin açık onayıyla.
* Dış etiketli veri, sentetik yorum, LLM etiketleri, yeniden etiketleme.
* Uzun CPU eğitimi. Gerçek profiller GPU olmadan başlamaz.
* Otomatik dağıtım. Terfi uygunluğu yalnızca bir öneridir.
