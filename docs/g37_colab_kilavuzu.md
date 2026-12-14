# G37 — 06 defteri Colab kullanım kılavuzu

Defter: `notebooks/06_sentimenttr_advanced_research_colab.ipynb` · Paket: `data/export/sentimenttr_g37_colab_paketi.zip`

> **Durum.** Defter yerelde yalnızca küçük, rastgele başlatılmış bir modelle CPU'da uçtan uca çalıştırıldı (kod yolu
> denetimi). **Gerçek GPU eğitimi henüz yapılmadı.** Aşağıdaki süreler ölçülmemiş bir varsayıma (T4'te 0,09 sn/adım)
> dayanır; defter Bölüm 11'de kendi GPU'nuzda ölçüp tabloyu yeniden hesaplar.

## 1. Colab'a yüklenecek dosyalar

| Dosya | Nereden | Not |
|---|---|---|
| `06_sentimenttr_advanced_research_colab.ipynb` | `notebooks/` | Colab → Dosya → Not defteri yükle |
| `sentimenttr_g37_colab_paketi.zip` (≈8,5 MB) | `data/export/` | Bölüm 9 hücresi yükleme penceresi açar |

Paketin SHA-256 özeti `data/export/sentimenttr_g37_colab_paketi.manifest.json` içindedir ve deftere gömülüdür. Paket
yeniden üretilirse (`python -m sentimenttr.lab.package`) defter de yeniden üretilmelidir
(`python scripts/build_notebook_06.py`); aksi hâlde Bölüm 9 bilerek durur.

Paket içeriği: kaynak kod (`sentimenttr` çekirdek + `research` alt kümesi + `lab`), train/validation CSV'si (maskeli
temiz metin, etiket, yıldız, grup, dev ayrımı), metin görünümleri, anonim ürün anahtarları (SHA-256 ilk 12 hane), fit OOF
sinyalleri, T02 dev/validation log-olasılıkları ve özet metrikleri, kayıt defteri JSON'u, gereksinimler. **Test bölümü,
ham `review_body`, ürün adı yoktur**; e-posta/URL/telefon/@kullanıcı kalıntı taraması 0 eşleşme.

## 2. Adım adım

1. Colab'da defteri açın → `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU` (varsa L4).
2. Bölüm 8 formunda `PROFIL` seçin. **İlk kez `SMOKE_TEST`** (≈10–20 dk): tüm kod yollarını gerçek BERTurk ile dener.
3. `Çalışma zamanı → Tümünü çalıştır`. Bölüm 9'da paketi seçin.
4. Bölüm 11 GPU'yu ölçer ve profil sürelerini günceller — bütçe kararını bu tabloya göre verin.
5. Bölüm 28 eğitimi koşturur (canlı tablo). Bölüm 29–38 analizleri, Bölüm 39 sonuç ZIP'ini üretir ve indirir.
6. SMOKE_TEST sorunsuz biterse yeni bir oturumda `QUICK_RESEARCH` (önerilen ilk gerçek profil) çalıştırın.

## 3. Profiller, GPU bütçesi ve disk (T4, 0,09 sn/adım varsayımıyla; ölçülmemiş)

| Profil | Pilot | Tam eğitim | Tohum koşusu | Tahmini süre | Disk | Ne zaman |
|---|---|---|---|---|---|---|
| SMOKE_TEST | 10 (fit %2, 1 epok) | 0 | 0 | 10–20 dk | ≈1,5 GB | her yeni ortamda ilk |
| QUICK_RESEARCH | 25 (24 aday + A00) | 4 (en iyi 3 + A00) | 0 | ≈2,4–3,6 sa | ≈4 GB | **önerilen başlangıç** |
| STANDARD_RESEARCH | 45 (44 + A00) | 9 (6 + A00 + 2 birleşim) | 0 | ≈4,7–7 sa | ≈7 GB | 4–6 saatlik oturum (RESUME ile bölünebilir) |
| EXTENDED_RESEARCH | 54 (53 + A00) | 14 (10 + A00 + 3 birleşim) | 4 | ≈7–10,4 sa | ≈12 GB | 8–12 saatlik ayrı bütçe; Drive şart |
| FULL_CONFIRMATION | 0 | 0 | 6 (en iyi + A00 × 43/44/45) | ≈1,1–1,7 sa | ≈4 GB | araştırma profilinden sonra |
| CUSTOM | seçime bağlı | | | | | tek deney / tekrar |
| RESUME | — | | | | | kesintiden sonra |

Pilot = fit'in sınıf tabakalı, sabit tohumlu %35 alt kümesi (23.438 kayıt: 1.301 / 1.137 / 21.000), 2 epok eşdeğeri adım, aynı tohum; tam eğitim = 66.968 kayıt,
3 epok eşdeğeri (6.279 optimizer adımı; dengeleme deneylerinde de adım sayısı aynı tutulur). Kodlayıcı maliyet çarpanları:
BERTurk 128k ×1,05, TabiBERT ×1,1, XLM-R ×1,6; R-Drop ≈×2.

**Maliyet.** Bu çalışmada ücretli servis kullanılmadı. Ücretsiz Colab belirli bir GPU'yu veya kesintisiz süreyi garanti
etmez (oturumlar boşta kalınca veya süre sınırında kapanabilir). Colab Pro / işlem birimi fiyatları bu çalışmada
doğrulanmadı; ücretli seçenek kullanıcının kararıdır.

## 4. Kontrol noktası ve devam

- Her koşu `g37_sonuclar/<deney>/latest/` altına 15 dakikada bir ve bütçe dolduğunda **atomik** kontrol noktası yazar
  (`latest.tmp` → tamamlanınca `latest`). İçerik: model ağırlıkları (safetensors), optimizer, zamanlayıcı, AMP ölçekleyici,
  Python/NumPy/Torch(+CUDA) RNG durumları, örnekleyici epok/parti konumu, adım, EMA gölgesi, veri haritası birikimleri,
  metrik geçmişi, yapılandırma, imza (yapılandırma + veri parmak izi).
- Tamamlanan koşu `metrics.json` yazar; aynı imzayla tekrar çağrılınca **yeniden kullanılır**. İmza farklıysa hata verir;
  eski sonuç sessizce kullanılmaz ve üzerine yazılmaz.
- Yerel testte kesintili + devam edilen koşu, kesintisiz koşuyla **bit düzeyinde aynı** logitleri üretti (fark 0,0).

**Oturum açıkken kesinti:** Bölüm 28'i yeniden çalıştırın.
**Çalışma zamanı silindiyse:** `/content` silinir. `DRIVE_KULLAN = True` ile çalışıyorduysanız paketi yeniden yükleyin,
`PROFIL = "RESUME"` ve `DRIVE_KULLAN = True` ile tümünü çalıştırın. Drive kapalıysa yalnızca indirdiğiniz ZIP kalır;
`DEVAM_NOKTALARINI_DISA_AKTAR = True` ile alınmış bir ZIP'i `/content/g37_sonuclar` altına açıp RESUME kullanabilirsiniz.

## 5. Google Drive

Varsayılan **kapalı**. Açıldığında Colab izin ister; yalnızca `MyDrive/sentimenttr_g37/{sonuclar,figurler}` yazılır.
Paket ve yorum metinleri Drive'a kopyalanmaz. Uzun profillerde (STANDARD/EXTENDED) önerilir.

## 6. GPU, bellek ve güvenlik davranışları

- GPU yoksa eğitim **reddedilir** (CPU'ya sessiz geçiş yok). T4 → fp16 + GradScaler; L4/A100 → bf16.
- Dinamik dolgu ve uzunluk kovalaması; bellek yetmezse mikro-parti yarıya iner (en çok 2 kez), etkin parti 32 korunur.
- Boş disk < 3 GB ise güvenli durur. Başarısız koşu `failure.json` ile kaydedilir, bağımsız koşular sürer.
- Pilot ağırlıkları disk için silinir (logitler kalır); tam eğitimlerin en iyi ağırlığı saklanır.

## 7. İndirilecek dosyalar ve yerel içe aktarma

Bölüm 39 `g37_sonuclar_<PROFIL>_<tarih>.zip` üretir ve indirir. İçerik: her koşu için `metrics.json`, `config.json`,
`history.csv`, dev/validation/izleme log-olasılıkları (`logp3_*.npy`), yıldız olasılıkları (`p5_*.npy`), gömme örneklemi,
veri haritası, ortam bilgisi, dosya SHA-256'ları; `sonuc_tablosu.csv`, `analiz_ozeti.json`, `calisma_gunlugu.txt`,
figürler, `results_manifest.json`. Ağırlık + tokenizer yalnızca `AGIRLIK_DISA_AKTAR` seçimine göre (varsayılan: dev'de en
iyi + referans). **Yorum metni ve test verisi yoktur.** Drive kapalıysa ZIP'i mutlaka indirin.

Yerelde:

```
python -m sentimenttr.lab.importer --zip g37_sonuclar_QUICK_RESEARCH_<tarih>.zip
```

İçe aktarıcı: güvenli açma (yol kaçışı engeli) → SHA-256 doğrulama → metrikleri **yerel etiketlerle yeniden hesaplama**
(eşleşmezse işaretler) → T02'ye karşı eşleştirilmiş grup bootstrap + McNemar + Holm → sıcaklık sonrası ECE → CPU gecikmesi
(ağırlık varsa, `LabSentimentModel` bağdaştırıcısı) → terfi denetimi → `reports/metrics/g37_colab_sonuclari.json`.
Dağıtımdaki model **otomatik değişmez**; öneri yoksa `keep_deployed_T02` yazılır.
