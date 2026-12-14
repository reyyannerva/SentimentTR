# G37 — Yerel doğrulama raporu

Tarih: 2026-12-13 · Dal: `g17-iyilestirme` · Ortam: Windows, Python 3.12, torch 2.15.0+**cpu**, transformers 4.57.6.

> **Hiçbir gerçek GPU eğitimi yapılmadı.** Aşağıdaki "eğitim" koşuları 2 katmanlı, **rastgele başlatılmış** küçük bir
> BERT ile CPU'da, fit'in %2'si üzerinde, 1 epok koşturuldu. Amaçları kod yollarını denetlemektir; skorları (ör. dev
> Macro-F1 0,035) **anlamsızdır ve başarım kanıtı değildir**.

## 1. Otomatik testler
| Komut | Sonuç |
|---|---|
| `pytest tests/test_lab.py` (yeni) | **70 geçti** |
| `pytest` (tüm depo) | **350 geçti, 1 başarısız** |

Başarısız test `tests/test_colab_notebook.py::test_package_sources_match_repository`: **gerçek bir bulgu**. G35 paketi
(05 defteri) içindeki `research/losses.py`, bu çalışmada düzeltilen hatalı sürümü içeriyor (aşağıda §5). 05 defteri bu
paketin SHA-256'sını sabitlediği için paketi yeniden üretmek 05 defterini değiştirmeyi gerektirir; koruma kuralı gereği
ikisine de dokunulmadı. Test bilerek başarısız bırakıldı.

`test_lab.py` kapsamı: 10 kaybın sonlu/negatif olmama ve float64 merkezi fark gradyan denetimi (göreli hata < 1e-5),
fp16/bf16 girdi yükseltme, CE/focal/Balanced Softmax/SCE/GCE/yumuşak hedef formül eşitlikleri, LDAM marjları, sınıf
ağırlığı şemaları (T02 ağırlıkları yeniden üretildi), DRW; CORN/CORAL olasılık geçerliliği ve sıra tutarlılığı,
4 yıldız başlığı + 5→3 bileşim, LDL hedefleri, OvR/hiyerarşik olasılıklar, tutarlılık/R-Drop/belirsizlik birleşimi;
SupCon aynı-grup dışlaması ve gradyanı; 5 dengeleme yönteminin hedef dağılıma ulaşması, sınıf-farkında kota, belirlenimcilik,
erteleme; metriklerin sklearn ile eşitliği, bootstrap/McNemar/Holm/Pareto, ölçülmemiş ölçütün terfiyi engellemesi, bölüm
karışımının reddi; ofset/sıralı medyan/füzyon/topluluk; metin görünümü denkliği ve maske; yumuşak hedefin yalnız verilen
çerçeveyi kullanması; kayıt defterinin 54 deneyinin geçerliliği ve geçersiz birleşimlerin reddi; imzanın yalnız işlemsel
alanları yok sayması; 6 model başlığı varyantının geçerli olasılığı; LLRD grupları ve EMA takası; kontrol noktası gidiş-dönüş
ve imza koruması; CPU eğitim reddi; ZIP yol kaçışı reddi; dışa aktarma manifesti ve kurcalama tespiti; defter 06 yapısı
(40 bölüm, çıktısız, sözdizimi, güvenli varsayılanlar, LaTeX, paket SHA) ve defter içe aktarımlarının pakette bulunması.

## 2. Paket denetimi (`python -m sentimenttr.lab.package`)
`data/export/sentimenttr_g37_colab_paketi.zip` · 8.461.808 bayt · SHA-256
`b7ac7aa2cd2dd7e10201e665a5c355e540370be6e9e9eabf95932d65ecd17b6b` · **GEÇTİ**: yalnız train+validation (90.358 kayıt),
test kaydı 0, manifest SHA'ları, kalıntı e-posta/URL/telefon eşleşmesi 0 (3 metin görünümü), yasak sütun yok, T02
validation Macro-F1 paket logitlerinden yeniden hesaplandı (0,6922). Bölüm çakışması: grup ve metin düzeyinde 0.

## 3. Duman testi (`scripts/smoke_test_g37.py` → `reports/metrics/g37_duman_testi.json`) — GEÇTİ
- **49/49** indirmesiz deney (D ailesi hariç tüm aileler: P, B, C, E, F, G, H, I + A00) uçtan uca tamamlandı, 0 hata.
- **Devam:** koşu adım 118'de bütçe kesintisiyle durduruldu, kontrol noktasından sürdürüldü; validation log-olasılıkları
  kesintisiz koşuyla **bit düzeyinde aynı** (en büyük mutlak fark 0,0).
- Aynı imzalı koşu yeniden kullanıldı; farklı yapılandırma aynı klasörde **reddedildi**; `allow_cpu` olmadan CPU eğitimi
  **reddedildi**.
- Planlayıcı (sentetik kayıtlarla): QUICK 25 pilot → A00 + en iyi 3 tam → birleşim L01 doğru kuruldu.
- Dışa aktarma → güvenli açma → SHA doğrulama → yerel etiketlerle yeniden hesap (51 koşunun tamamı eşleşti) → T02'ye karşı
  istatistik → öneri `keep_deployed_T02` (beklenen; rastgele model). CPU bağdaştırıcısı olasılıkları toplam 1.

## 4. Defter 06'nın yerel yürütülmesi (`scripts/run_notebook_06_local.py` → `reports/metrics/g37_defter_yerel_yurutme.json`)
Defterin bir **kopyası** `SENTIMENTTR_NB_YEREL_TEST=1` ile nbclient üzerinden çalıştırıldı: **35/35 kod hücresi hatasız**,
26 figür, sonuç ZIP'i üretildi ve yerel içe aktarıcıyla açıldı (10 koşu, yeniden hesap eşleşti, öneri T02'yi koru).
Teslim edilen defter **çıktısızdır**. Gerçek veri analizleri (Bölüm 12–19) gerçek paket verisiyle çalıştı; yalnızca model
küçük/rastgeleydi. GPU ölçüm hücresi (Bölüm 11) GPU olmadığı için **çalışmadı** (atlama dalı denetlendi).

## 5. Bulunan ve düzeltilen hatalar
| Hata | Etki | Düzeltme |
|---|---|---|
| `research/losses.py::_up` kendini çağırıyordu (sonsuz özyineleme) | 05 defterinin fp16/bf16 GPU eğitiminde kayıp çağrıları RecursionError ile çökerdi; yerel fp32 testleri yakalamamıştı | `z.float()`; yeni fp16/bf16 testi |
| Yalnız-yıldız başlıklarında veri haritası birikmiyordu | G04/G06 "benzersiz görülen kayıt" 0 raporluyordu | 5→3 bileşimden P(gerçek sınıf) |
| Kayıplar girdiyi her zaman fp32'ye indiriyordu | gradyan denetimi yalnız ≈1e-2 doğrulukta yapılabiliyordu | yalnız fp16/bf16 yükseltilir |
| Hiyerarşik/OvR başlıklar sınıf ağırlığını sessizce yok sayıyordu | F ailesi "ağırlıklı" görünürken ağırlıksızdı | kayıt defteri açıkça `none`; aksi yapılandırma reddedilir |
| Profil bütçeleri tahminlerin altındaydı; STANDARD açıklaması "≈38 aday" | yanlış bilgi | 220/420/720 dk; 24/44/53 aday |
| Figürler kapatılmıyordu | defterde çift görüntü, bellek birikimi | `_save` figürü kapatır |
| Literatür belgesinde yanlış deney kimlikleri (Balanced Softmax C05→C02, GCE C07→C09) | belge–kod tutarsızlığı | belgeler kayıt defterinden üretildi/düzeltildi |
| SCE sabiti A için doğrulanmamış iddia (kod yorumu) | olası yanlış kaynak bilgisi | "doğrulanmadı" olarak yeniden yazıldı |

## 6. Doğrulanamayanlar
GPU hızı/bellek, fp16/bf16 gerçek davranışı, TabiBERT/ELECTRA/Cosmos/XLM-R indirme ve uyumluluğu (yerelde indirme
yapılmadı), gerçek başarım, Drive bağlama, Colab dosya yükleme/indirme pencereleri.
