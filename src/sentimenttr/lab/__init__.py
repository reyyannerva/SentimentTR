"""G37 — SentimentTR ileri araştırma laboratuvarı (izole deney alanı).

Bu alt paket dağıtımdaki sistemi (uygulama, G092-T02 modeli, veritabanı, donmuş test artefaktları) **değiştirmez**.
Yalnızca `notebooks/06_sentimenttr_advanced_research_colab.ipynb` defterinin ve onun Colab eğitim paketinin
kullandığı, test edilebilir yardımcı kodları içerir.

Alt modüller:

* ``textviews``     — aynı kayıtların farklı transformer metin görünümleri (ön işleme ablasyonu).
* ``data_research`` — veri merkezli araştırma: dağılımlar, çelişkili gruplar, etiket entropisi, Nötr örüntüleri,
  eğitim-içi ampirik yumuşak hedefler, güvenli öğrenme (confident learning) ve veri haritası (cartography) özetleri.
* ``objectives``    — yeni kayıplar: LDAM(-DRW), Symmetric CE, yumuşak hedefli CE, grup-farkında SupCon, CORN,
  yıldız dağılımı öğrenmesi, duygu–yıldız tutarlılığı, belirsizlik tabanlı görev ağırlığı, R-Drop.
* ``balancing``     — yalnızca eğitimde uygulanan açık hedef dağılımlı örnekleme, sınıf-farkında parti, ertelenmiş örnekleme.
* ``model``         — tek kodlayıcı + yapılandırılabilir başlıklar (3 sınıf, hiyerarşik, OvR, kosinüs, yıldız başlıkları).
* ``metrics``       — eksiksiz metrikler, istatistiksel karşılaştırma ve çok hedefli (Pareto) seçim.
* ``decision``      — dev'de uydurulan karar kuralları, ordinal Bayes kuralı, risk–kapsam analizi, topluluklar.
* ``registry``      — deney kayıt defteri, çalışma profilleri ve aşama planlayıcısı.
* ``trainer``       — devam ettirilebilir GPU eğitim döngüsü (canlı ilerleme, OOM kurtarma, atomik kontrol noktası).
* ``package``       — test içermeyen, gizlilik denetimli G37 Colab paketi.
* ``figures``       — renk körlüğüne uygun, Türkçe akademik grafikler.
* ``importer``      — Colab sonuçlarının yerelde doğrulanması ve güvenli çıkarım adaptörü.
"""

LAB_VERSION = "g37-1"
