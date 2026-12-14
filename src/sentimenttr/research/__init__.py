"""G30–G36 ileri model optimizasyonu çerçevesi.

Alt modüller:

* ``losses``        — dengesiz sınıflar ve etiket gürültüsü için kayıp işlevleri (PyTorch).
* ``sampling``      — yalnızca eğitim kümesine uygulanan sınıf örnekleme planları (NumPy).
* ``heads``         — hiyerarşik (iki aşamalı) ve ordinal (CORAL) çıktı başlıkları, olasılık birleştirme.
* ``checkpointing`` — Colab kopmalarına dayanıklı, uyumluluk imzalı kontrol noktası / devam ettirme.
* ``selection``     — önceden kaydedilmiş ölçütlerle aday seçimi (yalnızca geliştirme verisi).
* ``experiments``   — deney kayıt defteri ve profiller.
* ``runner``        — tek denetimli deney koşucusu (GPU; yerelde yalnızca küçük duman testi).
* ``colab_package`` — test içermeyen, SHA-256 manifestli Colab eğitim paketi.
* ``result_import`` — Colab sonuçlarının yerel doğrulaması ve karşılaştırması.

Hiçbir modül özgün veriyi, etiketleri veya dondurulmuş test sonuçlarını değiştirmez.
"""
