"""G47–G52 — Uygulama kabul raporunu ve ekran görüntüsü dizinini kayıtlı test çıktılarından üretir (elle sayı girilmez).

Girdiler: uygulama/g52_tarayici_kabul.json, g49_tanilama_ozeti.json, g50_toplu_kenar_durumlari.json, reports/figures/uygulama_g52/
Kullanım:  python scripts/build_acceptance_report_g52.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "reports" / "final_evidence" / "uygulama"
SHOTS = ROOT / "reports" / "figures" / "uygulama_g52"


def load(name: str) -> dict:
    return json.loads((EV / name).read_text(encoding="utf-8"))


def main() -> int:
    g52, g49, g50 = load("g52_tarayici_kabul.json"), load("g49_tanilama_ozeti.json"), load("g50_toplu_kenar_durumlari.json")
    o = g52["ozet"]
    L = ["# G47–G52 — Uygulama kabul raporu", "",
         "Üretim: `python scripts/build_acceptance_report_g52.py` (kayıtlı JSON'lardan). Tarayıcı: başsız Microsoft Edge + "
         "Chrome DevTools Protokolü, http://localhost:8501, ışık teması. Güvenlik: `g51_guvenlik_incelemesi.md`.", "",
         "## 1. Özet", "",
         f"- Sayfa: {o['sayfa']}/6 · senaryo: {o['senaryo']} · görünüm kontrolü: {o['gorunum_kontrolu']} (5 genişlik × 6 sayfa)",
         f"- Streamlit istisna kutusu (toplam): **{o['toplam_istisna_kutusu']}**",
         f"- Sayfa düzeyinde yatay taşma: **{len(o['yatay_tasan_sayfa'])}** ({', '.join(o['yatay_tasan_sayfa']) or 'yok'})",
         f"- Ekran görüntüsü: {o['ekran_goruntusu']} (`reports/figures/uygulama_g52/`)",
         f"- Tekil tanılama (G49): {g49['cases']} örnek, {g49['valid_inputs']} geçerli, {len(g49['rejected_inputs'])} gerekçeli ret; "
         f"sezgisel beklentiyle aynı {g49['matches_intuitive_expectation']}/{g49['cases_with_intuitive_expectation']}; "
         f"olasılık toplamları 1: {g49['probability_sums_ok']}; yıldız modeli: {g49['star_model_available']}; "
         f"medyan çıkarım {g49['median_inference_ms']} ms",
         f"- Toplu CSV kenar durumları (G50): {g50['uyumlu']}/{g50['durum_sayisi']} uyumlu, beklenmeyen istisna {g50['beklenmeyen_istisna']}",
         "", "## 2. Sayfalar (1440 px) ve yükleme süreleri", "",
         "| Sayfa | Yol | Başlık | Yükleme (sn) | İstisna |", "|---|---|---|---|---|"]
    for p in g52["sayfalar"]:
        L.append(f"| {p['sayfa']} | `{p['yol']}` | {p['baslik']} | {p['yukleme_s']} | {p['hata_kutusu']} |")
    L += ["", "Yükleme süresi = gezinme + Streamlit çalışmasının bitmesi (harness'in 3 sn sabit bekleme payı dahil); ilk sayfa "
          "model/önbellek ısınmasını içerir.", "", "## 3. Senaryolar", "",
          "| Senaryo | Sonuç | Uyarılar / notlar | İstisna |", "|---|---|---|---|"]
    for s in g52["senaryolar"]:
        result = s.get("rozet") or s.get("kpi") or ("tamamlandı" if s.get("tamamlandi") else "") or \
            ("başlat düğmesi yok" if s.get("baslat_dugmesi_var") is False else "")
        if s.get("guven_etiketi"):
            result += f" · {s['guven_etiketi']}"
        if s.get("yildiz_metrikleri"):
            result += f" · {s['yildiz_metrikleri']}"
        notes = " / ".join(a.replace("|", "/")[:110] for a in s.get("uyarilar", [])[:2])
        L.append(f"| {s['senaryo']} | {str(result).replace('|', '·')} | {notes} | {s.get('hata_kutusu', '')} |")
    L += ["", "## 4. Görünüm genişlikleri", "", "| Genişlik | Sayfa | Yatay taşma (px) | Görünüm dışına uzanan öğe* | İstisna |",
          "|---|---|---|---|---|"]
    for g in g52["gorunumler"]:
        L.append(f"| {g['genislik']} | {g['sayfa']} | {g['yatay_tasma_px']} | {g['tasan_oge']} | {g['hata_kutusu']} |")
    L += ["", "*Tablo, grafik ve kod blokları hariç; sayfa taşması 0 iken > 0 olan değerler kendi yatay kaydırma kabındaki "
          "öğelerdir (sekme çubuğu, geniş tablolar) — 390 px ekran görüntüsünde görsel olarak doğrulandı.", "",
          "## 5. Bulgular ve işlem", "",
          "| # | Bulgu | Önem | İşlem |", "|---|---|---|---|",
          "| 1 | Girdi uyarısıyla 'Düşük'e sınırlanan tahminde (ör. 👎) büyük 'Kalibre edilmiş güven %93' göstergesi ve "
          "'sınıflar arasında kararsız' metni çelişkiliydi | Orta (yanıltıcı) | **Düzeltildi** (G48): etiket 'Model olasılığı "
          "(girdi uyarısı nedeniyle güvenilmez)', gerekçe girdi türü; regresyon testi; tarayıcıda doğrulandı |",
          "| 2 | Model ironiyi yanlış sınıflandırır (G49 #28, #29) | Model sınırlılığı | Raporlandı; model değiştirilmedi |",
          "| 3 | 'Ne çok iyi ne de çok kötü.' → Olumsuz | Model sınırlılığı | Raporlandı |",
          "| 4 | Dosya yükleyici metni İngilizce (Streamlit yerleşik) | Düşük | Çerçeve sınırı; belgelendi |",
          "| 5 | CSV'deki tamamen boş satırlar satır sayılmaz | Düşük | Standart CSV davranışı; belgelendi |",
          "| 6 | Kabul betiğinin ilk sürümü uyarıları `stAlert` ile arıyordu (uygulama `.str-note` kullanır) | Test aracı | Betik düzeltildi |",
          "", "## 6. Ekran görüntüsü dizini", "", "| Dosya | İçerik |", "|---|---|"]
    desc = {"1440_": "1440 px tam sayfa", "1280_": "1280 px görünüm", "768_": "768 px tam sayfa", "390_": "390 px (telefon) tam sayfa",
            "tekil_": "Yorum Analizi senaryosu", "toplu_": "Toplu analiz senaryosu", "model_lab_sekme_": "Model Laboratuvarı sekmesi",
            "urun_": "Ürün Analitiği — puan–metin uyumu"}
    for f in sorted(SHOTS.glob("*.png")):
        d = next((v for k, v in desc.items() if f.name.startswith(k)), "")
        L.append(f"| `{f.name}` | {d}: {f.stem.split('_', 1)[-1].replace('_', ' ')} |")
    (EV / "g47_g52_uygulama_kabul_raporu.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:12]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
