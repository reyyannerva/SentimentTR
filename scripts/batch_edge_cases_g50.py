"""G50 — Toplu CSV analizi kenar durumları (servis katmanı; uygulamanın kullandığı fonksiyonlar).

Dosyalar SENTETİKTİR ve .tmp/g50_csv/ altına üretilir (eğitimde kullanılmaz). Her durum için beklenen davranış
(kabul / anlaşılır hata) ile gerçekleşen davranış karşılaştırılır; ayrıca indirilen CSV'de formül enjeksiyonu
nötrleştirmesi doğrulanır.

Kullanım:  python scripts/batch_edge_cases_g50.py
Çıktı:     reports/final_evidence/uygulama/g50_toplu_kenar_durumlari.json
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
TMP = ROOT / ".tmp" / "g50_csv"
OUT = ROOT / "reports" / "final_evidence" / "uygulama" / "g50_toplu_kenar_durumlari.json"


def cases() -> dict[str, tuple[bytes, str]]:
    ok = "yorum,puan\nÜrün çok güzel,5\nHiç beğenmedim iade ettim,1\nİdare eder,3\n"
    many = "yorum\n" + "\n".join(f"Ürün güzel {i}" for i in range(2001)) + "\n"
    return {
        "gecerli_utf8": (ok.encode("utf-8"), "kabul"),
        "gecerli_utf8_bom": (ok.encode("utf-8-sig"), "kabul"),
        "gecerli_noktali_virgul": (ok.replace(",", ";").encode("utf-8"), "kabul"),
        "gecerli_cp1254": (ok.encode("cp1254"), "kabul"),
        "bos_dosya": (b"", "hata"),
        "yalniz_baslik": (b"yorum,puan\n", "hata"),
        "yalniz_bosluk": (b"   \n  \n", "hata"),
        "metin_sutunu_adi_yok": ("aciklama,x\nÜrün çok güzel,1\nKötü,2\n".encode("utf-8"), "kabul (sütun tahmini)"),
        "gecersiz_puanlar": ("yorum,puan\nGüzel,7\nKötü,abc\nİdare eder,\nSüper,4.5\n".encode("utf-8"), "kabul (puan yok sayılır/işaretlenir)"),
        "bos_ve_anlamsiz_satirlar": ("yorum\n\n   \n123456\nasdfgh qwerty\n👎\nÇok iyi\n".encode("utf-8"), "kabul (satırlar geçersiz olarak işaretlenir, atılmaz)"),
        "yinelenen_satirlar": ("yorum\nGüzel ürün\nGüzel ürün\nGüzel ürün\n".encode("utf-8"), "kabul"),
        "formul_enjeksiyonu": ('yorum,not\n"=HYPERLINK(""http://ornek.invalid"",""tikla"")",=1+1\n+SUM(A1:A2),-2\n@cmd,\tx\nNormal güzel ürün,ok\n'.encode("utf-8"), "kabul + indirmede nötrleştirme"),
        "html_icerik": ('yorum\n"<script>alert(1)</script> güzel ürün"\n<b>kalın</b> kötü\n'.encode("utf-8"), "kabul (metin olarak)"),
        "satir_siniri_asimi_2001": (many.encode("utf-8"), "hata"),
        "boyut_siniri_asimi_6mb": (("yorum\n" + ("a" * 1000 + "\n") * 6300).encode("utf-8"), "hata"),
        "ikili_dosya": (bytes(range(256)) * 50, "hata"),
        "bozuk_tirnak": ('yorum,puan\n"kapanmayan tırnak,5\nnormal,4\n'.encode("utf-8"), "kabul veya anlaşılır hata"),
    }


def main() -> int:
    from sentimenttr.app import services

    TMP.mkdir(parents=True, exist_ok=True)
    active = services.load_active_model().active
    report = []
    for name, (raw, expected) in cases().items():
        (TMP / f"{name}.csv").write_bytes(raw)
        entry = {"durum": name, "bayt": len(raw), "beklenen": expected}
        try:
            frame, enc = services.read_uploaded_csv(raw)
        except services.BatchInputError as exc:
            entry.update(sonuc="hata", mesaj=str(exc))
            entry["uyumlu"] = expected.startswith("hata") or "anlaşılır hata" in expected
            report.append(entry)
            continue
        except Exception as exc:  # noqa: BLE001 — beklenmeyen istisna = kusur
            entry.update(sonuc="BEKLENMEYEN İSTİSNA", mesaj=f"{type(exc).__name__}: {exc}", uyumlu=False)
            report.append(entry)
            continue
        col = frame.columns[services.guess_text_column(frame)]
        results, secs = services.predict(active, frame[col].tolist())
        rating_col = "puan" if "puan" in frame.columns else None
        out = services.results_frame(frame, col, results, active.provides_probabilities, rating_column=rating_col)
        csv_bytes = services.safe_csv_bytes(out)
        downloaded = pd.read_csv(io.BytesIO(csv_bytes), dtype=str, keep_default_na=False, encoding="utf-8-sig")
        dangerous = [v for v in downloaded.to_numpy().ravel() if isinstance(v, str) and v[:1] in services.FORMULA_PREFIXES]
        entry.update(sonuc="kabul", kodlama=enc, satir=len(frame), sutunlar=list(frame.columns), secilen_metin_sutunu=col,
                     gecerli_tahmin=sum(r["valid"] for r in results), gecersiz=sum(not r["valid"] for r in results),
                     girdi_durumlari=pd.Series([r["input_status"] for r in results]).value_counts().to_dict(),
                     tahminler=pd.Series([r.get("label") for r in results if r["valid"]]).value_counts().to_dict(),
                     indirilen_satir=len(downloaded), indirmede_tehlikeli_hucre=len(dangerous),
                     satir_kaybi_yok=len(downloaded) == len(frame), sure_s=round(secs, 3))
        if name == "formul_enjeksiyonu":
            entry["indirilen_ornek"] = downloaded.iloc[:3, :2].to_dict(orient="records")
        entry["uyumlu"] = expected.startswith("kabul") and not dangerous and len(downloaded) == len(frame)
        report.append(entry)
    summary = {"durum_sayisi": len(report), "uyumlu": sum(e["uyumlu"] for e in report),
               "beklenmeyen_istisna": sum(e["sonuc"] == "BEKLENMEYEN İSTİSNA" for e in report), "durumlar": report,
               "not": "Sentetik test dosyaları .tmp/g50_csv/ altındadır; eğitimde kullanılmaz."}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for e in report:
        print(f"{'OK ' if e['uyumlu'] else 'XX '} {e['durum']:28s} {e['sonuc']:8s} {e.get('mesaj', '')[:80]} "
              f"{e.get('girdi_durumlari', '')} tehlikeli={e.get('indirmede_tehlikeli_hucre', '-')}")
    print(f"{summary['uyumlu']}/{summary['durum_sayisi']} uyumlu")
    return 0 if summary["uyumlu"] == summary["durum_sayisi"] else 1


if __name__ == "__main__":
    sys.exit(main())
