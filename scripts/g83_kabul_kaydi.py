"""G83 — kabul kaydı: test sayısını, bütünlük denetimini ve korunan özetleri ÖLÇER ve tek dosyaya yazar.

Sistem ve Güvenilirlik sayfası bu kaydı gösterir; böylece arayüzde sabit yazılmış test sayısı kalmaz.

Adımlar:
1. Tüm pytest takımı (JUnit XML ile sayılır).
2. scripts/g70_butunluk.py (14 denetim; çıktı: reports/data_centric_research/g70_butunluk.json).
3. G80 korunan artefakt özetleri (SHA-256, yeniden hesaplanır).
4. Tarayıcı kabul sonucu (scripts/g83_tarayici_kabul.py çıktısı; burada yeniden çalıştırılmaz).

Kullanım:  python scripts/g83_kabul_kaydi.py
Çıktı: reports/final_evidence/uygulama/g83_kabul_kaydi.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentimenttr.app import services  # noqa: E402

OUT = ROOT / "reports" / "final_evidence" / "uygulama" / "g83_kabul_kaydi.json"
BROWSER = ROOT / "reports" / "final_evidence" / "uygulama" / "g83_tarayici_kabul.json"


def run_tests() -> dict:
    xml = Path(tempfile.mkdtemp()) / "junit.xml"
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}"],
                          cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    suite = ET.parse(xml).getroot()
    suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
    total, failures, errors, skipped = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
    return {"toplam": total, "gecen": total - failures - errors - skipped, "basarisiz": failures + errors,
            "atlanan": skipped, "sure_sn": round(time.time() - t0), "ozet": proc.stdout.strip().splitlines()[-1]}


def run_integrity() -> dict:
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "g70_butunluk.py")], cwd=ROOT, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    data = json.loads((ROOT / "reports" / "data_centric_research" / "g70_butunluk.json").read_text(encoding="utf-8"))
    return {"toplam": data["toplam"], "gecen": data["geçen"], "tamam": proc.returncode == 0 and data["geçen"] == data["toplam"]}


def main() -> int:
    tests = run_tests()
    print("testler:", tests, flush=True)
    integrity = run_integrity()
    print("bütünlük:", integrity, flush=True)
    h = services.verify_protected_hashes()
    hashes = {"toplam": h["total"], "eslesen": h["matched"], "eksik": h["missing"]}
    print("özetler:", hashes, flush=True)
    browser = json.loads(BROWSER.read_text(encoding="utf-8")) if BROWSER.exists() else {}
    record = {"tarih": time.strftime("%d.%m.%Y %H:%M"), "testler": tests, "butunluk": integrity, "hashler": hashes,
              "tarayici": {"toplam": browser.get("toplam", 0), "gecen": browser.get("gecen", 0),
                           "tarih": browser.get("tarih"), "dis_ag_istegi": browser.get("dis_ag_istegi", []),
                           "ekran_goruntusu": len(browser.get("ekran_goruntuleri", []))}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = tests["basarisiz"] == 0 and integrity["tamam"] and hashes["eslesen"] == hashes["toplam"]
    print("kabul kaydı yazıldı:", OUT.relative_to(ROOT), "· durum:", "TAMAM" if ok else "SORUN VAR")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
