"""G28 — Altı sayfanın masaüstü/tablet/mobil görünüm denetimi (Edge başsız, yalnızca localhost).

Her genişlikte her sayfa için: yatay taşma (px), görünür alanı aşan öğe sayısı, Streamlit hata kutusu sayısı ve kenar
çubuğunun açık olup olmadığı ölçülür. Ekran görüntüleri ``.tmp/g28/ekran/`` altına, metin içermeyen kayıt
``reports/metrics/g28_gorunum_denetimi.json`` dosyasına yazılır.

Kullanım:  python scripts/check_viewports.py   (uygulama http://localhost:8501 üzerinde çalışıyor olmalı)
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("capture", ROOT / "scripts" / "capture_screenshots.py")
cap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cap)

OUT = ROOT / ".tmp" / "g28" / "ekran"
RECORD = ROOT / "reports" / "metrics" / "g28_gorunum_denetimi.json"
VIEWPORTS = [(1440, 960, "masaüstü"), (1024, 768, "küçük dizüstü"), (768, 1024, "tablet"), (390, 844, "mobil")]
PAGES = ["", "yorum-analizi", "toplu-analiz", "urun-analitigi", "model-laboratuvari", "sistem"]
SIDEBAR_OPEN = ("(() => { const s = document.querySelector('[data-testid=stSidebar]'); if (!s) return null; "
                "const r = s.getBoundingClientRect(); return s.getAttribute('aria-expanded') !== 'false' && r.width > 50 && r.right > 10; })()")
WIDE = ("Array.from(document.querySelectorAll('[data-testid=stMain] *')).filter(e => e.getBoundingClientRect().right > "
        "window.innerWidth + 2 && !e.closest('[data-testid=stDataFrame],[data-testid=stTable],.stVegaLiteChart') && "
        "getComputedStyle(e).overflowX !== 'auto').length")


async def main() -> int:
    cap.OUT = OUT
    OUT.mkdir(parents=True, exist_ok=True)
    edge = next(p for p in cap.EDGE_CANDIDATES if p.exists())
    proc = subprocess.Popen([str(edge), "--headless=new", f"--remote-debugging-port={cap.PORT}",
                             f"--user-data-dir={ROOT / '.tmp' / 'edge-cdp-profile-g28'}", "--no-first-run", "--disable-gpu",
                             "--hide-scrollbars", "--force-prefers-color-scheme=light", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = []
    try:
        for _ in range(40):
            try:
                target = next(t for t in json.loads(urllib.request.urlopen(f"http://127.0.0.1:{cap.PORT}/json", timeout=2).read())
                              if t["type"] == "page")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        ws = await cap.websocket_connect(target["webSocketDebuggerUrl"], max_message_size=64 * 2**20)
        page = cap.Page(ws)
        await page.call("Page.enable")
        await page.call("Runtime.enable")
        for width, height, label in VIEWPORTS:
            cap.WIDTH, cap.HEIGHT = width, height
            await page.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1,
                            mobile=width < 500)
            for path in PAGES:
                started = time.perf_counter()
                await page.goto(path)
                seconds = time.perf_counter() - started
                name = f"{width}px_{path or 'genel-bakis'}"
                rows.append({"viewport": f"{width}×{height}", "device": label, "page": path or "genel-bakis",
                             "horizontal_overflow_px": await page.js("document.documentElement.scrollWidth - window.innerWidth"),
                             "elements_beyond_viewport": await page.js(WIDE),
                             "error_boxes": await page.errors(), "sidebar_open": await page.js(SIDEBAR_OPEN),
                             "load_seconds": round(seconds, 1)})
                await page.shot(name)
                print(rows[-1], flush=True)
        ws.close()
    finally:
        proc.terminate()
    record = {"stage": "G28 görünüm denetimi", "run": time.strftime("%Y-%m-%dT%H:%M:%S"), "browser": "Microsoft Edge (başsız)",
              "screenshots": ".tmp/g28/ekran (Git dışı)", "rows": rows,
              "summary": {"pages_with_overflow": sum(r["horizontal_overflow_px"] > 0 for r in rows),
                          "pages_with_errors": sum(r["error_boxes"] > 0 for r in rows),
                          "mobile_sidebar_open_on_load": [r["page"] for r in rows if r["device"] == "mobil" and r["sidebar_open"]]}}
    RECORD.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(record["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
