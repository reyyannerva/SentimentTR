"""G47/G52 — Gerçek tarayıcı ile ürün kabul testi (başsız Microsoft Edge + Chrome DevTools Protokolü).

``scripts/capture_screenshots.py`` içindeki Page sınıfını kullanır; ek paket kurmaz, yalnızca localhost'a bağlanır.
Kapsam: altı sayfanın tamamı, tekil analiz senaryoları (deneysel yıldız dahil), toplu analiz (demo + kenar durumu
CSV'leri), ürün analitiği, model laboratuvarı sekmeleri, sistem sayfası, 1440/1280/1024/768/390 px genişlikte yatay
taşma ve istisna denetimi, sayfa yükleme süreleri.

Önkoşul: uygulama http://localhost:8501 üzerinde çalışıyor olmalı; ``python scripts/batch_edge_cases_g50.py`` bir kez
çalıştırılmış olmalı (kenar durumu CSV'leri .tmp/g50_csv/ altında).
Kullanım:  python scripts/browser_acceptance_g52.py
Çıktı:     reports/figures/uygulama_g52/*.png, reports/final_evidence/uygulama/g52_tarayici_kabul.json
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from tornado.websocket import websocket_connect

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_screenshots as cs  # noqa: E402

ROOT = cs.ROOT
cs.OUT = ROOT / "reports" / "figures" / "uygulama_g52"
REPORT = ROOT / "reports" / "final_evidence" / "uygulama" / "g52_tarayici_kabul.json"
PAGES = [("", "genel_bakis"), ("yorum-analizi", "yorum_analizi"), ("toplu-analiz", "toplu_analiz"),
         ("urun-analitigi", "urun_analitigi"), ("model-laboratuvari", "model_laboratuvari"), ("sistem", "sistem")]
VIEWPORTS = [1440, 1280, 1024, 768, 390]
CSV_DIR = ROOT / ".tmp" / "g50_csv"

results: dict = {"sayfalar": [], "senaryolar": [], "gorunumler": [], "kusurlar": []}


def set_size(width: int, height: int) -> None:
    cs.WIDTH, cs.HEIGHT = width, height


async def resize(page: cs.Page, width: int, height: int = 900) -> None:
    set_size(width, height)
    await page.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1,
                    mobile=width < 500)


async def alerts(page: cs.Page) -> list[str]:
    return await page.js("[...document.querySelectorAll('[data-testid=\"stAlert\"], .str-note')].map(x => x.innerText.trim().slice(0, 160))") or []


async def body_has(page: cs.Page, needle: str) -> bool:
    return bool(await page.js(f"document.body.innerText.includes({json.dumps(needle)})"))


async def single(page: cs.Page, text: str, name: str, star: bool = False) -> dict:
    await page.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.trim().endsWith('Analiz et'))", 120)
    await page.type_textarea(text)
    t0 = time.perf_counter()
    await page.click_button("Analiz et")
    await asyncio.sleep(1.0)
    await page.wait_for("!!document.querySelector('.str-words') || document.querySelectorAll('[data-testid=\"stAlert\"], .str-note.warn').length > 0", 90)
    await page.settle()
    elapsed = time.perf_counter() - t0
    entry = {"senaryo": f"tekil: {name}", "metin": text[:80], "rozet": await page.text_of(".str-badge"),
             "guven_etiketi": await page.js("[...document.querySelectorAll('[data-testid=\"stMetricLabel\"]')].map(x=>x.innerText).join(' | ')"),
             "uyarilar": await alerts(page), "hata_kutusu": await page.errors(), "sure_s": round(elapsed, 2)}
    if star:
        entry["yildiz_metrikleri"] = await page.js("[...document.querySelectorAll('[data-testid=\"stMetric\"]')].map(x => x.innerText.replace(/\\n/g, ' ')).join(' | ')")
    results["senaryolar"].append(entry)
    print(entry)
    return entry


async def upload_and_run(page: cs.Page, csv_path: Path, name: str, expect_error: bool) -> dict:
    await page.goto("toplu-analiz")
    await page.upload(csv_path)
    await asyncio.sleep(2)
    await page.settle()
    entry = {"senaryo": f"toplu: {name}", "dosya": csv_path.name}
    if expect_error:
        await page.wait_for("document.querySelectorAll('[data-testid=\"stAlert\"], .str-note').length > 0", 30)
        entry["uyarilar"] = await alerts(page)
        entry["baslat_dugmesi_var"] = bool(await page.js("[...document.querySelectorAll('button')].some(b => b.innerText.includes('Toplu analizi başlat'))"))
    else:
        await page.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.includes('Toplu analizi başlat'))", 60)
        t0 = time.perf_counter()
        await page.click_button("Toplu analizi başlat")
        ok = await page.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.includes('CSV olarak indir'))", 240)
        await page.settle()
        entry.update(tamamlandi=ok, sure_s=round(time.perf_counter() - t0, 2),
                     kpi=await page.js("[...document.querySelectorAll('.str-kpi .value')].map(x=>x.innerText).join(' | ')"),
                     uyarilar=await alerts(page))
    entry["hata_kutusu"] = await page.errors()
    await page.shot(f"toplu_{name}")
    results["senaryolar"].append(entry)
    print(entry)
    return entry


async def run() -> None:
    edge = next((p for p in cs.EDGE_CANDIDATES if p.exists()), None)
    if edge is None:
        sys.exit("Microsoft Edge bulunamadı.")
    cs.OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    profile = ROOT / ".tmp" / "edge-cdp-profile-g52"
    proc = subprocess.Popen([str(edge), "--headless=new", f"--remote-debugging-port={cs.PORT}", f"--user-data-dir={profile}",
                             "--no-first-run", "--disable-gpu", "--hide-scrollbars", "--window-size=1440,900",
                             "--force-prefers-color-scheme=light", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try:
                targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{cs.PORT}/json", timeout=2).read())
                target = next(t for t in targets if t["type"] == "page")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        else:
            raise RuntimeError("Edge DevTools uç noktasına bağlanılamadı.")
        ws = await websocket_connect(target["webSocketDebuggerUrl"], max_message_size=64 * 2**20)
        page = cs.Page(ws)
        await page.call("Page.enable")
        await page.call("Runtime.enable")
        await resize(page, 1440)

        # 1) Altı sayfa: yükleme süresi, başlık, istisna kutusu, tam sayfa görüntü (1440 px)
        for slug, name in PAGES:
            t0 = time.perf_counter()
            await page.goto(slug)
            elapsed = time.perf_counter() - t0
            entry = {"sayfa": name, "yol": "/" + slug, "yukleme_s": round(elapsed, 2),
                     "baslik": await page.text_of("[data-testid='stMain'] h1"),
                     "hata_kutusu": await page.errors(), "uyarilar": await alerts(page)}
            results["sayfalar"].append(entry)
            print(entry)
            await page.shot(f"1440_{name}")

        # 2) Tekil analiz senaryoları (kullanıcının listesindeki örnekler dahil)
        await page.goto("yorum-analizi")
        for text, name in [("Ürün gerçekten çok kaliteli, beklentimin üzerinde.", "olumlu"),
                           ("Hiç memnun kalmadım, iade edeceğim.", "olumsuz"),
                           ("Fena değil ama daha iyi olabilirdi.", "notr"),
                           ("Ürün güzel fakat kargo çok geç geldi.", "karisik"),
                           ("Mükemmel(!) daha ilk günden kırıldı.", "ironi"),
                           ("👎", "yalniz_emoji"), ("asdfgh qwerty", "anlamsiz"), ("123456", "yalniz_rakam")]:
            await single(page, text, name)
            await page.shot(f"tekil_{name}")
        toggled = await page.js("""(() => { const l = [...document.querySelectorAll('label')].find(x => x.innerText.includes('Deneysel: 1–5 yıldız'));
            if (l) l.click(); return !!l; })()""")
        if toggled:
            await asyncio.sleep(1.0)
            await single(page, "Beklediğim kadar iyi değil.", "yildiz_deneysel", star=True)
            await page.shot("tekil_yildiz_deneysel")
        else:
            results["kusurlar"].append("Deneysel yıldız seçeneği görünmedi.")

        # 3) Toplu analiz: demo + kenar durumları
        await upload_and_run(page, ROOT / "examples" / "demo_yorumlari.csv", "demo", expect_error=False)
        for name, err in [("formul_enjeksiyonu", False), ("bos_ve_anlamsiz_satirlar", False), ("gecerli_cp1254", False),
                          ("bos_dosya", True), ("satir_siniri_asimi_2001", True), ("ikili_dosya", True)]:
            path = CSV_DIR / f"{name}.csv"
            if path.exists():
                await upload_and_run(page, path, name, expect_error=err)
            else:
                results["kusurlar"].append(f"Kenar durumu CSV'si yok: {path.name} (önce batch_edge_cases_g50.py çalıştırın)")

        # 4) Ürün analitiği + model laboratuvarı sekmeleri
        await page.goto("urun-analitigi")
        try:
            await page.click_button("Uyumu hesapla")
            await page.wait_for("[...document.querySelectorAll('.str-kpi .label')].some(x => x.innerText.includes('Puan–metin uyumu'))", 180)
            await page.settle()
            results["senaryolar"].append({"senaryo": "ürün analitiği: uyumu hesapla", "hata_kutusu": await page.errors(),
                                          "kpi": await page.js("[...document.querySelectorAll('.str-kpi')].map(x=>x.innerText.replace(/\\n/g,' ')).join(' | ')")})
            await page.shot("urun_analitigi_uyum")
        except RuntimeError as exc:
            results["kusurlar"].append(f"Ürün analitiği: {str(exc)[:200]}")
        await page.goto("model-laboratuvari")
        tabs = await page.js("[...document.querySelectorAll('button[role=tab]')].map(x => x.innerText.trim())") or []
        for i, tab in enumerate(tabs):
            await page.js(f"document.querySelectorAll('button[role=tab]')[{i}].click()")
            await page.settle()
            results["senaryolar"].append({"senaryo": f"model laboratuvarı sekmesi: {tab}", "hata_kutusu": await page.errors()})
            await page.shot(f"model_lab_sekme_{i + 1}")

        # 5) Görünüm genişlikleri: yatay taşma + istisna
        for width in VIEWPORTS:
            await resize(page, width, 900 if width > 500 else 844)
            for slug, name in PAGES:
                await page.goto(slug)
                overflow = await page.js("document.documentElement.scrollWidth - window.innerWidth")
                wide = await page.js("""[...document.querySelectorAll('[data-testid="stMain"] *')].filter(e => {
                    const r = e.getBoundingClientRect(); return r.width > 0 && r.right > window.innerWidth + 2 &&
                    !e.closest('[data-testid="stDataFrame"], [data-testid="stTable"], .stPlotlyChart, [data-testid="stVegaLiteChart"], pre, code'); }).length""")
                entry = {"genislik": width, "sayfa": name, "yatay_tasma_px": overflow, "tasan_oge": wide,
                         "hata_kutusu": await page.errors()}
                results["gorunumler"].append(entry)
                if width in (1280, 768, 390):
                    await page.shot(f"{width}_{name}", full=width != 1280)
            print(width, [(e["sayfa"], e["yatay_tasma_px"], e["tasan_oge"]) for e in results["gorunumler"] if e["genislik"] == width])
        ws.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    exc_total = sum(e.get("hata_kutusu", 0) or 0 for k in ("sayfalar", "senaryolar", "gorunumler") for e in results[k])
    results["ozet"] = {"sayfa": len(results["sayfalar"]), "senaryo": len(results["senaryolar"]),
                       "gorunum_kontrolu": len(results["gorunumler"]), "toplam_istisna_kutusu": exc_total,
                       "yatay_tasan_sayfa": [f"{e['genislik']}:{e['sayfa']}" for e in results["gorunumler"] if (e["yatay_tasma_px"] or 0) > 0],
                       "ekran_goruntusu": len(list(cs.OUT.glob("*.png")))}
    REPORT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(results["ozet"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(run())
