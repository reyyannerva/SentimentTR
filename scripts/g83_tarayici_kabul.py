"""G83 — Gerçek tarayıcıda (headless Chrome, DevTools protokolü) uygulama kabul testi ve ekran görüntüleri.

Ne yapar:
- Uygulamayı ayrı bir portta (varsayılan 8503) çevrimdışı ortam değişkenleriyle başlatır (HF_HUB_OFFLINE=1,
  TRANSFORMERS_OFFLINE=1). Kullanıcının 8501'deki sunucusuna dokunmaz.
- Altı sayfayı ve önemli Model Laboratuvarı sekmelerini masaüstü (1440 px), tablet (820 px) ve mobil (390 px)
  genişliklerinde açar; gerçek etkileşim yapar (yorum analizi, CSV yükleme, sekme geçişi).
- Her adımda denetler: Streamlit istisnası yok, beklenen metin var, yatay taşma yok, localhost dışına ağ isteği yok.
- Ekran görüntülerini reports/figures/uygulama_final/ altına, sonuçları
  reports/final_evidence/uygulama/g83_tarayici_kabul.json dosyasına yazar.

Kullanım:  python scripts/g83_tarayici_kabul.py [--port 8503] [--chrome yol]
Gereken: Google Chrome veya Microsoft Edge. Ek Python paketi gerekmez (Streamlit'in bağımlılığı tornado kullanılır).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "reports" / "figures" / "uygulama_final"
OUT = ROOT / "reports" / "final_evidence" / "uygulama" / "g83_tarayici_kabul.json"
DEMO_CSV = ROOT / "examples" / "demo_yorumlari.csv"
CHROMES = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
           r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
VIEWPORTS = {"masaustu": (1440, 900, 1, False), "tablet": (820, 1180, 1, True), "mobil": (390, 844, 2, True)}
MAX_PNG = 1_400_000  # depo güvenlik testi 1,5 MB üstü dosyaları reddeder


class CDP:
    def __init__(self, ws):
        self.ws, self.i, self.pending, self.events = ws, 0, {}, []

    @classmethod
    async def connect(cls, url):
        from tornado.websocket import websocket_connect

        self = cls(await websocket_connect(url, max_message_size=256 * 1024 * 1024))
        asyncio.ensure_future(self._pump())
        return self

    async def _pump(self):
        while True:
            msg = await self.ws.read_message()
            if msg is None:
                return
            data = json.loads(msg)
            if "id" in data and data["id"] in self.pending:
                self.pending.pop(data["id"]).set_result(data)
            elif "method" in data:
                self.events.append(data)

    async def send(self, method, **params):
        self.i += 1
        fut = asyncio.get_event_loop().create_future()
        self.pending[self.i] = fut
        self.ws.write_message(json.dumps({"id": self.i, "method": method, "params": params}))
        res = await asyncio.wait_for(fut, 120)
        if "error" in res:
            raise RuntimeError(f"{method}: {res['error']}")
        return res.get("result", {})

    async def js(self, expr):
        r = await self.send("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        return r.get("result", {}).get("value")


IDLE_JS = """(() => { const s = document.querySelector('[data-testid="stStatusWidget"]');
  return !(s && /Running|Çalışıyor|running/i.test(s.innerText)); })()"""


async def wait_ready(c: CDP, must: str | None = None, timeout: float = 180) -> bool:
    """Beklenen metin görünene ve sayfa iki ardışık ölçümde değişmeyene kadar bekler."""
    t0, last, stable = time.time(), -1, 0
    while time.time() - t0 < timeout:
        text = await c.js("document.body ? document.body.innerText : ''") or ""
        idle = await c.js(IDLE_JS)
        ok = (must is None or must.lower() in text.lower()) and idle
        stable = stable + 1 if ok and len(text) == last else 0
        last = len(text)
        if stable >= 2:
            return True
        await asyncio.sleep(0.8)
    return False


async def page_checks(c: CDP, expect: list[str]) -> dict:
    text = (await c.js("document.body.innerText")) or ""
    exc = await c.js("document.querySelectorAll('[data-testid=\"stException\"]').length")
    overflow = await c.js("document.documentElement.scrollWidth - window.innerWidth")
    missing = [e for e in expect if e.lower() not in text.lower()]
    return {"istisna": int(exc or 0), "eksik_metin": missing, "yatay_tasma_px": int(overflow or 0),
            "gecti": not exc and not missing and (overflow or 0) <= 2}


async def shot(c: CDP, name: str, vp: tuple, full: bool) -> str:
    w, h, dpr, mobile = vp
    if full:
        height = await c.js("""Math.max(...['[data-testid="stMain"]','[data-testid="stAppViewContainer"]',
            '[data-testid="stMainBlockContainer"]'].map(s => { const e = document.querySelector(s);
            return e ? e.scrollHeight : 0; }), document.documentElement.scrollHeight)""")
        await c.send("Emulation.setDeviceMetricsOverride", width=w, height=int(min(max(h, (height or h) + 40), 9000)),
                     deviceScaleFactor=dpr, mobile=mobile)
        await asyncio.sleep(1.2)
    data = base64.b64decode((await c.send("Page.captureScreenshot", format="png"))["data"])
    if full:
        await c.send("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=dpr, mobile=mobile)
    path = SHOTS / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(data) > MAX_PNG:  # büyük tam sayfa görüntüleri: renk paletli PNG (görsel kayıp çok küçük)
        from PIL import Image

        im = Image.open(io.BytesIO(data)).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        data = buf.getvalue()
        if len(data) > MAX_PNG:
            path = path.with_suffix(".jpg")
            buf = io.BytesIO()
            Image.open(io.BytesIO(base64.b64decode((await c.send("Page.captureScreenshot", format="png"))["data"]))
                       ).convert("RGB").save(buf, format="JPEG", quality=85, optimize=True)
            data = buf.getvalue()
    path.write_bytes(data)
    return str(path.relative_to(ROOT)).replace("\\", "/")


async def goto(c: CDP, base: str, path: str, must: str) -> bool:
    await c.send("Page.navigate", url=f"{base}/{path}")
    await asyncio.sleep(1.5)
    return await wait_ready(c, must)


async def click_text(c: CDP, selector: str, text: str) -> bool:
    return bool(await c.js(f"""(() => {{ const t = {json.dumps(text)};
        const els = [...document.querySelectorAll({json.dumps(selector)})].filter(e => e.innerText.replace(/\\s+/g, ' ').includes(t));
        if (!els.length) return false; els[0].scrollIntoView({{block: 'center'}}); els[0].click(); return true; }})()"""))


async def run(base: str, chrome: str, port: int) -> dict:
    profile = tempfile.mkdtemp(prefix="g83_chrome_")
    dbg = 9300 + (port % 100)
    proc = subprocess.Popen([chrome, "--headless=new", f"--remote-debugging-port={dbg}", f"--user-data-dir={profile}",
                             "--no-first-run", "--no-default-browser-check", "--hide-scrollbars", "--lang=tr-TR",
                             "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    results, shots_taken = [], []
    try:
        for _ in range(60):
            try:
                targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{dbg}/json/list", timeout=2).read())
                page = next(t for t in targets if t["type"] == "page")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        c = await CDP.connect(page["webSocketDebuggerUrl"])
        for dom in ("Page", "Runtime", "Network", "DOM", "Log"):
            await c.send(f"{dom}.enable")

        async def step(name, vp_key, ok, expect, full=True, shot_name=None):
            checks = await page_checks(c, expect)
            checks["yuklendi"] = ok
            checks["gecti"] = checks["gecti"] and ok
            entry = {"adim": name, "gorunum": vp_key, **checks}
            if shot_name:
                entry["ekran_goruntusu"] = await shot(c, shot_name, VIEWPORTS[vp_key], full)
                shots_taken.append(entry["ekran_goruntusu"])
            results.append(entry)
            print(("GEÇTİ " if entry["gecti"] else "KALDI ") + f"{vp_key:9s} {name}"
                  + ("" if entry["gecti"] else f"  {checks}"), flush=True)

        for vp_key, vp in VIEWPORTS.items():
            w, h, dpr, mobile = vp
            await c.send("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=dpr, mobile=mobile)
            d = vp_key == "masaustu"
            pre = {"masaustu": "1", "tablet": "2", "mobil": "3"}[vp_key]
            # 1) Genel bakış
            ok = await goto(c, base, "", "Araştırma özeti")
            await step("Genel Bakış", vp_key, ok, ["Müşteri yorumlarından", "Macro-F1", "Gerçek deney", "G092-T02"],
                       shot_name=f"{vp_key}/{pre}01_genel_bakis")
            # 2) Tekil yorum: zor örnek (ironi) + karışık örnek (masaüstünde)
            ok = await goto(c, base, "yorum-analizi", "Analiz et")
            samples = [("ironi", "Harika bir ürün, iki gün kullandım ve bozuldu. Tebrikler gerçekten!")]
            if d:
                samples += [("karisik", "Ürün güzel ama kargo çok geç geldi ve kutu ezilmişti."),
                            ("anlamsiz", "asdfgh qwerty zxcv")]
            for tag, text in samples:
                if tag != samples[0][0]:
                    ok = await goto(c, base, "yorum-analizi", "Analiz et")
                await c.js("(() => { const t = document.querySelector('textarea'); t.focus(); t.select(); })()")
                await c.send("Input.insertText", text=text)
                await c.js("document.querySelector('textarea').blur()")
                await asyncio.sleep(1.0)
                await wait_ready(c, None, 30)
                await click_text(c, "button", "Analiz et")
                await asyncio.sleep(1.0)
                must = "sözcüklerin hiçbiri" if tag == "anlamsiz" else "Çıkarım süresi"
                ok2 = await wait_ready(c, must, 240)
                expect = ["sözcüklerin hiçbiri"] if tag == "anlamsiz" else ["Güven düzeyi:", "Çıkarım süresi",
                                                                            "Tahmini en çok etkileyen kelimeler"]
                await step(f"Yorum analizi — {tag}", vp_key, ok and ok2, expect,
                           shot_name=f"{vp_key}/{pre}02_yorum_analizi_{tag}")
            # 3) Toplu CSV
            ok = await goto(c, base, "toplu-analiz", "CSV dosyası")
            doc = await c.send("DOM.getDocument", depth=-1, pierce=True)
            node = await c.send("DOM.querySelector", nodeId=doc["root"]["nodeId"], selector="input[type=file]")
            await c.send("DOM.setFileInputFiles", nodeId=node["nodeId"], files=[str(DEMO_CSV)])
            ok2 = await wait_ready(c, "Toplu analizi başlat", 60)
            await click_text(c, "button", "Toplu analizi başlat")
            await asyncio.sleep(1.5)
            ok3 = await wait_ready(c, "Tüm sonuçları CSV olarak indir", 240)
            await step("Toplu CSV analizi (30 sentetik yorum)", vp_key, ok and ok2 and ok3,
                       ["Analiz edilen yorum", "Puan–metin uyumsuzluğu", "Tüm sonuçları CSV olarak indir"],
                       shot_name=f"{vp_key}/{pre}03_toplu_analiz")
            # 4) Ürün analitiği
            ok = await goto(c, base, "urun-analitigi", "Ürün")
            await step("Ürün Analitiği", vp_key, ok, ["Ürün analitiği"], shot_name=f"{vp_key}/{pre}04_urun_analitigi")
            # 5) Model laboratuvarı + sekmeler
            ok = await goto(c, base, "model-laboratuvari", "Validation Macro-F1")
            await step("Model Laboratuvarı — karşılaştırma", vp_key, ok, ["Model laboratuvarı", "Karşılaştırma"],
                       shot_name=f"{vp_key}/{pre}05_model_laboratuvari")
            tabs = [("Nihai seçim", "neden hâlâ T02", "06_lab_nihai_secim"),
                    ("Araştırma haritası", "Tam deney envanteri", "07_lab_arastirma_haritasi"),
                    ("İnsan doğrulaması", "yapay zekâ danışmanlı", "08_lab_insan_dogrulamasi"),
                    ("Bağımsız test", "Validation ve test", "09_lab_bagimsiz_test"),
                    ("Araştırma (G37", "G82 · Bilgi damıtma", "10_lab_arastirma_g37_g82")]
            if not d:
                tabs = tabs[1:3]
            for label, must, fname in tabs:
                clicked = await click_text(c, 'button[role="tab"]', label)
                await asyncio.sleep(1.0)
                ok = clicked and await wait_ready(c, must, 60)
                await step(f"Model Laboratuvarı — {label}", vp_key, ok, [must], shot_name=f"{vp_key}/{pre}{fname}")
            # 6) Sistem
            ok = await goto(c, base, "sistem", "Doğrulama ve yeniden üretilebilirlik")
            await step("Sistem ve Güvenilirlik", vp_key, ok, ["Bilinen sınırlamalar", "Doğrulama ve yeniden üretilebilirlik"],
                       shot_name=f"{vp_key}/{pre}11_sistem")

        # 7) Çevrimdışı benzetimi: localhost dışındaki tüm adresler engellenir; uygulama ve gerçek tahmin çalışmalı
        n_before = len(c.events)
        w, h, dpr, mobile = (1440, 900, 1, False)
        await c.send("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=dpr, mobile=mobile)
        await c.send("Network.setBlockedURLs", urls=["*://fonts.gstatic.com/*", "*://*.googleapis.com/*", "*://*.google.com/*",
                                                     "*://*.githubusercontent.com/*", "*://huggingface.co/*"])
        await c.send("Network.setCacheDisabled", cacheDisabled=True)
        ok = await goto(c, base, "yorum-analizi", "Analiz et")
        await c.js("(() => { const t = document.querySelector('textarea'); t.focus(); t.select(); })()")
        await c.send("Input.insertText", text="Ürün güzel ama kargo çok geç geldi ve kutu ezilmişti.")
        await c.js("document.querySelector('textarea').blur()")
        await asyncio.sleep(1.0)
        await wait_ready(c, None, 30)
        await click_text(c, "button", "Analiz et")
        await asyncio.sleep(1.0)
        ok2 = await wait_ready(c, "Çıkarım süresi", 240)
        await step("Çevrimdışı benzetimi — dış adresler engelli, gerçek tahmin", "masaustu", ok and ok2,
                   ["Güven düzeyi:", "Çıkarım süresi"], shot_name="masaustu/112_cevrimdisi_yorum_analizi")
        blocked = sorted({e["params"].get("blockedReason", "") for e in c.events[n_before:]
                          if e.get("method") == "Network.loadingFailed" and e["params"].get("blockedReason")})
        results[-1]["engellenen_istek_nedeni"] = blocked
        await c.send("Network.setBlockedURLs", urls=[])

        hosts = sorted({urllib.parse.urlparse(e["params"]["request"]["url"]).hostname or ""
                        for e in c.events if e.get("method") == "Network.requestWillBeSent"})
        external = [h for h in hosts if h not in ("127.0.0.1", "localhost", "")]
        external_urls = sorted({e["params"]["request"]["url"][:160] for e in c.events
                                if e.get("method") == "Network.requestWillBeSent"
                                and (urllib.parse.urlparse(e["params"]["request"]["url"]).hostname or "") in external})
        not_found = sorted({e["params"]["response"]["url"][:160] for e in c.events
                            if e.get("method") == "Network.responseReceived" and e["params"]["response"]["status"] == 404})
        console_errors = [e["params"]["entry"]["text"][:200] for e in c.events
                          if e.get("method") == "Log.entryAdded" and e["params"]["entry"]["level"] == "error"]
    finally:
        proc.terminate()
        shutil.rmtree(profile, ignore_errors=True)
    return {"adimlar": results, "ag_hostlari": hosts, "dis_ag_istegi": external, "dis_ag_url": external_urls,
            "bulunamayan_url_404": not_found, "konsol_hatalari": console_errors,
            "ekran_goruntuleri": shots_taken}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8503)
    ap.add_argument("--chrome", default=next((p for p in CHROMES if Path(p).exists()), None))
    ap.add_argument("--gorunum", nargs="*", default=list(VIEWPORTS), help="masaustu tablet mobil")
    args = ap.parse_args()
    if not args.chrome:
        print("Chrome/Edge bulunamadı.")
        return 2
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
    server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "src/sentimenttr/app/main.py"),
                               "--server.port", str(args.port), "--server.address", "127.0.0.1", "--server.headless", "true",
                               "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{args.port}"
    t0 = time.time()
    try:
        for _ in range(120):
            try:
                if urllib.request.urlopen(f"{base}/_stcore/health", timeout=2).read().strip() == b"ok":
                    break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        if SHOTS.exists():
            for old in SHOTS.rglob("*.png"):
                old.unlink()
            for old in SHOTS.rglob("*.jpg"):
                old.unlink()
        for k in list(VIEWPORTS):
            if k not in args.gorunum:
                VIEWPORTS.pop(k)
        res = asyncio.run(run(base, args.chrome, args.port))
    finally:
        server.terminate()
    steps = res["adimlar"]
    out = {"tarih": time.strftime("%Y-%m-%d %H:%M"), "tarayici": Path(args.chrome).stem, "sunucu": "ayrı port, çevrimdışı ortam",
           "toplam": len(steps), "gecen": sum(s["gecti"] for s in steps), "sure_sn": round(time.time() - t0), **res}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out['gecen']}/{out['toplam']} adım geçti · dış ağ isteği: {res['dis_ag_istegi'] or 'yok'} · "
          f"konsol hatası: {len(res['konsol_hatalari'])} · {out['sure_sn']} sn")
    # Bilinen tek dış istek: st.Page gezinme ikonlarının SVG'leri (fonts.gstatic.com). Çevrimdışıyken yalnız bu ikonlar
    # görünmez; çevrimdışı benzetimi adımı uygulamanın ve tahminin çalıştığını ayrıca doğrular.
    unexpected = [x for x in res["dis_ag_istegi"] if x != "fonts.gstatic.com"]
    return 0 if out["gecen"] == out["toplam"] and not unexpected else 1


if __name__ == "__main__":
    sys.exit(main())
