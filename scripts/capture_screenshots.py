"""Yerel SentimentTR uygulamasının gerçek ekran görüntülerini alır (kurulu Microsoft Edge, Chrome DevTools Protokolü).

Ek paket kurmaz: Edge başsız çalıştırılır, Tornado websocket istemcisiyle kontrol edilir. Yalnızca localhost'a bağlanır.
Kullanım:  python scripts/capture_screenshots.py   (uygulama http://localhost:8501 üzerinde çalışıyor olmalı)
"""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from tornado.websocket import websocket_connect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures" / "uygulama"
EDGE_CANDIDATES = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
                   Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]
BASE = "http://localhost:8501"
PORT = 9333
WIDTH, HEIGHT = 1440, 960


class Page:
    def __init__(self, ws):
        self.ws, self.next_id = ws, 0

    async def call(self, method: str, **params):
        self.next_id += 1
        msg_id = self.next_id
        await self.ws.write_message(json.dumps({"id": msg_id, "method": method, "params": params}))
        while True:
            raw = await self.ws.read_message()
            if raw is None:
                raise RuntimeError("DevTools bağlantısı kapandı.")
            data = json.loads(raw)
            if data.get("id") == msg_id:
                if "error" in data:
                    raise RuntimeError(data["error"])
                return data.get("result", {})

    async def js(self, expression: str):
        result = await self.call("Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True)
        return result.get("result", {}).get("value")

    async def wait_for(self, expression: str, timeout: float = 60) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if await self.js(expression):
                return True
            await asyncio.sleep(0.5)
        return False

    async def settle(self, timeout: float = 90) -> None:
        """Streamlit çalışmayı bitirene kadar (durum göstergesi kaybolana kadar) bekler."""
        await asyncio.sleep(1.5)
        await self.wait_for("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout)
        await asyncio.sleep(1.5)

    async def goto(self, path: str) -> None:
        await self.call("Page.navigate", url=f"{BASE}/{path}")
        await self.wait_for("!!document.querySelector('[data-testid=\"stMain\"] h1, .str-header')", 90)
        await self.settle()

    async def shot(self, name: str, full: bool = True) -> Path:
        if full:
            height = await self.js("Math.min(4200, Math.ceil(document.querySelector('[data-testid=\"stMain\"]')?.scrollHeight || 960) + 40)")
            await self.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=int(height or HEIGHT), deviceScaleFactor=1, mobile=False)
            await asyncio.sleep(1.2)
        data = await self.call("Page.captureScreenshot", format="png", captureBeyondViewport=True)
        path = OUT / f"{name}.png"
        path.write_bytes(base64.b64decode(data["data"]))
        await self.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=HEIGHT, deviceScaleFactor=1, mobile=False)
        print("kaydedildi:", path.relative_to(ROOT))
        return path

    async def type_textarea(self, text: str) -> None:
        payload = json.dumps(text)
        await self.js(f"""(() => {{
            const el = document.querySelector('textarea');
            const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;
            setter.call(el, {payload}); el.dispatchEvent(new Event('input', {{bubbles: true}}));
            el.focus(); el.blur(); return true; }})()""")
        await asyncio.sleep(1.0)

    async def click_button(self, label: str) -> None:
        # Simge içeren düğmelerde innerText simge adını da içerir; etiket sonda aranır.
        found = await self.js(f"""(() => {{ const b = [...document.querySelectorAll('button')].find(x => x.innerText.trim().endsWith({json.dumps(label)}));
            if (b) b.click(); return !!b; }})()""")
        if not found:
            body = await self.js("document.body.innerText.slice(0, 1500)")
            buttons = await self.js("[...document.querySelectorAll('button')].map(b => b.innerText.trim()).join(' | ')")
            raise RuntimeError(f"Düğme bulunamadı: {label}\nDüğmeler: {buttons}\nSayfa: {body}")

    async def errors(self) -> int:
        """Sayfada görünen Streamlit istisna kutusu sayısı (0 olmalı)."""
        return await self.js("document.querySelectorAll('[data-testid=\"stException\"]').length")

    async def text_of(self, selector: str) -> str:
        return await self.js(f"(document.querySelector({json.dumps(selector)})||{{innerText:''}}).innerText")

    async def upload(self, file_path: Path) -> None:
        doc = await self.call("DOM.getDocument", depth=-1, pierce=True)
        node = await self.call("DOM.querySelector", nodeId=doc["root"]["nodeId"], selector="input[type=file]")
        await self.call("DOM.setFileInputFiles", files=[str(file_path)], nodeId=node["nodeId"])


async def run() -> None:
    global WIDTH, HEIGHT
    edge = next((p for p in EDGE_CANDIDATES if p.exists()), None)
    if edge is None:
        sys.exit("Microsoft Edge bulunamadı; ekran görüntüleri alınamadı.")
    OUT.mkdir(parents=True, exist_ok=True)
    profile = ROOT / ".tmp" / "edge-cdp-profile"
    proc = subprocess.Popen([str(edge), "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={profile}",
                             "--no-first-run", "--disable-gpu", "--hide-scrollbars", f"--window-size={WIDTH},{HEIGHT}",
                             "--force-prefers-color-scheme=light", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try:
                targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=2).read())
                target = next(t for t in targets if t["type"] == "page")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        else:
            raise RuntimeError("Edge DevTools uç noktasına bağlanılamadı.")
        ws = await websocket_connect(target["webSocketDebuggerUrl"], max_message_size=64 * 2**20)
        page = Page(ws)
        await page.call("Page.enable")
        await page.call("Runtime.enable")
        await page.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
        await page.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=HEIGHT, deviceScaleFactor=1, mobile=False)

        checks: list[str] = []
        download_dir = ROOT / ".tmp" / "indirme_testi"
        download_dir.mkdir(parents=True, exist_ok=True)
        for old in download_dir.glob("*"):
            old.unlink()
        await page.call("Browser.setDownloadBehavior", behavior="allow", downloadPath=str(download_dir))

        async def analyze(text: str, name: str) -> None:
            await page.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.trim().endsWith('Analiz et'))", 120)
            await page.type_textarea(text)
            await page.click_button("Analiz et")
            await asyncio.sleep(1.5)
            await page.wait_for("!!document.querySelector('.str-words')", 90)
            await page.settle()
            checks.append(f"tekil analiz [{name}]: {await page.text_of('.str-badge')}")
            await page.shot(name)

        # 1-2. Genel bakış
        await page.goto("")  # varsayılan sayfa kök adreste sunulur
        await page.shot("01_genel_bakis")
        checks.append(f"genel bakış hata kutusu: {await page.errors()}")

        # 3-5. Tekil analiz: olumlu, olumsuz, karışık
        await page.goto("yorum-analizi")
        await analyze("Kumaşı çok kaliteli, dikişleri düzgün ve kargo hızlıydı. Kesinlikle tavsiye ederim.", "02_yorum_analizi_olumlu")
        await analyze("İlk yıkamada rengi attı ve çekti. Müşteri hizmetlerine ulaşamadım, param çöpe gitti.", "03_yorum_analizi_olumsuz")
        await analyze("Rengi ve modeli çok güzel ama kalıbı dar, bir beden büyük alınmalı. Kargo da geç geldi.", "04_yorum_analizi_karisik")
        # 4b. Deneysel yıldız tahmini (isteğe bağlı; yerel G21-MT ağırlıkları varsa)
        toggled = await page.js("""(() => { const l = [...document.querySelectorAll('label')].find(x => x.innerText.includes('Deneysel: 1–5 yıldız'));
            if (l) l.click(); return !!l; })()""")
        if toggled:
            await asyncio.sleep(1.0)
            await page.click_button("Analiz et")
            await page.wait_for("[...document.querySelectorAll('h3, .str-section, p')].some(x => x.innerText.includes('Deneysel 1–5 yıldız tahmini'))", 120)
            await page.wait_for("!!document.querySelector('.str-words')", 90)
            await page.settle()
            stars = await page.js("[...document.querySelectorAll('[data-testid=\"stMetric\"]')].map(x => x.innerText.replace(/\\n/g, ' ')).join(' | ')")
            checks.append(f"deneysel yıldız tahmini: {stars} · hata kutusu: {await page.errors()}")
            await page.shot("04b_yorum_analizi_yildiz_deneysel")
        else:
            checks.append("deneysel yıldız tahmini: seçenek görünmedi (yerel ağırlık yok)")

        # 6-8. Toplu analiz: boş durum, yükleme, analiz, filtre, indirme
        await page.goto("toplu-analiz")
        await page.shot("05_toplu_analiz_bos", full=False)
        await page.upload(ROOT / "examples" / "demo_yorumlari.csv")
        await page.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.includes('Toplu analizi başlat'))", 60)
        await page.settle()
        await page.click_button("Toplu analizi başlat")
        await page.wait_for("[...document.querySelectorAll('button')].some(b => b.innerText.includes('CSV olarak indir'))", 180)
        await page.settle()
        checks.append("toplu analiz özeti: " + (await page.js("[...document.querySelectorAll('.str-kpi .value')].map(x=>x.innerText).join(' | ')")))
        checks.append("toplu analiz ek bilgiler: " + (await page.js("[...document.querySelectorAll('.str-chip')].map(x=>x.innerText).filter(t=>t.includes('Puan') || t.includes('yinelenen') || t.includes('Uyarılı')).join(' | ')")))
        await page.shot("06_toplu_analiz_sonuc")
        removed = await page.js("""(() => { const tags = [...document.querySelectorAll('[data-baseweb="tag"]')];
            const t = tags.find(x => x.innerText.trim().startsWith('Olumlu')); if (!t) return false;
            const close = t.querySelector('[role="presentation"], svg'); (close.closest('span[role]') || close).dispatchEvent(new MouseEvent('click', {bubbles: true})); return true; })()""")
        await page.settle()
        checks.append(f"filtre (Olumlu kaldırıldı={removed}): " + (await page.js("[...document.querySelectorAll('[data-testid=\"stCaptionContainer\"]')].map(x=>x.innerText).find(t=>t.includes('gösteriliyor'))||''")))
        await page.click_button("Tüm sonuçları CSV olarak indir")
        for _ in range(20):
            files = [f for f in download_dir.glob("*.csv")]
            if files:
                break
            await asyncio.sleep(0.5)
        if files:
            lines = files[0].read_text(encoding="utf-8-sig").splitlines()
            checks.append(f"indirilen dosya: {files[0].name}, {len(lines) - 1} veri satırı, başlık: {lines[0][:90]}")
        else:
            checks.append("indirilen dosya: BULUNAMADI")

        # 9. Ürün karşılaştırma + puan-metin uyumu
        await page.goto("urun-analitigi")
        await page.click_button("Uyumu hesapla")
        await asyncio.sleep(2)
        await page.wait_for("[...document.querySelectorAll('.str-kpi .label')].some(x => x.innerText.includes('Puan–metin uyumu'))", 120)
        await page.settle()
        checks.append("ürün analitiği hata kutusu: " + str(await page.errors()))
        await page.shot("07_urun_analitigi")

        # 10. Model laboratuvarı
        await page.goto("model-laboratuvari")
        await page.shot("08_model_laboratuvari")
        for tab, name in (("Eğitim eğrileri", "09_model_laboratuvari_egriler"), ("Nihai seçim", "10_model_laboratuvari_secim"),
                          ("Bağımsız test", "11_model_laboratuvari_test"),
                          ("Geliştirme bulguları", "11b_model_laboratuvari_gelistirme")):
            await page.js(f"""(() => {{ const t = [...document.querySelectorAll('button[role=tab]')].find(x => x.innerText.includes({json.dumps(tab)})); if (t) t.click(); return !!t; }})()""")
            await page.settle()
            await page.shot(name)
        checks.append("model laboratuvarı hata kutusu: " + str(await page.errors()))

        # 11. Sistem ve güvenilirlik
        await page.goto("sistem")
        await page.shot("12_sistem_guvenilirlik")
        checks.append("sistem hata kutusu: " + str(await page.errors()))

        # Küçük ekran (1024 px genişlik)
        WIDTH, HEIGHT = 1024, 768
        await page.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=HEIGHT, deviceScaleFactor=1, mobile=False)
        await page.goto("")
        overflow = await page.js("document.documentElement.scrollWidth > window.innerWidth")
        checks.append(f"1024 px yatay taşma: {overflow}")
        await page.shot("13_genel_bakis_1024px")
        await page.goto("yorum-analizi")
        await analyze("Fiyatına göre idare eder, çok kaliteli değil ama iş görür.", "14_yorum_analizi_1024px")

        report = ROOT / ".tmp" / "ekran_dogrulama.txt"
        report.write_text("\n".join(checks), encoding="utf-8")
        print("\n".join(checks))
        ws.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    asyncio.run(run())
