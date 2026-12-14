"""G57 — Çalıştırılmış G37 Colab defterinden (notebook 06) sonuçların kurtarılması.

Sonuç ZIP'i (g37_sonuclar_EXTENDED_RESEARCH_*.zip) kaybolduğu için, Colab'da çalıştırılmış ve
kaydedilmiş defterin hücre çıktılarından kurtarılabilen her şeyi dışa aktarır:

* her kod hücresinin metin (stream / text/plain) çıktıları  -> hucre_ciktilari.md
* HTML tablolar (pandas DataFrame görüntüleri)               -> tablolar/hNN_tK.csv
* PNG grafikler                                               -> grafikler/hNN_gK.png
* kaynak defterin SHA-256'sı ve envanter                     -> envanter.json

Salt-okunur çalışır: girdi defterine yazmaz. Model ağırlıkları, ham tahminler (logit) ve
kontrol noktaları defter çıktılarında bulunmadığı için kurtarılamaz; envanterde açıkça belirtilir.

Kullanım:  python scripts/g57_g37_kurtarma.py <defter.ipynb> [cikti_klasoru]
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _text(x) -> str:
    return "".join(x) if isinstance(x, list) else str(x)


def _strip_ansi(s: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", s)


def _collapse_progress(s: str) -> str:
    """tqdm '\r' ilerleme satırlarından yalnızca son durumu tut."""
    out = []
    for line in s.split("\n"):
        out.append(line.split("\r")[-1] if "\r" in line else line)
    return "\n".join(out)


RUN_LINE = re.compile(r"(\d\d:\d\d:\d\d) ✔ (\S+): dev ([\d.]+) \| val Macro-F1 ([\d.]+) \| Nötr F1 ([\d.]+) \| "
                      r"Olumsuz F1 ([\d.]+) \| ([\d.]+) dk")
TITLE_LINE = re.compile(r"▶ (\S+) \[(\w+)\] (.+)")


def parse_run_lines(text: str) -> pd.DataFrame:
    """Eğitim günlüğündeki '✔ <koşu>: dev … | val …' özet satırlarını tabloya çevirir (her koşu bir satır)."""
    titles = {m.group(1): m.group(3).strip() for m in TITLE_LINE.finditer(text)}
    rows = []
    for m in RUN_LINE.finditer(text):
        run = m.group(2)
        stage = "pilot" if run.endswith("-P") else ("tohum" if re.search(r"-S\d+$", run) else
                                                    ("duman" if run.endswith("-SMOKE") else "tam"))
        rows.append({"saat": m.group(1), "kosu": run, "deney": re.sub(r"-(P|S\d+|SMOKE)$", "", run), "asama": stage,
                     "dev_macro_f1": float(m.group(3)), "val_macro_f1": float(m.group(4)),
                     "val_f1_Notr": float(m.group(5)), "val_f1_Olumsuz": float(m.group(6)),
                     "sure_dk": float(m.group(7)), "aciklama": titles.get(run, titles.get(re.sub(r"-S\d+$", "", run), ""))})
    return pd.DataFrame(rows)


def recover(nb_path: Path, out_dir: Path) -> dict:
    raw = nb_path.read_bytes()
    nb = json.loads(raw.decode("utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tablolar").mkdir(exist_ok=True)
    (out_dir / "grafikler").mkdir(exist_ok=True)

    md = ["# G37 defter çıktıları (kurtarılmış)\n",
          f"Kaynak SHA-256: `{hashlib.sha256(raw).hexdigest()}`\n"]
    inv = {"kaynak_defter": nb_path.name, "kaynak_sha256": hashlib.sha256(raw).hexdigest(),
           "hucre_sayisi": len(nb["cells"]), "tablolar": [], "grafikler": [], "hatalar": [],
           "bolumler": []}
    section = ""
    for ci, cell in enumerate(nb["cells"]):
        src = _text(cell.get("source", ""))
        if cell["cell_type"] == "markdown":
            first = src.strip().split("\n")[0]
            if first.startswith("## ") or first.startswith("# "):
                section = first.lstrip("# ").strip()
                md.append(f"\n## [{ci}] {section}\n")
            continue
        outs = cell.get("outputs", [])
        inv["bolumler"].append({"hucre": ci, "bolum": section, "cikti_sayisi": len(outs),
                                "execution_count": cell.get("execution_count")})
        t_k = g_k = 0
        buf: list[str] = []
        for o in outs:
            ot = o["output_type"]
            if ot == "stream":
                buf.append(_collapse_progress(_strip_ansi(_text(o["text"]))))
            elif ot == "error":
                inv["hatalar"].append({"hucre": ci, "ename": o.get("ename"), "evalue": o.get("evalue")})
                buf.append(f"[HATA] {o.get('ename')}: {o.get('evalue')}")
            elif ot in ("display_data", "execute_result"):
                data = o.get("data", {})
                if "image/png" in data:
                    g_k += 1
                    name = f"h{ci:02d}_g{g_k}.png"
                    (out_dir / "grafikler" / name).write_bytes(base64.b64decode(_text(data["image/png"])))
                    inv["grafikler"].append({"hucre": ci, "bolum": section, "dosya": name})
                    buf.append(f"[GRAFİK] grafikler/{name}")
                elif "text/html" in data and "<table" in _text(data["text/html"]):
                    t_k += 1
                    name = f"h{ci:02d}_t{t_k}.csv"
                    try:
                        dfs = pd.read_html(io.StringIO(_text(data["text/html"])))
                        df = dfs[0]
                        if isinstance(df.columns, pd.MultiIndex):
                            df.columns = [" | ".join(str(c) for c in col if not str(c).startswith("Unnamed"))
                                          for col in df.columns]
                        df.to_csv(out_dir / "tablolar" / name, index=False, encoding="utf-8")
                        inv["tablolar"].append({"hucre": ci, "bolum": section, "dosya": name,
                                                "satir": int(len(df)), "sutun": [str(c) for c in df.columns]})
                        buf.append(f"[TABLO] tablolar/{name}  ({len(df)} satır)\n"
                                   + _text(data.get("text/plain", ""))[:4000])
                    except Exception as exc:  # noqa: BLE001
                        buf.append(f"[TABLO okunamadı: {exc}]\n" + _text(data.get("text/plain", ""))[:4000])
                elif "text/plain" in data:
                    tp = _text(data["text/plain"])
                    if "widget" not in tp.lower():
                        buf.append(tp)
        if buf:
            md.append(f"\n### Hücre {ci} (exec {cell.get('execution_count')})\n```text\n"
                      + "\n".join(buf).strip() + "\n```\n")
    (out_dir / "hucre_ciktilari.md").write_text("\n".join(md), encoding="utf-8")
    runs = parse_run_lines("\n".join(md))
    runs.to_csv(out_dir / "g37_kosu_ozeti.csv", index=False, encoding="utf-8")
    inv["kosu_ozeti"] = {"satir": int(len(runs)), "pilot": int((runs["asama"] == "pilot").sum()),
                         "tam": int((runs["asama"] == "tam").sum()), "tohum": int((runs["asama"] == "tohum").sum())}
    inv["kurtarilamayanlar"] = [
        "Model ağırlıkları / LoRA bağdaştırıcıları (defter çıktısında yok)",
        "Ham logit ve tahmin dosyaları (dev/val .npy/.parquet) — yalnızca özet metrikler var",
        "Kontrol noktaları, optimizer/scheduler durumları",
        "Sonuç ZIP'indeki JSON/CSV dosyalarının, defterde görüntülenmeyen kısımları",
    ]
    (out_dir / "envanter.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")
    return inv


if __name__ == "__main__":
    nb = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("D:/06_sentimenttr_advanced_research_colab.ipynb")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "reports" / "g37_kurtarma"
    inv = recover(nb, out)
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in inv.items()}, ensure_ascii=False))
