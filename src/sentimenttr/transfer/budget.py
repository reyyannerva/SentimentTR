"""Oturumlar arası birikimli GPU bütçesi.

* Varsayılan toplam bütçe 180 dk (FINAL_RESEARCH); FAST_RESEARCH 90 dk; OPTIONAL_EXTENSION en çok +60 dk ve yalnız
  açık kullanıcı onayıyla (``extension_approved=True``) eklenir; RESUME kalan onaylı bütçeyle sürer.
* Bütçe; bütünlük denetimi, model indirme/yükleme, eğitim, değerlendirme ve dışa aktarmayı **birlikte** sayar: sayaç
  defterin bütçe hücresi çalıştığında başlar, harcanan süre her ``checkpoint()`` çağrısında ``butce.json``'a yazılır.
* Dışa aktarma için ``reserve_min`` dakika her zaman ayrılır; bir aşama ``can_start(dk)`` yanlışsa başlatılmaz,
  eğitim döngüsü ``deadline()`` anında güvenle durur (en iyi kontrol noktası korunur).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROFILE_MINUTES = {"SMOKE_TEST": 15, "FAST_RESEARCH": 90, "FINAL_RESEARCH": 180}
MAX_EXTENSION_MIN = 60
BUDGET_FILE = "butce.json"


class BudgetError(RuntimeError):
    pass


@dataclass
class Budget:
    profile: str
    total_min: float
    reserve_min: float = 8.0
    spent_before_min: float = 0.0
    extension_min: float = 0.0
    path: Path | None = None
    started_at: float = field(default_factory=time.time)
    events: list[dict[str, Any]] = field(default_factory=list)

    # ------------------------------------------------------------------ kurulum
    @classmethod
    def create(cls, profile: str, out_root: Path, *, extension_min: float = 0.0, extension_approved: bool = False,
               reserve_min: float = 8.0, resume: bool = False, base_profile: str | None = None) -> "Budget":
        out_root = Path(out_root)
        out_root.mkdir(parents=True, exist_ok=True)
        path = out_root / BUDGET_FILE
        if extension_min and not extension_approved:
            raise BudgetError("Ek süre (OPTIONAL_EXTENSION) yalnız açık kullanıcı onayıyla eklenir: EK_SURE_ONAY = True.")
        if extension_min > MAX_EXTENSION_MIN:
            raise BudgetError(f"Ek süre en çok {MAX_EXTENSION_MIN} dk olabilir.")
        if resume:
            if not path.exists():
                raise BudgetError("RESUME için önceki butce.json bulunamadı (önceki oturumun klasörü/Drive kopyası gerekli).")
            prev = json.loads(path.read_text(encoding="utf-8"))
            b = cls(profile=prev["profile"], total_min=prev["total_min"], reserve_min=prev["reserve_min"],
                    spent_before_min=prev["spent_min"], extension_min=prev.get("extension_min", 0.0) + extension_min,
                    path=path, events=prev.get("events", []))
        else:
            base = base_profile or profile
            if base not in PROFILE_MINUTES:
                raise BudgetError(f"Bilinmeyen profil: {base}")
            if path.exists():
                prev = json.loads(path.read_text(encoding="utf-8"))
                if prev.get("spent_min", 0) > 0:
                    raise BudgetError("Bu klasörde önceki bir bütçe kaydı var. Kalan süreyle sürdürmek için PROFIL='RESUME' "
                                      "seçin; baştan başlamak bilinçli bir karar olmalıdır (klasörü yeniden adlandırın).")
            b = cls(profile=base, total_min=PROFILE_MINUTES[base], reserve_min=reserve_min,
                    extension_min=extension_min, path=path)
        b.log("oturum_basladi", {"resume": resume, "extension_min": extension_min})
        return b

    # ------------------------------------------------------------------ sorgular
    @property
    def approved_min(self) -> float:
        return self.total_min + self.extension_min

    def session_min(self) -> float:
        return (time.time() - self.started_at) / 60.0

    def spent_min(self) -> float:
        return self.spent_before_min + self.session_min()

    def remaining_min(self) -> float:
        return self.approved_min - self.spent_min()

    def usable_min(self) -> float:
        """Dışa aktarma rezervi düşülmüş kalan süre."""
        return self.remaining_min() - self.reserve_min

    def can_start(self, need_min: float) -> bool:
        return self.usable_min() >= need_min

    def deadline(self, cap_min: float | None = None) -> float:
        """Mutlak zaman damgası: min(şimdi + üst sınır, rezerv öncesi bütçe sonu)."""
        end = time.time() + self.usable_min() * 60.0
        if cap_min is not None:
            end = min(end, time.time() + cap_min * 60.0)
        return end

    # ------------------------------------------------------------------ kayıt
    def log(self, event: str, info: dict[str, Any] | None = None) -> None:
        self.events.append({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "spent_min": round(self.spent_min(), 2),
                            "event": event, **(info or {})})
        self.checkpoint()

    def checkpoint(self) -> None:
        if self.path is None:
            return
        state = {k: v for k, v in asdict(self).items() if k not in ("path", "started_at")}
        state.update({"spent_min": round(self.spent_min(), 3), "approved_min": self.approved_min,
                      "remaining_min": round(self.remaining_min(), 3)})
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def summary(self) -> str:
        return (f"Bütçe [{self.profile}] onaylı {self.approved_min:.0f} dk | harcanan {self.spent_min():.1f} dk | "
                f"kalan {self.remaining_min():.1f} dk (dışa aktarma rezervi {self.reserve_min:.0f} dk)")
