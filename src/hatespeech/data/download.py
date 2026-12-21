"""HateXplain ham verisini indirir, önbelleğe alır ve bütünlüğünü kontrol eder."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

BASE_URL = "https://raw.githubusercontent.com/punyajoy/HateXplain/master/Data"
FILES = {
    "dataset.json": "63bb3340fee0ec469b09690d04cb68f7c187787dd8b83807f071892c084967fb",
    "post_id_divisions.json": "c2fb0d89862e7897b11ea3e9380753f15a793482b4b70ad0532dfb1212212835",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw_files(cache_dir: str | Path = "data/raw", verify: bool = True) -> dict[str, Path]:
    """Eksik dosyaları indirir. Yeni indirilen dosyanın SHA-256'sı bilinen değerle eşleşmezse uyarır."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, expected in FILES.items():
        path = cache_dir / name
        if not path.exists():
            import requests

            url = f"{BASE_URL}/{name}"
            logger.info("İndiriliyor: %s", url)
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(resp.content)
            tmp.replace(path)
            if verify and _sha256(path) != expected:
                logger.warning(
                    "%s beklenen SHA-256 ile eşleşmiyor; HateXplain deposu değişmiş olabilir. "
                    "Sonuçlar yayımlanan sayılarla karşılaştırılamayabilir.",
                    name,
                )
        paths[name] = path
    return paths


def load_raw(cache_dir: str | Path = "data/raw") -> tuple[dict, dict]:
    """(dataset, divisions) sözlüklerini döndürür."""
    paths = ensure_raw_files(cache_dir)
    data = json.loads(paths["dataset.json"].read_text(encoding="utf-8"))
    divisions = json.loads(paths["post_id_divisions.json"].read_text(encoding="utf-8"))
    return data, divisions
