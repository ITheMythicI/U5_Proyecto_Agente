"""Read-only integrity manifests for operational models and environments."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUT = ROOT / "reports" / "experimental_phase_ml" / "integrity"

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def manifest(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    packages = {}
    for module in ("sklearn", "flaml", "xgboost", "lightgbm", "catboost"):
        try:
            loaded = __import__(module)
            packages[module] = getattr(loaded, "__version__", "installed")
        except ImportError:
            packages[module] = None
    payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
               "platform": platform.platform(), "packages": packages,
               "models": [{"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in sorted(MODELS.rglob("*")) if path.is_file()]}
    target = OUT / f"{name}.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target

if __name__ == "__main__":
    print(manifest(sys.argv[1] if len(sys.argv) > 1 else "manifest"))
