"""Muestreo mínimo y reanudable de endpoints GOAT a nivel de partido.

No es una descarga histórica masiva.  Su único propósito es comprobar, con un
partido ya finalizado, qué endpoints y campos están disponibles antes de
autorizar una ingesta extensa.  Las respuestas se conservan crudas para que la
auditoría sea reproducible, y el informe no contiene la clave de API.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import RAW_DATA_DIR, ROOT_DIR
from src.data.balldontlie_client import BALLDONTLIEClient
from src.etl.player_ingest import save_atomic_json


ENDPOINTS = (
    "player_match_stats",
    "team_match_stats",
    "match_events",
    "match_lineups",
    "match_shots",
    "match_momentum",
    "match_best_players",
    "match_pregame_forms",
)

SAMPLE_DIR = RAW_DATA_DIR / "goat_advanced_samples"
CHECKPOINT_PATH = SAMPLE_DIR / "checkpoint.json"
REPORT_PATH = ROOT_DIR / "reports" / "goat_advanced_sampling_report.json"


def load_json(path: Path, fallback: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return fallback
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    return payload if isinstance(payload, dict) else fallback


def select_completed_match(season: int) -> dict[str, Any]:
    """Return a deterministic completed match, never a scheduled fixture."""
    path = RAW_DATA_DIR / f"matches_{season}.json"
    payload = load_json(path, {})
    matches = payload.get("data", [])
    completed = [
        match for match in matches
        if isinstance(match, dict) and match.get("status_state") == "final"
    ]
    if not completed:
        raise RuntimeError(
            f"No hay partido finalizado en {path}. "
            "No se permite muestrear datos postpartido sobre fixtures programados."
        )
    return min(completed, key=lambda match: (str(match.get("date", "")), int(match["id"])))


def summarize_response(response: dict[str, Any], raw_path: Path) -> dict[str, Any]:
    records = response.get("data", [])
    if not isinstance(records, list):
        records = []
    first = records[0] if records and isinstance(records[0], dict) else {}
    meta = response.get("meta") if isinstance(response.get("meta"), dict) else {}
    return {
        "status": "success",
        "records_in_first_page": len(records),
        "empty": not records,
        "sample_fields": sorted(first.keys()),
        "pagination_next_cursor": meta.get("next_cursor"),
        "pagination_requires_follow_up": bool(meta.get("next_cursor")),
        "raw_file": str(raw_path.relative_to(ROOT_DIR)),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def run(season: int, force: bool = False) -> dict[str, Any]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = load_json(CHECKPOINT_PATH, {"version": 1, "samples": {}})
    match = select_completed_match(season)
    match_id = int(match["id"])

    # Autorización delimitada a este proceso; no cambia .env ni imprime secretos.
    client = BALLDONTLIEClient(allow_paid_endpoints=True, request_interval=12.5)
    for endpoint in ENDPOINTS:
        sample_key = f"s{season}_m{match_id}_{endpoint}"
        previous = checkpoint["samples"].get(sample_key, {})
        if previous.get("status") == "success" and not force:
            continue

        raw_path = SAMPLE_DIR / f"{sample_key}.json"
        entry = {
            "endpoint": f"/{endpoint}",
            "season": season,
            "match_id": match_id,
            "match_date": match.get("date"),
            "match_status_state": match.get("status_state"),
            "params": {"match_ids[]": match_id, "per_page": 100},
        }
        try:
            response = client._request(f"/{endpoint}", params=entry["params"])
            save_atomic_json(raw_path, response)
            entry.update(summarize_response(response, raw_path))
        except Exception as exc:  # Record failures so they can be explicitly retried.
            entry.update({
                "status": "error",
                "error": str(exc),
                "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            })
        checkpoint["samples"][sample_key] = entry
        save_atomic_json(CHECKPOINT_PATH, checkpoint)

    samples = checkpoint["samples"]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Minimal endpoint-availability sampling; not a training dataset.",
        "season": season,
        "selected_completed_match": {
            "id": match_id,
            "date": match.get("date"),
            "status_state": match.get("status_state"),
        },
        "request_interval_seconds": client.request_interval,
        "successful": sum(item.get("status") == "success" for item in samples.values()),
        "errors": sum(item.get("status") == "error" for item in samples.values()),
        "samples": samples,
    }
    save_atomic_json(REPORT_PATH, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=2019)
    parser.add_argument("--force", action="store_true", help="Reintenta también muestras correctas.")
    args = parser.parse_args()
    report = run(args.season, force=args.force)
    print(
        f"Muestreo finalizado: {report['successful']} correctos, "
        f"{report['errors']} con error. Informe: {REPORT_PATH}"
    )
    return 0 if report["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
