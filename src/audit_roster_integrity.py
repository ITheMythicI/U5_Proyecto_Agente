"""
Auditoría de integridad de rosters para la muestra EPL 2025-26.

Ejecutar desde la raíz del proyecto:
    PYTHONPATH=. python -u src/audit_roster_integrity.py

Descarga los rosters de los equipos 5 y 14 para season=2025, pagina con
meta.next_cursor, guarda cada página y compara roster, alineaciones y
estadísticas individuales. No modifica DuckDB ni auditorías anteriores.
"""

import json
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import BALLDONTLIE_API_KEY, ALLOW_PAID_ENDPOINTS
from src.data.balldontlie_client import BALLDONTLIEClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RosterIntegrityAudit")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "api_coverage"
PAGES_DIR = DATA_DIR / "roster_pages"
CHECKPOINT_PATH = DATA_DIR / "roster_integrity_checkpoint.json"
REPORT_PATH = DATA_DIR / "roster_integrity_report.json"

SEASON = 2025
MATCH_ID = 1932
TEAM_IDS = (5, 14)

RELATED_FILES = {
    "lineups": DATA_DIR / f"match_lineups_{SEASON}_{MATCH_ID}.json",
    "player_stats": DATA_DIR / f"player_match_stats_{SEASON}_{MATCH_ID}.json",
    "players_catalog": DATA_DIR / "players_catalog.json",
}


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
    temp_path.replace(path)


def load_json(path: Path) -> Any:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_checkpoint() -> dict:
    checkpoint = load_json(CHECKPOINT_PATH)
    if isinstance(checkpoint, dict):
        checkpoint.setdefault("teams", {})
        return checkpoint
    return {"created_at": datetime.now().isoformat(), "season": SEASON, "teams": {}}


def records_from(payload: Any) -> list[dict]:
    if not isinstance(payload, dict):
        return []
    records = payload.get("data", [])
    return records if isinstance(records, list) else []


def fetch_roster_paginated(client: BALLDONTLIEClient, team_id: int, checkpoint: dict) -> list[dict]:
    """Descarga y persiste cada página; respeta el rate limiter del cliente."""
    team_key = str(team_id)
    state = checkpoint["teams"].setdefault(
        team_key, {"status": "in_progress", "next_cursor": None, "pages": 0, "records": 0}
    )

    all_records = []
    for page_number in range(1, state["pages"] + 1):
        page_path = PAGES_DIR / f"roster_{SEASON}_team_{team_id}_page_{page_number}.json"
        page_payload = load_json(page_path)
        if page_payload is None:
            raise RuntimeError(f"Falta la página persistida: {page_path}")
        all_records.extend(records_from(page_payload))

    if state.get("status") == "success":
        logger.info("Roster team_id=%s ya estaba completo; se reutiliza.", team_id)
        return all_records

    cursor = state.get("next_cursor")
    page_number = state["pages"] + 1

    while True:
        params = {"team_id": team_id, "season": SEASON, "per_page": 100}
        if cursor is not None:
            params["cursor"] = cursor

        logger.info("Consultando roster season=%s team_id=%s página=%s",
                    SEASON, team_id, page_number)
        response = client._request("/rosters", params=params)
        if not isinstance(response, dict):
            raise RuntimeError(f"Respuesta inesperada para team_id={team_id}")

        page_records = records_from(response)
        page_path = PAGES_DIR / f"roster_{SEASON}_team_{team_id}_page_{page_number}.json"
        save_json(page_path, response)
        all_records.extend(page_records)

        meta = response.get("meta") or {}
        next_cursor = meta.get("next_cursor")

        state.update({
            "status": "in_progress",
            "pages": page_number,
            "records": len(all_records),
            "next_cursor": next_cursor,
            "last_page_file": str(page_path.relative_to(ROOT)),
            "updated_at": datetime.now().isoformat(),
        })
        save_json(CHECKPOINT_PATH, checkpoint)

        logger.info("Página %s: %s registros.", page_number, len(page_records))
        if next_cursor is None:
            break
        cursor = next_cursor
        page_number += 1

    consolidated_path = DATA_DIR / f"roster_{SEASON}_team_{team_id}.json"
    save_json(consolidated_path, {"data": all_records, "meta": {"pages": page_number}})
    state.update({
        "status": "success",
        "records": len(all_records),
        "next_cursor": None,
        "raw_file": str(consolidated_path.relative_to(ROOT)),
        "completed_at": datetime.now().isoformat(),
    })
    save_json(CHECKPOINT_PATH, checkpoint)
    return all_records


def nested_null_counts(value: Any, prefix: str = "") -> tuple[Counter, Counter]:
    """Cuenta campos y nulos recursivamente, incluyendo objetos y listas."""
    totals, nulls = Counter(), Counter()
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else key
            child_totals, child_nulls = nested_null_counts(child, path)
            totals.update(child_totals)
            nulls.update(child_nulls)
    elif isinstance(value, list):
        for child in value:
            child_totals, child_nulls = nested_null_counts(child, f"{prefix}[]")
            totals.update(child_totals)
            nulls.update(child_nulls)
    elif prefix:
        totals[prefix] += 1
        if value is None:
            nulls[prefix] += 1
    return totals, nulls


def ids_from(records: list[dict], path: str) -> set[int]:
    result = set()
    for record in records:
        value: Any = record
        for part in path.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        if value is not None:
            try:
                result.add(int(value))
            except (TypeError, ValueError):
                pass
    return result


def compare_ids(left: set[int], right: set[int]) -> dict:
    return {
        "left_count": len(left),
        "right_count": len(right),
        "intersection_count": len(left & right),
        "only_left": sorted(left - right),
        "only_right": sorted(right - left),
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PAGES_DIR.mkdir(parents=True, exist_ok=True)

    if not BALLDONTLIE_API_KEY:
        raise RuntimeError("No se encontró BALLDONTLIE_API_KEY en .env")
    if not ALLOW_PAID_ENDPOINTS:
        raise RuntimeError("ALLOW_PAID_ENDPOINTS debe estar habilitado.")

    client = BALLDONTLIEClient()
    checkpoint = load_checkpoint()
    logger.info("Intervalo configurado entre solicitudes: %.1fs", client.request_interval)

    rosters_by_team = {
        team_id: fetch_roster_paginated(client, team_id, checkpoint)
        for team_id in TEAM_IDS
    }

    related = {}
    missing_files = []
    for name, path in RELATED_FILES.items():
        payload = load_json(path)
        if payload is None:
            missing_files.append(str(path.relative_to(ROOT)))
            related[name] = []
        else:
            related[name] = records_from(payload)

    report = {
        "generated_at": datetime.now().isoformat(),
        "season": SEASON,
        "match_id": MATCH_ID,
        "team_ids": list(TEAM_IDS),
        "rosters": {},
        "cross_checks": {},
        "nested_nulls": {},
        "missing_related_files": missing_files,
        "notes": [
            "players_catalog.json contiene solo cinco registros; no es un catálogo completo.",
            "Los rosters se comparan por team_id y player.id.",
            "Los registros sin participación y sus valores nulos se conservan.",
        ],
    }

    roster_ids_by_team = {}
    for team_id, roster_records in rosters_by_team.items():
        player_ids = ids_from(roster_records, "player.id")
        roster_ids_by_team[team_id] = player_ids
        totals, nulls = nested_null_counts(roster_records)
        report["rosters"][str(team_id)] = {
            "records": len(roster_records),
            "unique_player_ids": len(player_ids),
            "duplicate_player_ids": len(roster_records) - len(player_ids),
            "nested_nulls": {
                field: {
                    "nulls": count,
                    "values": totals[field],
                    "null_pct": round(count / totals[field] * 100, 2),
                }
                for field, count in nulls.items() if totals[field]
            },
        }

    lineups = related["lineups"]
    stats = related["player_stats"]
    for team_id in TEAM_IDS:
        roster_ids = roster_ids_by_team[team_id]
        team_lineups = [row for row in lineups if row.get("team_id") == team_id]
        team_stats = [row for row in stats if row.get("team_id") == team_id]
        lineup_ids = ids_from(team_lineups, "player.id")
        stats_ids = ids_from(team_stats, "player_id")

        report["cross_checks"][str(team_id)] = {
            "roster_vs_lineups": compare_ids(roster_ids, lineup_ids),
            "roster_vs_player_stats": compare_ids(roster_ids, stats_ids),
            "lineups_vs_player_stats": compare_ids(lineup_ids, stats_ids),
            "lineup_records": len(team_lineups),
            "player_stat_records": len(team_stats),
        }

    catalog_ids = ids_from(related["players_catalog"], "id")
    sample_player_ids = set()
    for records in rosters_by_team.values():
        sample_player_ids.update(ids_from(records, "player.id"))
    sample_player_ids.update(ids_from(lineups, "player.id"))
    sample_player_ids.update(ids_from(stats, "player_id"))

    report["catalog_sample"] = {
        "records": len(related["players_catalog"]),
        "sample_player_ids_found": len(sample_player_ids & catalog_ids),
        "sample_player_ids_not_found": len(sample_player_ids - catalog_ids),
        "interpretation": (
            "La ausencia en esta muestra de cinco jugadores no demuestra que el jugador "
            "no exista en el catálogo completo."
        ),
    }

    save_json(REPORT_PATH, report)

    print("\\n" + "=" * 68)
    print("AUDITORÍA DE INTEGRIDAD DE ROSTERS")
    print("=" * 68)
    for team_id in TEAM_IDS:
        roster = report["rosters"][str(team_id)]
        checks = report["cross_checks"][str(team_id)]
        print(
            f"Equipo {team_id}: roster={roster['records']} | "
            f"jugadores únicos={roster['unique_player_ids']} | "
            f"duplicados={roster['duplicate_player_ids']}"
        )
        for label, key in (
            ("Roster vs alineación", "roster_vs_lineups"),
            ("Roster vs estadísticas", "roster_vs_player_stats"),
        ):
            result = checks[key]
            print(
                f"  {label}: {result['intersection_count']} coincidencias; "
                f"{len(result['only_left'])} solo izquierda; "
                f"{len(result['only_right'])} solo derecha"
            )

    if missing_files:
        print("\\nArchivos relacionados faltantes:")
        for filename in missing_files:
            print(f"- {filename}")
    print(f"\\nInforme guardado en: {REPORT_PATH}")


if __name__ == "__main__":
    main()
