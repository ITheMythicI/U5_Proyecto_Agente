
import json
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("SampleQualityAudit")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "api_coverage"
REPORT_PATH = DATA_DIR / "sample_quality_report.json"

# Archivos que se analizarán.
FILES = {
    "players_catalog": "players_catalog.json",
    "roster_2022": "roster_2022.json",
    "roster_2023": "roster_2023.json",
    "roster_2024": "roster_2024.json",
    "roster_2025": "roster_2025.json",
}

MATCH_FILES = {
    2022: {
        "match_id": 6590,
        "player_stats": "player_match_stats_2022_6590.json",
        "team_stats": "team_match_stats_2022_6590.json",
        "lineups": "match_lineups_2022_6590.json",
        "events": "match_events_2022_6590.json",
    },
    2023: {
        "match_id": 8141,
        "player_stats": "player_match_stats_2023_8141.json",
        "team_stats": "team_match_stats_2023_8141.json",
        "lineups": "match_lineups_2023_8141.json",
        "events": "match_events_2023_8141.json",
    },
    2024: {
        "match_id": 371,
        "player_stats": "player_match_stats_2024_371.json",
        "team_stats": "team_match_stats_2024_371.json",
        "lineups": "match_lineups_2024_371.json",
        "events": "match_events_2024_371.json",
    },
    2025: {
        "match_id": 1932,
        "player_stats": "player_match_stats_2025_1932.json",
        "team_stats": "team_match_stats_2025_1932.json",
        "lineups": "match_lineups_2025_1932.json",
        "events": "match_events_2025_1932.json",
        "shots": "match_shots_2025_1932.json",
        "momentum": "match_momentum_2025_1932.json",
        "best_players": "match_best_players_2025_1932.json",
        "pregame_forms": "match_pregame_forms_2025_1932.json",
    },
}

KEYS = {
    "players_catalog": ["id"],
    "roster": ["season", "team_id", "player.id"],
    "player_stats": ["match_id", "player_id"],
    "team_stats": ["match_id", "team_id"],
    "lineups": ["match_id", "team_id", "player.id"],
    "events": ["id"],
    "shots": ["id"],
    "momentum": ["match_id", "minute"],
    "best_players": ["match_id", "player_id"],
    "pregame_forms": ["match_id", "team_id"],
}


def load_records(filename):
    path = DATA_DIR / filename

    if not path.exists():
        logger.warning("Archivo no encontrado: %s", filename)
        return None

    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        records = payload.get("data", [])

        if not isinstance(records, list):
            logger.warning("Formato inesperado en %s", filename)
            return None

        return records

    except (json.JSONDecodeError, OSError) as exc:
        logger.error("No se pudo leer %s: %s", filename, exc)
        return None


def get_nested(record, field):
    value = record

    for part in field.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)

    return value


def analyze_records(records, entity_type):
    if records is None:
        return {"status": "missing_file"}

    if not records:
        return {
            "status": "empty",
            "records": 0,
        }

    key_fields = KEYS[entity_type]
    key_values = []

    for record in records:
        key = tuple(get_nested(record, field) for field in key_fields)
        key_values.append(key)

    duplicates = len(key_values) - len(set(key_values))

    null_counts = Counter()
    field_counts = Counter()

    for record in records:
        for field, value in record.items():
            field_counts[field] += 1

            if value is None:
                null_counts[field] += 1

    null_percentages = {
        field: round(null_counts[field] / count * 100, 2)
        for field, count in field_counts.items()
        if null_counts[field] > 0
    }

    return {
        "status": "analyzed",
        "records": len(records),
        "key_fields": key_fields,
        "unique_keys": len(set(key_values)),
        "duplicate_keys": duplicates,
        "null_counts": dict(null_counts),
        "null_percentages": null_percentages,
        "fields": list(field_counts.keys()),
    }


def collect_ids(records, field):
    if records is None:
        return set()

    return {
        get_nested(record, field)
        for record in records
        if get_nested(record, field) is not None
    }


def analyze_player_stats(records):
    if records is None:
        return {}

    zero_appearances = [
        r for r in records if r.get("appearances") == 0
    ]

    missing_minutes = [
        r for r in records if r.get("minutes_played") is None
    ]

    participated = [
        r for r in records if (r.get("appearances") or 0) > 0
    ]

    return {
        "zero_appearances": len(zero_appearances),
        "missing_minutes": len(missing_minutes),
        "positive_appearances": len(participated),
        "records_with_rating": sum(
            r.get("rating") is not None for r in records
        ),
    }


def compare_sets(left, right):
    return {
        "left_count": len(left),
        "right_count": len(right),
        "intersection": len(left & right),
        "only_left": sorted(left - right),
        "only_right": sorted(right - left),
    }


def main():
    report = {
        "generated_at": datetime.now().isoformat(),
        "source": str(DATA_DIR.relative_to(ROOT)),
        "files": {},
        "cross_checks": {},
        "warnings": [],
    }

    loaded = {}

    # 1. Catálogo y rosters.
    for name, filename in FILES.items():
        records = load_records(filename)
        loaded[name] = records

        entity_type = (
            "players_catalog" if name == "players_catalog" else "roster"
        )

        report["files"][filename] = analyze_records(
            records, entity_type
        )

    # 2. Partidos y sus endpoints relacionados.
    for season, sample in MATCH_FILES.items():
        match_id = sample["match_id"]

        for endpoint, filename in sample.items():
            if endpoint == "match_id":
                continue

            records = load_records(filename)
            loaded[f"{endpoint}_{season}"] = records

            entity_type = endpoint

            report["files"][filename] = analyze_records(
                records, entity_type
            )

            if endpoint == "player_stats":
                report["files"][filename]["participation"] = (
                    analyze_player_stats(records)
                )

                # Comprueba que los registros pertenecen al partido esperado.
                wrong_match_ids = [
                    r.get("match_id")
                    for r in (records or [])
                    if r.get("match_id") != match_id
                ]

                report["files"][filename]["wrong_match_ids"] = (
                    wrong_match_ids
                )

        # 3. Consistencia entre estadísticas y alineaciones.
        stats = loaded.get(f"player_stats_{season}")
        lineups = loaded.get(f"lineups_{season}")

        stats_players = collect_ids(stats, "player_id")
        lineup_players = collect_ids(lineups, "player.id")

        report["cross_checks"][f"players_{season}"] = compare_sets(
            stats_players, lineup_players
        )

        stats_teams = collect_ids(stats, "team_id")
        lineup_teams = collect_ids(lineups, "team_id")

        report["cross_checks"][f"teams_{season}"] = compare_sets(
            stats_teams, lineup_teams
        )

        # 4. Consistencia entre estadísticas individuales y colectivas.
        team_stats = loaded.get(f"team_stats_{season}")
        team_stat_ids = collect_ids(team_stats, "team_id")

        report["cross_checks"][f"team_stats_vs_players_{season}"] = (
            compare_sets(stats_teams, team_stat_ids)
        )

    # 5. Integridad básica del catálogo.
    catalog = collect_ids(
        loaded.get("players_catalog"), "id"
    )

    report["catalog_sample"] = {
        "players_in_sample": len(catalog),
        "note": (
            "El catálogo contiene únicamente la primera página "
            "solicitada con per_page=5."
        ),
    }

    # 6. Resumen y advertencias.
    analyzed = [
        result
        for result in report["files"].values()
        if result.get("status") == "analyzed"
    ]

    report["summary"] = {
        "files_analyzed": len(analyzed),
        "total_records": sum(
            item.get("records", 0) for item in analyzed
        ),
        "files_with_duplicates": sum(
            item.get("duplicate_keys", 0) > 0 for item in analyzed
        ),
        "total_duplicate_keys": sum(
            item.get("duplicate_keys", 0) for item in analyzed
        ),
        "files_missing": sum(
            item.get("status") == "missing_file"
            for item in report["files"].values()
        ),
    }

    for filename, result in report["files"].items():
        if result.get("duplicate_keys", 0) > 0:
            report["warnings"].append(
                f"{filename}: {result['duplicate_keys']} claves duplicadas."
            )

        if result.get("status") == "missing_file":
            report["warnings"].append(
                f"Archivo no encontrado: {filename}"
            )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 65)
    print("AUDITORÍA LOCAL DE CALIDAD")
    print("=" * 65)
    print(f"Archivos analizados: {report['summary']['files_analyzed']}")
    print(f"Registros inspeccionados: {report['summary']['total_records']}")
    print(f"Archivos con duplicados: {report['summary']['files_with_duplicates']}")
    print(f"Claves duplicadas: {report['summary']['total_duplicate_keys']}")
    print(f"Archivos faltantes: {report['summary']['files_missing']}")

    print("\nCONSISTENCIA ENTRE JUGADORES")
    for season in MATCH_FILES:
        result = report["cross_checks"][f"players_{season}"]
        print(
            f"{season}: estadísticas={result['left_count']} | "
            f"alineaciones={result['right_count']} | "
            f"coincidencias={result['intersection']} | "
            f"solo estadísticas={len(result['only_left'])} | "
            f"solo alineaciones={len(result['only_right'])}"
        )

    print("\nADVERTENCIAS")
    if report["warnings"]:
        for warning in report["warnings"]:
            print(f"- {warning}")
    else:
        print("No se detectaron duplicados ni archivos faltantes.")

    print(f"\nInforme guardado en: {REPORT_PATH}")


if __name__ == "__main__":
    main()
