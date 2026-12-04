
import json
import logging
from pathlib import Path
from datetime import datetime

from src.data.balldontlie_client import BALLDONTLIEClient
from src.config import BALLDONTLIE_API_KEY, ALLOW_PAID_ENDPOINTS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("APICoverageAudit")

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "raw" / "api_coverage"
CHECKPOINT_FILE = OUTPUT_DIR / "checkpoint.json"

# Muestras verificadas en DuckDB y una muestra consultada
# previamente en la API para la temporada 2025-26.
MATCHES = {
    2022: {"match_id": 6590, "team_id": 2},
    2023: {"match_id": 8141, "team_id": 2},
    2024: {"match_id": 371, "team_id": 1},
    2025: {"match_id": 1932, "team_id": 2},
}

MATCH_ENDPOINTS = [
    "player_match_stats",
    "team_match_stats",
    "match_events",
    "match_lineups",
]

ADVANCED_ENDPOINTS = [
    "match_shots",
    "match_momentum",
    "match_best_players",
    "match_pregame_forms",
]


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def load_checkpoint() -> dict:
    if CHECKPOINT_FILE.exists():
        with CHECKPOINT_FILE.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {"created_at": datetime.now().isoformat(), "results": {}}


def run_check(client, checkpoint, name, endpoint, params=None):
    results = checkpoint["results"]

    # Evita repetir solicitudes que ya terminaron correctamente.
    if name in results and results[name].get("status") == "success":
        logger.info("Ya auditado, se omite: %s", name)
        return results[name]

    logger.info("Consultando %s | %s", endpoint, name)

    try:
        response = client._request(
            f"/{endpoint}",
            params=params or {}
        )

        data = response.get("data", [])
        if not isinstance(data, list):
            data = []

        raw_path = OUTPUT_DIR / f"{name}.json"
        save_json(raw_path, response)

        result = {
            "status": "success",
            "endpoint": f"/{endpoint}",
            "params": params or {},
            "records": len(data),
            "empty": len(data) == 0,
            "response_keys": list(response.keys()),
            "sample_fields": list(data[0].keys()) if data else [],
            "raw_file": str(raw_path.relative_to(ROOT)),
            "checked_at": datetime.now().isoformat(),
        }

        logger.info(
            "%s: %s registros",
            name,
            result["records"]
        )

    except Exception as exc:
        result = {
            "status": "error",
            "endpoint": f"/{endpoint}",
            "params": params or {},
            "error": str(exc),
            "checked_at": datetime.now().isoformat(),
        }
        logger.exception("Falló la consulta %s", name)

    results[name] = result
    save_json(CHECKPOINT_FILE, checkpoint)
    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not BALLDONTLIE_API_KEY:
        raise RuntimeError("No se encontró BALLDONTLIE_API_KEY en .env")

    if not ALLOW_PAID_ENDPOINTS:
        raise RuntimeError(
            "ALLOW_PAID_ENDPOINTS debe estar habilitado para esta auditoría."
        )

    client = BALLDONTLIEClient()
    checkpoint = load_checkpoint()

    logger.info("Iniciando auditoría de cobertura EPL")
    logger.info("Intervalo entre solicitudes: %.1f segundos",
                client.request_interval)

    # 1. Catálogo general de jugadores.
    run_check(
        client, checkpoint,
        "players_catalog",
        "players",
        {"per_page": 5}
    )

    # 2. Plantillas por temporada.
    for season, sample in MATCHES.items():
        run_check(
            client, checkpoint,
            f"roster_{season}",
            "rosters",
            {
                "team_id": sample["team_id"],
                "season": season,
            }
        )

    # 3. Estadísticas, eventos y alineaciones.
    for season, sample in MATCHES.items():
        match_id = sample["match_id"]

        for endpoint in MATCH_ENDPOINTS:
            run_check(
                client, checkpoint,
                f"{endpoint}_{season}_{match_id}",
                endpoint,
                {
                    "match_ids[]": match_id,
                    "per_page": 100,
                }
            )

    # 4. Datos avanzados: solo muestra 2025-26.
    match_id = MATCHES[2025]["match_id"]

    for endpoint in ADVANCED_ENDPOINTS:
        run_check(
            client, checkpoint,
            f"{endpoint}_2025_{match_id}",
            endpoint,
            {
                "match_ids[]": match_id,
                "per_page": 100,
            }
        )

    # 5. Informe consolidado.
    results = checkpoint["results"]

    report = {
        "generated_at": datetime.now().isoformat(),
        "total_checks": len(results),
        "successful": sum(
            r.get("status") == "success" for r in results.values()
        ),
        "errors": sum(
            r.get("status") == "error" for r in results.values()
        ),
        "empty_responses": sum(
            r.get("status") == "success" and r.get("empty", False)
            for r in results.values()
        ),
        "results": results,
    }

    save_json(OUTPUT_DIR / "coverage_report.json", report)

    logger.info("Auditoría finalizada.")
    logger.info("Consultas: %s", report["total_checks"])
    logger.info("Correctas: %s", report["successful"])
    logger.info("Errores: %s", report["errors"])
    logger.info("Respuestas vacías: %s", report["empty_responses"])
    logger.info("Informe: %s", OUTPUT_DIR / "coverage_report.json")


if __name__ == "__main__":
    main()
