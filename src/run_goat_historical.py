"""Ejecutor reanudable para descargar partidos EPL autorizados de BALLDONTLIE.

No imprime credenciales. El progreso queda en data/raw/.checkpoint_historical.json
y cada temporada se consolida sólo cuando todas sus páginas están disponibles.
"""

import argparse
import json
from pathlib import Path

from src.historical_ingest import HistoricalIngestManager


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingesta histórica EPL reanudable")
    parser.add_argument(
        "--seasons", type=int, nargs="+", required=True,
        help="Años iniciales de temporada, por ejemplo 2019 para 2019-20.",
    )
    args = parser.parse_args()

    result = HistoricalIngestManager(seasons=args.seasons).run_ingestion()
    report_path = Path("reports") / "goat_historical_ingest_result.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
