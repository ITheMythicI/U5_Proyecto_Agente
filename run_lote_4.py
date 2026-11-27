#!/usr/bin/env python3
"""
Ejecución del Lote 4 (ALL-ACCESS):
- match_shots (1 tarea: match_shots_s2025_m1932)
- match_momentum (1 tarea: match_momentum_s2025_m1932)
- match_best_players (1 tarea: match_best_players_s2025_m1932)
- match_pregame_forms (1 tarea: match_pregame_forms_s2025_m1932)
Rate limit estricto: 15s (4 RPM).
Persistencia atómica, validación Pydantic V2, verificación de Lakehouse y conteo acumulado de las 26 tareas.
"""
import sys
import time
import json
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.etl.player_pipeline import ExtendedRawPipeline, BatchValidationError
from src.etl.player_ingest import load_checkpoint

def run():
    print(f"[{datetime.now().isoformat()}] === INICIANDO EJECUCIÓN DEL LOTE 4 (ALL-ACCESS) ===")
    start_time = time.time()
    
    pipeline = ExtendedRawPipeline()
    
    # 1. Integridad Lakehouse previa
    pre_integrity = pipeline.verify_lakehouse_integrity()
    print(f"[{datetime.now().isoformat()}] Integridad Lakehouse inicial: {pre_integrity['is_valid']}")
    if not pre_integrity["is_valid"]:
        raise RuntimeError(f"Lakehouse previo inválido: {pre_integrity['discrepancies']}")

    endpoints = ["match_shots", "match_momentum", "match_best_players", "match_pregame_forms"]
    expected_tasks = [
        "match_shots_s2025_m1932",
        "match_momentum_s2025_m1932",
        "match_best_players_s2025_m1932",
        "match_pregame_forms_s2025_m1932"
    ]

    # 2. Ejecutar ingesta real
    try:
        res = pipeline.run_extended_ingest(
            endpoints=endpoints,
            dry_run=False
        )
    except Exception as exc:
        print(f"[{datetime.now().isoformat()}] ERROR CRÍTICO durante ejecución del Lote 4: {exc}")
        elapsed = time.time() - start_time
        err_summary = {
            "batch": "lote_4",
            "status": "failed",
            "error": str(exc),
            "duration_seconds": round(elapsed, 2),
            "timestamp": datetime.now().isoformat()
        }
        with open(pipeline.raw_extended_dir / "lote_4_execution_summary.json", "w") as f:
            json.dump(err_summary, f, indent=2)
        raise

    duration = time.time() - start_time
    print(f"[{datetime.now().isoformat()}] Ingesta de Lote 4 finalizada en {duration:.2f} s. Tareas procesadas: {res['executed_tasks']}")

    # 3. Validar con validate_batch_completion
    val_res = pipeline.validate_batch_completion(
        expected_task_ids=expected_tasks,
        allowed_partial_task_ids=[],
        raise_on_error=True
    )
    print(f"[{datetime.now().isoformat()}] Validación exitosa: {val_res['is_valid']} ({val_res['complete_tasks_count']}/4 completas)")

    # 4. Integridad Lakehouse posterior
    post_integrity = pipeline.verify_lakehouse_integrity()
    print(f"[{datetime.now().isoformat()}] Integridad Lakehouse posterior: {post_integrity['is_valid']}")
    assert post_integrity["is_valid"], "Discrepancia en Lakehouse posterior"

    # 5. Conteo acumulado global de las 26 tareas y registros RAW
    all_checkpoints = sorted((pipeline.raw_extended_dir / "checkpoints").glob("checkpoint_*.json"))
    cumulative_tasks = {}
    total_raw_records = 0
    total_raw_pages = 0
    
    for chk_p in all_checkpoints:
        chk_data = load_checkpoint(chk_p)
        for tid, tinfo in chk_data.get("tasks", {}).items():
            cumulative_tasks[tid] = {
                "endpoint": tinfo.get("endpoint"),
                "status": tinfo.get("status"),
                "pages_downloaded": tinfo.get("pages_downloaded", 0),
                "total_records": tinfo.get("total_records", 0),
                "next_cursor": tinfo.get("next_cursor")
            }
            total_raw_records += tinfo.get("total_records", 0)
            total_raw_pages += tinfo.get("pages_downloaded", 0)

    print(f"[{datetime.now().isoformat()}] Conteo acumulado global:")
    print(f"  - Tareas en checkpoints: {len(cumulative_tasks)}/26")
    print(f"  - Registros RAW acumulados: {total_raw_records}")
    print(f"  - Páginas RAW acumuladas: {total_raw_pages}")

    # 6. Persistir resumen de lote
    summary_data = {
        "batch": "lote_4",
        "executed_at": datetime.now().isoformat(),
        "duration_seconds": round(duration, 2),
        "executed_tasks_count": res["executed_tasks"],
        "results": res["results"],
        "validation": val_res,
        "lakehouse_integrity_before": pre_integrity,
        "lakehouse_integrity_after": post_integrity,
        "cumulative_stats": {
            "total_tasks_count": len(cumulative_tasks),
            "total_raw_records": total_raw_records,
            "total_raw_pages": total_raw_pages,
            "tasks": cumulative_tasks
        }
    }
    
    summary_path = pipeline.raw_extended_dir / "lote_4_execution_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    print(f"[{datetime.now().isoformat()}] Resumen persistido en {summary_path}")

if __name__ == "__main__":
    run()
