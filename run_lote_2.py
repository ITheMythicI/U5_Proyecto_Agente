#!/usr/bin/env python3
"""
Script de ejecución controlada del Lote 2:
- team_match_stats (4 tareas)
- match_events (4 tareas)
Aplica rate limiter estricto de 15 segundos entre solicitudes (4 RPM).
Captura métricas de tiempo, solicitudes y valida la finalización.
"""
import sys
import time
import json
from pathlib import Path
from datetime import datetime

# Añadir raíz al sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.etl.player_pipeline import ExtendedRawPipeline, BatchValidationError

def run():
    print(f"[{datetime.now().isoformat()}] === INICIANDO EJECUCIÓN DEL LOTE 2 (ALL-ACCESS) ===")
    start_time = time.time()
    
    pipeline = ExtendedRawPipeline()
    
    # 1. Verificar Lakehouse previo
    pre_integrity = pipeline.verify_lakehouse_integrity()
    print(f"[{datetime.now().isoformat()}] Integridad Lakehouse inicial: {pre_integrity['is_valid']}")
    if not pre_integrity["is_valid"]:
        raise RuntimeError(f"Lakehouse previo inválido: {pre_integrity['discrepancies']}")

    endpoints = ["team_match_stats", "match_events"]
    
    # 2. Ejecutar ingesta real
    try:
        res = pipeline.run_extended_ingest(
            endpoints=endpoints,
            dry_run=False
        )
    except Exception as exc:
        print(f"[{datetime.now().isoformat()}] ERROR CRÍTICO durante ejecución: {exc}")
        elapsed = time.time() - start_time
        err_summary = {
            "batch": "lote_2",
            "status": "failed",
            "error": str(exc),
            "duration_seconds": round(elapsed, 2),
            "timestamp": datetime.now().isoformat()
        }
        with open(pipeline.raw_extended_dir / "lote_2_execution_summary.json", "w") as f:
            json.dump(err_summary, f, indent=2)
        raise

    duration = time.time() - start_time
    print(f"[{datetime.now().isoformat()}] Ingesta de Lote 2 finalizada en {duration:.2f} s. Tareas procesadas: {res['executed_tasks']}")

    # 3. Validar con validate_batch_completion
    expected_tasks = [
        "team_match_stats_s2022_m6590",
        "team_match_stats_s2023_m8141",
        "team_match_stats_s2024_m371",
        "team_match_stats_s2025_m1932",
        "match_events_s2022_m6590",
        "match_events_s2023_m8141",
        "match_events_s2024_m371",
        "match_events_s2025_m1932"
    ]
    
    val_res = pipeline.validate_batch_completion(
        expected_task_ids=expected_tasks,
        allowed_partial_task_ids=[],
        raise_on_error=False
    )
    
    # 4. Verificar Lakehouse posterior
    post_integrity = pipeline.verify_lakehouse_integrity()
    print(f"[{datetime.now().isoformat()}] Integridad Lakehouse posterior: {post_integrity['is_valid']}")
    
    # 5. Generar reporte consolidado
    summary_data = {
        "batch": "lote_2",
        "executed_at": datetime.now().isoformat(),
        "duration_seconds": round(duration, 2),
        "executed_tasks_count": res["executed_tasks"],
        "results": res["results"],
        "validation": val_res,
        "lakehouse_integrity_before": pre_integrity,
        "lakehouse_integrity_after": post_integrity
    }
    
    summary_path = pipeline.raw_extended_dir / "lote_2_execution_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    
    print(f"[{datetime.now().isoformat()}] Resumen persistido en {summary_path}")
    print(f"[{datetime.now().isoformat()}] Validación exitosa: {val_res['is_valid']}")
    print(f"[{datetime.now().isoformat()}] Tareas completas: {val_res['complete_tasks_count']}/8")
    for tid, tinfo in val_res["details"]["complete_tasks"].items():
        print(f"  - {tid}: status={tinfo['status']}, records={tinfo['total_records']}, pages={tinfo['pages_downloaded']}")

if __name__ == "__main__":
    run()
