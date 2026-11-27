#!/usr/bin/env python3
"""
Adopción segura e incremental del Lote 3 (match_lineups y player_match_stats)
a partir de las muestras auditadas en data/raw/api_coverage/.
Garantiza cero llamadas HTTP, validación Pydantic V2 estricta,
persistencia atómica de checkpoints e integridad absoluta del Lakehouse.
"""
import sys
import json
import shutil
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.etl.player_ingest import (
    checkpoint_lock,
    load_checkpoint,
    save_checkpoint,
    save_atomic_json,
    load_json
)
from src.schemas.match_statistics_schemas import MatchLineupItem
from src.schemas.player_schemas import PlayerMatchStatsItem
from src.etl.player_pipeline import ExtendedRawPipeline

def run_adoption():
    print(f"[{datetime.now().isoformat()}] === INICIANDO ADOPCIÓN SEGURA: LOTE 3 ===")
    
    pipeline = ExtendedRawPipeline()
    pre_integrity = pipeline.verify_lakehouse_integrity()
    print(f"[{datetime.now().isoformat()}] Integridad Lakehouse inicial: {pre_integrity['is_valid']}")
    if not pre_integrity["is_valid"]:
        raise RuntimeError("Integridad previa de Lakehouse inválida.")

    cov_dir = BASE_DIR / "data" / "raw" / "api_coverage"
    ext_dir = pipeline.raw_extended_dir
    chk_dir = ext_dir / "checkpoints"
    chk_dir.mkdir(parents=True, exist_ok=True)

    tasks_def = [
        # match_lineups
        {"task_id": "match_lineups_s2022_m6590", "endpoint": "match_lineups", "season": 2022, "match_id": 6590, "schema": MatchLineupItem, "src_file": "match_lineups_2022_6590.json"},
        {"task_id": "match_lineups_s2023_m8141", "endpoint": "match_lineups", "season": 2023, "match_id": 8141, "schema": MatchLineupItem, "src_file": "match_lineups_2023_8141.json"},
        {"task_id": "match_lineups_s2024_m371", "endpoint": "match_lineups", "season": 2024, "match_id": 371, "schema": MatchLineupItem, "src_file": "match_lineups_2024_371.json"},
        {"task_id": "match_lineups_s2025_m1932", "endpoint": "match_lineups", "season": 2025, "match_id": 1932, "schema": MatchLineupItem, "src_file": "match_lineups_2025_1932.json"},
        # player_match_stats
        {"task_id": "player_match_stats_s2022_m6590", "endpoint": "player_match_stats", "season": 2022, "match_id": 6590, "schema": PlayerMatchStatsItem, "src_file": "player_match_stats_2022_6590.json"},
        {"task_id": "player_match_stats_s2023_m8141", "endpoint": "player_match_stats", "season": 2023, "match_id": 8141, "schema": PlayerMatchStatsItem, "src_file": "player_match_stats_2023_8141.json"},
        {"task_id": "player_match_stats_s2024_m371", "endpoint": "player_match_stats", "season": 2024, "match_id": 371, "schema": PlayerMatchStatsItem, "src_file": "player_match_stats_2024_371.json"},
        {"task_id": "player_match_stats_s2025_m1932", "endpoint": "player_match_stats", "season": 2025, "match_id": 1932, "schema": PlayerMatchStatsItem, "src_file": "player_match_stats_2025_1932.json"},
    ]

    adopted_results = []
    
    # Agrupar por endpoint para checkpoints
    by_endpoint = {}
    for t in tasks_def:
        by_endpoint.setdefault(t["endpoint"], []).append(t)

    for ep, ep_tasks in by_endpoint.items():
        ep_dir = ext_dir / ep
        ep_dir.mkdir(parents=True, exist_ok=True)
        chk_file = chk_dir / f"checkpoint_{ep}.json"
        lock_file = chk_dir / f"checkpoint_{ep}.lock"

        with checkpoint_lock(lock_file):
            chk_data = load_checkpoint(chk_file)
            chk_tasks = chk_data.setdefault("tasks", {})

            for t in ep_tasks:
                tid = t["task_id"]
                mid = t["match_id"]
                src_p = cov_dir / t["src_file"]
                dest_p = ep_dir / f"{tid}_page_1.json"

                print(f"[{datetime.now().isoformat()}] Procesando tarea: {tid}")
                if not src_p.exists():
                    raise FileNotFoundError(f"Archivo de origen no existe: {src_p}")

                # Cargar y verificar integridad JSON
                raw_payload = load_json(src_p)
                if not isinstance(raw_payload, dict) or "data" not in raw_payload:
                    raise ValueError(f"Payload inválido en {src_p}")

                data = raw_payload.get("data", [])
                meta = raw_payload.get("meta") or {}
                next_cursor = meta.get("next_cursor")

                if next_cursor is not None:
                    raise ValueError(f"Tarea {tid} tiene next_cursor activo ({next_cursor}) en origen. Se requiere None.")

                # Validar Pydantic y correspondencia de match_id
                schema_cls = t["schema"]
                for idx, item in enumerate(data):
                    schema_cls.model_validate(item)
                    item_mid = item.get("match_id")
                    if item_mid != mid:
                        raise ValueError(f"Discrepancia en {tid}: registro {idx} tiene match_id={item_mid}, esperado={mid}")

                # Persistencia atómica en la capa extendida (sin sobrescribir destructivamente)
                if not dest_p.exists():
                    save_atomic_json(dest_p, raw_payload)
                    print(f"  -> Copiado atómicamente a: {dest_p}")
                else:
                    print(f"  -> Archivo destino ya existía: {dest_p}")

                # Actualizar checkpoint
                task_state = {
                    "status": "completed",
                    "pages_downloaded": 1,
                    "total_records": len(data),
                    "next_cursor": None,
                    "page_files": [str(dest_p)],
                    "endpoint": ep,
                    "task_id": tid,
                    "adopted_from": str(src_p),
                    "updated_at": datetime.now().isoformat()
                }
                chk_tasks[tid] = task_state
                
                adopted_results.append({
                    "task_id": tid,
                    "endpoint": ep,
                    "match_id": mid,
                    "records_count": len(data),
                    "pydantic_schema": schema_cls.__name__,
                    "source_path": str(src_p),
                    "dest_path": str(dest_p),
                    "status": "completed"
                })

            chk_data["updated_at"] = datetime.now().isoformat()
            save_checkpoint(chk_file, chk_data)
            print(f"[{datetime.now().isoformat()}] Checkpoint actualizado con éxito: {chk_file}")

    # Validación universal del lote
    print(f"[{datetime.now().isoformat()}] Ejecutando validate_batch_completion...")
    expected_tids = [t["task_id"] for t in tasks_def]
    val_res = pipeline.validate_batch_completion(
        expected_task_ids=expected_tids,
        allowed_partial_task_ids=[],
        raise_on_error=True
    )
    print(f"[{datetime.now().isoformat()}] Validación de lote: is_valid={val_res['is_valid']}, completas={val_res['complete_tasks_count']}/8")

    # Verificación post-adopción de Lakehouse
    post_integrity = pipeline.verify_lakehouse_integrity()
    print(f"[{datetime.now().isoformat()}] Integridad Lakehouse posterior: {post_integrity['is_valid']}")
    assert post_integrity["is_valid"], "El Lakehouse se vio afectado"

    # Persistir resumen
    summary = {
        "batch": "lote_3",
        "method": "raw_adoption_option_a",
        "adopted_tasks_count": len(adopted_results),
        "adopted_results": adopted_results,
        "validation": val_res,
        "lakehouse_integrity_before": pre_integrity,
        "lakehouse_integrity_after": post_integrity,
        "completed_at": datetime.now().isoformat()
    }
    summary_path = ext_dir / "lote_3_execution_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[{datetime.now().isoformat()}] Resumen persistido en: {summary_path}")

if __name__ == "__main__":
    run_adoption()
