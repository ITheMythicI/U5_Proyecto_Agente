"""
Pruebas unitarias completas para el módulo de ingesta RAW incremental (Fase 2.1).
Premier League - BALLDONTLIE EPL API V2.

Criterios evaluados (13 originales + 10 auditoría):
ORIGINALES:
1. test_single_page_download: Descarga correcta de página única simulada.
2. test_multi_page_pagination: Paginación multi-página mediante cursor iterativo.
3. test_pagination_termination_on_null_cursor: Terminación exacta al recibir next_cursor nulo.
4. test_individual_page_persistence: Persistencia física independiente de cada página JSON.
5. test_atomic_writing_no_corrupted_files: Escritura atómica (.tmp -> replace) sin corrupción ante fallos.
6. test_checkpoint_creation_and_update: Creación y actualización de estado en checkpoint.
7. test_resumption_from_existing_checkpoint: Omisión de solicitudes para tareas ya completadas con archivos íntegros.
8. test_recovery_after_simulated_interruption: Reanudación exacta tras interrupción simulada sin re-descargar pág. 1.
9. test_empty_response_handling: Tratamiento de respuestas con data vacía [] y cursor nulo.
10. test_duplicate_prevention_on_consolidation: Deduplicación en memoria por clave simple y compuesta.
11. test_separation_by_endpoint_and_params: Aislamiento estructural por endpoint, temporada y partido.
12. test_zero_real_http_calls: Verificación de cero llamadas HTTP salientes a la red real.
13. test_lakehouse_and_original_data_intact: Comprobación de integridad del Lakehouse DuckDB y Parquet originales.

NUEVAS AUDITORÍA (10 adicionales):
14. test_checkpoint_completed_with_deleted_file: Re-descarga si falta un archivo registrado en completed.
15. test_checkpoint_completed_with_corrupt_json: Re-descarga si un archivo completado contiene JSON corrupto.
16. test_parameter_change_in_existing_task: Detección y reinicio cuando los parámetros cambian (ej. per_page).
17. test_distinct_queries_separate_page_files: Diferentes temporadas, equipos o partidos no colisionan en archivos.
18. test_concurrent_execution_attempt: Rechazo explícito con ConcurrentExecutionError ante ejecución paralela.
19. test_empty_page_with_non_null_next_cursor: Tratamiento seguro y acotado ante data=[] con next_cursor activo.
20. test_momentum_preserves_duplicate_minute_and_value: Preservación íntegra de observaciones en match_momentum.
21. test_resumption_after_network_error_at_page_two: Reanudación tras fallo de red preservando página 1.
22. test_coverage_partial_vs_confirmed: Matriz de cobertura excluye unavailable y unverified, restringiendo partial.
23. test_duckdb_season_to_api_season_correspondence: Correspondencia 1:1 entre año de DuckDB y parámetro API.
"""

import json
import os
import socket
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.etl.player_ingest import (
    RawIngestManager,
    save_atomic_json,
    load_json,
    load_checkpoint,
    save_checkpoint,
    consolidate_pages,
    checkpoint_lock,
    normalize_params,
    ConcurrentExecutionError,
    EXTENDED_RAW_DIR
)
from src.etl.player_pipeline import (
    ExtendedRawPipeline,
    CoverageStatus,
    EndpointCoverageRegistry,
    duckdb_season_to_api_season,
    BatchValidationError
)
from src.data.balldontlie_client import BALLDONTLIEClient, BallDontLieAPIError


@pytest.fixture
def temp_ingest_env(tmp_path):
    """Crea un entorno aislado para directorios de datos crudos y checkpoints."""
    raw_dir = tmp_path / "raw_extended"
    chk_dir = tmp_path / "checkpoints"
    raw_dir.mkdir(parents=True, exist_ok=True)
    chk_dir.mkdir(parents=True, exist_ok=True)
    return {"raw_dir": raw_dir, "chk_dir": chk_dir}


@pytest.fixture
def mock_client():
    """Cliente simulado que evita llamadas externas a la red."""
    client = MagicMock(spec=BALLDONTLIEClient)
    client.allow_paid_endpoints = True
    return client


# 1. Descarga de página única
def test_single_page_download(temp_ingest_env, mock_client):
    mock_response = {
        "data": [{"id": 1, "first_name": "Bukayo", "last_name": "Saka"}],
        "meta": {"next_cursor": None, "per_page": 100}
    }
    mock_client._request.return_value = mock_response

    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    result = manager.ingest_paginated_endpoint(
        endpoint="players",
        params={"per_page": 100},
        task_id="test_single_player"
    )

    assert result["status"] == "completed"
    assert result["pages_downloaded"] == 1
    assert result["total_records"] == 1
    assert len(result["page_files"]) == 1
    assert Path(result["page_files"][0]).exists()

    saved_data = load_json(result["page_files"][0])
    assert saved_data["data"][0]["first_name"] == "Bukayo"
    assert mock_client._request.call_count == 1


# 2. Paginación multi-página por cursor
def test_multi_page_pagination(temp_ingest_env, mock_client):
    page_1 = {
        "data": [{"id": 10, "name": "Player 10"}, {"id": 11, "name": "Player 11"}],
        "meta": {"next_cursor": 200, "per_page": 2}
    }
    page_2 = {
        "data": [{"id": 12, "name": "Player 12"}, {"id": 13, "name": "Player 13"}],
        "meta": {"next_cursor": 300, "per_page": 2}
    }
    page_3 = {
        "data": [{"id": 14, "name": "Player 14"}],
        "meta": {"next_cursor": None, "per_page": 2}
    }

    mock_client._request.side_effect = [page_1, page_2, page_3]

    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    result = manager.ingest_paginated_endpoint(
        endpoint="players",
        params={"per_page": 2},
        task_id="test_multi_page"
    )

    assert result["status"] == "completed"
    assert result["pages_downloaded"] == 3
    assert result["total_records"] == 5
    assert len(result["page_files"]) == 3
    assert mock_client._request.call_count == 3

    call_args_list = mock_client._request.call_args_list
    assert "cursor" not in call_args_list[0][1]["params"]
    assert call_args_list[1][1]["params"]["cursor"] == 200
    assert call_args_list[2][1]["params"]["cursor"] == 300


# 3. Terminación al recibir cursor nulo o ausente
def test_pagination_termination_on_null_cursor(temp_ingest_env, mock_client):
    mock_client._request.return_value = {
        "data": [{"id": 50}],
        "meta": {"next_cursor": None}
    }

    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    result = manager.ingest_paginated_endpoint(endpoint="players", task_id="test_term_null")
    assert result["status"] == "completed"
    assert result["pages_downloaded"] == 1
    assert mock_client._request.call_count == 1


# 4. Persistencia independiente por página
def test_individual_page_persistence(temp_ingest_env, mock_client):
    page_1 = {"data": [{"id": 1}], "meta": {"next_cursor": "c2"}}
    page_2 = {"data": [{"id": 2}], "meta": {"next_cursor": None}}
    mock_client._request.side_effect = [page_1, page_2]

    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    result = manager.ingest_paginated_endpoint(endpoint="match_events", task_id="test_indiv_pages")
    page_files = result["page_files"]
    assert len(page_files) == 2

    p1 = Path(page_files[0])
    p2 = Path(page_files[1])
    assert p1.exists() and p2.exists()
    assert p1.name.endswith("_page_1.json")
    assert p2.name.endswith("_page_2.json")

    assert load_json(p1)["data"][0]["id"] == 1
    assert load_json(p2)["data"][0]["id"] == 2


# 5. Escritura atómica y protección contra corrupción
def test_atomic_writing_no_corrupted_files(tmp_path):
    target_file = tmp_path / "data.json"
    initial_content = {"status": "original_intact"}
    save_atomic_json(target_file, initial_content)
    assert load_json(target_file) == initial_content

    with patch("json.dump", side_effect=IOError("Fallo simulado de disco durante la serialización")):
        with pytest.raises(IOError):
            save_atomic_json(target_file, {"status": "partial_corrupt_data"})

    assert target_file.exists()
    assert load_json(target_file) == initial_content

    temp_files = list(tmp_path.glob("*.tmp*"))
    assert len(temp_files) == 0


def test_atomic_writing_retries_transient_windows_access_error(tmp_path):
    """Un WinError 5 temporal no debe perder ni corromper el checkpoint."""
    target = tmp_path / "checkpoint.json"
    original_replace = os.replace
    transient_error = PermissionError("Acceso denegado temporalmente")
    transient_error.winerror = 5

    attempts = 0
    def replace_side_effect(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise transient_error
        return original_replace(source, destination)

    with patch(
        "src.etl.player_ingest.os.replace",
        side_effect=replace_side_effect,
    ) as mocked_replace:
        save_atomic_json(target, {"status": "recovered"})

    assert mocked_replace.call_count == 2
    assert load_json(target) == {"status": "recovered"}
    assert not list(tmp_path.glob(".tmp_*.json"))


# 6. Creación y actualización de checkpoint
def test_checkpoint_creation_and_update(temp_ingest_env, mock_client):
    mock_client._request.return_value = {
        "data": [{"id": 100}],
        "meta": {"next_cursor": None}
    }

    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    manager.ingest_paginated_endpoint(endpoint="team_match_stats", task_id="test_chk_task")
    chk_path = manager._get_checkpoint_path("team_match_stats")
    assert chk_path.exists()

    state = load_checkpoint(chk_path)
    assert "test_chk_task" in state["tasks"]
    task_info = state["tasks"]["test_chk_task"]
    assert task_info["status"] == "completed"
    assert task_info["pages_downloaded"] == 1
    assert task_info["total_records"] == 1
    assert "updated_at" in task_info


# 7. Reanudación: omisión si ya está completado e íntegro
def test_resumption_from_existing_checkpoint(temp_ingest_env, mock_client):
    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )
    
    # Crear un archivo de página real en disco
    page_file = temp_ingest_env["raw_dir"] / "players" / "players_catalog_page_1.json"
    save_atomic_json(page_file, {"data": [{"id": 1}], "meta": {"next_cursor": None}})

    chk_path = manager._get_checkpoint_path("players")
    state = load_checkpoint(chk_path)
    state["tasks"]["players_catalog"] = {
        "task_id": "players_catalog",
        "endpoint": "players",
        "params": {"per_page": 100},
        "status": "completed",
        "pages_downloaded": 1,
        "total_records": 1,
        "page_files": [str(page_file)]
    }
    save_checkpoint(chk_path, state)

    result = manager.ingest_players_catalog(per_page=100)

    assert result["status"] == "completed"
    assert result["already_completed"] is True
    assert mock_client._request.call_count == 0


# 8. Recuperación tras fallo/interrupción sin re-descargar página 1
def test_recovery_after_simulated_interruption(temp_ingest_env, mock_client):
    page_1 = {"data": [{"id": 1}], "meta": {"next_cursor": 55}}
    page_2 = {"data": [{"id": 2}], "meta": {"next_cursor": None}}

    mock_client._request.side_effect = [page_1, BallDontLieAPIError("Fallo de red simulado")]

    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    with pytest.raises(BallDontLieAPIError):
        manager.ingest_paginated_endpoint(endpoint="rosters", task_id="test_interrupted")

    chk_path = manager._get_checkpoint_path("rosters")
    state = load_checkpoint(chk_path)
    task_state = state["tasks"]["test_interrupted"]
    assert task_state["status"] == "error"
    assert task_state["pages_downloaded"] == 1
    assert task_state["next_cursor"] == 55

    mock_client._request.side_effect = [page_2]
    result = manager.ingest_paginated_endpoint(endpoint="rosters", task_id="test_interrupted")

    assert result["status"] == "completed"
    assert result["pages_downloaded"] == 2
    assert result["total_records"] == 2
    assert len(result["page_files"]) == 2
    assert mock_client._request.call_count == 3


# 9. Manejo de respuesta vacía (data = [])
def test_empty_response_handling(temp_ingest_env, mock_client):
    mock_client._request.return_value = {
        "data": [],
        "meta": {"next_cursor": None, "per_page": 100}
    }

    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    result = manager.ingest_paginated_endpoint(endpoint="match_shots", task_id="empty_shots")
    assert result["status"] == "completed"
    assert result["total_records"] == 0
    assert result["pages_downloaded"] == 1
    assert Path(result["page_files"][0]).exists()


# 10. Prevención de duplicados en consolidación
def test_duplicate_prevention_on_consolidation(tmp_path):
    p1 = tmp_path / "page_1.json"
    p2 = tmp_path / "page_2.json"

    save_atomic_json(p1, {"data": [{"id": 1, "name": "A"}, {"id": 2, "name": "B"}]})
    save_atomic_json(p2, {"data": [{"id": 2, "name": "B"}, {"id": 3, "name": "C"}]})

    consolidated = consolidate_pages([p1, p2], dedup_key="id")
    assert len(consolidated) == 3
    assert [x["id"] for x in consolidated] == [1, 2, 3]

    p3 = tmp_path / "page_stats.json"
    save_atomic_json(p3, {"data": [
        {"match_id": 10, "player_id": 100, "goals": 1},
        {"match_id": 10, "player_id": 100, "goals": 1},
        {"match_id": 10, "player_id": 101, "goals": 0}
    ]})
    comp_consolidated = consolidate_pages(p3, dedup_key=("match_id", "player_id"))
    assert len(comp_consolidated) == 2
    assert comp_consolidated[0]["player_id"] == 100
    assert comp_consolidated[1]["player_id"] == 101


# 11. Separación estructural por endpoint y parámetros
def test_separation_by_endpoint_and_params(temp_ingest_env, mock_client):
    mock_client._request.return_value = {"data": [{"id": 1}], "meta": {"next_cursor": None}}
    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    res_players = manager.ingest_players_catalog()
    res_roster = manager.ingest_roster(team_id=5, season=2024)
    res_stats = manager.ingest_match_endpoint("player_match_stats", match_id=371, season=2024)

    path_players = Path(res_players["page_files"][0])
    path_roster = Path(res_roster["page_files"][0])
    path_stats = Path(res_stats["page_files"][0])

    assert "players" in str(path_players.parent)
    assert "rosters" in str(path_roster.parent) and "season_2024" in str(path_roster.parent)
    assert "player_match_stats" in str(path_stats.parent) and "season_2024" in str(path_stats.parent)
    assert path_players != path_roster != path_stats


# 12. Garantía de CERO llamadas HTTP externas reales
def test_zero_real_http_calls(monkeypatch, temp_ingest_env):
    def block_socket_connect(*args, **kwargs):
        raise RuntimeError("VIOLACIÓN DE RED: Intento de conexión externa no autorizado.")

    monkeypatch.setattr(socket.socket, "connect", block_socket_connect)

    pipeline = ExtendedRawPipeline(raw_extended_dir=temp_ingest_env["raw_dir"])
    plan = pipeline.run_extended_ingest(dry_run=True)
    assert plan["dry_run"] is True
    assert plan["summary"]["total_tasks"] > 0


# 13. Integridad de DuckDB y archivos Parquet originales
def test_lakehouse_and_original_data_intact():
    pipeline = ExtendedRawPipeline()
    integrity = pipeline.verify_lakehouse_integrity()

    assert integrity["is_valid"] is True, f"Fallo en la integridad del Lakehouse: {integrity['discrepancies']}"
    assert integrity["table_counts"]["matches"] == 1140
    assert integrity["table_counts"]["matches_features"] == 1140
    assert integrity["table_counts"]["standings"] == 2
    assert integrity["table_counts"]["teams"] == 24
    assert integrity["table_counts"]["teams_clustered"] == 60
    assert all(integrity["original_parquets_exist"].values())


# =========================================================================
# NUEVAS PRUEBAS DE AUDITORÍA TÉCNICA (Criterios 14 a 23)
# =========================================================================

# 14. Checkpoint completed con archivo eliminado -> Re-descarga automática
def test_checkpoint_completed_with_deleted_file(temp_ingest_env, mock_client):
    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )
    
    page_file = temp_ingest_env["raw_dir"] / "players" / "task_del_page_1.json"
    save_atomic_json(page_file, {"data": [{"id": 1}], "meta": {"next_cursor": None}})
    assert page_file.exists()

    chk_path = manager._get_checkpoint_path("players")
    state = load_checkpoint(chk_path)
    state["tasks"]["task_del"] = {
        "task_id": "task_del",
        "endpoint": "players",
        "params": {"per_page": 100},
        "status": "completed",
        "pages_downloaded": 1,
        "total_records": 1,
        "page_files": [str(page_file)]
    }
    save_checkpoint(chk_path, state)

    # Simular eliminación manual del archivo físico
    page_file.unlink()
    assert not page_file.exists()

    # Nueva descarga simulada
    mock_client._request.return_value = {
        "data": [{"id": 1, "reloaded": True}],
        "meta": {"next_cursor": None}
    }

    result = manager.ingest_paginated_endpoint(
        endpoint="players",
        params={"per_page": 100},
        task_id="task_del"
    )

    # Debe haber detectado la falta de archivo y ejecutado la re-descarga limpia
    assert mock_client._request.call_count == 1
    assert result["status"] == "completed"
    assert page_file.exists()


# 15. Checkpoint completed con JSON corrupto -> Re-descarga automática
def test_checkpoint_completed_with_corrupt_json(temp_ingest_env, mock_client):
    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    page_file = temp_ingest_env["raw_dir"] / "players" / "task_corrupt_page_1.json"
    page_file.parent.mkdir(parents=True, exist_ok=True)
    # Escribir contenido corrupto / truncado
    page_file.write_text('{"data": [{"id": 12, "name": "truncated', encoding="utf-8")

    chk_path = manager._get_checkpoint_path("players")
    state = load_checkpoint(chk_path)
    state["tasks"]["task_corrupt"] = {
        "task_id": "task_corrupt",
        "endpoint": "players",
        "params": {"per_page": 100},
        "status": "completed",
        "pages_downloaded": 1,
        "total_records": 1,
        "page_files": [str(page_file)]
    }
    save_checkpoint(chk_path, state)

    mock_client._request.return_value = {
        "data": [{"id": 12, "name": "repaired"}],
        "meta": {"next_cursor": None}
    }

    result = manager.ingest_paginated_endpoint(
        endpoint="players",
        params={"per_page": 100},
        task_id="task_corrupt"
    )

    assert mock_client._request.call_count == 1
    assert result["status"] == "completed"
    content = load_json(page_file)
    assert content["data"][0]["name"] == "repaired"


# 16. Detección de cambio de parámetros en tarea existente
def test_parameter_change_in_existing_task(temp_ingest_env, mock_client):
    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    # 1. Ejecutar inicialmente con per_page=50
    mock_client._request.return_value = {"data": [{"id": 1}], "meta": {"next_cursor": None}}
    res1 = manager.ingest_paginated_endpoint(
        endpoint="players",
        params={"per_page": 50},
        task_id="dynamic_task"
    )
    assert res1["status"] == "completed"
    assert mock_client._request.call_count == 1

    # 2. Ejecutar misma tarea pero con per_page=100 (cambio de parámetros)
    mock_client._request.return_value = {"data": [{"id": 1}, {"id": 2}], "meta": {"next_cursor": None}}
    res2 = manager.ingest_paginated_endpoint(
        endpoint="players",
        params={"per_page": 100},
        task_id="dynamic_task"
    )

    # Debe detectar la divergencia de parámetros y re-ejecutar en lugar de omitir
    assert mock_client._request.call_count == 2
    assert res2["total_records"] == 2


# 17. Tareas distintas del mismo endpoint no colisionan en archivos
def test_distinct_queries_separate_page_files(temp_ingest_env, mock_client):
    mock_client._request.return_value = {"data": [{"id": 99}], "meta": {"next_cursor": None}}
    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    # Variaciones de team_id, season y match_ids[]
    r_t1 = manager.ingest_roster(team_id=1, season=2024)
    r_t2 = manager.ingest_roster(team_id=2, season=2024)
    r_s23 = manager.ingest_roster(team_id=1, season=2023)

    f_t1 = Path(r_t1["page_files"][0])
    f_t2 = Path(r_t2["page_files"][0])
    f_s23 = Path(r_s23["page_files"][0])

    assert f_t1 != f_t2 != f_s23
    assert f_t1.name != f_t2.name
    assert "season_2024" in str(f_t1)
    assert "season_2023" in str(f_s23)


# 18. Rechazo explícito con ConcurrentExecutionError ante ejecución concurrente
def test_concurrent_execution_attempt(temp_ingest_env, mock_client):
    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    lock_file = manager._get_lock_path("players")

    # Adquirir el bloqueo de archivo simulando otro proceso activo
    with checkpoint_lock(lock_file):
        with pytest.raises(ConcurrentExecutionError) as exc_info:
            manager.ingest_players_catalog()

    assert "Bloqueo activo" in str(exc_info.value)


# 19. Manejo seguro de página vacía con next_cursor activo (evita bucle y NO marca completed)
def test_empty_page_with_non_null_next_cursor(temp_ingest_env, mock_client):
    # Simular 2 páginas vacías consecutivas con cursor que no avanza
    empty_with_cursor_1 = {"data": [], "meta": {"next_cursor": "c2"}}
    empty_with_cursor_2 = {"data": [], "meta": {"next_cursor": "c3"}}

    mock_client._request.side_effect = [empty_with_cursor_1, empty_with_cursor_2]

    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    # Debe detenerse tras el umbral máximo de páginas vacías consecutivas (2) con estado incomplete
    result = manager.ingest_paginated_endpoint(
        endpoint="match_events",
        task_id="empty_cursor_loop"
    )

    assert result["status"] == "incomplete"  # NUNCA completed con cursor activo pendiente
    assert result["next_cursor"] == "c3"  # Cursor activo preservado para recuperación
    assert result["pages_downloaded"] == 2
    assert result["total_records"] == 0
    assert mock_client._request.call_count == 2

    chk_path = manager._get_checkpoint_path("match_events")
    state = load_checkpoint(chk_path)
    task_chk = state["tasks"]["empty_cursor_loop"]
    assert task_chk["status"] == "incomplete"
    assert task_chk["next_cursor"] == "c3"


# 20. Preservación íntegra de observaciones en match_momentum
def test_momentum_preserves_duplicate_minute_and_value(tmp_path):
    p1 = tmp_path / "momentum_page_1.json"
    p2 = tmp_path / "momentum_page_2.json"

    # Dos observaciones con idéntico minuto y valor (ej. minuto de descuento con dos mediciones)
    payload_1 = {"data": [{"match_id": 1932, "minute": 45, "value": 3}]}
    payload_2 = {"data": [{"match_id": 1932, "minute": 45, "value": 3}]}

    save_atomic_json(p1, payload_1)
    save_atomic_json(p2, payload_2)

    consolidated = consolidate_pages([p1, p2], endpoint="match_momentum")

    # Ninguna observación debe ser descartada
    assert len(consolidated) == 2
    assert consolidated[0]["minute"] == 45
    assert consolidated[1]["minute"] == 45


# 21. Reanudación tras fallo de red preservando página 1 íntegra
def test_resumption_after_network_error_at_page_two(temp_ingest_env, mock_client):
    p1 = {"data": [{"id": 1}], "meta": {"next_cursor": 10}}
    p2 = {"data": [{"id": 2}], "meta": {"next_cursor": None}}

    mock_client._request.side_effect = [p1, BallDontLieAPIError("Error 503 Service Unavailable")]

    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    with pytest.raises(BallDontLieAPIError):
        manager.ingest_paginated_endpoint(endpoint="players", task_id="network_recovery_task")

    # Segundo intento con éxito
    mock_client._request.side_effect = [p2]
    res = manager.ingest_paginated_endpoint(endpoint="players", task_id="network_recovery_task")

    assert res["status"] == "completed"
    assert res["pages_downloaded"] == 2
    assert res["total_records"] == 2


# 22. Matriz de cobertura: exclusión de unavailable/unverified y filtro de partial
def test_coverage_partial_vs_confirmed(temp_ingest_env):
    pipeline = ExtendedRawPipeline(raw_extended_dir=temp_ingest_env["raw_dir"])
    registry = pipeline.coverage_registry

    # Registrar explícitamente escenarios de prueba
    registry.register("match_shots", 2022, CoverageStatus.UNAVAILABLE)
    registry.register("match_shots", 2024, CoverageStatus.UNVERIFIED)
    registry.register("match_shots", 2025, CoverageStatus.PARTIAL, audited_ids=[1932])
    registry.register("match_lineups", 2024, CoverageStatus.PARTIAL, audited_ids=[371])

    plan = pipeline.build_execution_inventory(
        endpoints=["match_shots", "match_lineups"],
        seasons=[2022, 2024, 2025]
    )

    task_ids = [t["task_id"] for t in plan["tasks"]]

    # 1. 2022 match_shots está UNAVAILABLE -> Ninguna tarea planificada
    assert not any("match_shots_s2022" in tid for tid in task_ids)

    # 2. 2024 match_shots está UNVERIFIED -> Ninguna tarea planificada
    assert not any("match_shots_s2024" in tid for tid in task_ids)

    # 3. 2025 match_shots está PARTIAL con partido 1932 auditado -> Solo partido 1932 incluido
    assert any("match_shots_s2025_m1932" in tid for tid in task_ids)

    # 4. 2024 match_lineups está PARTIAL con partido 371 -> Solo partido 371 incluido
    assert any("match_lineups_s2024_m371" in tid for tid in task_ids)


# 23. Correspondencia 1:1 entre año de temporada DuckDB y parámetro API
def test_duckdb_season_to_api_season_correspondence():
    # Correspondencias válidas
    assert duckdb_season_to_api_season(2022) == 2022
    assert duckdb_season_to_api_season(2023) == 2023
    assert duckdb_season_to_api_season(2024) == 2024
    assert duckdb_season_to_api_season(2025) == 2025

    # Años fuera de rango o tipos inválidos
    with pytest.raises(ValueError):
        duckdb_season_to_api_season(1990)

    with pytest.raises(ValueError):
        duckdb_season_to_api_season(2050)

    with pytest.raises(ValueError):
        duckdb_season_to_api_season("2024")  # type: ignore


# 24. Demostración de que una tarea con cursor activo no puede declararse completed por umbral de vacíos
def test_empty_page_with_active_cursor_never_marked_completed(temp_ingest_env, mock_client):
    empty_with_cursor = {"data": [], "meta": {"next_cursor": 9999}}
    mock_client._request.side_effect = [empty_with_cursor, empty_with_cursor]

    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    result = manager.ingest_paginated_endpoint(
        endpoint="players",
        task_id="task_must_not_be_completed"
    )

    assert result["status"] != "completed"
    assert result["status"] == "incomplete"
    assert result["next_cursor"] == 9999


# 25. Confirmación de que el catálogo de jugadores es PARTIAL y no CONFIRMED
def test_players_catalog_coverage_is_partial_not_confirmed():
    pipeline = ExtendedRawPipeline()
    cov = pipeline.coverage_registry.get_coverage("players", None)

    assert cov["status"] == CoverageStatus.PARTIAL
    assert cov["status"] != CoverageStatus.CONFIRMED
    assert len(cov.get("audited_ids", [])) == 5
    assert 214 in cov.get("audited_ids", [])  # Aaron Anselmino en muestra auditada


# 26. Métricas avanzadas 2022 y 2023 son UNVERIFIED y no UNAVAILABLE
def test_advanced_metrics_2022_2023_are_unverified_not_unavailable():
    pipeline = ExtendedRawPipeline()
    registry = pipeline.coverage_registry

    advanced_endpoints = ["match_shots", "match_momentum", "match_best_players", "match_pregame_forms"]
    for ep in advanced_endpoints:
        cov_2022 = registry.get_coverage(ep, 2022)
        cov_2023 = registry.get_coverage(ep, 2023)
        cov_2024 = registry.get_coverage(ep, 2024)

        assert cov_2022["status"] == CoverageStatus.UNVERIFIED, f"{ep} 2022 debe ser unverified"
        assert cov_2023["status"] == CoverageStatus.UNVERIFIED, f"{ep} 2023 debe ser unverified"
        assert cov_2024["status"] == CoverageStatus.UNVERIFIED, f"{ep} 2024 debe ser unverified"
        assert cov_2022["status"] != CoverageStatus.UNAVAILABLE
        assert cov_2023["status"] != CoverageStatus.UNAVAILABLE


# 27. Ciclo completo de reanudación de una tarea en estado incomplete
def test_incomplete_task_resumption_cycle(temp_ingest_env, mock_client):
    # Fase 1: Dos páginas vacías con cursor -> termina en 'incomplete'
    empty_p1 = {"data": [], "meta": {"next_cursor": "c2"}}
    empty_p2 = {"data": [], "meta": {"next_cursor": "c3"}}
    mock_client._request.side_effect = [empty_p1, empty_p2]

    manager = RawIngestManager(
        client=mock_client,
        base_dir=temp_ingest_env["raw_dir"],
        checkpoint_dir=temp_ingest_env["chk_dir"]
    )

    res1 = manager.ingest_paginated_endpoint(
        endpoint="match_events",
        task_id="task_cycle_incomplete"
    )

    assert res1["status"] == "incomplete"
    assert res1["next_cursor"] == "c3"
    assert res1["pages_downloaded"] == 2
    assert len(res1["page_files"]) == 2

    # Verificar que el checkpoint nunca lo marque como completed
    chk_path = manager._get_checkpoint_path("match_events")
    chk_state = load_checkpoint(chk_path)
    task_chk = chk_state["tasks"]["task_cycle_incomplete"]
    assert task_chk["status"] == "incomplete"
    assert task_chk["next_cursor"] == "c3"

    # Fase 2: Reanudación con datos válidos y fin de paginación
    valid_p3 = {"data": [{"id": 777}], "meta": {"next_cursor": None}}
    mock_client._request.side_effect = [valid_p3]

    res2 = manager.ingest_paginated_endpoint(
        endpoint="match_events",
        task_id="task_cycle_incomplete"
    )

    # Debe haber llamado a la API con el cursor preservado "c3"
    assert mock_client._request.call_count == 3
    last_call_params = mock_client._request.call_args_list[-1][1]["params"]
    assert last_call_params.get("cursor") == "c3"

    # Verificaciones finales de estado y archivos
    assert res2["status"] == "completed"
    assert res2["pages_downloaded"] == 3
    assert res2["total_records"] == 1
    assert len(res2["page_files"]) == 3

    # Comprobar existencia de las 3 páginas sin duplicación
    p1 = Path(res2["page_files"][0])
    p2 = Path(res2["page_files"][1])
    p3 = Path(res2["page_files"][2])
    assert p1.exists() and p2.exists() and p3.exists()
    assert p1.name.endswith("_page_1.json")
    assert p2.name.endswith("_page_2.json")
    assert p3.name.endswith("_page_3.json")


# 28. Planificación de players: parámetros válidos sin IDs ficticios
def test_players_catalog_params_do_not_contain_fictive_ids(temp_ingest_env):
    pipeline = ExtendedRawPipeline(raw_extended_dir=temp_ingest_env["raw_dir"])
    plan = pipeline.build_execution_inventory(endpoints=["players"])

    assert len(plan["tasks"]) == 1
    task = plan["tasks"][0]
    assert task["endpoint"] == "players"
    assert "player_ids" not in task["params"]
    assert "player_id" not in task["params"]
    assert "ids" not in task["params"]
    assert task["params"] == {"per_page": 100}
    assert "audited_evidence" in task


# 29. Validador de lote: Falla inmediatamente si alguna tarea esperada está ausente
def test_batch_validator_fails_if_task_missing(temp_ingest_env):
    pipeline = ExtendedRawPipeline(raw_extended_dir=temp_ingest_env["raw_dir"])
    expected_tasks = [
        "players_catalog_audited_sample",
        "roster_s2022_t2",
        "roster_s2023_t2",
        "roster_s2024_t1",
        "roster_s2025_t5",
        "roster_s2025_t14"
    ]
    with pytest.raises(BatchValidationError) as exc_info:
        pipeline.validate_batch_completion(expected_tasks, raise_on_error=True)
    assert "AUSENTE de los checkpoints" in str(exc_info.value)


# 30. Validador de lote: Falla si una tarea está en 'incomplete', 'error', 'in_progress' o 'pending'
def test_batch_validator_fails_if_task_not_completed(temp_ingest_env):
    chk_dir = temp_ingest_env["raw_dir"] / "checkpoints"
    chk_dir.mkdir(parents=True, exist_ok=True)
    chk_file = chk_dir / "checkpoint_rosters.json"

    # Se simula una tarea en estado incomplete o error
    chk_content = {
        "created_at": "2026-11-26T00:00:00",
        "tasks": {
            "roster_s2022_t2": {
                "task_id": "roster_s2022_t2",
                "endpoint": "rosters",
                "status": "incomplete",
                "pages_downloaded": 1,
                "total_records": 10,
                "next_cursor": "cur_active",
                "page_files": []
            }
        }
    }
    with open(chk_file, "w") as f:
        json.dump(chk_content, f)

    pipeline = ExtendedRawPipeline(raw_extended_dir=temp_ingest_env["raw_dir"])
    with pytest.raises(BatchValidationError) as exc_info:
        pipeline.validate_batch_completion(["roster_s2022_t2"], raise_on_error=True)
    assert "tiene estado 'incomplete'" in str(exc_info.value)


# 31. Validador de lote: Falla si una plantilla (roster) tiene next_cursor activo en checkpoint
def test_batch_validator_fails_if_roster_has_active_cursor_in_checkpoint(temp_ingest_env):
    chk_dir = temp_ingest_env["raw_dir"] / "checkpoints"
    chk_dir.mkdir(parents=True, exist_ok=True)
    chk_file = chk_dir / "checkpoint_rosters.json"

    chk_content = {
        "created_at": "2026-11-26T00:00:00",
        "tasks": {
            "roster_s2022_t2": {
                "task_id": "roster_s2022_t2",
                "endpoint": "rosters",
                "status": "completed",
                "pages_downloaded": 1,
                "total_records": 35,
                "next_cursor": "cur_active",  # Cursor activo en checkpoint de roster!
                "page_files": []
            }
        }
    }
    with open(chk_file, "w") as f:
        json.dump(chk_content, f)

    pipeline = ExtendedRawPipeline(raw_extended_dir=temp_ingest_env["raw_dir"])
    with pytest.raises(BatchValidationError) as exc_info:
        pipeline.validate_batch_completion(["roster_s2022_t2"], raise_on_error=True)
    assert "tiene next_cursor activo (cur_active)" in str(exc_info.value)


# 32. Validador de lote: Abre la última página física de roster y falla si meta.next_cursor es activo
def test_batch_validator_fails_if_last_page_file_has_active_cursor(temp_ingest_env):
    chk_dir = temp_ingest_env["raw_dir"] / "checkpoints"
    out_dir = temp_ingest_env["raw_dir"] / "rosters"
    chk_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    page_file = out_dir / "roster_sample_page_1.json"
    with open(page_file, "w") as f:
        json.dump({
            "data": [{
                "team_id": 2,
                "season": 2022,
                "player": {"id": 10, "first_name": "Emi", "last_name": "Martinez"}
            }],
            "meta": {"next_cursor": "cur_active_p2", "per_page": 100}  # Cursor activo en la respuesta de roster!
        }, f)

    chk_file = chk_dir / "checkpoint_rosters.json"
    chk_content = {
        "created_at": "2026-11-26T00:00:00",
        "tasks": {
            "roster_s2022_t2": {
                "task_id": "roster_s2022_t2",
                "endpoint": "rosters",
                "status": "completed",
                "pages_downloaded": 1,
                "total_records": 1,
                "next_cursor": None,  # Checkpoint engañoso con None
                "page_files": [str(page_file)]
            }
        }
    }
    with open(chk_file, "w") as f:
        json.dump(chk_content, f)

    pipeline = ExtendedRawPipeline(raw_extended_dir=temp_ingest_env["raw_dir"])
    with pytest.raises(BatchValidationError) as exc_info:
        pipeline.validate_batch_completion(["roster_s2022_t2"], raise_on_error=True)
    assert "tiene meta.next_cursor activo (cur_active_p2)" in str(exc_info.value)


# 33. Validador de lote: Aprueba estrictamente cuando todas las tareas cumplen los criterios (descarga exhaustiva)
def test_batch_validator_approves_when_all_criteria_met(temp_ingest_env):
    chk_dir = temp_ingest_env["raw_dir"] / "checkpoints"
    out_players = temp_ingest_env["raw_dir"] / "players"
    out_rosters = temp_ingest_env["raw_dir"] / "rosters"
    chk_dir.mkdir(parents=True, exist_ok=True)
    out_players.mkdir(parents=True, exist_ok=True)
    out_rosters.mkdir(parents=True, exist_ok=True)

    expected_tasks = [
        "players_catalog_audited_sample",
        "roster_s2022_t2",
        "roster_s2023_t2",
        "roster_s2024_t1",
        "roster_s2025_t5",
        "roster_s2025_t14"
    ]

    # Crear página y checkpoint para players (validada con PlayerCatalogItem)
    p_file = out_players / "players_page_1.json"
    with open(p_file, "w") as f:
        json.dump({
            "data": [{"id": 1, "first_name": "Bukayo", "last_name": "Saka"}],
            "meta": {"next_cursor": None}
        }, f)

    chk_p = {
        "created_at": "2026-11-26T00:00:00",
        "tasks": {
            "players_catalog_audited_sample": {
                "task_id": "players_catalog_audited_sample",
                "endpoint": "players",
                "status": "completed",
                "pages_downloaded": 1,
                "total_records": 1,
                "next_cursor": None,
                "page_files": [str(p_file)]
            }
        }
    }
    with open(chk_dir / "checkpoint_players.json", "w") as f:
        json.dump(chk_p, f)

    # Crear páginas y checkpoints para los 5 rosters (validados con PlayerRosterItem)
    chk_r = {"created_at": "2026-11-26T00:00:00", "tasks": {}}
    for tid in expected_tasks[1:]:
        rf = out_rosters / f"{tid}_page_1.json"
        with open(rf, "w") as f:
            json.dump({
                "data": [{
                    "team_id": 2,
                    "season": 2022,
                    "player": {"id": 10, "first_name": "Roster", "last_name": "Player"}
                }],
                "meta": {"next_cursor": None}
            }, f)
        chk_r["tasks"][tid] = {
            "task_id": tid,
            "endpoint": "rosters",
            "status": "completed",
            "pages_downloaded": 1,
            "total_records": 1,
            "next_cursor": None,
            "page_files": [str(rf)]
        }
    with open(chk_dir / "checkpoint_rosters.json", "w") as f:
        json.dump(chk_r, f)

    pipeline = ExtendedRawPipeline(raw_extended_dir=temp_ingest_env["raw_dir"])
    result = pipeline.validate_batch_completion(expected_tasks, raise_on_error=True)

    assert result["is_valid"] is True
    assert result["expected_tasks_count"] == 6
    assert result["validated_tasks_count"] == 6
    assert len(result["errors"]) == 0


# 34. Ejecución de Lote 1: max_pages individual no limita los rosters
def test_individual_max_pages_by_endpoint_players_and_rosters(temp_ingest_env, mock_client):
    pipeline = ExtendedRawPipeline(raw_extended_dir=temp_ingest_env["raw_dir"])
    pipeline.ingest_manager.client = mock_client

    def mock_request_side_effect(endpoint, params=None):
        if "players" in endpoint:
            # players devuelve cursor pero se debe limitar a 1 página por max_pages_by_endpoint
            return {
                "data": [{"id": 100, "name": "Player 1"}],
                "meta": {"next_cursor": 200, "per_page": 100}
            }
        elif "rosters" in endpoint:
            cur = (params or {}).get("cursor")
            if cur is None:
                # Página 1 de roster con cursor hacia página 2
                return {
                    "data": [{"id": 1, "name": "Roster P1"}],
                    "meta": {"next_cursor": "cur_p2", "per_page": 100}
                }
            else:
                # Página 2 de roster finaliza con cursor nulo
                return {
                    "data": [{"id": 2, "name": "Roster P2"}],
                    "meta": {"next_cursor": None, "per_page": 100}
                }
        return {"data": [], "meta": {"next_cursor": None}}

    mock_client._request.side_effect = mock_request_side_effect

    # Ejecutar con max_pages_by_endpoint={'players': 1}
    res = pipeline.run_extended_ingest(
        endpoints=["players", "rosters"],
        seasons=[2022],  # Limitar a season 2022 para prueba puntual de roster
        max_pages_by_endpoint={"players": 1},
        dry_run=False
    )

    # Buscar resultado de players y roster
    players_res = next(r for r in res["results"] if r["task_id"] == "players_catalog_audited_sample")
    roster_res = next(r for r in res["results"] if "roster" in r["task_id"])

    # players se detuvo exactamente en la página 1 (no paginó más a pesar de cursor=200)
    assert players_res["pages_downloaded"] == 1

    # roster NO fue limitado por max_pages de players: paginó dinámicamente hasta la página 2 y completó!
    assert roster_res["pages_downloaded"] == 2
    assert roster_res["status"] == "completed"
    assert roster_res["next_cursor"] is None


# 35. Consulta exploratoria de players: Aceptada como parcial y distinguida de las 5 plantillas completas
def test_players_exploratory_partial_approved_and_distinguished_from_complete(temp_ingest_env):
    chk_dir = temp_ingest_env["raw_dir"] / "checkpoints"
    out_players = temp_ingest_env["raw_dir"] / "players"
    out_rosters = temp_ingest_env["raw_dir"] / "rosters"
    chk_dir.mkdir(parents=True, exist_ok=True)
    out_players.mkdir(parents=True, exist_ok=True)
    out_rosters.mkdir(parents=True, exist_ok=True)

    expected_tasks = [
        "players_catalog_audited_sample",
        "roster_s2022_t2",
        "roster_s2023_t2",
        "roster_s2024_t1",
        "roster_s2025_t5",
        "roster_s2025_t14"
    ]

    # 1. Crear página de players con 100 registros conformes con PlayerCatalogItem y next_cursor=101
    p_file = out_players / "players_page_1.json"
    sample_players = [
        {"id": i, "first_name": f"First{i}", "last_name": f"Last{i}", "display_name": f"First{i} Last{i}"}
        for i in range(1, 101)
    ]
    with open(p_file, "w") as f:
        json.dump({
            "data": sample_players,
            "meta": {"next_cursor": 101, "per_page": 100}
        }, f)

    chk_p = {
        "created_at": "2026-11-26T00:00:00",
        "tasks": {
            "players_catalog_audited_sample": {
                "task_id": "players_catalog_audited_sample",
                "endpoint": "players",
                "status": "in_progress",  # Estado resultante de max_pages=1 con cursor activo
                "pages_downloaded": 1,
                "total_records": 100,
                "next_cursor": 101,  # Cursor activo correctamente conservado
                "page_files": [str(p_file)]
            }
        }
    }
    with open(chk_dir / "checkpoint_players.json", "w") as f:
        json.dump(chk_p, f)

    # 2. Crear páginas y checkpoints para los 5 rosters completos (validados con PlayerRosterItem, cursor nulo)
    chk_r = {"created_at": "2026-11-26T00:00:00", "tasks": {}}
    for tid in expected_tasks[1:]:
        rf = out_rosters / f"{tid}_page_1.json"
        with open(rf, "w") as f:
            json.dump({
                "data": [{
                    "team_id": 2,
                    "season": 2022,
                    "player": {"id": 10, "first_name": "Roster", "last_name": "Player"}
                }],
                "meta": {"next_cursor": None}
            }, f)
        chk_r["tasks"][tid] = {
            "task_id": tid,
            "endpoint": "rosters",
            "status": "completed",
            "pages_downloaded": 1,
            "total_records": 1,
            "next_cursor": None,
            "page_files": [str(rf)]
        }
    with open(chk_dir / "checkpoint_rosters.json", "w") as f:
        json.dump(chk_r, f)

    pipeline = ExtendedRawPipeline(raw_extended_dir=temp_ingest_env["raw_dir"])
    res = pipeline.validate_batch_completion(expected_tasks, raise_on_error=True)

    # Aprobación global
    assert res["is_valid"] is True
    assert res["expected_tasks_count"] == 6
    assert res["validated_tasks_count"] == 6

    # Distinción inequívoca requerida por el usuario:
    assert res["exploratory_partial_count"] == 1
    assert res["complete_tasks_count"] == 5

    # players es validado como consulta exploratoria parcial, NUNCA como catálogo completo
    partial_info = res["details"]["partial_tasks"]["players_catalog_audited_sample"]
    assert partial_info["classification"] == "exploratory_partial"
    assert partial_info["active_cursor"] == 101
    assert partial_info["pages_downloaded"] == 1
    assert partial_info["total_records"] == 100
    assert "players_catalog_audited_sample" not in res["details"]["complete_tasks"]

    # Los 5 rosters están certificados como completos
    for tid in expected_tasks[1:]:
        assert tid in res["details"]["complete_tasks"]
        assert res["details"]["complete_tasks"][tid]["classification"] == "complete"
        assert res["details"]["complete_tasks"][tid]["status"] == "completed"




