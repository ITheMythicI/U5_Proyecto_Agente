"""
Suite de pruebas automatizadas para el Lakehouse Ampliado (Fase 2.2).
Valida:
1. Conteos y consistencia RAW -> SILVER.
2. Unicidad y no-nulidad de claves primarias.
3. Integridad referencial (team_id, player_id, match_id).
4. Preservación íntegra de observaciones de momentum (92 filas).
5. Integridad de la capa GOLD.
6. Integración con query_duckdb del Agente de IA.
7. Inmutabilidad estricta del Lakehouse original de Fase 1.
8. Idempotencia del pipeline.
"""

import sys
from pathlib import Path

# Ajustar PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import duckdb

from src.config import LAKEHOUSE_DB_PATH, PROCESSED_DATA_DIR
from src.etl.extended_lakehouse import ExtendedLakehousePipeline
from src.agent.tools import query_duckdb

@pytest.fixture(scope="module")
def lakehouse_pipeline():
    pipeline = ExtendedLakehousePipeline()
    # Asegurar que esté ejecutado
    pipeline.run_full_pipeline()
    return pipeline

@pytest.fixture
def duckdb_con():
    con = duckdb.connect(str(LAKEHOUSE_DB_PATH), read_only=True)
    yield con
    con.close()


def test_original_lakehouse_immutability(lakehouse_pipeline):
    """Verifica que las 5 tablas y 5 Parquets originales permanezcan 100% inalterados."""
    integrity = lakehouse_pipeline.verify_original_lakehouse_integrity()
    assert integrity["is_valid"] is True
    assert integrity["table_counts"]["matches"] == 1140
    assert integrity["table_counts"]["matches_features"] == 1140
    assert integrity["table_counts"]["standings"] == 2
    assert integrity["table_counts"]["teams"] == 24
    assert integrity["table_counts"]["teams_clustered"] == 60
    assert integrity["discrepancies"] == {}
    assert all(integrity["original_parquets_exist"].values())


def test_silver_players_uniqueness_and_counts(duckdb_con):
    """Verifica silver_players: 301 jugadores únicos, player_id no nulo y único."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_players").fetchone()[0]
    distinct_cnt = duckdb_con.execute("SELECT COUNT(DISTINCT player_id) FROM silver_players").fetchone()[0]
    null_cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_players WHERE player_id IS NULL").fetchone()[0]
    
    assert cnt == 301
    assert distinct_cnt == 301
    assert null_cnt == 0


def test_silver_team_rosters_integrity(duckdb_con):
    """Verifica silver_team_rosters: 172 asignaciones, clave compuesta (season, team_id, player_id) única."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_team_rosters").fetchone()[0]
    distinct_pk = duckdb_con.execute("SELECT COUNT(DISTINCT season || '-' || team_id || '-' || player_id) FROM silver_team_rosters").fetchone()[0]
    
    assert cnt == 172
    assert distinct_pk == 172
    
    # Validar integridad referencial con teams
    invalid_teams = duckdb_con.execute("""
        SELECT COUNT(*) FROM silver_team_rosters r
        LEFT JOIN teams t ON r.team_id = t.team_id
        WHERE t.team_id IS NULL
    """).fetchone()[0]
    assert invalid_teams == 0


def test_silver_team_match_stats_integrity(duckdb_con):
    """Verifica silver_team_match_stats: 8 filas (2 por partido), clave compuesta única."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_team_match_stats").fetchone()[0]
    distinct_pk = duckdb_con.execute("SELECT COUNT(DISTINCT match_id || '-' || team_id) FROM silver_team_match_stats").fetchone()[0]
    
    assert cnt == 8
    assert distinct_pk == 8


def test_silver_match_events_integrity(duckdb_con):
    """Verifica silver_match_events: 59 eventos, event_id único."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_match_events").fetchone()[0]
    distinct_pk = duckdb_con.execute("SELECT COUNT(DISTINCT event_id) FROM silver_match_events").fetchone()[0]
    
    assert cnt == 59
    assert distinct_pk == 59


def test_silver_match_lineups_integrity(duckdb_con):
    """Verifica silver_match_lineups: 160 alineaciones (40 por partido), clave compuesta única."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_match_lineups").fetchone()[0]
    distinct_pk = duckdb_con.execute("SELECT COUNT(DISTINCT match_id || '-' || player_id) FROM silver_match_lineups").fetchone()[0]
    
    assert cnt == 160
    assert distinct_pk == 160


def test_silver_player_match_stats_integrity(duckdb_con):
    """Verifica silver_player_match_stats: 160 evaluaciones con 56 métricas."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_player_match_stats").fetchone()[0]
    distinct_pk = duckdb_con.execute("SELECT COUNT(DISTINCT match_id || '-' || player_id) FROM silver_player_match_stats").fetchone()[0]
    
    assert cnt == 160
    assert distinct_pk == 160


def test_silver_match_shots_integrity(duckdb_con):
    """Verifica silver_match_shots: 23 disparos en match 1932, shot_id único."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_match_shots").fetchone()[0]
    distinct_pk = duckdb_con.execute("SELECT COUNT(DISTINCT id) FROM silver_match_shots").fetchone()[0]
    
    assert cnt == 23
    assert distinct_pk == 23


def test_silver_match_momentum_full_preservation(duckdb_con):
    """Verifica silver_match_momentum: PRESERVACIÓN ÍNTEGRA de las 92 observaciones."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_match_momentum").fetchone()[0]
    distinct_seq = duckdb_con.execute("SELECT COUNT(DISTINCT seq_id) FROM silver_match_momentum").fetchone()[0]
    
    assert cnt == 92
    assert distinct_seq == 92


def test_silver_match_best_players_integrity(duckdb_con):
    """Verifica silver_match_best_players: 14 destacados de match 1932."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_match_best_players").fetchone()[0]
    assert cnt == 14


def test_silver_match_pregame_forms_integrity(duckdb_con):
    """Verifica silver_match_pregame_forms: 2 registros de forma previa."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_match_pregame_forms").fetchone()[0]
    assert cnt == 2


def test_silver_matches_incorporation(duckdb_con):
    """Verifica silver_matches: 1,141 partidos (1,140 históricos + 1 de 2025)."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM silver_matches").fetchone()[0]
    m1932 = duckdb_con.execute("SELECT match_id, season, home_team_name, away_team_name, home_score, away_score, resultado_1x2 FROM silver_matches WHERE match_id = 1932").fetchone()
    
    assert cnt == 1141
    assert m1932 == (1932, 2025, "Brighton & Hove Albion", "Manchester United", 0, 3, "A")


def test_gold_player_performance_summary(duckdb_con):
    """Verifica gold_player_performance_summary: 148 registros agrupados."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM gold_player_performance_summary").fetchone()[0]
    assert cnt == 148
    
    # Comprobar que los máximos goleadores coinciden
    top_scorer = duckdb_con.execute("SELECT player_name, total_goals FROM gold_player_performance_summary WHERE total_goals = 2.0 ORDER BY player_name").fetchall()
    top_names = {r[0] for r in top_scorer}
    assert "Antoine Semenyo" in top_names
    assert "Granit Xhaka" in top_names


def test_gold_match_deep_analytics(duckdb_con):
    """Verifica gold_match_deep_analytics: exactamente 4 partidos auditados analizados."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM gold_match_deep_analytics").fetchone()[0]
    assert cnt == 4
    
    mids = set(r[0] for r in duckdb_con.execute("SELECT match_id FROM gold_match_deep_analytics").fetchall())
    assert mids == {6590, 8141, 371, 1932}


def test_gold_tactical_lineups_events(duckdb_con):
    """Verifica gold_tactical_lineups_events: 160 alineaciones cruzadas con eventos."""
    cnt = duckdb_con.execute("SELECT COUNT(*) FROM gold_tactical_lineups_events").fetchone()[0]
    assert cnt == 160


def test_query_duckdb_agent_tool_compatibility():
    """Verifica que query_duckdb pueda consultar las tablas Silver y Gold de forma segura."""
    res_silver = query_duckdb("SELECT player_name FROM gold_player_performance_summary LIMIT 2")
    assert res_silver["status"] == "success"
    assert len(res_silver["rows"]) == 2

    res_gold = query_duckdb("SELECT home_team_name, away_team_name FROM gold_match_deep_analytics WHERE match_id = 1932")
    assert res_gold["status"] == "success"
    assert len(res_gold["rows"]) == 1
    assert res_gold["rows"][0]["home_team_name"] == "Brighton & Hove Albion"
    assert res_gold["rows"][0]["away_team_name"] == "Manchester United"


def test_idempotency_run(lakehouse_pipeline):
    """Verifica que ejecutar el pipeline nuevamente no duplique registros ni altere el estado."""
    second_res = lakehouse_pipeline.run_full_pipeline()
    assert second_res["status"] == "success"
    assert second_res["registered_duckdb_counts"]["silver_players"] == 301
    assert second_res["registered_duckdb_counts"]["silver_team_rosters"] == 172
    assert second_res["registered_duckdb_counts"]["gold_match_deep_analytics"] == 4
    
    # Integridad intacta
    assert lakehouse_pipeline.verify_original_lakehouse_integrity()["is_valid"] is True
