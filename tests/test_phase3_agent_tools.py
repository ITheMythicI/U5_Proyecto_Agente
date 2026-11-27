"""
Suite de Pruebas Automatizadas para la Fase 3:
Herramientas Especializadas del Agente, Integración con Lakehouse Ampliado,
RAG Semántico, Endpoint GET /api/v1/tools y Seguridad Operativa.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from fastapi.testclient import TestClient
from src.agent.tools import (
    get_player_profile,
    get_player_advanced_stats,
    get_player_roster_history,
    get_match_summary,
    get_match_deep_analytics,
    get_match_shot_map,
    get_match_momentum,
    get_match_events,
    get_match_lineups,
    get_team_match_stats,
    get_team_comparison,
    get_top_performers,
    query_duckdb
)
from src.agent.agent import SportsAnalystAgent
from src.agent.rag import RAGPipeline
from src.agent.config import config
from src.api.main import app


# ===========================================================================
# 1. Pruebas Unitarias de las 12 Herramientas Especializadas
# ===========================================================================

class TestSpecializedTools:
    """Verificación funcional directa de cada una de las 12 herramientas sobre DuckDB."""

    def test_get_player_profile_by_name(self):
        res = get_player_profile(player_name="Saka")
        assert res["status"] == "success"
        assert res["total_found"] >= 1
        assert "Aviso de Cobertura" in res["coverage_notice"]
        p = res["players"][0]
        assert "Saka" in p["display_name"]
        assert p["player_id"] is not None
        assert p["citizenship"] == "England"
        assert "last_recorded_team" in p
        assert "last_recorded_position" in p
        assert "last_recorded_season" in p

    def test_get_player_profile_by_id(self):
        res = get_player_profile(player_id=422)  # Bruno Fernandes
        assert res["status"] == "success"
        p = res["players"][0]
        assert "Fernandes" in p["display_name"]
        assert p["player_id"] == 422
        assert p["citizenship"] == "Portugal"

    def test_get_player_profile_not_found_and_empty(self):
        empty_res = get_player_profile()
        assert empty_res["status"] == "error"

        not_found = get_player_profile(player_name="JugadorInexistenteXYZ123")
        assert not_found["status"] == "not_found"

    def test_get_player_advanced_stats_gold_aggregate(self):
        res = get_player_advanced_stats(player_name="Fernandes")
        assert res["status"] == "success"
        assert res["scope"] == "resumen_acumulado_gold"
        assert len(res["data"]) >= 1
        assert "Aviso de Cobertura" in res["coverage_notice"]
        stats = res["data"][0]
        assert stats["total_minutes"] is not None

    def test_get_player_advanced_stats_individual_match(self):
        res = get_player_advanced_stats(player_name="Fernandes", match_id=1932)
        assert res["status"] == "success"
        assert res["scope"] == "partido_individual_1932"
        assert len(res["data"]) >= 1
        p = res["data"][0]
        assert p["match_id"] == 1932
        assert p["goals"] is not None

    def test_get_player_roster_history(self):
        res = get_player_roster_history(player_name="Saka")
        assert res["status"] == "success"
        assert res["total_records"] >= 1
        rosters = res["roster_history"]
        seasons = [r["season"] for r in rosters]
        assert 2022 in seasons or 2023 in seasons

    def test_get_match_summary_existing(self):
        res = get_match_summary(match_id=1932)
        assert res["status"] == "success"
        assert res["match_id"] == 1932
        m = res["match"]
        assert "Manchester United" in [m["home_team_name"], m["away_team_name"]]
        assert res["has_deep_analytics"] is True

    def test_get_match_summary_not_found(self):
        res = get_match_summary(match_id=999999)
        assert res["status"] == "not_found"

    def test_get_match_deep_analytics_audited(self):
        res = get_match_deep_analytics(match_id=1932)
        assert res["status"] == "success"
        da = res["deep_analytics"]
        assert da["home_xg"] is not None
        assert da["away_xg"] is not None
        assert da["home_possession_pct"] is not None

    def test_get_match_deep_analytics_unaudited(self):
        res = get_match_deep_analytics(match_id=999999)
        assert res["status"] == "not_found"
        assert "6590" in res["message"]

    def test_get_match_shot_map(self):
        res = get_match_shot_map(match_id=1932)
        assert res["status"] == "success"
        assert res["total_shots"] == 23
        assert res["total_xg"] > 0
        s0 = res["shots"][0]
        assert "player_x" in s0
        assert "player_y" in s0

    def test_get_match_momentum(self):
        res = get_match_momentum(match_id=1932)
        assert res["status"] == "success"
        assert res["total_observations"] == 92
        assert res["average_momentum"] is not None
        assert len(res["momentum_series"]) == 92

    def test_get_match_events_with_filter(self):
        res = get_match_events(match_id=1932, event_type="goal")
        assert res["status"] == "success"
        assert res["total_events"] >= 2
        for ev in res["events"]:
            assert "goal" in ev["event_type"].lower()

    def test_get_match_lineups(self):
        res = get_match_lineups(match_id=1932)
        assert res["status"] == "success"
        assert len(res["lineups"]) == 2  # Ambos equipos
        for tname, l in res["lineups"].items():
            assert len(l["starters"]) == 11
            assert len(l["substitutes"]) == 9

    def test_get_team_match_stats(self):
        res = get_team_match_stats(match_id=1932)
        assert res["status"] == "success"
        assert len(res["team_stats"]) == 2
        for ts in res["team_stats"]:
            assert ts["possession_pct"] is not None
            assert ts["shots"] is not None

    def test_get_team_comparison(self):
        res = get_team_comparison(home_team="Arsenal", away_team="Chelsea")
        assert res["status"] == "success"
        assert res["teams"]["home"] == "Arsenal"
        assert res["teams"]["away"] == "Chelsea"
        assert res["historial_directo"]["total_encuentros"] >= 1
        assert res["perfil_local"] is not None
        assert res["perfil_visita"] is not None

    def test_get_top_performers_valid_and_invalid(self):
        # Métrica válida: goles
        res_goals = get_top_performers(metric="goals", limit=5)
        assert res_goals["status"] == "success"
        assert len(res_goals["rankings"]) <= 5
        assert "Aviso de Cobertura" in res_goals["coverage_notice"]

        # Métrica válida: xG
        res_xg = get_top_performers(metric="xg", limit=3)
        assert res_xg["status"] == "success"
        assert len(res_xg["rankings"]) <= 3

        # Métrica inválida
        res_inv = get_top_performers(metric="metric_ficticia")
        assert res_inv["status"] == "error"
        assert "no válida" in res_inv["message"]


# ===========================================================================
# 2. Pruebas de Integración con el Agente y Despachador
# ===========================================================================

class TestAgentToolIntegration:
    """Verifica que el agente contenga y despache correctamente las 19 herramientas."""

    @pytest.fixture(scope="class")
    def agent(self):
        return SportsAnalystAgent()

    def test_tools_list_count_and_types(self, agent):
        tools = agent._get_tools_list()
        assert len(tools) == 19
        tool_names = [t.__name__ for t in tools]
        expected_new_tools = [
            "get_player_profile",
            "get_player_advanced_stats",
            "get_player_roster_history",
            "get_match_summary",
            "get_match_deep_analytics",
            "get_match_shot_map",
            "get_match_momentum",
            "get_match_events",
            "get_match_lineups",
            "get_team_match_stats",
            "get_team_comparison",
            "get_top_performers"
        ]
        for ent in expected_new_tools:
            assert ent in tool_names

    def test_execute_tool_by_name(self, agent):
        # Ejecución controlada vía dispatcher interno
        res = agent._execute_tool_by_name("get_match_summary", {"match_id": 1932})
        assert res["status"] == "success"
        assert res["match_id"] == 1932

        # Error en herramienta inexistente
        err = agent._execute_tool_by_name("non_existent_tool_123", {})
        assert err["status"] == "error"

    def test_local_dispatcher_player_profile(self, agent):
        res = agent._ask_local_dispatcher("Perfil de Bukayo Saka")
        assert res["status"] == "success"
        assert any(tc["tool"] == "get_player_profile" for tc in res["tool_calls"])
        assert "Bukayo Saka" in res["response"]

    def test_local_dispatcher_match_shots(self, agent):
        res = agent._ask_local_dispatcher("Mapa de disparos del partido 1932")
        assert res["status"] == "success"
        assert any(tc["tool"] == "get_match_shot_map" for tc in res["tool_calls"])
        assert "Tiros Registrados" in res["response"]

    def test_local_dispatcher_top_performers(self, agent):
        res = agent._ask_local_dispatcher("¿Quiénes son los máximos goleadores en los partidos analizados?")
        assert res["status"] == "success"
        assert any(tc["tool"] == "get_top_performers" for tc in res["tool_calls"])
        assert "Top Jugadores" in res["response"]


# ===========================================================================
# 3. Pruebas de RAG Semántico sobre Nuevo Conocimiento
# ===========================================================================

class TestRAGKnowledgeExpansion:
    """Verifica la fragmentación y recuperación sobre el diccionario de datos y métricas avanzadas."""

    @pytest.fixture(scope="class")
    def rag(self):
        r = RAGPipeline(knowledge_dir=config.knowledge_dir)
        r.initialize()
        return r

    def test_rag_indexes_new_files(self, rag):
        indexed_files = {c.source_file for c in rag.vector_store.chunks}
        assert "lakehouse_data_dictionary.md" in indexed_files
        assert "advanced_football_metrics.md" in indexed_files
        assert len(rag.vector_store.chunks) >= 30

    def test_rag_retrieves_dictionary_info(self, rag):
        retrieved = rag.retrieve("¿Qué columnas y cuántas filas tiene silver_player_match_stats?", top_k=2)
        assert len(retrieved) >= 1
        sources = [r["source_file"] for r in retrieved]
        assert "lakehouse_data_dictionary.md" in sources

    def test_rag_retrieves_metric_explanations(self, rag):
        retrieved = rag.retrieve("¿Qué significa el valor negativo en el índice de momentum?", top_k=2)
        assert len(retrieved) >= 1
        found_momentum = any("momentum" in r["text"].lower() for r in retrieved)
        assert found_momentum is True


# ===========================================================================
# 4. Pruebas de API REST: GET /api/v1/tools
# ===========================================================================

class TestApiToolsEndpoint:
    """Verifica el endpoint GET /api/v1/tools."""

    @pytest.fixture(scope="class")
    def client(self):
        return TestClient(app)

    def test_get_tools_catalog(self, client):
        resp = client.get("/api/v1/tools")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "success"
        assert data["total_tools"] == 19
        tool_names = [t["name"] for t in data["tools"]]
        assert "get_player_profile" in tool_names
        assert "get_match_deep_analytics" in tool_names
        assert "get_top_performers" in tool_names
        assert "query_duckdb" in tool_names

        # Verificar parámetros estructurados
        sample_tool = next(t for t in data["tools"] if t["name"] == "get_match_summary")
        assert len(sample_tool["parameters"]) == 1
        assert sample_tool["parameters"][0]["name"] == "match_id"
        assert sample_tool["parameters"][0]["required"] is True


# ===========================================================================
# 5. Auditoría de Seguridad Operativa y Solo Lectura
# ===========================================================================

class TestSecurityAndSafety:
    """Garantiza la inmutabilidad y seguridad del Lakehouse."""

    def test_lakehouse_read_only_protection(self):
        # Intentar ejecutar DDL/DML destructivo a través de query_duckdb
        malicious_queries = [
            "DROP TABLE silver_players",
            "DELETE FROM silver_matches WHERE match_id = 1932",
            "UPDATE silver_players SET display_name = 'Hacked'",
            "INSERT INTO silver_matches (match_id) VALUES (99999)"
        ]
        for mq in malicious_queries:
            res = query_duckdb(mq)
            assert res["status"] == "error"
            assert "estrictamente restringido" in res["message"]

    def test_no_nan_in_serialized_tool_outputs(self):
        # Verificar que get_match_deep_analytics no retorne NaN crudos
        res = get_match_deep_analytics(match_id=6590)  # Partido donde home_xg es NaN
        assert res["status"] == "success"
        da = res["deep_analytics"]
        # Debe ser None (null en JSON), no float('nan')
        assert da["home_xg"] is None
        assert da["away_xg"] is None
