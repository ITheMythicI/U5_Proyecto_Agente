"""
Paquete del Agente de Análisis Deportivo con IA.
"""

from .config import config, AgentConfig
from .memory import AgentMemory
from .tools import (
    query_duckdb,
    predict_match,
    get_team_profile,
    get_standings,
    generate_chart,
    resolve_team_name,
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
    get_top_performers
)
from .rag import RAGPipeline
from .code_executor import ControlledCodeExecutor
from .agent import SportsAnalystAgent

__all__ = [
    "config",
    "AgentConfig",
    "AgentMemory",
    "query_duckdb",
    "predict_match",
    "get_team_profile",
    "get_standings",
    "generate_chart",
    "resolve_team_name",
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
    "get_top_performers",
    "RAGPipeline",
    "ControlledCodeExecutor",
    "SportsAnalystAgent"
]
