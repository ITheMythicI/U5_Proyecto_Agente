"""
Pipeline de transformación e integración del Lakehouse Ampliado (Fase 2.2).
Construye las capas SILVER y GOLD a partir de los datos crudos en data/raw/extended/
con persistencia atómica en Parquet (data/processed/silver/ y data/processed/gold/)
y registro en DuckDB (data/lakehouse/epl.duckdb).

Garantías:
- Inmutabilidad estricta de las 5 tablas originales de DuckDB y 5 Parquet de Fase 1.
- Idempotencia estricta en cada ejecución.
- Tipado riguroso, validación Pydantic V2 y trazabilidad hacia archivos RAW de origen.
- Preservación íntegra de observaciones de momentum.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

# Ajustar PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    LAKEHOUSE_DB_PATH
)
from src.etl.player_ingest import load_json
from src.schemas.player_schemas import PlayerCatalogItem, PlayerRosterItem, PlayerMatchStatsItem
from src.schemas.match_statistics_schemas import (
    TeamMatchStatsItem,
    MatchEventItem,
    MatchLineupItem,
    MatchShotItem,
    MatchMomentumItem,
    MatchBestPlayerItem,
    MatchPregameFormItem
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ExtendedLakehouse")


class ExtendedLakehousePipeline:
    """
    Orquestador de construcción y registro de las capas SILVER y GOLD del Lakehouse ampliado.
    """

    def __init__(
        self,
        raw_extended_dir: Optional[Path] = None,
        processed_dir: Optional[Path] = None,
        db_path: Optional[Path] = None
    ):
        self.raw_extended_dir = raw_extended_dir or (RAW_DATA_DIR / "extended")
        self.processed_dir = processed_dir or PROCESSED_DATA_DIR
        self.silver_dir = self.processed_dir / "silver"
        self.gold_dir = self.processed_dir / "gold"
        self.db_path = db_path or LAKEHOUSE_DB_PATH

        self.silver_dir.mkdir(parents=True, exist_ok=True)
        self.gold_dir.mkdir(parents=True, exist_ok=True)

        self.ORIGINAL_TABLES = {
            "matches": 1140,
            "matches_features": 1140,
            "standings": 2,
            "teams": 24,
            "teams_clustered": 60
        }
        self.ORIGINAL_PARQUETS = [
            "matches.parquet",
            "matches_features.parquet",
            "standings.parquet",
            "teams.parquet",
            "teams_clustered.parquet"
        ]

    # =========================================================================
    # 1. VERIFICACIÓN DE INTEGRIDAD DEL LAKEHOUSE ORIGINAL
    # =========================================================================

    def verify_original_lakehouse_integrity(self) -> Dict[str, Any]:
        """Verifica que las tablas originales de DuckDB y los Parquets de Fase 1 permanezcan intactos."""
        if not self.db_path.exists():
            return {"is_valid": False, "error": f"Base DuckDB no existe en {self.db_path}"}

        con = duckdb.connect(str(self.db_path), read_only=True)
        counts = {}
        discrepancies = {}
        try:
            for tbl, expected in self.ORIGINAL_TABLES.items():
                try:
                    c = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                    counts[tbl] = c
                    if c != expected:
                        discrepancies[tbl] = {"expected": expected, "actual": c}
                except Exception as e:
                    discrepancies[tbl] = {"expected": expected, "error": str(e)}
        finally:
            con.close()

        parquets_exist = {}
        for pq_name in self.ORIGINAL_PARQUETS:
            p = self.processed_dir / pq_name
            parquets_exist[pq_name] = p.exists()

        is_valid = (len(discrepancies) == 0) and all(parquets_exist.values())
        return {
            "is_valid": is_valid,
            "table_counts": counts,
            "discrepancies": discrepancies,
            "original_parquets_exist": parquets_exist
        }

    # =========================================================================
    # 2. CAPA SILVER: CONSTRUCCIÓN Y TRANSFORMACIONES
    # =========================================================================

    def _write_parquet_atomic(self, table: pa.Table, destination_path: Path) -> Path:
        """Escribe un PyArrow Table de forma atómica a Parquet."""
        temp_path = destination_path.with_suffix(".tmp.parquet")
        pq.write_table(table, temp_path, compression="snappy")
        temp_path.replace(destination_path)
        return destination_path

    def build_silver_players(self) -> Dict[str, Any]:
        """
        Construye silver_players deduplicando y unificando el universo de jugadores (301 registros)
        a partir de players, rosters, match_lineups y match_events.
        """
        players_dict: Dict[int, Dict[str, Any]] = {}

        def update_player(p_id: int, p_data: dict, source_ep: str):
            if p_id not in players_dict:
                players_dict[p_id] = {
                    "player_id": p_id,
                    "first_name": p_data.get("first_name"),
                    "last_name": p_data.get("last_name"),
                    "display_name": p_data.get("display_name") or f"{p_data.get('first_name', '')} {p_data.get('last_name', '')}".strip() or None,
                    "short_name": p_data.get("short_name"),
                    "date_of_birth": p_data.get("date_of_birth"),
                    "age": p_data.get("age"),
                    "height": p_data.get("height"),
                    "weight": p_data.get("weight"),
                    "citizenship": p_data.get("citizenship"),
                    "preferred_foot": p_data.get("preferred_foot"),
                    "sources": {source_ep}
                }
            else:
                existing = players_dict[p_id]
                existing["sources"].add(source_ep)
                for k in ["first_name", "last_name", "display_name", "short_name", "date_of_birth", "age", "height", "weight", "citizenship", "preferred_foot"]:
                    if not existing.get(k) and p_data.get(k):
                        existing[k] = p_data[k]

        # 1. Catálogo /players
        pl_dir = self.raw_extended_dir / "players"
        if pl_dir.exists():
            for pf in pl_dir.glob("*.json"):
                payload = load_json(pf) or {}
                for item in payload.get("data", []):
                    pid = item.get("id")
                    if pid:
                        update_player(pid, item, "players")

        # 2. Rosters
        ros_dir = self.raw_extended_dir / "rosters"
        if ros_dir.exists():
            for pf in ros_dir.glob("*.json"):
                payload = load_json(pf) or {}
                for item in payload.get("data", []):
                    p = item.get("player", {})
                    pid = p.get("id")
                    if pid:
                        update_player(pid, p, "rosters")

        # 3. Lineups
        lin_dir = self.raw_extended_dir / "match_lineups"
        if lin_dir.exists():
            for pf in lin_dir.glob("*.json"):
                payload = load_json(pf) or {}
                for item in payload.get("data", []):
                    p = item.get("player", {})
                    pid = p.get("id")
                    if pid:
                        update_player(pid, p, "match_lineups")

        # 4. Events
        evt_dir = self.raw_extended_dir / "match_events"
        if evt_dir.exists():
            for pf in evt_dir.glob("*.json"):
                payload = load_json(pf) or {}
                for item in payload.get("data", []):
                    for pk_field in ["player", "secondary_player"]:
                        p = item.get(pk_field)
                        if isinstance(p, dict) and p.get("id"):
                            update_player(p["id"], p, "match_events")

        rows = []
        for pid in sorted(players_dict.keys()):
            pinfo = players_dict[pid]
            rows.append({
                "player_id": int(pinfo["player_id"]),
                "first_name": pinfo["first_name"],
                "last_name": pinfo["last_name"],
                "display_name": pinfo["display_name"],
                "short_name": pinfo["short_name"],
                "date_of_birth": pinfo["date_of_birth"],
                "age": int(pinfo["age"]) if pinfo["age"] is not None else None,
                "height": pinfo["height"],
                "weight": pinfo["weight"],
                "citizenship": pinfo["citizenship"],
                "preferred_foot": pinfo["preferred_foot"],
                "source_endpoints": ",".join(sorted(pinfo["sources"]))
            })

        table = pa.Table.from_pylist(rows)
        dest_p = self.silver_dir / "silver_players.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("silver_players construido: %d registros en %s", len(rows), dest_p)
        return {"table": "silver_players", "rows": len(rows), "path": str(dest_p)}

    def build_silver_team_rosters(self) -> Dict[str, Any]:
        """Construye silver_team_rosters a partir de rosters (5 archivos, 172 registros)."""
        rows = []
        ros_dir = self.raw_extended_dir / "rosters"
        for pf in sorted(ros_dir.glob("*.json")):
            payload = load_json(pf) or {}
            for item in payload.get("data", []):
                p = item.get("player", {})
                pid = p.get("id")
                jersey = item.get("jersey_number")
                try:
                    jersey_int = int(jersey) if jersey is not None and str(jersey).strip().isdigit() else None
                except (ValueError, TypeError):
                    jersey_int = None

                rows.append({
                    "season": int(item["season"]),
                    "team_id": int(item["team_id"]),
                    "player_id": int(pid),
                    "jersey_number": jersey_int,
                    "position": item.get("position"),
                    "position_abbreviation": item.get("position_abbreviation"),
                    "is_active": bool(item.get("is_active", True)),
                    "source_file": pf.name
                })

        # Deduplicar por clave compuesta (season, team_id, player_id)
        seen = set()
        dedup_rows = []
        for r in rows:
            k = (r["season"], r["team_id"], r["player_id"])
            if k not in seen:
                seen.add(k)
                dedup_rows.append(r)

        table = pa.Table.from_pylist(dedup_rows)
        dest_p = self.silver_dir / "silver_team_rosters.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("silver_team_rosters construido: %d registros en %s", len(dedup_rows), dest_p)
        return {"table": "silver_team_rosters", "rows": len(dedup_rows), "path": str(dest_p)}

    def build_silver_team_match_stats(self) -> Dict[str, Any]:
        """Construye silver_team_match_stats (4 archivos, 8 registros)."""
        rows = []
        tms_dir = self.raw_extended_dir / "team_match_stats"
        for pf in sorted(tms_dir.glob("*.json")):
            payload = load_json(pf) or {}
            for item in payload.get("data", []):
                val_item = TeamMatchStatsItem.model_validate(item).model_dump()
                val_item["source_file"] = pf.name
                rows.append(val_item)

        table = pa.Table.from_pylist(rows)
        dest_p = self.silver_dir / "silver_team_match_stats.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("silver_team_match_stats construido: %d registros en %s", len(rows), dest_p)
        return {"table": "silver_team_match_stats", "rows": len(rows), "path": str(dest_p)}

    def build_silver_match_events(self) -> Dict[str, Any]:
        """Construye silver_match_events desanidando perfiles de jugador (4 archivos, 59 registros)."""
        rows = []
        evt_dir = self.raw_extended_dir / "match_events"
        for pf in sorted(evt_dir.glob("*.json")):
            payload = load_json(pf) or {}
            for item in payload.get("data", []):
                val_item = MatchEventItem.model_validate(item).model_dump()
                p = val_item.get("player") or {}
                sp = val_item.get("secondary_player") or {}
                rows.append({
                    "event_id": int(val_item["id"]),
                    "match_id": int(val_item["match_id"]),
                    "team_id": int(val_item["team_id"]),
                    "event_type": str(val_item["event_type"]),
                    "event_time": int(val_item["event_time"]),
                    "period": int(val_item["period"]),
                    "player_id": int(p["id"]) if isinstance(p, dict) and "id" in p else None,
                    "secondary_player_id": int(sp["id"]) if isinstance(sp, dict) and "id" in sp else None,
                    "goal_type": val_item.get("goal_type"),
                    "is_own_goal": bool(val_item.get("is_own_goal", False)) if val_item.get("is_own_goal") is not None else False,
                    "source_file": pf.name
                })

        table = pa.Table.from_pylist(rows)
        dest_p = self.silver_dir / "silver_match_events.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("silver_match_events construido: %d registros en %s", len(rows), dest_p)
        return {"table": "silver_match_events", "rows": len(rows), "path": str(dest_p)}

    def build_silver_match_lineups(self) -> Dict[str, Any]:
        """Construye silver_match_lineups (4 archivos, 160 registros)."""
        rows = []
        lin_dir = self.raw_extended_dir / "match_lineups"
        for pf in sorted(lin_dir.glob("*.json")):
            payload = load_json(pf) or {}
            for item in payload.get("data", []):
                val_item = MatchLineupItem.model_validate(item).model_dump()
                p = val_item.get("player") or {}
                jersey = val_item.get("jersey_number")
                try:
                    jersey_int = int(jersey) if jersey is not None and str(jersey).strip().isdigit() else None
                except (ValueError, TypeError):
                    jersey_int = None

                rows.append({
                    "match_id": int(val_item["match_id"]),
                    "team_id": int(val_item["team_id"]),
                    "player_id": int(p["id"]),
                    "is_starter": bool(val_item["is_starter"]),
                    "position": val_item.get("position"),
                    "position_abbreviation": val_item.get("position_abbreviation"),
                    "formation_position": val_item.get("formation_position"),
                    "jersey_number": jersey_int,
                    "source_file": pf.name
                })

        table = pa.Table.from_pylist(rows)
        dest_p = self.silver_dir / "silver_match_lineups.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("silver_match_lineups construido: %d registros en %s", len(rows), dest_p)
        return {"table": "silver_match_lineups", "rows": len(rows), "path": str(dest_p)}

    def build_silver_player_match_stats(self) -> Dict[str, Any]:
        """Construye silver_player_match_stats con 56 métricas (4 archivos, 160 registros)."""
        rows = []
        pms_dir = self.raw_extended_dir / "player_match_stats"
        for pf in sorted(pms_dir.glob("*.json")):
            payload = load_json(pf) or {}
            for item in payload.get("data", []):
                val_item = PlayerMatchStatsItem.model_validate(item).model_dump()
                val_item["source_file"] = pf.name
                rows.append(val_item)

        table = pa.Table.from_pylist(rows)
        dest_p = self.silver_dir / "silver_player_match_stats.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("silver_player_match_stats construido: %d registros en %s", len(rows), dest_p)
        return {"table": "silver_player_match_stats", "rows": len(rows), "path": str(dest_p)}

    def build_silver_match_shots(self) -> Dict[str, Any]:
        """Construye silver_match_shots (1 archivo, 23 registros)."""
        rows = []
        sht_dir = self.raw_extended_dir / "match_shots"
        for pf in sorted(sht_dir.glob("*.json")):
            payload = load_json(pf) or {}
            for item in payload.get("data", []):
                val_item = MatchShotItem.model_validate(item).model_dump()
                val_item["source_file"] = pf.name
                rows.append(val_item)

        table = pa.Table.from_pylist(rows)
        dest_p = self.silver_dir / "silver_match_shots.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("silver_match_shots construido: %d registros en %s", len(rows), dest_p)
        return {"table": "silver_match_shots", "rows": len(rows), "path": str(dest_p)}

    def build_silver_match_momentum(self) -> Dict[str, Any]:
        """
        Construye silver_match_momentum con PRESERVACIÓN ÍNTEGRA ABSOLUTA (92 registros).
        No aplica deduplicación por claves candidatas conforme a la política auditada.
        """
        rows = []
        mom_dir = self.raw_extended_dir / "match_momentum"
        seq = 1
        for pf in sorted(mom_dir.glob("*.json")):
            payload = load_json(pf) or {}
            for item in payload.get("data", []):
                val_item = MatchMomentumItem.model_validate(item).model_dump()
                rows.append({
                    "match_id": int(val_item["match_id"]),
                    "minute": float(val_item["minute"]),
                    "value": float(val_item["value"]),
                    "seq_id": seq,
                    "source_file": pf.name
                })
                seq += 1

        table = pa.Table.from_pylist(rows)
        dest_p = self.silver_dir / "silver_match_momentum.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("silver_match_momentum construido: %d registros íntegros en %s", len(rows), dest_p)
        return {"table": "silver_match_momentum", "rows": len(rows), "path": str(dest_p)}

    def build_silver_match_best_players(self) -> Dict[str, Any]:
        """Construye silver_match_best_players (1 archivo, 14 registros)."""
        rows = []
        bst_dir = self.raw_extended_dir / "match_best_players"
        for pf in sorted(bst_dir.glob("*.json")):
            payload = load_json(pf) or {}
            for item in payload.get("data", []):
                val_item = MatchBestPlayerItem.model_validate(item).model_dump()
                val_item["source_file"] = pf.name
                rows.append(val_item)

        table = pa.Table.from_pylist(rows)
        dest_p = self.silver_dir / "silver_match_best_players.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("silver_match_best_players construido: %d registros en %s", len(rows), dest_p)
        return {"table": "silver_match_best_players", "rows": len(rows), "path": str(dest_p)}

    def build_silver_match_pregame_forms(self) -> Dict[str, Any]:
        """Construye silver_match_pregame_forms (1 archivo, 2 registros)."""
        rows = []
        pgf_dir = self.raw_extended_dir / "match_pregame_forms"
        for pf in sorted(pgf_dir.glob("*.json")):
            payload = load_json(pf) or {}
            for item in payload.get("data", []):
                val_item = MatchPregameFormItem.model_validate(item).model_dump()
                form_val = val_item.get("form")
                form_str = ",".join(form_val) if isinstance(form_val, list) else None
                rows.append({
                    "match_id": int(val_item["match_id"]),
                    "team_id": int(val_item["team_id"]),
                    "is_home": bool(val_item["is_home"]),
                    "avg_rating": float(val_item["avg_rating"]) if val_item["avg_rating"] is not None else None,
                    "position": int(val_item["position"]) if val_item["position"] is not None else None,
                    "value": str(val_item.get("value", "")),
                    "form_sequence": form_str,
                    "source_file": pf.name
                })

        table = pa.Table.from_pylist(rows)
        dest_p = self.silver_dir / "silver_match_pregame_forms.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("silver_match_pregame_forms construido: %d registros en %s", len(rows), dest_p)
        return {"table": "silver_match_pregame_forms", "rows": len(rows), "path": str(dest_p)}

    def build_silver_matches(self) -> Dict[str, Any]:
        """
        Construye silver_matches incorporando los 1,140 partidos de Fase 1 más el partido auditado 1932 (2025).
        Metadatos de 1932 verificados: Brighton (home_id 5) 0 - 3 Manchester United (away_id 14), resultado 'A'.
        """
        con = duckdb.connect(str(self.db_path), read_only=True)
        try:
            df = con.execute("SELECT * FROM matches ORDER BY match_id").fetchdf()
        finally:
            con.close()

        # Registro verificado de partido 1932
        m1932_record = {
            "match_id": 1932,
            "match_date": None,  # No disponible en eventos RAW, no se fabrica sintéticamente
            "match_name": "Brighton & Hove Albion vs. Manchester United",
            "match_short_name": "BHA vs. MAN",
            "home_team_id": 5,
            "home_team_name": "Brighton & Hove Albion",
            "home_team_abbr": "BHA",
            "away_team_id": 14,
            "away_team_name": "Manchester United",
            "away_team_abbr": "MAN",
            "home_score": 0,
            "away_score": 3,
            "status": "completed",
            "status_state": "post",
            "status_detail": "FT",
            "attendance": None,
            "venue_name": None,
            "venue_city": None,
            "resultado_1x2": "A",
            "total_goles": 3,
            "diferencia_goles": -3,
            "season": 2025
        }

        # Convertir a pyarrow table
        existing_table = pa.Table.from_pandas(df)
        new_row_table = pa.Table.from_pylist([m1932_record], schema=existing_table.schema)
        combined_table = pa.concat_tables([existing_table, new_row_table])

        dest_p = self.silver_dir / "silver_matches.parquet"
        self._write_parquet_atomic(combined_table, dest_p)
        logger.info("silver_matches construido: %d registros en %s", len(combined_table), dest_p)
        return {"table": "silver_matches", "rows": len(combined_table), "path": str(dest_p)}

    # =========================================================================
    # 3. CAPA GOLD: CONSTRUCCIÓN Y TRANSFORMACIONES ANALÍTICAS
    # =========================================================================

    def build_gold_player_performance_summary(self) -> Dict[str, Any]:
        """
        Construye gold_player_performance_summary agrupando métricas avanzadas por jugador y equipo.
        Une silver_player_match_stats con silver_players y teams.
        """
        con = duckdb.connect()
        try:
            con.execute(f"CREATE TABLE silver_pms AS SELECT * FROM read_parquet('{self.silver_dir}/silver_player_match_stats.parquet')")
            con.execute(f"CREATE TABLE silver_pl AS SELECT * FROM read_parquet('{self.silver_dir}/silver_players.parquet')")
            con.execute(f"CREATE TABLE teams_dim AS SELECT * FROM read_parquet('{self.processed_dir}/teams.parquet')")

            query = """
            SELECT
                pms.player_id,
                COALESCE(pl.display_name, pl.short_name, 'Desconocido') AS player_name,
                pms.team_id,
                COALESCE(t.team_name, 'Club ID ' || pms.team_id) AS team_name,
                COUNT(DISTINCT pms.match_id) AS matches_analyzed,
                SUM(COALESCE(pms.minutes_played, 0)) AS total_minutes,
                SUM(COALESCE(pms.goals, 0)) AS total_goals,
                SUM(COALESCE(pms.assists, 0)) AS total_assists,
                SUM(COALESCE(pms.shots_total, 0)) AS total_shots,
                SUM(COALESCE(pms.shots_on_target, 0)) AS total_shots_on_target,
                ROUND(SUM(COALESCE(pms.expected_goals, 0.0)), 2) AS total_xg,
                ROUND(SUM(COALESCE(pms.expected_assists, 0.0)), 2) AS total_xa,
                SUM(COALESCE(pms.passes_total, 0)) AS total_passes,
                SUM(COALESCE(pms.passes_accurate, 0)) AS total_passes_accurate,
                ROUND(AVG(NULLIF(pms.rating, 0.0)), 2) AS avg_rating,
                'Muestra Auditada EPL (1-4 partidos)' AS coverage_scope
            FROM silver_pms pms
            LEFT JOIN silver_pl pl ON pms.player_id = pl.player_id
            LEFT JOIN teams_dim t ON pms.team_id = t.team_id
            GROUP BY pms.player_id, pl.display_name, pl.short_name, pms.team_id, t.team_name
            ORDER BY total_goals DESC, total_xg DESC, total_minutes DESC
            """
            gold_df = con.execute(query).fetchdf()
        finally:
            con.close()

        table = pa.Table.from_pandas(gold_df)
        dest_p = self.gold_dir / "gold_player_performance_summary.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("gold_player_performance_summary construido: %d filas en %s", len(gold_df), dest_p)
        return {"table": "gold_player_performance_summary", "rows": len(gold_df), "path": str(dest_p)}

    def build_gold_match_deep_analytics(self) -> Dict[str, Any]:
        """
        Construye gold_match_deep_analytics uniendo métricas colectivas, disparos y momentum para los 4 partidos auditados.
        """
        con = duckdb.connect()
        try:
            con.execute(f"CREATE TABLE silver_m AS SELECT * FROM read_parquet('{self.silver_dir}/silver_matches.parquet')")
            con.execute(f"CREATE TABLE silver_tms AS SELECT * FROM read_parquet('{self.silver_dir}/silver_team_match_stats.parquet')")
            con.execute(f"CREATE TABLE silver_sht AS SELECT * FROM read_parquet('{self.silver_dir}/silver_match_shots.parquet')")
            con.execute(f"CREATE TABLE silver_mom AS SELECT * FROM read_parquet('{self.silver_dir}/silver_match_momentum.parquet')")

            query = """
            WITH shots_agg AS (
                SELECT
                    match_id,
                    COUNT(*) AS shots_recorded_count,
                    ROUND(SUM(COALESCE(xg, 0.0)), 2) AS total_shots_xg
                FROM silver_sht
                GROUP BY match_id
            ),
            momentum_agg AS (
                SELECT
                    match_id,
                    COUNT(*) AS momentum_observations,
                    ROUND(AVG(value), 2) AS avg_momentum_index
                FROM silver_mom
                GROUP BY match_id
            ),
            home_tms AS (
                SELECT * FROM silver_tms WHERE team_id IN (SELECT home_team_id FROM silver_m WHERE silver_m.match_id = silver_tms.match_id)
            ),
            away_tms AS (
                SELECT * FROM silver_tms WHERE team_id IN (SELECT away_team_id FROM silver_m WHERE silver_m.match_id = silver_tms.match_id)
            )
            SELECT
                m.match_id,
                m.season,
                m.home_team_id,
                m.home_team_name,
                m.away_team_id,
                m.away_team_name,
                m.home_score,
                m.away_score,
                m.resultado_1x2,
                h.possession_pct AS home_possession_pct,
                a.possession_pct AS away_possession_pct,
                h.shots AS home_shots,
                a.shots AS away_shots,
                h.shots_on_target AS home_shots_on_target,
                a.shots_on_target AS away_shots_on_target,
                ROUND(h.expected_goals, 2) AS home_xg,
                ROUND(a.expected_goals, 2) AS away_xg,
                COALESCE(sa.shots_recorded_count, 0) AS advanced_shots_recorded,
                COALESCE(ma.momentum_observations, 0) AS momentum_observations,
                ma.avg_momentum_index,
                'Analítica Profunda Auditada (4 partidos EPL)' AS coverage_tier
            FROM silver_m m
            JOIN home_tms h ON m.match_id = h.match_id
            JOIN away_tms a ON m.match_id = a.match_id
            LEFT JOIN shots_agg sa ON m.match_id = sa.match_id
            LEFT JOIN momentum_agg ma ON m.match_id = ma.match_id
            ORDER BY m.season, m.match_id
            """
            gold_df = con.execute(query).fetchdf()
        finally:
            con.close()

        table = pa.Table.from_pandas(gold_df)
        dest_p = self.gold_dir / "gold_match_deep_analytics.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("gold_match_deep_analytics construido: %d filas en %s", len(gold_df), dest_p)
        return {"table": "gold_match_deep_analytics", "rows": len(gold_df), "path": str(dest_p)}

    def build_gold_tactical_lineups_events(self) -> Dict[str, Any]:
        """
        Construye gold_tactical_lineups_events integrando alineaciones titulares con eventos clave (goles, tarjetas, cambios).
        """
        con = duckdb.connect()
        try:
            con.execute(f"CREATE TABLE silver_match_lineups AS SELECT * FROM read_parquet('{self.silver_dir}/silver_match_lineups.parquet')")
            con.execute(f"CREATE TABLE silver_evt AS SELECT * FROM read_parquet('{self.silver_dir}/silver_match_events.parquet')")
            con.execute(f"CREATE TABLE silver_pl AS SELECT * FROM read_parquet('{self.silver_dir}/silver_players.parquet')")
            con.execute(f"CREATE TABLE teams_dim AS SELECT * FROM read_parquet('{self.processed_dir}/teams.parquet')")

            query = """
            WITH goals_agg AS (
                SELECT match_id, player_id, COUNT(*) AS goals_scored
                FROM silver_evt
                WHERE event_type = 'goal' AND player_id IS NOT NULL
                GROUP BY match_id, player_id
            ),
            cards_agg AS (
                SELECT
                    match_id, player_id,
                    COUNT(CASE WHEN event_type = 'card' THEN 1 END) AS yellow_cards,
                    COUNT(CASE WHEN event_type = 'red_card' THEN 1 END) AS red_cards
                FROM silver_evt
                WHERE player_id IS NOT NULL
                GROUP BY match_id, player_id
            ),
            subs_out AS (
                SELECT match_id, player_id, MIN(event_time) AS sub_out_minute
                FROM silver_evt
                WHERE event_type = 'substitution' AND player_id IS NOT NULL
                GROUP BY match_id, player_id
            ),
            subs_in AS (
                SELECT match_id, secondary_player_id AS player_id, MIN(event_time) AS sub_in_minute
                FROM silver_evt
                WHERE event_type = 'substitution' AND secondary_player_id IS NOT NULL
                GROUP BY match_id, secondary_player_id
            )
            SELECT
                lin.match_id,
                lin.team_id,
                COALESCE(t.team_name, 'Club ' || lin.team_id) AS team_name,
                lin.player_id,
                COALESCE(pl.display_name, pl.short_name, 'Jugador ' || lin.player_id) AS player_name,
                lin.is_starter,
                lin.position,
                lin.formation_position,
                lin.jersey_number,
                COALESCE(g.goals_scored, 0) AS goals_scored,
                COALESCE(c.yellow_cards, 0) AS yellow_cards,
                COALESCE(c.red_cards, 0) AS red_cards,
                (so.sub_out_minute IS NOT NULL) AS was_subbed_out,
                so.sub_out_minute,
                (si.sub_in_minute IS NOT NULL) AS was_subbed_in,
                si.sub_in_minute,
                'Alineaciones y Táctica Auditada (4 partidos EPL)' AS coverage_scope
            FROM silver_match_lineups lin
            LEFT JOIN silver_pl pl ON lin.player_id = pl.player_id
            LEFT JOIN teams_dim t ON lin.team_id = t.team_id
            LEFT JOIN goals_agg g ON lin.match_id = g.match_id AND lin.player_id = g.player_id
            LEFT JOIN cards_agg c ON lin.match_id = c.match_id AND lin.player_id = c.player_id
            LEFT JOIN subs_out so ON lin.match_id = so.match_id AND lin.player_id = so.player_id
            LEFT JOIN subs_in si ON lin.match_id = si.match_id AND lin.player_id = si.player_id
            ORDER BY lin.match_id, lin.team_id, lin.is_starter DESC, lin.jersey_number
            """
            gold_df = con.execute(query).fetchdf()
        finally:
            con.close()

        table = pa.Table.from_pandas(gold_df)
        dest_p = self.gold_dir / "gold_tactical_lineups_events.parquet"
        self._write_parquet_atomic(table, dest_p)
        logger.info("gold_tactical_lineups_events construido: %d filas en %s", len(gold_df), dest_p)
        return {"table": "gold_tactical_lineups_events", "rows": len(gold_df), "path": str(dest_p)}

    # =========================================================================
    # 4. REGISTRO EN DUCKDB (ISOLATION-SAFE)
    # =========================================================================

    def register_lakehouse_tables(self) -> Dict[str, Any]:
        """
        Registra todas las tablas SILVER y GOLD en DuckDB mediante CREATE OR REPLACE TABLE.
        Garantiza que matches, matches_features, standings, teams, teams_clustered NO sean modificadas.
        """
        con = duckdb.connect(str(self.db_path), read_only=False)
        registered_tables = {}
        try:
            # 1. Registrar tablas Silver
            silver_files = sorted(self.silver_dir.glob("*.parquet"))
            for sf in silver_files:
                tbl_name = sf.stem  # ej. silver_players
                con.execute(f"CREATE OR REPLACE TABLE {tbl_name} AS SELECT * FROM read_parquet('{sf}')")
                cnt = con.execute(f"SELECT COUNT(*) FROM {tbl_name}").fetchone()[0]
                registered_tables[tbl_name] = cnt

            # 2. Registrar tablas Gold
            gold_files = sorted(self.gold_dir.glob("*.parquet"))
            for gf in gold_files:
                tbl_name = gf.stem  # ej. gold_player_performance_summary
                con.execute(f"CREATE OR REPLACE TABLE {tbl_name} AS SELECT * FROM read_parquet('{gf}')")
                cnt = con.execute(f"SELECT COUNT(*) FROM {tbl_name}").fetchone()[0]
                registered_tables[tbl_name] = cnt

        finally:
            con.close()

        logger.info("Tablas registradas en DuckDB con éxito: %s", registered_tables)
        return registered_tables

    # =========================================================================
    # 5. EJECUCIÓN INTEGRAL COORDINADA
    # =========================================================================

    def run_full_pipeline(self) -> Dict[str, Any]:
        """Ejecuta el ciclo coordinado completo de construcción y registro."""
        start_time = datetime.now()
        logger.info("Iniciando ejecución coordinada del Lakehouse Ampliado (Fase 2.2)...")

        # 1. Integridad previa
        pre_integrity = self.verify_original_lakehouse_integrity()
        if not pre_integrity["is_valid"]:
            raise RuntimeError(f"Lakehouse previo en estado inválido: {pre_integrity['discrepancies']}")

        # 2. Construir Capa Silver
        silver_results = {}
        silver_results["silver_players"] = self.build_silver_players()
        silver_results["silver_team_rosters"] = self.build_silver_team_rosters()
        silver_results["silver_team_match_stats"] = self.build_silver_team_match_stats()
        silver_results["silver_match_events"] = self.build_silver_match_events()
        silver_results["silver_match_lineups"] = self.build_silver_match_lineups()
        silver_results["silver_player_match_stats"] = self.build_silver_player_match_stats()
        silver_results["silver_match_shots"] = self.build_silver_match_shots()
        silver_results["silver_match_momentum"] = self.build_silver_match_momentum()
        silver_results["silver_match_best_players"] = self.build_silver_match_best_players()
        silver_results["silver_match_pregame_forms"] = self.build_silver_match_pregame_forms()
        silver_results["silver_matches"] = self.build_silver_matches()

        # 3. Construir Capa Gold
        gold_results = {}
        gold_results["gold_player_performance_summary"] = self.build_gold_player_performance_summary()
        gold_results["gold_match_deep_analytics"] = self.build_gold_match_deep_analytics()
        gold_results["gold_tactical_lineups_events"] = self.build_gold_tactical_lineups_events()

        # 4. Registrar en DuckDB
        duckdb_registered = self.register_lakehouse_tables()

        # 5. Integridad posterior
        post_integrity = self.verify_original_lakehouse_integrity()
        if not post_integrity["is_valid"]:
            raise RuntimeError(f"El Lakehouse original sufrió alteraciones: {post_integrity['discrepancies']}")

        elapsed = (datetime.now() - start_time).total_seconds()
        logger.info("Ciclo coordinado completado exitosamente en %.2f segundos.", elapsed)

        return {
            "status": "success",
            "duration_seconds": round(elapsed, 2),
            "completed_at": datetime.now().isoformat(),
            "silver_tables": silver_results,
            "gold_tables": gold_results,
            "registered_duckdb_counts": duckdb_registered,
            "lakehouse_integrity_before": pre_integrity,
            "lakehouse_integrity_after": post_integrity
        }
