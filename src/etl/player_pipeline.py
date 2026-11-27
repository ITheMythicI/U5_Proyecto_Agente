"""
Orquestador del Pipeline Extendido de Ingesta RAW (Fase 2.1).
Premier League - BALLDONTLIE EPL API V2.

Responsabilidades:
1. Descubrimiento local de partidos y equipos de referencia desde DuckDB (modo solo-lectura)
   o archivos locales, SIN realizar llamadas a la API externa.
2. Matriz explícita y extensible de cobertura por endpoint y temporada:
   - confirmed: cobertura verificada completa.
   - partial: cobertura verificada solo para partidos o clubes auditados explícitos.
   - unavailable: ausencia confirmada de datos en la API para esa temporada.
   - unverified: cobertura aún no demostrada empíricamente.
3. Planificación automática restringida a coberturas confirmadas (y parciales auditadas explícitas).
4. Verificación de correspondencia entre años de temporada en DuckDB y parámetros API.
5. Coordinación de ingesta secuencial apoyada en RawIngestManager y checkpoints protegidos.
6. Verificación de integridad del Lakehouse original (5 tablas intactas, Parquet inalterados).
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import duckdb

from src.config import (
    ROOT_DIR,
    LAKEHOUSE_DB_PATH,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR
)
from src.etl.player_ingest import (
    RawIngestManager,
    EXTENDED_RAW_DIR,
    DEFAULT_CHECKPOINT_DIR,
    load_checkpoint,
    verify_page_files_integrity,
    extract_records_from_page
)
from src.schemas.player_schemas import (
    PlayerCatalogItem,
    PlayerRosterItem,
    PlayerMatchStatsItem
)
from src.schemas.match_statistics_schemas import (
    TeamMatchStatsItem,
    MatchEventItem,
    MatchLineupItem,
    MatchShotItem,
    MatchMomentumItem,
    MatchBestPlayerItem,
    MatchPregameFormItem
)

logger = logging.getLogger("PlayerPipelineOrchestrator")


class BatchValidationError(Exception):
    """Excepción lanzada cuando una o más tareas esperadas de un lote no cumplen los criterios de finalización."""
    pass


class CoverageStatus:
    """Clasificación formal de cobertura de datos por endpoint y temporada."""
    CONFIRMED = "confirmed"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"
    UNVERIFIED = "unverified"


def duckdb_season_to_api_season(duckdb_season: int) -> int:
    """
    Verifica y mapea la correspondencia entre el año de temporada en DuckDB y el parámetro API.
    
    Regla EPL / BALLDONTLIE:
    - DuckDB almacena el año de inicio de la temporada como entero (ej. 2022 para 2022-23).
    - BALLDONTLIE EPL V2 recibe el año de inicio en el parámetro season (ej. ?season=2022).
    - La correspondencia es una identidad directa 1:1 para años válidos (2000 - 2030).
    """
    if not isinstance(duckdb_season, int) or duckdb_season < 2000 or duckdb_season > 2030:
        raise ValueError(f"Año de temporada inválido en DuckDB: {duckdb_season}")
    return duckdb_season


class EndpointCoverageRegistry:
    """
    Registro explícito y extensible de cobertura técnica por endpoint y temporada.
    Permite registrar nuevas temporadas sin alterar la lógica de planificación.
    """

    def __init__(self):
        # Mapeo: (endpoint, season) -> {"status": CoverageStatus, "audited_ids": List[int]}
        self._coverage_map: Dict[Tuple[str, Optional[int]], Dict[str, Any]] = {}
        self._initialize_baseline_coverage()

    def _initialize_baseline_coverage(self):
        """Inicializa la cobertura auditada empíricamente en data/raw/api_coverage/."""
        # 1. Catálogo de jugadores (/players):
        # NOTA TÉCNICA: data/raw/api_coverage/players_catalog.json contiene únicamente una muestra
        # parcial auditada de 5 jugadores con next_cursor=101 y per_page=5. No existe evidencia de una
        # extracción paginada completa en el repositorio que alcance el final real (next_cursor=None).
        # Por tanto, su estado formal es PARTIAL (muestra auditada), no CONFIRMED.
        self.register("players", None, CoverageStatus.PARTIAL, audited_ids=[214, 4027, 6375, 583, 101])

        # 2. Plantillas (/rosters): Muestras parciales de equipos auditados
        self.register("rosters", 2022, CoverageStatus.PARTIAL, audited_ids=[2])
        self.register("rosters", 2023, CoverageStatus.PARTIAL, audited_ids=[2])
        self.register("rosters", 2024, CoverageStatus.PARTIAL, audited_ids=[1])
        self.register("rosters", 2025, CoverageStatus.PARTIAL, audited_ids=[5, 14])

        # 3. Estadísticas base de partido (player_match_stats, team_match_stats, match_lineups, match_events)
        standard_endpoints = ["player_match_stats", "team_match_stats", "match_lineups", "match_events"]
        audited_matches = {2022: [6590], 2023: [8141], 2024: [371], 2025: [1932]}

        for ep in standard_endpoints:
            for season, mids in audited_matches.items():
                self.register(ep, season, CoverageStatus.PARTIAL, audited_ids=mids)

        # 4. Métricas avanzadas (match_shots, match_momentum, match_best_players, match_pregame_forms)
        advanced_endpoints = ["match_shots", "match_momentum", "match_best_players", "match_pregame_forms"]
        for ep in advanced_endpoints:
            # Para las temporadas 2022 y 2023 no se ha ejecutado una auditoría exhaustiva sobre los 380 partidos
            # de cada temporada, ni existe documentación oficial que demuestre la ausencia de datos en todo el año.
            # Una muestra aislada no permite declarar UNAVAILABLE toda una temporada; por tanto, su estado es UNVERIFIED.
            self.register(ep, 2022, CoverageStatus.UNVERIFIED)
            self.register(ep, 2023, CoverageStatus.UNVERIFIED)
            # Para 2024 tampoco existen muestras auditadas completas (UNVERIFIED)
            self.register(ep, 2024, CoverageStatus.UNVERIFIED)
            # Para 2025 existe muestra auditada exclusivamente para el partido 1932 (PARTIAL)
            self.register(ep, 2025, CoverageStatus.PARTIAL, audited_ids=[1932])

    def register(
        self,
        endpoint: str,
        season: Optional[int],
        status: str,
        audited_ids: Optional[List[int]] = None
    ) -> None:
        """Registra o actualiza el estado de cobertura de una combinación endpoint-temporada."""
        valid_statuses = {
            CoverageStatus.CONFIRMED,
            CoverageStatus.PARTIAL,
            CoverageStatus.UNAVAILABLE,
            CoverageStatus.UNVERIFIED
        }
        if status not in valid_statuses:
            raise ValueError(f"Estado de cobertura inválido: {status}. Opciones: {valid_statuses}")

        clean_ep = endpoint.strip("/")
        self._coverage_map[(clean_ep, season)] = {
            "status": status,
            "audited_ids": sorted(list(set(audited_ids or [])))
        }

    def get_coverage(self, endpoint: str, season: Optional[int]) -> Dict[str, Any]:
        """Obtiene la cobertura registrada. Si no existe, devuelve UNVERIFIED por defecto."""
        clean_ep = endpoint.strip("/")
        return self._coverage_map.get(
            (clean_ep, season),
            {"status": CoverageStatus.UNVERIFIED, "audited_ids": []}
        )

    def export_matrix(self) -> Dict[str, Any]:
        """Exporta la matriz completa de cobertura para auditoría y visualización."""
        exported = {}
        for (ep, season), data in sorted(self._coverage_map.items(), key=lambda x: (x[0][0], x[0][1] or 0)):
            season_key = str(season) if season is not None else "all"
            if ep not in exported:
                exported[ep] = {}
            exported[ep][season_key] = data
        return exported


class ExtendedRawPipeline:
    """
    Orquestador de ingesta extendida RAW con matriz de cobertura explícita.
    Coordina tareas de descarga respetando los datos históricos existentes.
    """

    ALL_ENDPOINTS = [
        "players",
        "rosters",
        "player_match_stats",
        "team_match_stats",
        "match_lineups",
        "match_events",
        "match_shots",
        "match_momentum",
        "match_best_players",
        "match_pregame_forms",
    ]

    EXPECTED_TABLE_COUNTS = {
        "matches": 1140,
        "matches_features": 1140,
        "standings": 2,
        "teams": 24,
        "teams_clustered": 60,
    }

    def __init__(
        self,
        lakehouse_path: Optional[Path] = None,
        raw_extended_dir: Optional[Path] = None,
        ingest_manager: Optional[RawIngestManager] = None,
        coverage_registry: Optional[EndpointCoverageRegistry] = None
    ):
        self.lakehouse_path = (lakehouse_path or LAKEHOUSE_DB_PATH).resolve()
        self.raw_extended_dir = (raw_extended_dir or EXTENDED_RAW_DIR).resolve()
        self.ingest_manager = ingest_manager or RawIngestManager(
            base_dir=self.raw_extended_dir,
            checkpoint_dir=self.raw_extended_dir / "checkpoints"
        )
        self.coverage_registry = coverage_registry or EndpointCoverageRegistry()

    def verify_lakehouse_integrity(self) -> Dict[str, Any]:
        """
        Verifica que el Lakehouse original de DuckDB y los archivos procesados
        se mantengan estrictamente inalterados.
        """
        if not self.lakehouse_path.exists():
            raise FileNotFoundError(f"No se encontró la base DuckDB en {self.lakehouse_path}")

        con = duckdb.connect(str(self.lakehouse_path), read_only=True)
        counts = {}
        discrepancies = {}

        try:
            tables = [t[0] for t in con.execute("SHOW TABLES").fetchall()]
            for table, expected in self.EXPECTED_TABLE_COUNTS.items():
                if table not in tables:
                    discrepancies[table] = {"expected": expected, "found": "MISSING"}
                    continue
                actual = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                counts[table] = actual
                if actual != expected:
                    discrepancies[table] = {"expected": expected, "found": actual}
        finally:
            con.close()

        # Verificar existencia de directorios parquet originales
        original_parquets = [
            PROCESSED_DATA_DIR / "matches.parquet",
            PROCESSED_DATA_DIR / "matches_features.parquet",
            PROCESSED_DATA_DIR / "standings.parquet",
            PROCESSED_DATA_DIR / "teams.parquet",
            PROCESSED_DATA_DIR / "teams_clustered.parquet",
        ]
        parquet_status = {str(p.name): p.exists() for p in original_parquets}

        is_valid = len(discrepancies) == 0 and all(parquet_status.values())
        return {
            "is_valid": is_valid,
            "table_counts": counts,
            "discrepancies": discrepancies,
            "original_parquets_exist": parquet_status,
        }

    def discover_local_reference_data(self) -> Dict[str, Any]:
        """
        Lee de forma local y exclusivamente en solo-lectura el directorio de
        partidos, temporadas y equipos desde DuckDB o archivos locales.
        Cero llamadas a la red.
        """
        matches_list: List[Dict[str, Any]] = []
        teams_list: List[Dict[str, Any]] = []
        seasons: Set[int] = set()

        if self.lakehouse_path.exists():
            con = duckdb.connect(str(self.lakehouse_path), read_only=True)
            try:
                # Partidos
                query_matches = "SELECT match_id, season, home_team_id, away_team_id, match_date FROM matches ORDER BY season, match_id"
                rows = con.execute(query_matches).fetchall()
                for r in rows:
                    api_s = duckdb_season_to_api_season(int(r[1])) if r[1] is not None else None
                    matches_list.append({
                        "id": r[0],
                        "season": api_s,
                        "home_team_id": r[2],
                        "away_team_id": r[3],
                        "match_date": str(r[4])
                    })
                    if api_s is not None:
                        seasons.add(api_s)

                # Equipos
                query_teams = "SELECT team_id, team_name FROM teams ORDER BY team_id"
                t_rows = con.execute(query_teams).fetchall()
                for tr in t_rows:
                    teams_list.append({"id": tr[0], "name": tr[1]})
            finally:
                con.close()

        # También incorporar muestras auditadas en api_coverage (ej. partidos auditados de 2025)
        coverage_dir = RAW_DATA_DIR / "api_coverage"
        if coverage_dir.exists():
            existing_ids = {m["id"] for m in matches_list}
            for p in coverage_dir.glob("match_*.json"):
                parts = p.stem.split("_")
                if len(parts) >= 3 and parts[-1].isdigit():
                    m_id = int(parts[-1])
                    m_season = int(parts[-2]) if parts[-2].isdigit() else None
                    if m_id not in existing_ids:
                        existing_ids.add(m_id)
                        matches_list.append({
                            "id": m_id,
                            "season": m_season,
                            "home_team_id": None,
                            "away_team_id": None,
                            "match_date": None
                        })
                        if m_season is not None:
                            seasons.add(m_season)

        return {
            "total_matches": len(matches_list),
            "total_teams": len(teams_list),
            "seasons": sorted(list(seasons)),
            "matches": matches_list,
            "teams": teams_list,
        }

    def build_execution_inventory(
        self,
        endpoints: Optional[List[str]] = None,
        seasons: Optional[List[int]] = None,
        limit_matches: Optional[int] = None,
        include_partial_audited: bool = True
    ) -> Dict[str, Any]:
        """
        Construye el inventario exhaustivo de tareas aplicando la matriz de cobertura:
        - Solo incluye combinaciones con cobertura CONFIRMED de manera automática.
        - Las combinaciones PARTIAL se incluyen ÚNICAMENTE para sus entidades auditadas
          explícitas si include_partial_audited=True.
        - Las combinaciones UNAVAILABLE y UNVERIFIED son estrictamente excluidas de la planificación.
        """
        target_endpoints = endpoints or self.ALL_ENDPOINTS
        ref_data = self.discover_local_reference_data()
        all_matches = ref_data["matches"]
        all_teams = ref_data["teams"]

        if seasons:
            all_matches = [m for m in all_matches if m.get("season") in seasons]

        if limit_matches:
            all_matches = all_matches[:limit_matches]

        task_catalog: List[Dict[str, Any]] = []
        coverage_summary = {
            "confirmed_tasks": 0,
            "partial_audited_tasks": 0,
            "skipped_unavailable": 0,
            "skipped_unverified": 0
        }

        # 1. Catálogo de jugadores (/players)
        if "players" in target_endpoints:
            cov = self.coverage_registry.get_coverage("players", None)
            status = cov["status"]
            if status == CoverageStatus.CONFIRMED:
                task_catalog.append({
                    "task_id": "players_catalog",
                    "endpoint": "players",
                    "category": "catalog",
                    "coverage_status": status,
                    "params": {"per_page": 100}
                })
                coverage_summary["confirmed_tasks"] += 1
            elif status == CoverageStatus.PARTIAL and include_partial_audited:
                # NOTA TÉCNICA AUDITADA:
                # Los IDs (214, 4027, 6375, 583, 101) son evidencia empírica documental de la muestra auditada
                # en data/raw/api_coverage/players_catalog.json, NO parámetros de filtrado HTTP.
                # El endpoint /players en BALLDONTLIE EPL V2 no admite player_ids[] como filtro.
                # Los parámetros válidos de consulta son exclusivamente paginación (?per_page=100) y cursor.
                task_catalog.append({
                    "task_id": "players_catalog_audited_sample",
                    "endpoint": "players",
                    "category": "catalog",
                    "coverage_status": status,
                    "audited_evidence": {
                        "source": "data/raw/api_coverage/players_catalog.json",
                        "sample_count": len(cov.get("audited_ids", [])),
                        "sample_cursor": 101
                    },
                    "params": {"per_page": 100}
                })
                coverage_summary["partial_audited_tasks"] += 1
            elif status == CoverageStatus.UNAVAILABLE:
                coverage_summary["skipped_unavailable"] += 1
            else:
                coverage_summary["skipped_unverified"] += 1

        # 2. Plantillas por equipo y temporada (/rosters)
        if "rosters" in target_endpoints:
            target_seasons = seasons or ref_data["seasons"] or [2022, 2023, 2024]
            for s in target_seasons:
                cov = self.coverage_registry.get_coverage("rosters", s)
                status = cov["status"]

                if status == CoverageStatus.CONFIRMED:
                    for t in all_teams:
                        task_catalog.append({
                            "task_id": f"roster_s{s}_t{t['id']}",
                            "endpoint": "rosters",
                            "category": "rosters",
                            "season": s,
                            "team_id": t["id"],
                            "coverage_status": status,
                            "params": {"team_id": t["id"], "season": s, "per_page": 100}
                        })
                        coverage_summary["confirmed_tasks"] += 1
                elif status == CoverageStatus.PARTIAL and include_partial_audited:
                    for tid in cov["audited_ids"]:
                        task_catalog.append({
                            "task_id": f"roster_s{s}_t{tid}",
                            "endpoint": "rosters",
                            "category": "rosters",
                            "season": s,
                            "team_id": tid,
                            "coverage_status": status,
                            "params": {"team_id": tid, "season": s, "per_page": 100}
                        })
                        coverage_summary["partial_audited_tasks"] += 1
                elif status == CoverageStatus.UNAVAILABLE:
                    coverage_summary["skipped_unavailable"] += len(all_teams)
                else:
                    coverage_summary["skipped_unverified"] += len(all_teams)

        # 3. Endpoints por partido
        match_endpoints = [
            ep for ep in target_endpoints
            if ep not in ("players", "rosters") and ep in self.ALL_ENDPOINTS
        ]

        for ep in match_endpoints:
            is_advanced = ep in ("match_shots", "match_momentum", "match_best_players", "match_pregame_forms")
            category = "advanced_match" if is_advanced else "match_stats"

            # Agrupar partidos por temporada para evaluar cobertura
            matches_by_season: Dict[int, List[Dict[str, Any]]] = {}
            for m in all_matches:
                s = m.get("season", 0)
                matches_by_season.setdefault(s, []).append(m)

            for s, s_matches in matches_by_season.items():
                cov = self.coverage_registry.get_coverage(ep, s)
                status = cov["status"]

                if status == CoverageStatus.CONFIRMED:
                    for m in s_matches:
                        mid = m["id"]
                        task_catalog.append({
                            "task_id": f"{ep}_s{s}_m{mid}",
                            "endpoint": ep,
                            "category": category,
                            "season": s,
                            "match_id": mid,
                            "coverage_status": status,
                            "params": {"match_ids[]": mid, "per_page": 100}
                        })
                        coverage_summary["confirmed_tasks"] += 1
                elif status == CoverageStatus.PARTIAL and include_partial_audited:
                    for m in s_matches:
                        mid = m["id"]
                        if mid in cov["audited_ids"]:
                            task_catalog.append({
                                "task_id": f"{ep}_s{s}_m{mid}",
                                "endpoint": ep,
                                "category": category,
                                "season": s,
                                "match_id": mid,
                                "coverage_status": status,
                                "params": {"match_ids[]": mid, "per_page": 100}
                            })
                            coverage_summary["partial_audited_tasks"] += 1
                elif status == CoverageStatus.UNAVAILABLE:
                    coverage_summary["skipped_unavailable"] += len(s_matches)
                else:
                    coverage_summary["skipped_unverified"] += len(s_matches)

        # Evaluar estado de cada tarea contra los checkpoints existentes
        inventory_by_endpoint: Dict[str, Dict[str, int]] = {}
        task_details = []

        for item in task_catalog:
            ep = item["endpoint"]
            tid = item["task_id"]
            chk_path = self.ingest_manager._get_checkpoint_path(ep)
            chk_data = load_checkpoint(chk_path)
            state = chk_data.get("tasks", {}).get(tid, {})
            task_status = state.get("status", "pending")

            item["status"] = task_status
            item["pages_downloaded"] = state.get("pages_downloaded", 0)
            item["total_records"] = state.get("total_records", 0)
            task_details.append(item)

            if ep not in inventory_by_endpoint:
                inventory_by_endpoint[ep] = {"total": 0, "pending": 0, "in_progress": 0, "completed": 0, "error": 0}

            inventory_by_endpoint[ep]["total"] += 1
            inventory_by_endpoint[ep][task_status] = inventory_by_endpoint[ep].get(task_status, 0) + 1

        total_tasks = len(task_details)
        completed_tasks = sum(1 for t in task_details if t["status"] == "completed")
        pending_tasks = sum(1 for t in task_details if t["status"] == "pending")

        return {
            "total_tasks": total_tasks,
            "completed_tasks": completed_tasks,
            "pending_tasks": pending_tasks,
            "coverage_summary": coverage_summary,
            "by_endpoint": inventory_by_endpoint,
            "tasks": task_details
        }

    def run_extended_ingest(
        self,
        endpoints: Optional[List[str]] = None,
        seasons: Optional[List[int]] = None,
        limit_matches: Optional[int] = None,
        include_partial_audited: bool = True,
        max_pages: Optional[int] = None,
        max_pages_by_endpoint: Optional[Dict[str, int]] = None,
        dry_run: bool = True
    ) -> Dict[str, Any]:
        """
        Ejecuta o simula la ingesta del inventario planificado.
        Si dry_run=True, no ejecuta ninguna petición externa y retorna el plan.
        Permite limitar páginas de forma global (max_pages) o individualmente por endpoint (max_pages_by_endpoint).
        """
        plan = self.build_execution_inventory(
            endpoints=endpoints,
            seasons=seasons,
            limit_matches=limit_matches,
            include_partial_audited=include_partial_audited
        )

        if dry_run:
            logger.info("Modo DRY-RUN activo. Tareas planificadas: %s (completadas: %s, pendientes: %s).",
                        plan["total_tasks"], plan["completed_tasks"], plan["pending_tasks"])
            return {
                "dry_run": True,
                "summary": {
                    "total_tasks": plan["total_tasks"],
                    "completed_tasks": plan["completed_tasks"],
                    "pending_tasks": plan["pending_tasks"],
                },
                "coverage_summary": plan["coverage_summary"],
                "by_endpoint": plan["by_endpoint"]
            }

        # Ejecución controlada estrictamente secuencial
        results = []
        for task in plan["tasks"]:
            if task["status"] == "completed":
                continue

            ep = task["endpoint"]
            params = task["params"]
            tid = task["task_id"]

            task_max_pages = max_pages
            if max_pages_by_endpoint and ep in max_pages_by_endpoint:
                task_max_pages = max_pages_by_endpoint[ep]

            res = self.ingest_manager.ingest_paginated_endpoint(
                endpoint=ep,
                params=params,
                task_id=tid,
                max_pages=task_max_pages
            )
            results.append(res)

        return {
            "dry_run": False,
            "executed_tasks": len(results),
            "results": results
        }

    def validate_batch_completion(
        self,
        expected_task_ids: List[str],
        allowed_partial_task_ids: Optional[List[str]] = None,
        raise_on_error: bool = True
    ) -> Dict[str, Any]:
        """
        Valida la finalización del lote distinguiendo entre consultas exploratorias parciales y descargas completas.

        Criterios de aceptación por tipo de tarea:
        1. Consulta Exploratoria Parcial (players / allowed_partial_task_ids):
           - Se acepta una extracción exploratoria parcial de 1 página (max_pages=1).
           - Sus archivos de página registrados deben ser íntegros en disco y no vacíos.
           - Validación Pydantic V2 estricta de todos los registros contra PlayerCatalogItem.
           - El cursor activo devuelto por la API debe conservarse correctamente en checkpoint y en archivo.
           - Se clasifica explícitamente como 'exploratory_partial', NUNCA como catálogo completo.
        2. Plantillas por equipo/temporada (rosters) y tareas completas:
           - Deben tener estado estrictamente 'completed'.
           - Deben tener next_cursor == None en checkpoint y en la última página física en disco.
           - Validación física de todas las páginas registradas.
           - Validación Pydantic V2 estricta contra PlayerRosterItem.
           - Se clasifica explícitamente como 'complete'.
        3. El resultado distingue de forma inequívoca entre consultas exploratorias parciales y plantillas completas.
        """
        errors: List[str] = []
        partial_details: Dict[str, Any] = {}
        complete_details: Dict[str, Any] = {}

        partial_set = set(allowed_partial_task_ids) if allowed_partial_task_ids is not None else {"players_catalog_audited_sample"}

        # 1. Integridad de DuckDB y Parquet originales
        lake_check = self.verify_lakehouse_integrity()
        if not lake_check.get("is_valid", False):
            errors.append(f"Corrupción en tablas DuckDB o Parquet originales: {lake_check.get('discrepancies')}")

        # 2. Cargar todos los checkpoints en ingest_manager.checkpoint_dir
        chk_dir = self.ingest_manager.checkpoint_dir
        loaded_tasks: Dict[str, Tuple[Dict[str, Any], Path]] = {}
        if chk_dir.exists():
            for chk_file in sorted(chk_dir.glob("checkpoint_*.json")):
                try:
                    with open(chk_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    for tid, tstate in data.get("tasks", {}).items():
                        loaded_tasks[tid] = (tstate, chk_file)
                except Exception as exc:
                    errors.append(f"Error leyendo checkpoint {chk_file.name}: {exc}")

        # 3. Validar exhaustivamente cada tarea esperada del lote
        for tid in expected_task_ids:
            if tid not in loaded_tasks:
                errors.append(f"Tarea esperada '{tid}' AUSENTE de los checkpoints registrados.")
                continue

            tstate, chk_file = loaded_tasks[tid]
            status = tstate.get("status")
            is_allowed_partial = tid in partial_set

            # --- CASO A: Tarea exploratoria parcial permitida (players) ---
            if is_allowed_partial:
                if status in ("error", "pending"):
                    errors.append(
                        f"Tarea exploratoria '{tid}' tiene estado no admisible '{status}' en {chk_file.name}."
                    )
                    continue

                page_files = tstate.get("page_files", [])
                pages_downloaded = tstate.get("pages_downloaded", 0)
                if pages_downloaded <= 0 or len(page_files) != pages_downloaded:
                    errors.append(
                        f"Tarea exploratoria '{tid}' presenta discrepancia de conteo: pages_downloaded={pages_downloaded} "
                        f"pero se registraron {len(page_files)} rutas en page_files."
                    )
                    continue

                is_valid, valid_files = verify_page_files_integrity(page_files)
                if not is_valid or len(valid_files) != pages_downloaded:
                    errors.append(
                        f"Tarea exploratoria '{tid}' contiene archivos de página faltantes o corruptos en disco."
                    )
                    continue

                # Validación Pydantic V2 de todos los registros de la página
                last_page_path = Path(page_files[-1])
                try:
                    with open(last_page_path, "r", encoding="utf-8") as pf:
                        page_json = json.load(pf)
                    page_records = extract_records_from_page(page_json)
                    for rec in page_records:
                        PlayerCatalogItem.model_validate(rec)
                except Exception as exc:
                    errors.append(f"Fallo de validación Pydantic en tarea exploratoria '{tid}': {exc}")
                    continue

                meta = page_json.get("meta") or {}
                file_cursor = meta.get("next_cursor")
                chk_cursor = tstate.get("next_cursor")

                # El cursor activo devuelto por la API debe conservarse correctamente
                if file_cursor is not None and chk_cursor != file_cursor:
                    errors.append(
                        f"Tarea exploratoria '{tid}' no conservó correctamente el cursor activo: "
                        f"archivo={file_cursor}, checkpoint={chk_cursor}."
                    )
                    continue

                # Clasificación inequívoca: NUNCA marcar como catálogo completo si tiene cursor activo o es exploratoria
                if file_cursor is not None:
                    classification = "exploratory_partial"
                    desc = f"Consulta exploratoria parcial ({pages_downloaded} pág, {len(page_records)} reg, cursor activo {file_cursor} preservado)"
                else:
                    classification = "complete"
                    desc = f"Catálogo completado en {pages_downloaded} pág ({len(page_records)} reg, cursor nulo)"

                partial_details[tid] = {
                    "endpoint": tstate.get("endpoint"),
                    "status": status,
                    "classification": classification,
                    "description": desc,
                    "pages_downloaded": pages_downloaded,
                    "total_records": tstate.get("total_records", len(page_records)),
                    "active_cursor": file_cursor,
                    "last_page_file": str(last_page_path),
                    "checkpoint": chk_file.name
                }

            # --- CASO B: Plantillas completas (rosters) y tareas exhaustivas ---
            else:
                if status != "completed":
                    errors.append(
                        f"Tarea '{tid}' tiene estado '{status}' en {chk_file.name} (se requiere estrictamente 'completed')."
                    )
                    continue

                chk_cursor = tstate.get("next_cursor")
                if chk_cursor is not None:
                    errors.append(
                        f"Tarea '{tid}' tiene next_cursor activo ({chk_cursor}) en checkpoint {chk_file.name}. "
                        "No debe aprobarse como completa mientras el cursor esté activo."
                    )

                page_files = tstate.get("page_files", [])
                pages_downloaded = tstate.get("pages_downloaded", 0)
                if pages_downloaded <= 0 or len(page_files) != pages_downloaded:
                    errors.append(
                        f"Tarea '{tid}' presenta discrepancia de conteo: pages_downloaded={pages_downloaded} "
                        f"pero se registraron {len(page_files)} rutas en page_files."
                    )
                    continue

                is_valid, valid_files = verify_page_files_integrity(page_files)
                if not is_valid or len(valid_files) != pages_downloaded:
                    errors.append(
                        f"Tarea '{tid}' contiene archivos de página faltantes, vacíos o corruptos en disco."
                    )
                    continue

                last_page_path = Path(page_files[-1])
                try:
                    with open(last_page_path, "r", encoding="utf-8") as pf:
                        last_page_data = json.load(pf)
                    meta = last_page_data.get("meta") or {}
                    last_page_cursor = meta.get("next_cursor")
                    if last_page_cursor is not None:
                        errors.append(
                            f"La última página física de '{tid}' ({last_page_path.name}) tiene meta.next_cursor activo ({last_page_cursor}). "
                            "No debe aprobarse como completa mientras exista un cursor no nulo en la respuesta de la API."
                        )

                    # Validación Pydantic V2 según el tipo de endpoint
                    ep_name = tstate.get("endpoint")
                    records = extract_records_from_page(last_page_data)
                    if ep_name == "rosters":
                        for rrec in records:
                            PlayerRosterItem.model_validate(rrec)
                    elif ep_name == "team_match_stats":
                        for rrec in records:
                            TeamMatchStatsItem.model_validate(rrec)
                    elif ep_name == "match_events":
                        for rrec in records:
                            MatchEventItem.model_validate(rrec)
                    elif ep_name == "match_lineups":
                        for rrec in records:
                            MatchLineupItem.model_validate(rrec)
                    elif ep_name == "player_match_stats":
                        for rrec in records:
                            PlayerMatchStatsItem.model_validate(rrec)
                    elif ep_name == "match_shots":
                        for rrec in records:
                            MatchShotItem.model_validate(rrec)
                    elif ep_name == "match_momentum":
                        for rrec in records:
                            MatchMomentumItem.model_validate(rrec)
                    elif ep_name == "match_best_players":
                        for rrec in records:
                            MatchBestPlayerItem.model_validate(rrec)
                    elif ep_name == "match_pregame_forms":
                        for rrec in records:
                            MatchPregameFormItem.model_validate(rrec)
                except Exception as exc:
                    errors.append(f"Error al inspeccionar/validar la última página física de '{tid}' ({last_page_path}): {exc}")

                complete_details[tid] = {
                    "endpoint": tstate.get("endpoint"),
                    "status": status,
                    "classification": "complete",
                    "description": f"Plantilla completa verificada ({pages_downloaded} páginas, {tstate.get('total_records', 0)} jugadores, cursor nulo)",
                    "pages_downloaded": pages_downloaded,
                    "total_records": tstate.get("total_records", 0),
                    "last_page_file": str(last_page_path),
                    "checkpoint": chk_file.name
                }

        total_validated = len(partial_details) + len(complete_details)
        is_success = len(errors) == 0 and total_validated == len(expected_task_ids)

        result_summary = {
            "is_valid": is_success,
            "expected_tasks_count": len(expected_task_ids),
            "validated_tasks_count": total_validated,
            "complete_tasks_count": len(complete_details),
            "exploratory_partial_count": len(partial_details),
            "summary": {
                "exploratory_partial_tasks": list(partial_details.keys()),
                "complete_tasks": list(complete_details.keys())
            },
            "errors": errors,
            "details": {
                "partial_tasks": partial_details,
                "complete_tasks": complete_details
            }
        }

        if not is_success and raise_on_error:
            error_summary = "Falló la validación estricta del lote:\n - " + "\n - ".join(errors)
            logger.error(error_summary)
            raise BatchValidationError(error_summary)

        return result_summary
