"""
Módulo de Herramientas Analíticas del Agente Deportivo.
Proporciona funciones estructuradas para DuckDB, predicción con modelos entrenados,
perfiles de clubes (PCA + K-Means) y generación de gráficos estadísticos.
"""

import re
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
import duckdb
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Backend no interactivo para entornos de servidor
import matplotlib.pyplot as plt
import seaborn as sns

from .config import config
from src.features.prediction_schema import PREDICTION_FEATURE_COLS

# Catálogo canónico de equipos y sinónimos comunes
CANONICAL_TEAMS = {
    "arsenal": "Arsenal",
    "aston villa": "Aston Villa",
    "villa": "Aston Villa",
    "bournemouth": "Bournemouth",
    "afc bournemouth": "Bournemouth",
    "brentford": "Brentford",
    "brighton": "Brighton",
    "brighton & hove albion": "Brighton",
    "burnley": "Burnley",
    "chelsea": "Chelsea",
    "crystal palace": "Crystal Palace",
    "palace": "Crystal Palace",
    "everton": "Everton",
    "fulham": "Fulham",
    "ipswich": "Ipswich Town",
    "ipswich town": "Ipswich Town",
    "leeds": "Leeds United",
    "leeds united": "Leeds United",
    "leicester": "Leicester City",
    "leicester city": "Leicester City",
    "liverpool": "Liverpool",
    "luton": "Luton Town",
    "luton town": "Luton Town",
    "man city": "Manchester City",
    "manchester city": "Manchester City",
    "city": "Manchester City",
    "man utd": "Manchester United",
    "man united": "Manchester United",
    "manchester united": "Manchester United",
    "united": "Manchester United",
    "newcastle": "Newcastle United",
    "newcastle united": "Newcastle United",
    "nottingham": "Nottingham Forest",
    "nottingham forest": "Nottingham Forest",
    "forest": "Nottingham Forest",
    "sheffield": "Sheffield United",
    "sheffield utd": "Sheffield United",
    "sheffield united": "Sheffield United",
    "southampton": "Southampton",
    "tottenham": "Tottenham Hotspur",
    "tottenham hotspur": "Tottenham Hotspur",
    "spurs": "Tottenham Hotspur",
    "west ham": "West Ham United",
    "west ham united": "West Ham United",
    "wolves": "Wolverhampton Wanderers",
    "wolverhampton": "Wolverhampton Wanderers",
    "wolverhampton wanderers": "Wolverhampton Wanderers"
}

FEATURE_COLS = list(PREDICTION_FEATURE_COLS)

CLASSES = ["Empate", "Local", "Visita"]


def resolve_team_name(name: str) -> Optional[str]:
    """Resuelve un nombre informal de club a su nomenclatura canónica."""
    cleaned = name.strip().lower()
    if cleaned in CANONICAL_TEAMS:
        return CANONICAL_TEAMS[cleaned]
    # Búsqueda por subcadena
    for alias, canonical in CANONICAL_TEAMS.items():
        if alias in cleaned or cleaned in alias:
            return canonical
    return None


def _clean_val(v: Any) -> Any:
    """Convierte tipos especiales de DuckDB/Numpy/Pandas a tipos nativos de Python conformes con JSON estándar (RFC 8259)."""
    if v is None:
        return None
    try:
        import math
        if isinstance(v, (float, np.floating)):
            if math.isnan(v) or math.isinf(v):
                return None
            return float(v)
    except Exception:
        pass
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, dict):
        return {k: _clean_val(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean_val(item) for item in v]
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if str(v) == "NaT" or str(v) == "nan":
        return None
    return v


def _clean_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Limpia registros de DuckDB para garantizar serialización JSON sin NaN ni NaT."""
    return [{k: _clean_val(v) for k, v in row.items()} for row in records]


def query_duckdb(sql_query: str) -> Dict[str, Any]:
    """
    Ejecuta una consulta SQL en modo de solo lectura sobre el Lakehouse DuckDB.
    Bloquea sentencias DDL/DML destructivas y limita los registros devueltos.

    Tablas disponibles en el Lakehouse:
    - Fase 1 (Originales):
        * matches (1,140 partidos de temporadas 2022 a 2024)
        * matches_features (1,140 filas de características rodantes)
        * teams (24 clubes de Premier League)
        * standings (clasificaciones oficiales)
        * teams_clustered (perfiles de clústeres K-Means/PCA)
    - Capa SILVER (Fase 2.2 Ampliada):
        * silver_players (301 jugadores únicos con datos demográficos)
        * silver_team_rosters (172 asignaciones oficiales de plantilla)
        * silver_team_match_stats (8 registros de métricas colectivas)
        * silver_match_events (59 eventos cronológicos de partido)
        * silver_match_lineups (160 alineaciones oficiales y táctica)
        * silver_player_match_stats (160 evaluaciones individuales con 56 métricas)
        * silver_match_shots (23 registros espaciales de disparos y xG)
        * silver_match_momentum (92 minutos de presión y flujo ofensivo)
        * silver_match_best_players (14 calificaciones y MVP)
        * silver_match_pregame_forms (2 rachas y forma previa)
        * silver_matches (1,141 partidos incluyendo partido 1932 de 2025)
    - Capa GOLD (Consumo Analítico):
        * gold_player_performance_summary (rendimiento individual agrupado)
        * gold_match_deep_analytics (tablero unificado de partido)
        * gold_tactical_lineups_events (alineaciones cruzadas con eventos)
    """
    # Validación de seguridad: solo lectura, sin DDL/DML, sin acceso a archivos externos ni extensiones
    forbidden_exact = [
        "insert", "update", "delete", "drop", "truncate", "alter",
        "create", "attach", "detach", "copy", "export", "pragma",
        "install", "load", "checkpoint", "vacuum"
    ]
    forbidden_patterns = [
        "read_parquet", "read_csv", "read_json", "scan_parquet",
        "parquet_scan", "httpfs", "glob("
    ]

    query_lower = sql_query.lower()
    for kw in forbidden_exact:
        if re.search(rf"\b{kw}\b", query_lower):
            return {
                "status": "error",
                "message": f"Operación no permitida: el comando '{kw.upper()}' está estrictamente restringido por política de seguridad del Lakehouse. Solo se permiten consultas de lectura (SELECT) sobre las tablas registradas.",
                "sql_query": sql_query
            }

    for pat in forbidden_patterns:
        if pat in query_lower:
            return {
                "status": "error",
                "message": f"Operación no permitida: la función '{pat}' está restringida para evitar acceso no controlado a archivos fuera del Lakehouse.",
                "sql_query": sql_query
            }

    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        # Limitar a 50 filas si no incluye LIMIT
        executed_query = sql_query.strip()
        if not re.search(r"\blimit\b", query_lower):
            executed_query = f"{executed_query.rstrip(';')} LIMIT 50"

        df = con.execute(executed_query).fetchdf()
        con.close()

        # Convertir timestamps a ISO strings y sanitizar NaNs
        raw_records = df.to_dict(orient="records")
        clean_rows = _clean_records(raw_records)

        return {
            "status": "success",
            "sql_query": executed_query,
            "row_count": len(df),
            "columns": list(df.columns),
            "rows": clean_rows
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Error ejecutando SQL: {str(e)}",
            "sql_query": sql_query
        }


def predict_match(home_team: str, away_team: str, model_type: str = "champion") -> Dict[str, Any]:
    """
    Ejecuta una predicción deportiva 1X2 utilizando los modelos supervisados entrenados.
    Calcula probabilidades para Local, Empate y Visita, y explica los factores determinantes.
    
    Args:
        home_team: Nombre del equipo local.
        away_team: Nombre del equipo visitante.
        model_type: Modelo predictivo ('champion' por defecto: Regresión Logística Balanceada).
    """
    c_home = resolve_team_name(home_team)
    c_away = resolve_team_name(away_team)

    if not c_home or not c_away:
        return {
            "status": "error",
            "message": f"No se reconocen los nombres de los equipos. Local detectado: '{c_home}', Visita detectado: '{c_away}'."
        }

    if c_home == c_away:
        return {
            "status": "error",
            "message": f"Un equipo no puede jugar contra sí mismo ({c_home})."
        }

    # Modelo operativo exclusivo: Regresión Logística Multinomial Balanceada (Campeón)
    model_file = config.models_dir / "logistic_regression_balanced.joblib"
    model_name = "Regresión Logística Multinomial Balanceada (Campeón)"

    if not model_file.exists():
        return {"status": "error", "message": f"Archivo de modelo no encontrado: {model_file}"}

    model = joblib.load(model_file)

    # Extraer las últimas características registradas en el Lakehouse para ambos clubes
    con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)

    # Métricas más recientes jugando de local para c_home
    home_stats = con.execute(f"""
        SELECT home_pts_ult5, home_gf_ult5, home_ga_ult5, home_gd_ult5, home_games_tracked,
               home_cum_pts, home_cum_gf, home_cum_ga, home_cum_pj, home_cum_ppg, home_rest_days,
               home_home_ppg_ult5, home_home_gd_ult5, home_elo_pre
        FROM matches_features
        WHERE home_team_name = '{c_home}'
        ORDER BY match_date DESC
        LIMIT 1
    """).fetchall()

    # Métricas más recientes jugando de visitante para c_away
    away_stats = con.execute(f"""
        SELECT away_pts_ult5, away_gf_ult5, away_ga_ult5, away_gd_ult5, away_games_tracked,
               away_cum_pts, away_cum_gf, away_cum_ga, away_cum_pj, away_cum_ppg, away_rest_days,
               away_away_ppg_ult5, away_away_gd_ult5, away_elo_pre
        FROM matches_features
        WHERE away_team_name = '{c_away}'
        ORDER BY match_date DESC
        LIMIT 1
    """).fetchall()
    # Últimos enfrentamientos directos, desde la perspectiva del próximo local.
    h2h_rows = con.execute("""
        SELECT home_team_name, away_team_name, home_score, away_score
        FROM matches
        WHERE (home_team_name = ? AND away_team_name = ?)
           OR (home_team_name = ? AND away_team_name = ?)
        ORDER BY match_date DESC, match_id DESC
        LIMIT 5
    """, [c_home, c_away, c_away, c_home]).fetchall()
    con.close()

    if not home_stats or not away_stats:
        return {
            "status": "error",
            "message": f"No se encontraron suficientes datos históricos recientes para {c_home} o {c_away}."
        }

    h = home_stats[0]
    a = away_stats[0]

    # Construir el vector de 26 variables pre-partido
    h_pts_5, h_gf_5, h_ga_5, h_gd_5, h_tracked = h[0], h[1], h[2], h[3], h[4]
    h_pts_cum, h_gf_cum, h_ga_cum, h_pj_cum, h_ppg_cum, h_rest = h[5], h[6], h[7], h[8], h[9], h[10]

    a_pts_5, a_gf_5, a_ga_5, a_gd_5, a_tracked = a[0], a[1], a[2], a[3], a[4]
    a_pts_cum, a_gf_cum, a_ga_cum, a_pj_cum, a_ppg_cum, a_rest = a[5], a[6], a[7], a[8], a[9], a[10]
    h_venue_ppg, h_venue_gd, h_elo = h[11], h[12], h[13]
    a_venue_ppg, a_venue_gd, a_elo = a[11], a[12], a[13]

    diff_pts_5 = h_pts_5 - a_pts_5
    diff_gd_5 = h_gd_5 - a_gd_5
    diff_ppg_cum = h_ppg_cum - a_ppg_cum
    diff_rest = h_rest - a_rest
    h2h_points, h2h_gd = [], []
    for h2h_home, h2h_away, h2h_home_score, h2h_away_score in h2h_rows:
        if h2h_home_score is None or h2h_away_score is None:
            continue
        home_is_target = h2h_home == c_home
        target_score = h2h_home_score if home_is_target else h2h_away_score
        opponent_score = h2h_away_score if home_is_target else h2h_home_score
        h2h_points.append(3 if target_score > opponent_score else 1 if target_score == opponent_score else 0)
        h2h_gd.append(target_score - opponent_score)
    h2h_games = len(h2h_points)
    h2h_ppg = round(sum(h2h_points) / h2h_games, 3) if h2h_games else 0.0
    h2h_goal_diff = sum(h2h_gd)

    feature_dict = {
        "home_pts_ult5": h_pts_5,
        "home_gf_ult5": h_gf_5,
        "home_ga_ult5": h_ga_5,
        "home_gd_ult5": h_gd_5,
        "home_games_tracked": h_tracked,
        "away_pts_ult5": a_pts_5,
        "away_gf_ult5": a_gf_5,
        "away_ga_ult5": a_ga_5,
        "away_gd_ult5": a_gd_5,
        "away_games_tracked": a_tracked,
        "diff_pts_ult5": diff_pts_5,
        "diff_gd_ult5": diff_gd_5,
        "home_cum_pts": h_pts_cum,
        "home_cum_gf": h_gf_cum,
        "home_cum_ga": h_ga_cum,
        "home_cum_pj": h_pj_cum,
        "home_cum_ppg": h_ppg_cum,
        "away_cum_pts": a_pts_cum,
        "away_cum_gf": a_gf_cum,
        "away_cum_ga": a_ga_cum,
        "away_cum_pj": a_pj_cum,
        "away_cum_ppg": a_ppg_cum,
        "diff_cum_ppg": diff_ppg_cum,
        "home_home_ppg_ult5": h_venue_ppg,
        "away_away_ppg_ult5": a_venue_ppg,
        "diff_venue_ppg_ult5": h_venue_ppg - a_venue_ppg,
        "home_home_gd_ult5": h_venue_gd,
        "away_away_gd_ult5": a_venue_gd,
        "diff_venue_gd_ult5": h_venue_gd - a_venue_gd,
        "h2h_home_games_tracked": h2h_games,
        "h2h_home_ppg_ult5": h2h_ppg,
        "h2h_home_gd_ult5": h2h_goal_diff,
        "home_elo_pre": h_elo,
        "away_elo_pre": a_elo,
        "elo_diff_pre": h_elo - a_elo,
        "home_rest_days": h_rest,
        "away_rest_days": a_rest,
        "diff_rest_days": diff_rest
    }

    X_pred = pd.DataFrame([{name: feature_dict[name] for name in FEATURE_COLS}])

    # Inferencia
    y_proba = model.predict_proba(X_pred)[0]
    classes_order = list(model.classes_)  # ['Empate', 'Local', 'Visita']

    prob_dict = {
        cls_name: round(float(y_proba[classes_order.index(cls_name)]), 4)
        for cls_name in ["Local", "Empate", "Visita"]
    }

    pred_class = max(prob_dict, key=prob_dict.get)

    # Explicación analítica de factores determinantes
    factors = []
    if diff_ppg_cum > 0.4:
        factors.append(f"Ventaja acumulada de temporada a favor de {c_home} (+{diff_ppg_cum:.2f} pts por partido).")
    elif diff_ppg_cum < -0.4:
        factors.append(f"Ventaja acumulada de temporada a favor de {c_away} ({-diff_ppg_cum:.2f} pts por partido más).")
    else:
        factors.append("Rendimiento acumulado de temporada muy parejo entre ambos clubes.")

    if diff_pts_5 >= 4:
        factors.append(f"{c_home} llega en mejor racha reciente (+{diff_pts_5} puntos en los últimos 5 partidos).")
    elif diff_pts_5 <= -4:
        factors.append(f"{c_away} llega en mejor racha reciente ({-diff_pts_5} puntos más en últimos 5 partidos).")

    if abs(diff_ppg_cum) < 0.2 and abs(diff_pts_5) <= 2:
        factors.append("Alta paridad en forma reciente y acumulada, lo que eleva la probabilidad estimada de Empate.")

    return {
        "status": "success",
        "home_team": c_home,
        "away_team": c_away,
        "modelo_utilizado": model_name,
        "probabilidades": prob_dict,
        "prediccion_estimada": pred_class,
        "confianza_maxima": prob_dict[pred_class],
        "factores_clave": factors,
        "metricas_prepartido": {
            "home_ppg_acumulado": round(h_ppg_cum, 2),
            "away_ppg_acumulado": round(a_ppg_cum, 2),
            "home_pts_ult5": h_pts_5,
            "away_pts_ult5": a_pts_5,
            "diferencial_puntos_ult5": diff_pts_5
        },
        "advertencia_metodologica": "Las probabilidades son estimaciones, no certezas. Como la interfaz no recibe fecha de fixture, los días de descanso proceden del último contexto histórico disponible; para una predicción operativa se debe proporcionar y calcular la fecha real del partido."
    }


def get_team_profile(team_name: str, season: Optional[int] = None) -> Dict[str, Any]:
    """
    Recupera el perfil taxonómico y analítico de un club (asignación de Clúster K-Means y PCA).
    """
    canonical = resolve_team_name(team_name)
    if not canonical:
        return {"status": "error", "message": f"No se reconoce el club '{team_name}'."}

    con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
    season_filter = f"AND season = {season}" if season else ""

    query = f"""
        SELECT team_name, season, puntos, goles_favor, goles_contra, diferencia_goles,
               victorias, empates, derrotas, cluster, cluster_name as etiqueta_cluster
        FROM teams_clustered
        WHERE team_name = '{canonical}' {season_filter}
        ORDER BY season DESC
    """
    raw_rows = con.execute(query).fetchdf().to_dict(orient="records")
    con.close()
    rows = _clean_records(raw_rows)

    if not rows:
        return {"status": "error", "message": f"No se encontraron registros de clúster para {canonical}."}

    return {
        "status": "success",
        "team_name": canonical,
        "perfiles_por_temporada": rows,
        "ultimo_perfil": rows[0]
    }


def get_standings(season: int = 2024) -> Dict[str, Any]:
    """
    Devuelve la tabla general de posiciones de la Premier League para una temporada específica.
    """
    con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
    query = f"""
        SELECT team_name, puntos, victorias, empates, derrotas, goles_favor, goles_contra,
               diferencia_goles, cluster, cluster_name as etiqueta_cluster
        FROM teams_clustered
        WHERE season = {season}
        ORDER BY puntos DESC, diferencia_goles DESC
    """
    raw_rows = con.execute(query).fetchdf().to_dict(orient="records")
    con.close()
    rows = _clean_records(raw_rows)

    if not rows:
        return {"status": "error", "message": f"No hay datos para la temporada {season}."}

    return {
        "status": "success",
        "season": season,
        "tabla": rows
    }


def generate_chart(chart_type: str, sql_query: str, title: str, output_filename: str) -> Dict[str, Any]:
    """
    Genera una visualización estadística (barras, dispersión, línea) y la almacena en disco.
    """
    res = query_duckdb(sql_query)
    if res["status"] != "success":
        return res

    df = pd.DataFrame(res["rows"])
    if df.empty:
        return {"status": "error", "message": "La consulta no devolvió datos para graficar."}

    # Asegurar extensión png
    filename = output_filename if output_filename.endswith(".png") else f"{output_filename}.png"
    out_path = config.reports_dir / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    cols = df.columns

    try:
        if chart_type == "bar":
            x_col, y_col = cols[0], cols[1]
            sns.barplot(data=df, x=x_col, y=y_col, ax=ax, palette="Blues_d")
            plt.xticks(rotation=45, ha="right")
        elif chart_type == "scatter":
            x_col, y_col = cols[0], cols[1]
            hue_col = cols[2] if len(cols) > 2 else None
            sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax, s=80)
        elif chart_type == "line":
            x_col, y_col = cols[0], cols[1]
            sns.lineplot(data=df, x=x_col, y=y_col, ax=ax, marker="o")
            plt.xticks(rotation=45, ha="right")
        else:
            plt.close(fig)
            return {"status": "error", "message": f"Tipo de gráfico '{chart_type}' no soportado (use 'bar', 'scatter', 'line')."}

        ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
        plt.tight_layout()
        fig.savefig(out_path, dpi=200)
        plt.close(fig)

        return {
            "status": "success",
            "chart_type": chart_type,
            "title": title,
            "output_path": str(out_path),
            "rows_plotted": len(df)
        }
    except Exception as e:
        plt.close(fig)
        return {"status": "error", "message": f"Error generando gráfico: {str(e)}"}


# ===========================================================================
# Herramientas Especializadas Fase 3: Lakehouse Ampliado (Silver y Gold)
# ===========================================================================

def get_player_profile(player_name: Optional[str] = None, player_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Obtiene el perfil biográfico y deportivo oficial de un jugador desde la capa SILVER.
    
    Args:
        player_name: Nombre o apellido del jugador (búsqueda insensible a mayúsculas).
        player_id: Identificador numérico único del jugador en BALLDONTLIE.
    """
    if not player_name and player_id is None:
        return {
            "status": "error",
            "message": "Debe proporcionar al menos un nombre ('player_name') o identificador ('player_id')."
        }

    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        where_clauses = []
        params = []

        if player_id is not None:
            where_clauses.append("p.player_id = ?")
            params.append(int(player_id))
        if player_name:
            where_clauses.append("(p.display_name ILIKE ? OR (p.first_name || ' ' || p.last_name) ILIKE ?)")
            params.extend([f"%{player_name.strip()}%", f"%{player_name.strip()}%"])

        query = f"""
            SELECT p.player_id, p.display_name, p.first_name, p.last_name, p.date_of_birth, p.age,
                   p.height, p.weight, p.citizenship, p.preferred_foot,
                   r.position, r.jersey_number, t.team_name, r.season
            FROM silver_players p
            LEFT JOIN silver_team_rosters r ON p.player_id = r.player_id
            LEFT JOIN teams t ON r.team_id = t.team_id
            WHERE {" AND ".join(where_clauses)}
            ORDER BY r.season DESC NULLS LAST
            LIMIT 10
        """
        raw_rows = con.execute(query, params).fetchdf().to_dict(orient="records")
        con.close()

        if not raw_rows:
            return {
                "status": "not_found",
                "message": f"No se encontró ningún jugador registrado con los criterios: name='{player_name}', id={player_id}."
            }

        # Consolidar registros para agrupar clubes y temporadas
        players_map: Dict[int, Dict[str, Any]] = {}
        for row in raw_rows:
            pid = row["player_id"]
            if pid not in players_map:
                players_map[pid] = {
                    "player_id": pid,
                    "display_name": row["display_name"],
                    "first_name": row["first_name"],
                    "last_name": row["last_name"],
                    "date_of_birth": _clean_val(row["date_of_birth"]),
                    "age": _clean_val(row["age"]),
                    "height": row["height"],
                    "weight": row["weight"],
                    "citizenship": row["citizenship"],
                    "preferred_foot": row["preferred_foot"],
                    "last_recorded_position": row["position"],
                    "last_recorded_jersey": _clean_val(row["jersey_number"]),
                    "last_recorded_team": row["team_name"],
                    "last_recorded_season": _clean_val(row["season"]),
                    "current_position": row["position"],  # Alias histórico retrocompatible
                    "current_jersey": _clean_val(row["jersey_number"]),
                    "current_team": row["team_name"],
                    "roster_records": []
                }
            if row["team_name"] and row["season"]:
                players_map[pid]["roster_records"].append({
                    "season": _clean_val(row["season"]),
                    "team": row["team_name"],
                    "jersey": _clean_val(row["jersey_number"]),
                    "position": row["position"]
                })

        return {
            "status": "success",
            "total_found": len(players_map),
            "players": list(players_map.values()),
            "coverage_notice": "Aviso de Cobertura: El club, dorsal y posición corresponden al último registro histórico en las plantillas auditadas del Lakehouse (temporadas 2022 a 2025). No constituyen una fuente de transferencias en tiempo real."
        }
    except Exception as e:
        return {"status": "error", "message": f"Error consultando perfil de jugador: {str(e)}"}


def get_player_advanced_stats(player_name: Optional[str] = None, player_id: Optional[int] = None, match_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Consulta métricas avanzadas de rendimiento individual (xG, xA, disparos, pases, rating).
    Si se especifica match_id, retorna las estadísticas del partido; si no, retorna el acumulado analizado (GOLD).
    
    Args:
        player_name: Nombre o apellido del jugador.
        player_id: Identificador único del jugador.
        match_id: Identificador opcional de un partido específico.
    """
    if not player_name and player_id is None:
        return {
            "status": "error",
            "message": "Debe especificar 'player_name' o 'player_id'."
        }

    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        if match_id is not None:
            where_clauses = ["s.match_id = ?"]
            params: List[Any] = [int(match_id)]
            if player_id is not None:
                where_clauses.append("s.player_id = ?")
                params.append(int(player_id))
            if player_name:
                where_clauses.append("(p.display_name ILIKE ? OR (p.first_name || ' ' || p.last_name) ILIKE ?)")
                params.extend([f"%{player_name.strip()}%", f"%{player_name.strip()}%"])

            query = f"""
                SELECT s.match_id, m.match_date, m.home_team_name || ' vs ' || m.away_team_name as match_name,
                       s.player_id, p.display_name as player_name, t.team_name,
                       s.minutes_played, s.shirt_number, s.lineup_position, s.was_substitute,
                       s.goals, s.assists, s.shots_total, s.shots_on_target, s.expected_goals, s.expected_assists,
                       s.passes_total, s.passes_accurate, s.key_passes, s.tackles, s.duels_won,
                       COALESCE(b.rating, s.rating) as rating, b.is_man_of_match
                FROM silver_player_match_stats s
                JOIN silver_players p ON s.player_id = p.player_id
                JOIN silver_matches m ON s.match_id = m.match_id
                LEFT JOIN teams t ON s.team_id = t.team_id
                LEFT JOIN silver_match_best_players b ON s.match_id = b.match_id AND s.player_id = b.player_id
                WHERE {" AND ".join(where_clauses)}
            """
            rows = _clean_records(con.execute(query, params).fetchdf().to_dict(orient="records"))
            con.close()

            return {
                "status": "success",
                "scope": f"partido_individual_{match_id}",
                "total_records": len(rows),
                "data": rows,
                "coverage_notice": "Aviso Metodológico: Estadísticas individuales del partido auditado en el Lakehouse."
            }
        else:
            where_clauses = []
            params = []
            if player_id is not None:
                where_clauses.append("player_id = ?")
                params.append(int(player_id))
            if player_name:
                where_clauses.append("player_name ILIKE ?")
                params.append(f"%{player_name.strip()}%")

            query = f"""
                SELECT player_id, player_name, team_id, team_name, matches_analyzed,
                       total_minutes, total_goals, total_assists, total_shots, total_shots_on_target,
                       total_xg, total_xa, total_passes, total_passes_accurate, avg_rating, coverage_scope
                FROM gold_player_performance_summary
                WHERE {" AND ".join(where_clauses)}
            """
            rows = _clean_records(con.execute(query, params).fetchdf().to_dict(orient="records"))
            con.close()

            return {
                "status": "success",
                "scope": "resumen_acumulado_gold",
                "total_records": len(rows),
                "data": rows,
                "coverage_notice": "Aviso de Cobertura: Métricas derivadas de la muestra auditada de partidos analizados (Fase 2.1). No representan totales acumulados de temporada completa."
            }
    except Exception as e:
        return {"status": "error", "message": f"Error consultando estadísticas avanzadas: {str(e)}"}


def get_player_roster_history(player_name: Optional[str] = None, player_id: Optional[int] = None, team_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Consulta el historial de inscripciones y plantillas oficiales de un jugador o plantilla de un club.
    
    Args:
        player_name: Nombre o apellido del jugador.
        player_id: Identificador numérico del jugador.
        team_name: Nombre del club (ej. 'Arsenal', 'Manchester United').
    """
    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        where_clauses = []
        params: List[Any] = []

        if player_id is not None:
            where_clauses.append("r.player_id = ?")
            params.append(int(player_id))
        if player_name:
            where_clauses.append("(p.display_name ILIKE ? OR (p.first_name || ' ' || p.last_name) ILIKE ?)")
            params.extend([f"%{player_name.strip()}%", f"%{player_name.strip()}%"])
        if team_name:
            c_team = resolve_team_name(team_name) or team_name
            where_clauses.append("t.team_name ILIKE ?")
            params.append(f"%{c_team}%")

        if not where_clauses:
            con.close()
            return {"status": "error", "message": "Debe especificar al menos 'player_name', 'player_id' o 'team_name'."}

        query = f"""
            SELECT r.season, t.team_name, p.player_id, p.display_name as player_name,
                   r.jersey_number, r.position, r.position_abbreviation, r.is_active
            FROM silver_team_rosters r
            JOIN silver_players p ON r.player_id = p.player_id
            JOIN teams t ON r.team_id = t.team_id
            WHERE {" AND ".join(where_clauses)}
            ORDER BY r.season DESC, r.jersey_number ASC
        """
        rows = _clean_records(con.execute(query, params).fetchdf().to_dict(orient="records"))
        con.close()

        return {
            "status": "success",
            "total_records": len(rows),
            "roster_history": rows,
            "coverage_notice": "Historial de plantillas oficiales auditadas en Fase 2 (Arsenal 2022-2023, Bournemouth 2024, Brighton 2025, Man United 2025)."
        }
    except Exception as e:
        return {"status": "error", "message": f"Error consultando historial de plantillas: {str(e)}"}


def get_match_summary(match_id: int) -> Dict[str, Any]:
    """
    Obtiene la ficha técnica oficial y resumen de un partido de Premier League.
    
    Args:
        match_id: Identificador numérico del partido.
    """
    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        query = """
            SELECT match_id, match_date, match_name, season,
                   home_team_name, away_team_name, home_score, away_score,
                   resultado_1x2, total_goles, diferencia_goles,
                   venue_name, venue_city, attendance, status
            FROM silver_matches
            WHERE match_id = ?
        """
        raw = con.execute(query, [int(match_id)]).fetchdf().to_dict(orient="records")
        if not raw:
            con.close()
            return {"status": "not_found", "message": f"No se encontró el partido con ID {match_id} en el Lakehouse."}

        match_info = _clean_records(raw)[0]

        # Verificar si cuenta con analítica profunda
        deep_chk = con.execute("SELECT home_xg, away_xg, home_possession_pct, away_possession_pct FROM gold_match_deep_analytics WHERE match_id = ?", [int(match_id)]).fetchdf().to_dict(orient="records")
        con.close()

        has_deep = len(deep_chk) > 0
        deep_data = _clean_records(deep_chk)[0] if has_deep else None

        return {
            "status": "success",
            "match_id": int(match_id),
            "match": match_info,
            "has_deep_analytics": has_deep,
            "quick_metrics": deep_data
        }
    except Exception as e:
        return {"status": "error", "message": f"Error obteniendo resumen del partido: {str(e)}"}


def get_match_deep_analytics(match_id: int) -> Dict[str, Any]:
    """
    Consulta la analítica profunda unificada (Capa GOLD) para un partido auditado.
    Incluye posesión, tiros, xG acumulado, observaciones de momentum y nivel de cobertura.
    
    Args:
        match_id: Identificador del partido (auditoría disponible: 6590, 8141, 371, 1932).
    """
    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        query = "SELECT * FROM gold_match_deep_analytics WHERE match_id = ?"
        raw = con.execute(query, [int(match_id)]).fetchdf().to_dict(orient="records")
        con.close()

        if not raw:
            return {
                "status": "not_found",
                "message": f"El partido {match_id} no cuenta con registro en gold_match_deep_analytics. Los 4 partidos auditados con analítica profunda son: 6590 (2022), 8141 (2023), 371 (2024) y 1932 (2025)."
            }

        data = _clean_records(raw)[0]
        return {
            "status": "success",
            "match_id": int(match_id),
            "deep_analytics": data,
            "coverage_tier": data.get("coverage_tier")
        }
    except Exception as e:
        return {"status": "error", "message": f"Error consultando analítica profunda: {str(e)}"}


def get_match_shot_map(match_id: int) -> Dict[str, Any]:
    """
    Obtiene el mapa espacial y métricas de disparos (xG, xGOT, coordenadas X/Y) de un partido.
    
    Args:
        match_id: Identificador numérico del partido.
    """
    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        query = """
            SELECT s.id as shot_id, s.match_id, s.time_minute, s.added_time,
                   p.display_name as player_name, s.is_home, s.shot_type,
                   s.situation, s.body_part, s.goal_type, s.xg, s.xgot,
                   s.player_x, s.player_y, s.goal_mouth_x, s.goal_mouth_y
            FROM silver_match_shots s
            LEFT JOIN silver_players p ON s.player_id = p.player_id
            WHERE s.match_id = ?
            ORDER BY s.time_minute ASC, s.time_seconds ASC NULLS LAST
        """
        raw = con.execute(query, [int(match_id)]).fetchdf().to_dict(orient="records")
        con.close()

        if not raw:
            return {
                "status": "not_found",
                "message": f"No hay registros espaciales de disparos para el partido {match_id}. El mapa de disparos está auditado para el partido 1932."
            }

        shots = _clean_records(raw)
        total_xg = sum(s["xg"] for s in shots if s["xg"] is not None)
        goals = sum(1 for s in shots if s.get("goal_type") is not None)

        return {
            "status": "success",
            "match_id": int(match_id),
            "total_shots": len(shots),
            "total_goals_recorded": goals,
            "total_xg": round(total_xg, 4),
            "shots": shots
        }
    except Exception as e:
        return {"status": "error", "message": f"Error consultando mapa de disparos: {str(e)}"}


def get_match_momentum(match_id: int) -> Dict[str, Any]:
    """
    Obtiene la serie temporal de presión ofensiva y momentum minuto a minuto de un partido.
    
    Args:
        match_id: Identificador del partido.
    """
    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        query = """
            SELECT minute, value
            FROM silver_match_momentum
            WHERE match_id = ?
            ORDER BY minute ASC, seq_id ASC
        """
        raw = con.execute(query, [int(match_id)]).fetchdf().to_dict(orient="records")
        con.close()

        if not raw:
            return {
                "status": "not_found",
                "message": f"No hay registros de momentum para el partido {match_id}. La serie de momentum está auditada para el partido 1932."
            }

        momentum_points = _clean_records(raw)
        values = [p["value"] for p in momentum_points if p["value"] is not None]
        avg_val = sum(values) / len(values) if values else 0.0

        home_dominant = sum(1 for v in values if v > 0)
        away_dominant = sum(1 for v in values if v < 0)

        return {
            "status": "success",
            "match_id": int(match_id),
            "total_observations": len(momentum_points),
            "average_momentum": round(avg_val, 2),
            "home_dominant_minutes": home_dominant,
            "away_dominant_minutes": away_dominant,
            "momentum_series": momentum_points
        }
    except Exception as e:
        return {"status": "error", "message": f"Error consultando momentum del partido: {str(e)}"}


def get_match_events(match_id: int, event_type: Optional[str] = None) -> Dict[str, Any]:
    """
    Obtiene la cronología detallada de eventos de un partido (goles, tarjetas, sustituciones).
    
    Args:
        match_id: Identificador numérico del partido.
        event_type: Filtro opcional por tipo de evento ('goal', 'card', 'substitution', etc.).
    """
    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        where_clauses = ["e.match_id = ?"]
        params: List[Any] = [int(match_id)]

        if event_type:
            where_clauses.append("e.event_type ILIKE ?")
            params.append(f"%{event_type.strip()}%")

        query = f"""
            SELECT e.event_id, e.event_time, e.period, e.event_type,
                   t.team_name, p1.display_name as player_name,
                   p2.display_name as secondary_player_name,
                   e.goal_type, e.is_own_goal
            FROM silver_match_events e
            LEFT JOIN teams t ON e.team_id = t.team_id
            LEFT JOIN silver_players p1 ON e.player_id = p1.player_id
            LEFT JOIN silver_players p2 ON e.secondary_player_id = p2.player_id
            WHERE {" AND ".join(where_clauses)}
            ORDER BY e.event_time ASC, e.event_id ASC
        """
        raw = con.execute(query, params).fetchdf().to_dict(orient="records")
        con.close()

        if not raw:
            return {
                "status": "not_found",
                "message": f"No se encontraron eventos para el partido {match_id} (filtro '{event_type}')."
            }

        return {
            "status": "success",
            "match_id": int(match_id),
            "total_events": len(raw),
            "events": _clean_records(raw)
        }
    except Exception as e:
        return {"status": "error", "message": f"Error consultando eventos del partido: {str(e)}"}


def get_match_lineups(match_id: int, team_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Obtiene las alineaciones oficiales titulares y suplentes con dorsal, posición y goles.
    
    Args:
        match_id: Identificador del partido.
        team_name: Filtro opcional por nombre del equipo.
    """
    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        where_clauses = ["match_id = ?"]
        params: List[Any] = [int(match_id)]

        if team_name:
            c_team = resolve_team_name(team_name) or team_name
            where_clauses.append("team_name ILIKE ?")
            params.append(f"%{c_team}%")

        query = f"""
            SELECT match_id, team_id, team_name, player_id, player_name,
                   is_starter, position, formation_position, jersey_number, goals_scored
            FROM gold_tactical_lineups_events
            WHERE {" AND ".join(where_clauses)}
            ORDER BY team_name, is_starter DESC, jersey_number ASC
        """
        raw = con.execute(query, params).fetchdf().to_dict(orient="records")
        con.close()

        if not raw:
            return {
                "status": "not_found",
                "message": f"No se encontraron alineaciones registradas para el partido {match_id}."
            }

        records = _clean_records(raw)
        # Agrupar por equipo y condición de titular/suplente
        lineups_by_team: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for r in records:
            tname = r["team_name"]
            if tname not in lineups_by_team:
                lineups_by_team[tname] = {"starters": [], "substitutes": []}
            if r["is_starter"]:
                lineups_by_team[tname]["starters"].append(r)
            else:
                lineups_by_team[tname]["substitutes"].append(r)

        return {
            "status": "success",
            "match_id": int(match_id),
            "lineups": lineups_by_team
        }
    except Exception as e:
        return {"status": "error", "message": f"Error consultando alineaciones: {str(e)}"}


def get_team_match_stats(match_id: int, team_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Obtiene las estadísticas colectivas completas (posesión, tiros, pases, faltas, duelos) de un partido.
    
    Args:
        match_id: Identificador del partido.
        team_name: Filtro opcional por club.
    """
    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        where_clauses = ["s.match_id = ?"]
        params: List[Any] = [int(match_id)]

        if team_name:
            c_team = resolve_team_name(team_name) or team_name
            where_clauses.append("t.team_name ILIKE ?")
            params.append(f"%{c_team}%")

        query = f"""
            SELECT s.match_id, t.team_name, s.possession_pct, s.passes, s.pass_accuracy_pct,
                   s.shots, s.shots_on_target, s.shots_inside_box, s.expected_goals,
                   s.big_chances, s.corners, s.fouls, s.yellow_cards, s.red_cards,
                   s.tackles, s.saves
            FROM silver_team_match_stats s
            JOIN teams t ON s.team_id = t.team_id
            WHERE {" AND ".join(where_clauses)}
        """
        raw = con.execute(query, params).fetchdf().to_dict(orient="records")
        con.close()

        if not raw:
            return {
                "status": "not_found",
                "message": f"No se encontraron estadísticas de equipo para el partido {match_id}."
            }

        return {
            "status": "success",
            "match_id": int(match_id),
            "team_stats": _clean_records(raw)
        }
    except Exception as e:
        return {"status": "error", "message": f"Error consultando estadísticas de equipo: {str(e)}"}


def get_team_comparison(home_team: str, away_team: str) -> Dict[str, Any]:
    """
    Realiza una comparación analítica integral entre dos clubes de Premier League:
    perfil taxonómico de clústeres, forma reciente, métricas ofensivas/defensivas e historial directo (H2H).
    
    Args:
        home_team: Nombre del primer equipo.
        away_team: Nombre del segundo equipo.
    """
    c_home = resolve_team_name(home_team)
    c_away = resolve_team_name(away_team)

    if not c_home or not c_away:
        return {
            "status": "error",
            "message": f"No se reconocen los nombres de los clubes. Local detectado: '{c_home}', Visita: '{c_away}'."
        }

    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)

        # 1. Perfil taxonómico y clasificación más reciente
        home_prof = con.execute("SELECT season, puntos, victorias, empates, derrotas, goles_favor, goles_contra, diferencia_goles, cluster, cluster_name FROM teams_clustered WHERE team_name = ? ORDER BY season DESC LIMIT 1", [c_home]).fetchdf().to_dict(orient="records")
        away_prof = con.execute("SELECT season, puntos, victorias, empates, derrotas, goles_favor, goles_contra, diferencia_goles, cluster, cluster_name FROM teams_clustered WHERE team_name = ? ORDER BY season DESC LIMIT 1", [c_away]).fetchdf().to_dict(orient="records")

        # 2. Historial directo (H2H) en el Lakehouse
        h2h_query = """
            SELECT count(*) as total_encuentros,
                   sum(case when home_team_name = ? and home_score > away_score then 1
                            when away_team_name = ? and away_score > home_score then 1 else 0 end) as victorias_local,
                   sum(case when home_team_name = ? and home_score > away_score then 1
                            when away_team_name = ? and away_score > home_score then 1 else 0 end) as victorias_visita,
                   sum(case when home_score = away_score then 1 else 0 end) as empates
            FROM matches
            WHERE (home_team_name = ? AND away_team_name = ?)
               OR (home_team_name = ? AND away_team_name = ?)
        """
        h2h_raw = con.execute(h2h_query, [c_home, c_home, c_away, c_away, c_home, c_away, c_away, c_home]).fetchdf().to_dict(orient="records")

        # 3. Forma reciente (últimos 5 partidos) desde matches_features
        f_home = con.execute("SELECT home_pts_ult5, home_gf_ult5, home_ga_ult5, home_gd_ult5, home_cum_ppg, home_rest_days FROM matches_features WHERE home_team_name = ? ORDER BY match_date DESC LIMIT 1", [c_home]).fetchdf().to_dict(orient="records")
        f_away = con.execute("SELECT away_pts_ult5, away_gf_ult5, away_ga_ult5, away_gd_ult5, away_cum_ppg, away_rest_days FROM matches_features WHERE away_team_name = ? ORDER BY match_date DESC LIMIT 1", [c_away]).fetchdf().to_dict(orient="records")
        con.close()

        return {
            "status": "success",
            "teams": {"home": c_home, "away": c_away},
            "perfil_local": _clean_records(home_prof)[0] if home_prof else None,
            "perfil_visita": _clean_records(away_prof)[0] if away_prof else None,
            "forma_reciente": {
                "local": _clean_records(f_home)[0] if f_home else None,
                "visita": _clean_records(f_away)[0] if f_away else None
            },
            "historial_directo": _clean_records(h2h_raw)[0] if h2h_raw else None
        }
    except Exception as e:
        return {"status": "error", "message": f"Error en comparación de equipos: {str(e)}"}


def get_top_performers(metric: str = "goals", limit: int = 5) -> Dict[str, Any]:
    """
    Obtiene el ranking de jugadores más destacados según una métrica avanzada en los partidos analizados (GOLD).
    
    Args:
        metric: Métrica a ordenar ('goals', 'assists', 'shots', 'shots_on_target', 'xg', 'xa', 'passes', 'rating').
        limit: Cantidad de jugadores a devolver (entre 1 y 20, default 5).
    """
    metric_col_map = {
        "goals": "total_goals",
        "assists": "total_assists",
        "shots": "total_shots",
        "shots_on_target": "total_shots_on_target",
        "xg": "total_xg",
        "xa": "total_xa",
        "passes": "total_passes",
        "rating": "avg_rating"
    }

    norm_metric = metric.strip().lower()
    if norm_metric not in metric_col_map:
        return {
            "status": "error",
            "message": f"Métrica '{metric}' no válida. Opciones permitidas: {list(metric_col_map.keys())}"
        }

    clamped_limit = max(1, min(int(limit), 20))
    target_col = metric_col_map[norm_metric]

    try:
        con = duckdb.connect(str(config.lakehouse_db_path), read_only=True)
        query = f"""
            SELECT player_name, team_name, {target_col} as valor_metrica,
                   matches_analyzed, total_minutes, total_goals, total_assists, total_xg, avg_rating
            FROM gold_player_performance_summary
            WHERE {target_col} IS NOT NULL
            ORDER BY {target_col} DESC
            LIMIT {clamped_limit}
        """
        raw = con.execute(query).fetchdf().to_dict(orient="records")
        con.close()

        return {
            "status": "success",
            "metric": norm_metric,
            "metric_column": target_col,
            "limit": clamped_limit,
            "rankings": _clean_records(raw),
            "coverage_notice": "Aviso de Cobertura: Ranking calculado exclusivamente sobre la muestra auditada de partidos analizados (Fase 2.1). No refleja totales de liga acumulados."
        }
    except Exception as e:
        return {"status": "error", "message": f"Error consultando top performers: {str(e)}"}


__all__ = [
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
]
