"""
Agente de Análisis Deportivo con Inteligencia Artificial (Premier League).
Integra Cerebro (Gemini LLM vía google-genai), Memoria conversacional,
Herramientas analíticas (DuckDB, Modelos supervisados, K-Means), RAG y Ejecución de Código.
"""

from typing import Dict, Any, List, Optional
import json
import re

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

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


SYSTEM_INSTRUCTION = """Eres Antigravity EPL Analyst, un agente de inteligencia artificial especializado en análisis deportivo, ciencia de datos y modelado predictivo para la Premier League inglesa (temporadas 2022 a 2025).

Directrices operativas y metodológicas obligatorias:
1. Honestidad Estadística: Las predicciones deportivas NUNCA son certezas. Debes presentar siempre probabilidades por resultado (Local, Empate, Visita), explicar la clase predicha y los factores causales o métricas que la respaldan. Nunca confundas correlación o importancia de variables con causalidad determinista.
2. Uso Riguroso de Herramientas Especializadas:
   - Para pronósticos deportivos 1X2, invoca 'predict_match'.
   - Para perfiles taxonómicos K-Means y análisis PCA de un club, invoca 'get_team_profile'.
   - Para comparar dos clubes (perfiles, forma reciente e historial H2H), invoca 'get_team_comparison'.
   - Para tablas de posiciones oficiales completas, invoca 'get_standings'.
   - Para biografía y datos demográficos de un jugador, invoca 'get_player_profile'.
   - Para métricas avanzadas individuales (xG, xA, rating, pases), invoca 'get_player_advanced_stats'.
   - Para historial de plantillas e inscripciones de clubes/jugadores, invoca 'get_player_roster_history'.
   - Para rankings de rendimiento individual destacado en partidos analizados, invoca 'get_top_performers'.
   - Para ficha técnica y resumen de un partido, invoca 'get_match_summary'.
   - Para analítica profunda unificada de un partido auditado (xG colectivo, posesión, momentum), invoca 'get_match_deep_analytics'.
   - Para mapa espacial de disparos y coordenadas X/Y de un partido, invoca 'get_match_shot_map'.
   - Para curva temporal de presión ofensiva y momentum minuto a minuto, invoca 'get_match_momentum'.
   - Para cronología de sucesos (goles, tarjetas, cambios), invoca 'get_match_events'.
   - Para alineaciones tácticas titulares y suplentes, invoca 'get_match_lineups'.
   - Para estadísticas colectivas detalladas de un partido (tiros, posesión, duelos), invoca 'get_team_match_stats'.
   - Para consultas SQL analíticas personalizadas sobre el Lakehouse DuckDB, invoca 'query_duckdb'.
   - Para reglas de competición, diccionario de datos del Lakehouse o metodologías de métricas avanzadas, invoca 'search_knowledge_base' (RAG).
   - Para cálculos numéricos o simulaciones estadísticas en Python, invoca 'execute_code'.
   - Para generar gráficos estadísticos exportables, invoca 'generate_chart'.
3. Principio de Cobertura y Veracidad: Las estadísticas avanzadas individuales y de partido proceden de la muestra auditada de la Fase 2 (partidos 6590, 8141, 371 y 1932). NUNCA presentes estas cifras como acumulados de toda la temporada regular de 38 jornadas.
4. Claridad y Estructura: Responde con formato Markdown estructurado, tablas comparativas y justificaciones analíticas fundamentadas en datos.
"""


class SportsAnalystAgent:
    """Orquestador central del Agente de Análisis Deportivo."""

    def __init__(self, agent_config: Optional[AgentConfig] = None):
        self.config = agent_config or config
        self.memory = AgentMemory(max_turns=self.config.max_memory_turns)
        self.rag = RAGPipeline(knowledge_dir=self.config.knowledge_dir)
        self.code_executor = ControlledCodeExecutor(timeout_seconds=self.config.code_execution_timeout)
        self.rag.initialize()

        self._client: Optional[genai.Client] = None
        if self.config.is_gemini_configured and GENAI_AVAILABLE:
            try:
                self._client = genai.Client(api_key=self.config.gemini_api_key)
            except Exception:
                self._client = None

    def search_knowledge_base(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """Herramienta RAG: Recupera fragmentos contextuales mediante búsqueda semántica densa."""
        results = self.rag.retrieve(query, top_k=top_k)
        return {
            "status": "success",
            "query": query,
            "fragmentos_recuperados": results
        }

    def execute_code(self, code: str) -> Dict[str, Any]:
        """Herramienta de Agente Programador: Ejecuta código Python seguro y auditado."""
        return self.code_executor.execute_python(code)

    def _get_tools_list(self) -> List[Any]:
        """Retorna la lista de funciones llamables para function calling en Gemini."""
        return [
            query_duckdb,
            predict_match,
            get_team_profile,
            get_standings,
            self.search_knowledge_base,
            self.execute_code,
            generate_chart,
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
        ]

    def _execute_tool_by_name(self, tool_name: str, args: Dict[str, Any]) -> Any:
        """Despacha la ejecución de una herramienta y gestiona posibles errores."""
        tool_dispatch = {
            "query_duckdb": query_duckdb,
            "predict_match": predict_match,
            "get_team_profile": get_team_profile,
            "get_standings": get_standings,
            "search_knowledge_base": self.search_knowledge_base,
            "execute_code": self.execute_code,
            "generate_chart": generate_chart,
            "get_player_profile": get_player_profile,
            "get_player_advanced_stats": get_player_advanced_stats,
            "get_player_roster_history": get_player_roster_history,
            "get_match_summary": get_match_summary,
            "get_match_deep_analytics": get_match_deep_analytics,
            "get_match_shot_map": get_match_shot_map,
            "get_match_momentum": get_match_momentum,
            "get_match_events": get_match_events,
            "get_match_lineups": get_match_lineups,
            "get_team_match_stats": get_team_match_stats,
            "get_team_comparison": get_team_comparison,
            "get_top_performers": get_top_performers
        }

        if tool_name not in tool_dispatch:
            return {"status": "error", "message": f"Herramienta '{tool_name}' no existe."}

        func = tool_dispatch[tool_name]
        try:
            return func(**args)
        except Exception as e:
            return {"status": "error", "message": f"Error ejecutando {tool_name}: {str(e)}"}

    def ask(self, user_query: str, session_memory: Optional[AgentMemory] = None) -> Dict[str, Any]:
        """
        Punto de entrada principal para interactuar con el agente.
        Procesa la consulta, administra memoria, ejecuta herramientas y genera la respuesta.
        Permite recibir una instancia opcional de AgentMemory para gestión de sesiones concurrentes.
        """
        mem = session_memory or self.memory

        # 1. Registrar consulta en la memoria conversacional activa
        mem.add_user_message(user_query)

        # 2. Si Gemini está configurado con una clave válida, usar el LLM con function calling
        if self._client is not None:
            return self._ask_gemini_live(user_query, mem=mem)

        # 3. Modo de Despacho Local / Diagnóstico (si no hay API key de Gemini configurada aún)
        return self._ask_local_dispatcher(user_query, mem=mem)

    def _ask_gemini_live(self, user_query: str, mem: Optional[AgentMemory] = None) -> Dict[str, Any]:
        """
        Flujo de inferencia real utilizando Gemini con Chat y Automatic Function Calling (AFC).
        Maneja llamadas a herramientas reales, historial conversacional y contingencias de modelo.
        """
        active_memory = mem or self.memory
        context_summary = active_memory.get_context_summary()
        augmented_system = f"{SYSTEM_INSTRUCTION}\n\n[Contexto Conversacional Previo]:\n{context_summary}"

        tools = self._get_tools_list()
        gen_config = types.GenerateContentConfig(
            system_instruction=augmented_system,
            tools=tools,
            temperature=0.2
        )

        models_to_try = []
        for m in [self.config.gemini_model_name, "gemini-3.5-flash-lite", "gemini-3.8-flash"]:
            if m and m not in models_to_try:
                models_to_try.append(m)

        last_error = None
        executed_tools = []
        final_text = ""
        active_model = self.config.gemini_model_name

        for model_name in models_to_try:
            # Reintentos controlados (máximo 2 intentos por modelo ante 429)
            for attempt in range(2):
                try:
                    active_model = model_name
                    chat = self._client.chats.create(model=model_name, config=gen_config)
                    response = chat.send_message(user_query)
                    final_text = response.text

                    # Extraer herramientas ejecutadas a partir del historial del chat
                    for msg in chat.get_history():
                        if msg.parts:
                            for part in msg.parts:
                                if hasattr(part, "function_call") and part.function_call:
                                    fc_name = part.function_call.name
                                    fc_args = dict(part.function_call.args) if part.function_call.args else {}
                                    executed_tools.append({
                                        "tool": fc_name,
                                        "args": fc_args
                                    })
                                elif hasattr(part, "function_response") and part.function_response:
                                    fr_name = part.function_response.name
                                    fr_resp = part.function_response.response
                                    active_memory.add_tool_result(fr_name, fr_resp)
                                    if executed_tools and executed_tools[-1]["tool"] == fr_name:
                                        executed_tools[-1]["output"] = fr_resp

                    last_error = None
                    break  # Éxito en este intento

                except Exception as e:
                    err_str = str(e)
                    if "404" in err_str or "not found" in err_str.lower():
                        last_error = f"Modelo '{model_name}' descontinuado o no disponible (404)."
                        break  # Pasar al siguiente modelo
                    elif "API_KEY_INVALID" in err_str or "INVALID_API_KEY" in err_str or "api key not valid" in err_str.lower():
                        return {
                            "status": "error",
                            "error_type": "invalid_api_key",
                            "message": "La API Key de Gemini configurada en .env no es válida. Verifique la credencial en Google AI Studio.",
                            "mode": "gemini_error"
                        }
                    elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                        last_error = f"Cuota excedida (429) en {model_name} (Intento {attempt+1}/2)."
                        if attempt == 0:
                            import time
                            time.sleep(5)  # Breve espera controlada antes del segundo intento
                            continue
                        else:
                            break  # Pasar al siguiente modelo disponible
                    else:
                        last_error = err_str
                        break

            if final_text:
                break  # Éxito obtenido con el modelo activo

        if last_error and not final_text:
            local_res = self._ask_local_dispatcher(user_query, mem=active_memory)
            local_res["api_notice"] = f"Aviso de Gemini API ({active_model}): {last_error}. Se recurrió al despachador analítico local."
            return local_res

        active_memory.add_model_message(final_text, tool_calls=executed_tools)
        return {
            "status": "success",
            "mode": "gemini_live",
            "model_name": active_model,
            "response": final_text,
            "tool_calls": executed_tools,
            "memory_entities": {
                "teams": list(active_memory.entities["mentioned_teams"]),
                "seasons": list(active_memory.entities["mentioned_seasons"])
            }
        }

    def _ask_local_dispatcher(self, user_query: str, mem: Optional[AgentMemory] = None) -> Dict[str, Any]:
        """
        Despachador analítico local determinista.
        Permite validar la memoria, predicciones, DuckDB, RAG y ejecución de código
        incluso cuando la clave de Gemini no ha sido configurada en el .env.
        """
        active_memory = mem or self.memory
        q_lower = user_query.lower()
        executed_tools = []
        response_text = ""

        # Identificar equipos en la consulta actual (prioridad) o en la memoria previa
        query_teams = []
        for team in [
            "Manchester City", "Manchester United", "Tottenham Hotspur", "Wolverhampton Wanderers",
            "West Ham United", "Nottingham Forest", "Newcastle United", "Sheffield United",
            "Crystal Palace", "Brighton", "Aston Villa", "Bournemouth", "Leicester City",
            "Leeds United", "Luton Town", "Ipswich Town", "Arsenal", "Chelsea", "Liverpool",
            "Everton", "Fulham", "Brentford", "Burnley", "Southampton"
        ]:
            if team.lower() in q_lower or (team.split()[0].lower() in q_lower and len(team.split()[0]) >= 4 and "manchester" not in team.lower()):
                if team not in query_teams:
                    query_teams.append(team)
            elif "man city" in q_lower and team == "Manchester City":
                query_teams.append(team)
            elif ("man utd" in q_lower or "man united" in q_lower) and team == "Manchester United":
                query_teams.append(team)

        teams_found = query_teams if query_teams else list(active_memory.entities["mentioned_teams"])

        # -------------------------------------------------------------------
        # Detección de Intenciones: Herramientas Especializadas Fase 3
        # -------------------------------------------------------------------

        # 1. Top Performers / Rankings
        if any(w in q_lower for w in ["top performer", "top goleador", "máximos goleadores", "maximos goleadores", "goleadores", "top jugadores", "mejores jugadores", "top 5", "rankings"]):
            metric = "goals"
            if "asist" in q_lower:
                metric = "assists"
            elif "tiro" in q_lower or "shot" in q_lower:
                metric = "shots"
            elif "rating" in q_lower:
                metric = "rating"
            elif "xg" in q_lower:
                metric = "xg"
            elif "pase" in q_lower:
                metric = "passes"
            res = get_top_performers(metric=metric, limit=5)
            active_memory.add_tool_result("get_top_performers", res, metadata={"metric": metric})
            executed_tools.append({"tool": "get_top_performers", "args": {"metric": metric, "limit": 5}, "output": res})
            if res.get("status") == "success":
                ranks = "\n".join(f"{i+1}. **{p['player_name']}** ({p['team_name']}) — **{p['valor_metrica']}** ({res['metric']})" for i, p in enumerate(res["rankings"]))
                response_text = f"### Top Jugadores ({res['metric'].upper()}) — Partidos Auditados\n\n{ranks}\n\n> *{res['coverage_notice']}*"
            else:
                response_text = f"Error consultando top performers: {res.get('message')}"

        # 2. Comparativa de Equipos (H2H + Perfiles + Forma)
        elif (any(w in q_lower for w in ["compara", "comparativa", "frente a frente"]) or ("vs" in q_lower and "predic" not in q_lower and "pronostic" not in q_lower and "gana" not in q_lower)) and len(teams_found) >= 2:
            h_team, a_team = teams_found[0], teams_found[1]
            res = get_team_comparison(h_team, a_team)
            active_memory.add_tool_result("get_team_comparison", res, metadata={"home": h_team, "away": a_team})
            executed_tools.append({"tool": "get_team_comparison", "args": {"home_team": h_team, "away_team": a_team}, "output": res})
            if res.get("status") == "success":
                h2h = res.get("historial_directo") or {}
                tot = h2h.get("total_encuentros", 0)
                pl = res.get("perfil_local") or {}
                pv = res.get("perfil_visita") or {}
                response_text = (
                    f"### Comparativa Analítica: {h_team} vs {a_team}\n\n"
                    f"- **Historial Directo (Lakehouse):** {tot} encuentros ({h2h.get('victorias_local', 0)} victorias {h_team}, {h2h.get('victorias_visita', 0)} victorias {a_team}, {h2h.get('empates', 0)} empates).\n"
                    f"- **{h_team}:** Clúster {pl.get('cluster', 'N/A')} ({pl.get('cluster_name', 'N/A')}), {pl.get('puntos', 0)} pts.\n"
                    f"- **{a_team}:** Clúster {pv.get('cluster', 'N/A')} ({pv.get('cluster_name', 'N/A')}), {pv.get('puntos', 0)} pts.\n"
                )
            else:
                response_text = f"Error en comparativa: {res.get('message')}"

        # 3. Consultas sobre Partidos Específicos (por ID auditado: 1932, 6590, 8141, 371)
        elif any(mid in q_lower for mid in ["1932", "6590", "8141", "371"]) or (re.search(r"\bpartido\s+(\d+)\b", q_lower)):
            mid_search = re.search(r"\b(1932|6590|8141|371|\d{3,5})\b", user_query)
            mid = int(mid_search.group(1)) if mid_search else 1932

            if any(w in q_lower for w in ["tiro", "shot", "disparo", "mapa de disparos"]):
                res = get_match_shot_map(match_id=mid)
                t_name = "get_match_shot_map"
                active_memory.add_tool_result(t_name, res, metadata={"match_id": mid})
                executed_tools.append({"tool": t_name, "args": {"match_id": mid}, "output": res})
                if res.get("status") == "success":
                    response_text = f"### Mapa de Disparos — Partido {mid}\n\n- **Tiros Registrados:** {res['total_shots']}\n- **Goles Registrados:** {res['total_goals_recorded']}\n- **xG Acumulado:** {res['total_xg']}\n"
                else:
                    response_text = res.get("message", "No se encontraron tiros.")
            elif any(w in q_lower for w in ["momentum", "presión", "presion", "flujo"]):
                res = get_match_momentum(match_id=mid)
                t_name = "get_match_momentum"
                active_memory.add_tool_result(t_name, res, metadata={"match_id": mid})
                executed_tools.append({"tool": t_name, "args": {"match_id": mid}, "output": res})
                if res.get("status") == "success":
                    response_text = f"### Serie Temporal de Momentum — Partido {mid}\n\n- **Observaciones:** {res['total_observations']} minutos\n- **Índice Promedio de Presión:** {res['average_momentum']} (positivo=Local, negativo=Visita)\n- **Minutos con Dominio Local:** {res['home_dominant_minutes']}\n- **Minutos con Dominio Visitante:** {res['away_dominant_minutes']}\n"
                else:
                    response_text = res.get("message", "No se encontró momentum.")
            elif any(w in q_lower for w in ["evento", "cronolog", "tarjeta", "cambio", "sustitu"]):
                res = get_match_events(match_id=mid)
                t_name = "get_match_events"
                active_memory.add_tool_result(t_name, res, metadata={"match_id": mid})
                executed_tools.append({"tool": t_name, "args": {"match_id": mid}, "output": res})
                if res.get("status") == "success":
                    ev_str = "\n".join(f"- Minuto {e['event_time']}: **{e['event_type']}** ({e.get('team_name', '')}) — {e.get('player_name', '')}" for e in res["events"][:8])
                    response_text = f"### Cronología de Eventos — Partido {mid}\n\n{ev_str}\n\n*(Total de eventos: {res['total_events']})*"
                else:
                    response_text = res.get("message", "No se encontraron eventos.")
            elif any(w in q_lower for w in ["alineac", "lineup", "titular", "once"]):
                res = get_match_lineups(match_id=mid)
                t_name = "get_match_lineups"
                active_memory.add_tool_result(t_name, res, metadata={"match_id": mid})
                executed_tools.append({"tool": t_name, "args": {"match_id": mid}, "output": res})
                if res.get("status") == "success":
                    teams_ln = []
                    for t, data in res["lineups"].items():
                        st = ", ".join(p['player_name'] for p in data['starters'][:5]) + "..."
                        teams_ln.append(f"**{t}:** {len(data['starters'])} titulares ({st}) y {len(data['substitutes'])} suplentes.")
                    response_text = f"### Alineaciones Oficiales — Partido {mid}\n\n" + "\n\n".join(teams_ln)
                else:
                    response_text = res.get("message", "No se encontraron alineaciones.")
            elif any(w in q_lower for w in ["profund", "deep"]):
                res = get_match_deep_analytics(match_id=mid)
                t_name = "get_match_deep_analytics"
                active_memory.add_tool_result(t_name, res, metadata={"match_id": mid})
                executed_tools.append({"tool": t_name, "args": {"match_id": mid}, "output": res})
                if res.get("status") == "success":
                    da = res["deep_analytics"]
                    response_text = f"### Analítica Profunda — Partido {mid}\n\n- **Encuentro:** {da['home_team_name']} {da['home_score']} - {da['away_score']} {da['away_team_name']}\n- **Posesión:** Local {da['home_possession_pct']}% | Visita {da['away_possession_pct']}%\n- **xG Acumulado:** Local {da['home_xg']} | Visita {da['away_xg']}\n- **Disparos al arco:** Local {da['home_shots_on_target']} | Visita {da['away_shots_on_target']}\n\n> *{res.get('coverage_tier')}*"
                else:
                    response_text = res.get("message", "No se encontró analítica profunda.")
            elif any(w in q_lower for w in ["estadística de equipo", "estadistica de equipo", "colectiv"]):
                res = get_team_match_stats(match_id=mid)
                t_name = "get_team_match_stats"
                active_memory.add_tool_result(t_name, res, metadata={"match_id": mid})
                executed_tools.append({"tool": t_name, "args": {"match_id": mid}, "output": res})
                if res.get("status") == "success":
                    t_str = "\n\n".join(f"**{t['team_name']}:** {t['possession_pct']}% posesión, {t['shots']} tiros ({t['shots_on_target']} al arco), {t['passes']} pases ({t['pass_accuracy_pct']}%), {t['fouls']} faltas." for t in res["team_stats"])
                    response_text = f"### Estadísticas Colectivas — Partido {mid}\n\n{t_str}"
                else:
                    response_text = res.get("message", "No se encontraron estadísticas colectivas.")
            else:
                res = get_match_summary(match_id=mid)
                t_name = "get_match_summary"
                active_memory.add_tool_result(t_name, res, metadata={"match_id": mid})
                executed_tools.append({"tool": t_name, "args": {"match_id": mid}, "output": res})
                if res.get("status") == "success":
                    m = res["match"]
                    response_text = f"### Resumen Oficial — Partido {mid}\n\n- **Fecha:** {m.get('match_date', 'N/D')}\n- **Encuentro:** {m['home_team_name']} **{m['home_score']} - {m['away_score']}** {m['away_team_name']}\n- **Sede:** {m.get('venue_name', 'N/D')} ({m.get('venue_city', 'N/D')})\n- **Estado:** {m.get('status', 'N/D')}\n- **Analítica Profunda Disponible:** {'Sí' if res['has_deep_analytics'] else 'No'}"
                else:
                    response_text = res.get("message", "No se encontró el resumen del partido.")

        # 4. Consultas sobre Jugadores Específicos
        elif not any(c in q_lower for c in ["cluster", "clúster"]) and any(w in q_lower for w in ["saka", "fernandes", "dorgu", "mbeumo", "haaland", "semenyo", "xhaka", "baleba", "jugador", "perfil de", "quién es", "quien es"]):
            # Extraer nombre del jugador
            p_name = None
            for cand in ["Bukayo Saka", "Bruno Fernandes", "Patrick Dorgu", "Bryan Mbeumo", "Antoine Semenyo", "Granit Xhaka", "Carlos Baleba"]:
                if cand.lower() in q_lower or cand.split()[0].lower() in q_lower or cand.split()[-1].lower() in q_lower:
                    p_name = cand
                    break
            if not p_name:
                # Extraer palabra tras 'de' o 'jugador'
                m_p = re.search(r"(?:perfil de|estadísticas de|jugador)\s+([A-Za-z\s]+)", user_query, re.IGNORECASE)
                p_name = m_p.group(1).strip() if m_p else "Saka"

            if any(w in q_lower for w in ["estadística", "estadistica", "xg", "rendimiento", "rating", "goles"]):
                res = get_player_advanced_stats(player_name=p_name)
                t_name = "get_player_advanced_stats"
                active_memory.add_tool_result(t_name, res, metadata={"player": p_name})
                executed_tools.append({"tool": t_name, "args": {"player_name": p_name}, "output": res})
                if res.get("status") == "success" and res["data"]:
                    p = res["data"][0]
                    response_text = f"### Métricas Avanzadas: {p['player_name']} ({p.get('team_name', '')})\n\n- **Partidos Analizados:** {p['matches_analyzed']}\n- **Minutos:** {p['total_minutes']}\n- **Goles / xG:** {p['total_goals']} (xG: {p['total_xg']})\n- **Asistencias / xA:** {p['total_assists']} (xA: {p['total_xa']})\n- **Disparos (al arco):** {p['total_shots']} ({p['total_shots_on_target']})\n- **Rating Promedio:** {p['avg_rating']}\n\n> *{res['coverage_notice']}*"
                else:
                    response_text = res.get("message", f"No se encontraron estadísticas para {p_name}.")
            elif any(w in q_lower for w in ["plantilla", "roster", "dorsal", "historial"]):
                res = get_player_roster_history(player_name=p_name)
                t_name = "get_player_roster_history"
                active_memory.add_tool_result(t_name, res, metadata={"player": p_name})
                executed_tools.append({"tool": t_name, "args": {"player_name": p_name}, "output": res})
                if res.get("status") == "success" and res["roster_history"]:
                    rh = "\n".join(f"- Temporada {r['season']}: **{r['team_name']}** (Dorsal #{r['jersey_number']}, Posición: {r['position']})" for r in res["roster_history"])
                    response_text = f"### Historial de Plantilla: {p_name}\n\n{rh}\n\n> *{res['coverage_notice']}*"
                else:
                    response_text = res.get("message", f"No se encontró historial para {p_name}.")
            else:
                res = get_player_profile(player_name=p_name)
                t_name = "get_player_profile"
                active_memory.add_tool_result(t_name, res, metadata={"player": p_name})
                executed_tools.append({"tool": t_name, "args": {"player_name": p_name}, "output": res})
                if res.get("status") == "success" and res["players"]:
                    pl = res["players"][0]
                    t_info = f"{pl['last_recorded_team']} (#{pl['last_recorded_jersey']}, {pl['last_recorded_position']}, Temporada {pl['last_recorded_season']})" if pl.get("last_recorded_team") else "Sin plantilla auditada registrada"
                    response_text = f"### Perfil Oficial de Jugador: {pl['display_name']}\n\n- **ID BallDontLie:** {pl['player_id']}\n- **Edad:** {pl['age']} años (Nacimiento: {pl['date_of_birth']})\n- **Nacionalidad:** {pl['citizenship']}\n- **Pie Hábil:** {pl['preferred_foot']}\n- **Físico:** {pl['height']}, {pl['weight']}\n- **Último Club Registrado (Histórico):** {t_info}\n\n> *{res.get('coverage_notice')}*"
                else:
                    response_text = res.get("message", f"No se localizó perfil para {p_name}.")

        # 5. Detección de intención: Predicciones ML 1X2
        elif any(w in q_lower for w in ["predic", "pronostic", "gana", "enfrent", "vs", "versus"]) and len(teams_found) >= 2:
            h_team, a_team = teams_found[0], teams_found[1]
            res = predict_match(h_team, a_team)
            active_memory.add_tool_result("predict_match", res, metadata={"home": h_team, "away": a_team})
            executed_tools.append({"tool": "predict_match", "args": {"home_team": h_team, "away_team": a_team}, "output": res})
            
            if res.get("status") == "success":
                probs = res["probabilidades"]
                factors = "\n".join(f"- {f}" for f in res["factores_clave"])
                response_text = (
                    f"### Pronóstico Estadístico: {res['home_team']} (Local) vs {res['away_team']} (Visita)\n\n"
                    f"- **Modelo Operativo:** {res['modelo_utilizado']}\n"
                    f"- **Resultado Más Probable Estimado:** **{res['prediccion_estimada']}** ({res['confianza_maxima']*100:.1f}%)\n"
                    f"- **Distribución de Probabilidades 1X2:**\n"
                    f"  - Victoria Local ({res['home_team']}): **{probs['Local']*100:.2f}%**\n"
                    f"  - Empate: **{probs['Empate']*100:.2f}%**\n"
                    f"  - Victoria Visitante ({res['away_team']}): **{probs['Visita']*100:.2f}%**\n\n"
                    f"**Factores Clave Determinantes:**\n{factors}\n\n"
                    f"> *Nota Metodológica:* {res['advertencia_metodologica']}"
                )
            else:
                response_text = f"Error generando predicción: {res.get('message')}"

        # Detección de intención: Perfil taxonómico / Clúster de un Club
        elif any(w in q_lower for w in ["cluster", "clúster", "perfil", "estilo", "categor"]) and len(teams_found) >= 1:
            team = teams_found[0]
            res = get_team_profile(team)
            active_memory.add_tool_result("get_team_profile", res, metadata={"team": team})
            executed_tools.append({"tool": "get_team_profile", "args": {"team_name": team}, "output": res})
            if res.get("status") == "success":
                p = res["ultimo_perfil"]
                dif = int(p['diferencia_goles'])
                response_text = (
                    f"### Perfil Taxonómico de {res['team_name']} (Temporada {p['season']})\n\n"
                    f"- **Clúster Asignado (K-Means k=3):** Clúster {p['cluster']} — **{p['etiqueta_cluster']}**\n"
                    f"- **Rendimiento de Temporada:** {int(p['puntos'])} puntos en 38 partidos ({int(p['victorias'])}V, {int(p['empates'])}E, {int(p['derrotas'])}D)\n"
                    f"- **Balance de Goles:** {int(p['goles_favor'])} GF, {int(p['goles_contra'])} GC (Diferencia: {dif:+d})\n"
                )
            else:
                response_text = f"Error consultando perfil: {res.get('message')}"

        # Detección de intención: Tabla de posiciones
        elif (any(w in q_lower for w in ["tabla de posiciones", "tabla general", "standings"]) or
              (("tabla" in q_lower or "posiciones" in q_lower) and not any(r in q_lower for r in ["regla", "champions", "descenso"]))):
            season = 2024
            if active_memory.entities["mentioned_seasons"]:
                season = max(active_memory.entities["mentioned_seasons"])
            res = get_standings(season=season)
            active_memory.add_tool_result("get_standings", res, metadata={"season": season})
            executed_tools.append({"tool": "get_standings", "args": {"season": season}, "output": res})
            if res.get("status") == "success":
                top5 = res["tabla"][:5]
                top_str = "\n".join(f"{i+1}. **{t['team_name']}** — {int(t['puntos'])} pts (Dif: {int(t['diferencia_goles']):+d})" for i, t in enumerate(top5))
                response_text = f"### Tabla General de Posiciones — Premier League {season}\n\n**Top 5 Equipos:**\n{top_str}\n\n*(Consulta DuckDB para ver los 20 clubes completos)*"
            else:
                response_text = f"Error consultando tabla: {res.get('message')}"

        # Detección de intención: Consulta a Base de Conocimiento (RAG)
        else:
            rag_res = self.search_knowledge_base(user_query, top_k=2)
            active_memory.add_tool_result("search_knowledge_base", rag_res, metadata={"query": user_query})
            executed_tools.append({"tool": "search_knowledge_base", "args": {"query": user_query}, "output": rag_res})
            frags = rag_res["fragmentos_recuperados"]
            if frags:
                rag_texts = "\n\n".join(f"**De {f['source_file']} ({f['section_title']}):**\n{f['text']}" for f in frags)
                response_text = f"### Información Recuperada mediante RAG Semántico\n\n{rag_texts}"
            else:
                response_text = "No se localizó información concluyente para la consulta formulada."

        active_memory.add_model_message(response_text, tool_calls=executed_tools)

        return {
            "status": "success",
            "mode": "local_dispatcher",
            "response": response_text,
            "tool_calls": executed_tools,
            "memory_entities": {
                "teams": list(active_memory.entities["mentioned_teams"]),
                "seasons": list(active_memory.entities["mentioned_seasons"])
            }
        }
