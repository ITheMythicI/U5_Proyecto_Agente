"""
Esquemas Pydantic V2 para el dominio de Estadísticas de Partido de la Premier League.
BALLDONTLIE EPL API V2.

Endpoints modelados:
4. team_match_stats (estadísticas agregadas de equipo por encuentro)
5. match_lineups (alineaciones titulares, banquillo y formaciones)
6. match_events (cronología de eventos: goles, tarjetas, sustituciones)
7. match_shots (registro espacial y analítico de disparos y xG)
8. match_momentum (índice minuto a minuto de dominio territorial)
9. match_best_players (futbolistas destacados y jugador del partido)
10. match_pregame_forms (dinámica de rendimiento previa al inicio)

POLÍTICA DE COERCIÓN EN IDENTIFICADORES (IDs):
- Se mantiene el modo por defecto de Pydantic V2 (sin activar strict=True global).
- Cadenas numéricas enteras: Se aceptan y convierten de forma segura (ej. "1932" -> 1932).
- Floats exactos sin parte fraccionaria: Se aceptan (ej. 1932.0 -> 1932).
- Floats con parte fraccionaria o cadenas no enteras: Son estrictamente rechazados (ej. 1932.5, "1932.5", "abc").
- Identificadores no positivos: Valores <= 0 continúan siendo estrictamente rechazados mediante validadores dedicados.

Principios de diseño:
- Reutilización directa del modelo PlayerProfile de player_schemas.py (sin duplicación).
- Distinción estricta entre NULL (None) y 0 / 0.0.
- Preservación tri-estado en is_own_goal (True, False, None sin coerción por defecto).
- Normalización y preservación de códigos de forma previa (form) sin pérdida silenciosa (DERR se preserva como token desconocido).
- Soporte para minutos decimales en momentum (45.5 y 90.5 para tiempo añadido).
- Conservación de campos no anticipados mediante extra="allow".
"""

from typing import Optional, List, Union, Dict, Any
from pydantic import BaseModel, Field, ConfigDict, field_validator

from .player_schemas import PlayerProfile


class TeamMatchStatsItem(BaseModel):
    """
    Estadísticas colectivas de un equipo en un partido específico (/v1/epl/team_match_stats).
    Contiene exactamente 38 campos en total:
    - 2 identificadores relacionales de contexto (match_id, team_id).
    - 36 métricas colectivas que abarcan posesión, remates, pases, duelos, labores defensivas y balón parado.

    Clave candidata: (match_id, team_id).
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    match_id: int = Field(..., description="ID del partido oficial.")
    team_id: int = Field(..., description="ID del club evaluado en el encuentro.")

    # Posesión y distribución (7 campos)
    possession_pct: Optional[float] = Field(None, ge=0.0, le=100.0, description="Porcentaje de posesión de balón.")
    passes: Optional[int] = Field(None, ge=0, description="Total de pases intentados por el equipo.")
    pass_accuracy_pct: Optional[float] = Field(None, ge=0.0, le=100.0, description="Porcentaje de precisión en pases completados.")
    long_balls_total: Optional[int] = Field(None, ge=0, description="Total de pases largos intentados.")
    long_balls_accurate: Optional[int] = Field(None, ge=0, description="Pases largos completados con éxito.")
    crosses_total: Optional[int] = Field(None, ge=0, description="Total de centros al área rival.")
    crosses_accurate: Optional[int] = Field(None, ge=0, description="Centros precisos completados.")

    # Remates y generación ofensiva (10 campos)
    shots: Optional[int] = Field(None, ge=0, description="Total de tiros ejecutados en el partido.")
    shots_on_target: Optional[int] = Field(None, ge=0, description="Disparos a portería.")
    shots_off_target: Optional[int] = Field(None, ge=0, description="Disparos fuera del arco.")
    shots_blocked: Optional[int] = Field(None, ge=0, description="Disparos propios bloqueados por la defensa rival.")
    shots_inside_box: Optional[int] = Field(None, ge=0, description="Disparos realizados desde el interior del área.")
    shots_outside_box: Optional[int] = Field(None, ge=0, description="Disparos realizados desde fuera del área.")
    expected_goals: Optional[float] = Field(None, ge=0.0, description="Métrica agregada de goles esperados (xG) colectivos.")
    big_chances: Optional[int] = Field(None, ge=0, description="Ocasiones manifiestas de gol generadas.")
    big_chances_missed: Optional[int] = Field(None, ge=0, description="Ocasiones manifiestas no concretadas.")
    hit_woodwork: Optional[int] = Field(None, ge=0, description="Balones estrellados en el poste o larguero.")

    # Duelos y regates colectivos (6 campos)
    ground_duels_won: Optional[int] = Field(None, ge=0, description="Duelos terrestres ganados.")
    ground_duels_total: Optional[int] = Field(None, ge=0, description="Duelos terrestres totales disputados.")
    aerial_duels_won: Optional[int] = Field(None, ge=0, description="Duelos aéreos ganados.")
    aerial_duels_total: Optional[int] = Field(None, ge=0, description="Duelos aéreos totales disputados.")
    dribbles_completed: Optional[int] = Field(None, ge=0, description="Regates colectivos exitosos.")
    dribbles_total: Optional[int] = Field(None, ge=0, description="Intentos totales de regate.")

    # Acciones defensivas y recuperaciones colectivas (5 campos)
    tackles: Optional[int] = Field(None, ge=0, description="Entradas defensivas totales.")
    interceptions: Optional[int] = Field(None, ge=0, description="Intercepciones colectivas de pases rivales.")
    clearances: Optional[int] = Field(None, ge=0, description="Despejes de zona de peligro.")
    saves: Optional[int] = Field(None, ge=0, description="Paradas totales efectuadas por los porteros del club.")
    big_saves: Optional[int] = Field(None, ge=0, description="Paradas a ocasiones manifiestas de gol.")

    # Balón parado, arbitraje y disciplina (8 campos)
    corners: Optional[int] = Field(None, ge=0, description="Tiros de esquina concedidos a favor.")
    fouls: Optional[int] = Field(None, ge=0, description="Faltas cometidas sancionadas.")
    yellow_cards: Optional[int] = Field(None, ge=0, description="Tarjetas amarillas totales del equipo.")
    red_cards: Optional[int] = Field(None, ge=0, description="Tarjetas rojas recibidas.")
    offsides: Optional[int] = Field(None, ge=0, description="Fueras de juego señalados.")
    throw_ins: Optional[int] = Field(None, ge=0, description="Saques de banda ejecutados.")
    goal_kicks: Optional[int] = Field(None, ge=0, description="Saques de meta ejecutados.")
    free_kicks: Optional[int] = Field(None, ge=0, description="Tiros libres a favor.")

    @field_validator("match_id", "team_id")
    @classmethod
    def validar_ids_positivos(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Los identificadores de partido y equipo deben ser enteros positivos, recibido: {v}")
        return v


class MatchLineupItem(BaseModel):
    """
    Registro individual de un jugador en la alineación del partido (/v1/epl/match_lineups).
    Reutiliza el esquema canónico PlayerProfile.

    Clave candidata: (match_id, team_id, player.id).
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    match_id: int = Field(..., description="ID del partido oficial.")
    team_id: int = Field(..., description="ID del equipo del jugador en el encuentro.")
    player: PlayerProfile = Field(..., description="Perfil anidado del futbolista.")
    is_starter: bool = Field(..., description="True si inició como titular; False si inició como suplente.")
    position: Optional[str] = Field(None, description="Posición descriptiva en cancha (ej. 'Right Back', 'Goalkeeper').")
    position_abbreviation: Optional[str] = Field(None, description="Abreviatura táctica (ej. 'RB', 'G', 'CM', 'CF').")
    formation_position: Optional[str] = Field(None, description="Código de posición dentro del esquema táctico (ej. '1', '2').")
    jersey_number: Optional[Union[str, int]] = Field(None, description="Dorsal oficial utilizado en el encuentro.")

    @field_validator("match_id", "team_id")
    @classmethod
    def validar_ids_positivos(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Los identificadores deben ser enteros positivos, recibido: {v}")
        return v

    @property
    def player_id(self) -> int:
        return self.player.id


class MatchEventItem(BaseModel):
    """
    Registro cronológico de una incidencia relevante del partido (/v1/epl/match_events).
    Eventos típicos: gol, tarjeta amarilla, tarjeta roja, sustitución.

    REGLA DE INTEGRIDAD EN AUTOGOLES:
    `is_own_goal` se modela con valor por defecto None. De esta forma, si el campo no viene
    en el payload de la API, se preserva como None (no registrado / no aplicable), sin forzarse
    falsamente a False. Admite None, False y True explícitos.

    Clave candidata: event_id (id).
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: int = Field(..., description="Identificador único del evento en BALLDONTLIE EPL V2.")
    match_id: int = Field(..., description="ID del partido en que ocurrió el suceso.")
    team_id: int = Field(..., description="ID del club al que se asocia la incidencia.")
    event_type: str = Field(..., description="Categoría de incidencia (ej. 'goal', 'yellow_card', 'substitution', 'red_card').")
    event_time: int = Field(..., ge=0, description="Minuto cronológico del partido en que se registró la acción.")
    period: int = Field(..., ge=1, le=4, description="Período reglamentario o prórroga (1=Primer tiempo, 2=Segundo tiempo, 3=Primer extra, 4=Segundo extra).")
    player: Optional[PlayerProfile] = Field(None, description="Futbolista protagonista del suceso (ej. autor del gol o sustituido).")
    secondary_player: Optional[Union[PlayerProfile, Dict[str, Any]]] = Field(
        None, 
        description="Segundo futbolista involucrado (ej. asistente en gol o jugador entrante en sustitución)."
    )
    goal_type: Optional[str] = Field(None, description="Subtipo descriptivo del gol ('header', 'normal', 'penalty', etc.).")
    is_own_goal: Optional[bool] = Field(
        None, 
        description="Indica si es autogol. Preserva None cuando está ausente, True cuando es autogol y False cuando no lo es."
    )

    @field_validator("id", "match_id", "team_id")
    @classmethod
    def validar_ids_positivos(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Los identificadores deben ser enteros positivos, recibido: {v}")
        return v


class MatchShotItem(BaseModel):
    """
    Registro geoespacial y cinemático de un remate (/v1/epl/match_shots).
    Incluye coordenadas normalizadas de disparo y portería, además de métricas xG y xGOT.

    Clave candidata: shot_id (id).
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: int = Field(..., description="Identificador único del remate.")
    match_id: int = Field(..., description="ID del partido oficial.")
    player_id: int = Field(..., description="ID del futbolista que ejecutó el disparo.")
    team_id: int = Field(..., description="ID del club del tirador.")
    is_home: bool = Field(..., description="True si el rematador formaba parte del equipo local.")
    shot_type: str = Field(..., description="Desenlace del disparo ('goal', 'miss', 'save', 'block').")
    situation: str = Field(..., description="Contexto táctico de la jugada ('open-play', 'assisted', 'corner', 'fast-break').")
    body_part: str = Field(..., description="Superficie de contacto empleada ('right-foot', 'left-foot', 'header').")
    goal_type: Optional[str] = Field(None, description="Clasificación del gol si el remate terminó en anotación.")
    xg: Optional[float] = Field(None, ge=0.0, le=1.0, description="Probabilidad de gol previa al remate (Expected Goals).")
    xgot: Optional[float] = Field(None, ge=0.0, le=1.0, description="Probabilidad post-remate basada en trayectoria (Expected Goals on Target).")
    player_x: Optional[float] = Field(None, description="Coordenada longitudinal del campo desde donde se efectuó el disparo.")
    player_y: Optional[float] = Field(None, description="Coordenada transversal del campo desde donde se efectuó el disparo.")
    goal_mouth_x: Optional[float] = Field(None, description="Posición horizontal de impacto en la línea de meta o portería.")
    goal_mouth_y: Optional[float] = Field(None, description="Posición vertical de elevación del balón en la portería.")
    block_x: Optional[float] = Field(None, description="Coordenada longitudinal donde un defensor bloqueó el remate.")
    block_y: Optional[float] = Field(None, description="Coordenada transversal donde un defensor bloqueó el remate.")
    time_minute: int = Field(..., ge=0, description="Minuto reglamentario del remate.")
    added_time: Optional[int] = Field(None, ge=0, description="Minutos adicionales de reposición al momento del remate.")
    time_seconds: Optional[int] = Field(None, ge=0, description="Segundo acumulado de partido en que ocurrió la acción.")

    @field_validator("id", "match_id", "player_id", "team_id")
    @classmethod
    def validar_ids_positivos(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Los identificadores deben ser enteros positivos, recibido: {v}")
        return v


class MatchMomentumItem(BaseModel):
    """
    Serie temporal de presión y dominio territorial de un partido (/v1/epl/match_momentum).
    
    CRÍTICA DE TIPADO:
    El minuto se modela como float porque la API utiliza valores fraccionarios (ej. 45.5 y 90.5)
    para representar el impulso acumulado en el tiempo añadido de cada período reglamentario.

    Clave candidata: (match_id, minute).
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    match_id: int = Field(..., description="ID del partido evaluado.")
    minute: float = Field(..., ge=0.0, description="Minuto de la serie (admite decimales como 45.5 para tiempo añadido).")
    value: float = Field(..., description="Índice de intensidad o dirección del dominio (positivo/negativo según equipo).")

    @field_validator("match_id")
    @classmethod
    def validar_match_id_positivo(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"match_id debe ser un entero positivo, recibido: {v}")
        return v


class MatchBestPlayerItem(BaseModel):
    """
    Calificación de futbolistas más influyentes en el partido (/v1/epl/match_best_players).
    
    Clave candidata: (match_id, player_id).
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    match_id: int = Field(..., description="ID del partido oficial.")
    player_id: int = Field(..., description="ID del futbolista destacado.")
    team_id: int = Field(..., description="ID del equipo correspondiente.")
    is_home: bool = Field(..., description="True si pertenece al equipo local.")
    side_rank: int = Field(..., ge=1, description="Posición jerárquica de rendimiento dentro de su respectivo club.")
    is_man_of_match: bool = Field(..., description="Distinción de Mejor Jugador del Partido (MVP oficial).")
    rating: float = Field(..., ge=0.0, le=10.0, description="Puntuación algorítmica final obtenida en el partido.")

    @field_validator("match_id", "player_id", "team_id")
    @classmethod
    def validar_ids_positivos(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Los identificadores deben ser enteros positivos, recibido: {v}")
        return v


class MatchPregameFormItem(BaseModel):
    """
    Estado de forma y métricas del club antes de disputar el encuentro (/v1/epl/match_pregame_forms).
    
    POLÍTICA DE NORMALIZACIÓN Y PRESERVACIÓN EN FORM:
    1. Se normalizan los códigos conocidos de resultado deportivo:
       - 'W' (Victoria / Win)
       - 'D' (Empate / Draw)
       - 'L' (Derrota / Loss)
       - Variantes de idioma: 'V' se mapea a 'W', 'E' se mapea a 'D'.
    2. Códigos no estándar o sin evidencia de mapeo oficial (ej. 'DERR', 'P' para pospuesto, etc.):
       - No se descartan silenciosamente ni se fuerzan erróneamente a derrota.
       - Se preservan intactos en mayúsculas tras limpiar espacios en blanco (ej. 'DERR' -> 'DERR').

    Clave candidata: (match_id, team_id).
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    match_id: int = Field(..., description="ID del partido a disputar.")
    team_id: int = Field(..., description="ID del equipo analizado.")
    is_home: bool = Field(..., description="Condición de local (True) o visitante (False) en el partido.")
    avg_rating: Optional[float] = Field(None, ge=0.0, le=10.0, description="Calificación promedio obtenida por el plantel en partidos previos.")
    position: Optional[int] = Field(None, ge=1, le=20, description="Posición en la tabla de clasificación al llegar al partido.")
    value: Optional[str] = Field(None, description="Índice porcentual o de valoración previa al partido (ej. '53', '68').")
    form: List[str] = Field(
        default_factory=list,
        description="Secuencia de resultados recientes. Códigos estándar ('W', 'D', 'L') normalizados; códigos sin evidencia ('DERR', 'P') preservados."
    )

    @field_validator("match_id", "team_id")
    @classmethod
    def validar_ids_positivos(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Los identificadores deben ser enteros positivos, recibido: {v}")
        return v

    @field_validator("form")
    @classmethod
    def normalizar_y_preservar_forma(cls, v: List[Any]) -> List[str]:
        """
        Normaliza códigos conocidos ('W', 'D', 'L' y alias 'V', 'E')
        y preserva cualquier otro token (como 'DERR' o 'P') en mayúsculas sin descarte.
        """
        if not v:
            return []
        
        # Mapeo restrictivo a códigos verificados. "DERR" no se asume derrota sin evidencia.
        mapa_normalizacion = {
            "W": "W", "WIN": "W", "V": "W", "VICTORIA": "W",
            "D": "D", "DRAW": "D", "E": "D", "EMPATE": "D",
            "L": "L", "LOSS": "L", "DERROTA": "L",
        }
        
        resultado_normalizado: List[str] = []
        for elem in v:
            if elem is None:
                continue
            token = str(elem).strip().upper()
            if not token:
                continue
            # Normalizar si coincide con alias verificado; de lo contrario, preservar como token original en mayúsculas
            codigo_final = mapa_normalizacion.get(token, token)
            resultado_normalizado.append(codigo_final)
            
        return resultado_normalizado


# Modelos contenedor (API Envelope) para deserialización masiva
class TeamMatchStatsEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    data: List[TeamMatchStatsItem]
    meta: Optional[Dict[str, Any]] = None


class MatchLineupsEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    data: List[MatchLineupItem]
    meta: Optional[Dict[str, Any]] = None


class MatchEventsEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    data: List[MatchEventItem]
    meta: Optional[Dict[str, Any]] = None


class MatchShotsEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    data: List[MatchShotItem]
    meta: Optional[Dict[str, Any]] = None


class MatchMomentumEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    data: List[MatchMomentumItem]
    meta: Optional[Dict[str, Any]] = None


class MatchBestPlayersEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    data: List[MatchBestPlayerItem]
    meta: Optional[Dict[str, Any]] = None


class MatchPregameFormsEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    data: List[MatchPregameFormItem]
    meta: Optional[Dict[str, Any]] = None
