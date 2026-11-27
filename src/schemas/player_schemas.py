"""
Esquemas Pydantic V2 para el dominio de Futbolistas (Players) de la Premier League.
BALLDONTLIE EPL API V2.

Endpoints modelados:
1. players (catálogo general)
2. rosters (plantillas por temporada y club)
3. player_match_stats (rendimiento individual por partido)

POLÍTICA DE COERCIÓN EN IDENTIFICADORES (IDs):
- Se mantiene el modo por defecto de Pydantic V2 (sin activar strict=True global).
- Cadenas numéricas enteras: Se aceptan y convierten de forma segura (ej. "144" -> 144).
- Floats exactos sin parte fraccionaria: Se aceptan (ej. 144.0 -> 144).
- Floats con parte fraccionaria o cadenas no enteras: Son estrictamente rechazados (ej. 144.5, "144.5", "abc").
- Identificadores no positivos: Valores <= 0 continúan siendo estrictamente rechazados mediante validadores dedicados.

Principios de diseño:
- Pydantic V2 (ConfigDict, field_validator, model_validator).
- Distinción estricta entre NULL (None: no registrado / no aplicable) y 0 (ocurrencia nula).
- Modelo de futbolista reutilizable (PlayerProfile) para anidación sin duplicación de código.
- Validación de formato ISO de fecha de nacimiento (AAAA-MM-DD), admitiendo None.
- Conservación de campos no anticipados mediante extra="allow" para evitar pérdida silenciosa.
"""

from typing import Optional, List, Union, Dict, Any
import re
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict, field_validator

DATE_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class PlayerProfile(BaseModel):
    """
    Modelo canónico y reutilizable para representar a un futbolista en la Premier League.
    Aparece como entidad raíz en el catálogo de jugadores y como objeto anidado en:
    - rosters
    - match_lineups
    - match_events

    Clave candidata: player_id (id).
    
    POLÍTICA DE IDENTIFICADOR:
    - id: Entero positivo obligatorio (> 0). Acepta enteros nativos y cadenas numéricas enteras (ej. "214").
    - Rechaza floats con decimales (ej. 214.5), cadenas alfanuméricas ("abc") y valores <= 0.
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: int = Field(..., description="Identificador único y permanente del jugador en BALLDONTLIE EPL V2.")
    first_name: Optional[str] = Field(None, description="Nombre de pila del futbolista.")
    last_name: Optional[str] = Field(None, description="Apellido del futbolista.")
    display_name: Optional[str] = Field(None, description="Nombre completo de presentación pública.")
    short_name: Optional[str] = Field(None, description="Nombre abreviado para alineaciones (ej. 'E. Haaland').")
    date_of_birth: Optional[str] = Field(None, description="Fecha de nacimiento en formato AAAA-MM-DD.")
    age: Optional[int] = Field(None, ge=14, le=55, description="Edad cronológica registrada al momento de la consulta.")
    height: Optional[str] = Field(None, description="Estatura reportada en sistema inglés (ej. '6\\' 4\\\"').")
    weight: Optional[str] = Field(None, description="Peso reportado en sistema inglés (ej. '194 lbs').")
    citizenship: Optional[str] = Field(None, description="Nacionalidad o país de afiliación deportiva FIFA.")
    preferred_foot: Optional[str] = Field(None, description="Perfil o pie hábil ('Right', 'Left', 'Both').")

    @field_validator("id")
    @classmethod
    def validar_id_positivo(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"El identificador del jugador debe ser un entero positivo, recibido: {v}")
        return v

    @field_validator("date_of_birth")
    @classmethod
    def validar_formato_fecha(cls, v: Optional[str]) -> Optional[str]:
        """
        Valida que date_of_birth tenga formato estricto ISO AAAA-MM-DD y sea una fecha válida.
        Permite None (ausente/no registrado en la API) sin alterarlo.
        """
        if v is None:
            return None
        v_str = str(v).strip()
        if not v_str:
            return None
        if not DATE_REGEX.match(v_str):
            raise ValueError(f"date_of_birth debe tener formato estricto AAAA-MM-DD, recibido: '{v}'")
        try:
            datetime.strptime(v_str, "%Y-%m-%d")
        except ValueError as err:
            raise ValueError(f"date_of_birth no corresponde a una fecha de calendario válida: '{v}' ({err})")
        return v_str


class PlayerCatalogItem(PlayerProfile):
    """
    Representación de un futbolista dentro del catálogo general (/v1/epl/players).
    Extiende PlayerProfile incorporando la relación con sus clubes de pertenencia.

    Clave candidata: player_id (id).
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    team_ids: List[int] = Field(
        default_factory=list,
        description="Lista de IDs de equipos en los cuales el jugador tiene registro histórico o actual."
    )


class PlayerRosterItem(BaseModel):
    """
    Registro de un jugador asignado a la plantilla de un equipo en una temporada (/v1/epl/rosters).
    
    Clave candidata: (season, team_id, player.id).
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    team_id: int = Field(..., description="ID del club de la Premier League al que pertenece la plantilla.")
    player: PlayerProfile = Field(..., description="Estructura de perfil anidada del futbolista.")
    season: int = Field(..., ge=2000, le=2050, description="Año de inicio de la temporada (ej. 2024 para 2024-25).")
    jersey_number: Optional[Union[str, int]] = Field(None, description="Dorsal o número de camiseta asignado.")
    position: Optional[str] = Field(None, description="Posición táctica general (Goalkeeper, Defender, Midfielder, Forward).")
    position_abbreviation: Optional[str] = Field(None, description="Abreviatura estándar de la posición (G, D, M, F).")
    is_active: Optional[bool] = Field(None, description="Indica si el jugador se encuentra actualmente activo en el plantel.")

    @field_validator("team_id")
    @classmethod
    def validar_team_id_positivo(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"team_id debe ser un entero positivo, recibido: {v}")
        return v

    @property
    def player_id(self) -> int:
        return self.player.id


class PlayerMatchStatsItem(BaseModel):
    """
    Métricas cuantitativas individuales de un futbolista en un partido específico (/v1/epl/player_match_stats).
    Contiene exactamente 56 campos en total:
    - 3 identificadores relacionales de contexto (match_id, player_id, team_id).
    - 5 variables de participación (appearances, minutes_played, shirt_number, lineup_position, was_substitute).
    - 48 métricas técnicas de rendimiento ofensivo, defensivo, distribución y portería.

    REGLA CRÍTICA DE INTEGRIDAD:
    - NULL (None): La estadística no fue registrada o el jugador no participó en dicha faceta de juego.
    - 0 / 0.0: El jugador disputó minutos y registró formalmente cero eventos en la categoría (ej. 0 faltas, 0 goles).

    Clave candidata: (match_id, player_id).
    """
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    # Identificadores relacionales de contexto (3 campos)
    match_id: int = Field(..., description="Identificador único del partido oficial.")
    player_id: int = Field(..., description="Identificador único del futbolista evaluado.")
    team_id: int = Field(..., description="Identificador del equipo con el que disputó el encuentro.")

    # Participación y tiempo en cancha (5 campos)
    appearances: Optional[int] = Field(None, ge=0, le=1, description="Indicador binario de aparición formal en el acta (0 o 1).")
    minutes_played: Optional[int] = Field(None, ge=0, le=150, description="Minutos totales sobre el terreno de juego.")
    shirt_number: Optional[int] = Field(None, ge=1, le=99, description="Dorsal utilizado durante el encuentro.")
    lineup_position: Optional[str] = Field(None, description="Posición registrada en la alineación (G, D, M, F).")
    was_substitute: Optional[bool] = Field(None, description="True si inició en el banquillo de suplentes, False si fue titular.")

    # Métricas ofensivas y de remate (10 campos)
    goals: Optional[int] = Field(None, ge=0, description="Goles marcados a favor.")
    assists: Optional[int] = Field(None, ge=0, description="Asistencias directas de gol.")
    shots_total: Optional[int] = Field(None, ge=0, description="Total de disparos ejecutados.")
    shots_on_target: Optional[int] = Field(None, ge=0, description="Disparos dirigidos entre los tres palos.")
    expected_goals: Optional[float] = Field(None, ge=0.0, description="Goles esperados (xG) según modelo probabilístico pre-remate.")
    expected_assists: Optional[float] = Field(None, ge=0.0, description="Asistencias esperadas (xA) generadas.")
    big_chances_created: Optional[int] = Field(None, ge=0, description="Ocasiones manifiestas de gol creadas para compañeros.")
    big_chances_missed: Optional[int] = Field(None, ge=0, description="Ocasiones manifiestas de gol erradas en remates.")
    hit_woodwork: Optional[int] = Field(None, ge=0, description="Balones estrellados en los postes o travesaño.")
    offsides: Optional[int] = Field(None, ge=0, description="Fueras de juego incurridos.")

    # Métricas de pase, distribución y creación (7 campos)
    key_passes: Optional[int] = Field(None, ge=0, description="Pases clave que derivaron en remate a puerta.")
    passes_total: Optional[int] = Field(None, ge=0, description="Total de intentos de pase.")
    passes_accurate: Optional[int] = Field(None, ge=0, description="Pases completados con éxito.")
    long_balls_total: Optional[int] = Field(None, ge=0, description="Total de pases largos intentados (>30 metros).")
    long_balls_accurate: Optional[int] = Field(None, ge=0, description="Pases largos completados.")
    crosses_total: Optional[int] = Field(None, ge=0, description="Total de centros al área ejecutados.")
    crosses_accurate: Optional[int] = Field(None, ge=0, description="Centros completados al destino.")

    # Regate, control y duelos (8 campos)
    dribbles_attempted: Optional[int] = Field(None, ge=0, description="Intentos de regate en el 1 vs 1.")
    dribbles_completed: Optional[int] = Field(None, ge=0, description="Regates superados con posesión mantenida.")
    touches: Optional[int] = Field(None, ge=0, description="Toques totales al balón durante el partido.")
    possession_lost: Optional[int] = Field(None, ge=0, description="Pérdidas de posesión por control o pase errático.")
    duels_won: Optional[int] = Field(None, ge=0, description="Total de duelos individuales ganados (terrestres y aéreos).")
    duels_lost: Optional[int] = Field(None, ge=0, description="Total de duelos individuales perdidos.")
    aerial_duels_won: Optional[int] = Field(None, ge=0, description="Duelos aéreos ganados.")
    aerial_duels_lost: Optional[int] = Field(None, ge=0, description="Duelos aéreos perdidos.")

    # Acciones defensivas y recuperaciones (6 campos)
    tackles: Optional[int] = Field(None, ge=0, description="Entradas defensivas totales intentadas.")
    tackles_won: Optional[int] = Field(None, ge=0, description="Entradas defensivas exitosas con retención o corte de balón.")
    interceptions: Optional[int] = Field(None, ge=0, description="Intercepciones de líneas de pase rival.")
    clearances: Optional[int] = Field(None, ge=0, description="Despejes del área propia o zona de peligro.")
    ball_recoveries: Optional[int] = Field(None, ge=0, description="Recuperaciones de balones sueltos o en disputa.")
    blocked_shots: Optional[int] = Field(None, ge=0, description="Disparos rivales bloqueados con el cuerpo.")

    # Disciplina, arbitraje y eventos (6 campos)
    fouls_committed: Optional[int] = Field(None, ge=0, description="Faltas cometidas sancionadas.")
    fouls_suffered: Optional[int] = Field(None, ge=0, description="Faltas recibidas reconocidas.")
    was_fouled: Optional[int] = Field(None, ge=0, description="Infracciones recibidas (métrica de control de posesión).")
    yellow_cards: Optional[int] = Field(None, ge=0, le=2, description="Tarjetas amarillas mostradas.")
    red_cards: Optional[int] = Field(None, ge=0, le=1, description="Tarjetas rojas directas o por acumulación.")
    own_goals: Optional[int] = Field(None, ge=0, description="Autogoles o goles en propia puerta concedidos.")

    # Métricas avanzadas de progresión y conducción (3 campos)
    total_progression: Optional[float] = Field(None, description="Metros netos de avance hacia el arco rival mediante pase y conducción.")
    ball_carries_count: Optional[int] = Field(None, ge=0, description="Número de conducciones controladas con el pie.")
    ball_carries_distance: Optional[float] = Field(None, ge=0.0, description="Distancia acumulada recorrida conduciendo el balón (metros).")

    # Métricas especializadas de portería (7 campos)
    saves: Optional[int] = Field(None, ge=0, description="Paradas totales registradas.")
    goalkeeper_saves: Optional[int] = Field(None, ge=0, description="Paradas exclusivas en condición de portero.")
    saves_inside_box: Optional[int] = Field(None, ge=0, description="Paradas a remates efectuados desde dentro del área grande.")
    penalty_saves: Optional[int] = Field(None, ge=0, description="Penaltis detenidos al rival.")
    punches: Optional[int] = Field(None, ge=0, description="Despejes de puño ante centros aéreos.")
    keeper_sweeper_total: Optional[int] = Field(None, ge=0, description="Salidas del área como arquero líbero.")
    keeper_sweeper_accurate: Optional[int] = Field(None, ge=0, description="Salidas de arquero líbero ejecutadas con éxito.")

    # Calificación cuantitativa global (1 campo)
    rating: Optional[float] = Field(None, ge=0.0, le=10.0, description="Calificación algorítmica de rendimiento individual (escala 0.0 a 10.0).")

    @field_validator("match_id", "player_id", "team_id")
    @classmethod
    def validar_ids_relacionales(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Los identificadores relacionales deben ser enteros positivos, recibido: {v}")
        return v


# Modelos contenedor (API Envelope) para facilitar la deserialización masiva
class PlayersCatalogEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    data: List[PlayerCatalogItem]
    meta: Optional[Dict[str, Any]] = None


class RostersEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    data: List[PlayerRosterItem]
    meta: Optional[Dict[str, Any]] = None


class PlayerMatchStatsEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    data: List[PlayerMatchStatsItem]
    meta: Optional[Dict[str, Any]] = None
