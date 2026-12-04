"""
Pruebas unitarias de validación y casos de borde para los esquemas Pydantic V2 de Futbolistas y Estadísticas EPL.
Verifica la conformidad estricta contra los archivos JSON reales de BALLDONTLIE EPL V2
ubicados en data/raw/api_coverage/, además de casos de borde y reglas de negocio.

Casos evaluados:
1. Deserialización de los 10 endpoints oficiales con datos reales.
2. Validación estricta y sin omisiones de los seis (6) archivos de rosters esperados.
3. Comportamiento tri-estado de is_own_goal (ausente, null, False, True).
4. Normalización y preservación de códigos en form (preservación de 'DERR' y tokens desconocidos).
5. Política de coerción segura en identificadores numéricos (rechazo de floats con decimales y valores <= 0).
6. Rango de periodos admitidos (1 a 4) en MatchEventItem.
7. Validación estricta de date_of_birth (fechas válidas, inválidas y None).
8. Preservación estricta de valores NULL (None) vs Cero (0/0.0).
9. Minutos decimales en series temporales de momentum (45.5, 90.5).
10. Preservación de campos extra en entidades raíz y anidadas (extra="allow").
11. Rechazo de valores inválidos.
"""

import json
import sys
from pathlib import Path
import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas.player_schemas import (
    PlayerProfile,
    PlayerCatalogItem,
    PlayerRosterItem,
    PlayerMatchStatsItem,
    PlayersCatalogEnvelope,
    RostersEnvelope,
    PlayerMatchStatsEnvelope
)

from src.schemas.match_statistics_schemas import (
    TeamMatchStatsItem,
    MatchLineupItem,
    MatchEventItem,
    MatchShotItem,
    MatchMomentumItem,
    MatchBestPlayerItem,
    MatchPregameFormItem,
    TeamMatchStatsEnvelope,
    MatchLineupsEnvelope,
    MatchEventsEnvelope,
    MatchShotsEnvelope,
    MatchMomentumEnvelope,
    MatchBestPlayersEnvelope,
    MatchPregameFormsEnvelope
)

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "api_coverage"


# ===========================================================================
# 1. PRUEBAS SOBRE ARCHIVOS JSON REALES (10 ENDPOINTS)
# ===========================================================================

def test_players_catalog_validation():
    """Valida el catálogo de jugadores con archivo players_catalog.json."""
    file_path = DATA_DIR / "players_catalog.json"
    assert file_path.exists(), f"Archivo requerido no encontrado: {file_path}"
    
    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    envelope = PlayersCatalogEnvelope.model_validate(raw_data)
    assert len(envelope.data) == 5
    first = envelope.data[0]
    assert first.id == 214
    assert first.display_name == "Aaron Anselmino"
    assert first.age == 21
    assert 7 in first.team_ids
    assert first.preferred_foot == "Right"


def test_roster_validation_multi_files():
    """
    Valida plantillas procesando estrictamente los seis (6) archivos esperados.
    No se omite ningún archivo mediante continue; cada ruta debe existir obligatoriamente.
    """
    roster_files = [
        "roster_2025_team_5.json",
        "roster_2025_team_14.json",
        "roster_2022.json",
        "roster_2023.json",
        "roster_2024.json",
        "roster_2025.json"
    ]
    
    archivos_procesados = 0
    for rf in roster_files:
        path = DATA_DIR / rf
        assert path.exists(), f"Archivo de plantilla obligatorio no encontrado: {path}"
        
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        
        envelope = RostersEnvelope.model_validate(raw_data)
        assert len(envelope.data) > 0, f"Plantilla vacía en archivo obligatorio: {rf}"
        
        sample = envelope.data[0]
        assert isinstance(sample.player, PlayerProfile)
        assert sample.player.id > 0
        assert sample.season >= 2022
        archivos_procesados += 1

    assert archivos_procesados == 6, f"Se debían procesar exactamente 6 archivos de roster, se procesaron {archivos_procesados}"


def test_player_match_stats_validation():
    """Valida estadísticas individuales en las cuatro temporadas."""
    stat_files = [
        "player_match_stats_2022_6590.json",
        "player_match_stats_2023_8141.json",
        "player_match_stats_2024_371.json",
        "player_match_stats_2025_1932.json"
    ]
    for sf in stat_files:
        path = DATA_DIR / sf
        assert path.exists(), f"Archivo requerido no encontrado: {path}"
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
            
        envelope = PlayerMatchStatsEnvelope.model_validate(raw_data)
        assert len(envelope.data) == 40


def test_team_match_stats_validation():
    """Valida estadísticas colectivas en las cuatro temporadas."""
    team_stat_files = [
        "team_match_stats_2022_6590.json",
        "team_match_stats_2023_8141.json",
        "team_match_stats_2024_371.json",
        "team_match_stats_2025_1932.json"
    ]
    for tsf in team_stat_files:
        path = DATA_DIR / tsf
        assert path.exists(), f"Archivo requerido no encontrado: {path}"
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
            
        envelope = TeamMatchStatsEnvelope.model_validate(raw_data)
        assert len(envelope.data) == 2


def test_match_lineups_validation():
    """Valida alineaciones en las cuatro temporadas."""
    lineup_files = [
        "match_lineups_2022_6590.json",
        "match_lineups_2023_8141.json",
        "match_lineups_2024_371.json",
        "match_lineups_2025_1932.json"
    ]
    for lf in lineup_files:
        path = DATA_DIR / lf
        assert path.exists(), f"Archivo requerido no encontrado: {path}"
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
            
        envelope = MatchLineupsEnvelope.model_validate(raw_data)
        assert len(envelope.data) == 40
        first = envelope.data[0]
        assert isinstance(first.player, PlayerProfile)
        assert first.player.id > 0


def test_match_events_validation():
    """Valida eventos de partido y verifica el rango de periodos admitidos (1 a 4)."""
    event_files = [
        "match_events_2022_6590.json",
        "match_events_2023_8141.json",
        "match_events_2024_371.json",
        "match_events_2025_1932.json"
    ]
    for ef in event_files:
        path = DATA_DIR / ef
        assert path.exists(), f"Archivo requerido no encontrado: {path}"
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
            
        envelope = MatchEventsEnvelope.model_validate(raw_data)
        assert len(envelope.data) > 0
        
        for ev in envelope.data:
            assert ev.id > 0
            # Rango legal 1..4 (incluye tiempos suplementarios)
            assert 1 <= ev.period <= 4, f"Período {ev.period} fuera del rango legal 1..4"


def test_match_shots_validation():
    """Valida remates y coordenadas espaciales."""
    file_path = DATA_DIR / "match_shots_2025_1932.json"
    assert file_path.exists()
    
    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
        
    envelope = MatchShotsEnvelope.model_validate(raw_data)
    assert len(envelope.data) == 23
    shot = envelope.data[0]
    assert shot.id == 212869
    assert shot.xg == 0.039


def test_match_momentum_validation():
    """Valida series de momentum y clave candidata (match_id, minute)."""
    file_path = DATA_DIR / "match_momentum_2025_1932.json"
    assert file_path.exists()
    
    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
        
    envelope = MatchMomentumEnvelope.model_validate(raw_data)
    assert len(envelope.data) == 92
    
    # Comprobar presencia de minutos decimales para reposición
    minutes = [m.minute for m in envelope.data]
    assert 45.5 in minutes
    assert 90.5 in minutes
    
    # Unicidad en la muestra
    keys = [(m.match_id, m.minute) for m in envelope.data]
    assert len(keys) == len(set(keys))


def test_match_best_players_validation():
    """Valida mejores jugadores y soporte de rating decimal."""
    file_path = DATA_DIR / "match_best_players_2025_1932.json"
    assert file_path.exists()
    
    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
        
    envelope = MatchBestPlayersEnvelope.model_validate(raw_data)
    assert len(envelope.data) == 14
    assert envelope.data[0].rating == 7.0
    assert envelope.data[1].rating == 6.8


def test_match_pregame_forms_validation():
    """Valida estados de forma pre-partido."""
    file_path = DATA_DIR / "match_pregame_forms_2025_1932.json"
    assert file_path.exists()
    
    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
        
    envelope = MatchPregameFormsEnvelope.model_validate(raw_data)
    assert len(envelope.data) == 2
    assert envelope.data[0].form == ["D", "W", "L", "W", "L"]
    assert envelope.data[1].form == ["W", "W", "W", "D", "W"]


# ===========================================================================
# 2. PRUEBAS ESPECÍFICAS DE REGLAS DE NEGOCIO Y CASOS DE BORDE
# ===========================================================================

def test_is_own_goal_tri_state():
    """
    Verifica que is_own_goal preserve estrictamente None, False y True
    sin forzar que la ausencia del campo se convierta en False.
    """
    base_event = {
        "id": 100,
        "match_id": 500,
        "team_id": 10,
        "event_type": "goal",
        "event_time": 25,
        "period": 1
    }

    # Caso A: Campo ausente en payload
    ev_absent = MatchEventItem.model_validate(base_event)
    assert ev_absent.is_own_goal is None, "La ausencia de is_own_goal debe preservarse como None"

    # Caso B: Campo explícitamente null (None)
    data_null = {**base_event, "is_own_goal": None}
    ev_null = MatchEventItem.model_validate(data_null)
    assert ev_null.is_own_goal is None, "El valor explícito null debe preservarse como None"

    # Caso C: Campo explícitamente False
    data_false = {**base_event, "is_own_goal": False}
    ev_false = MatchEventItem.model_validate(data_false)
    assert ev_false.is_own_goal is False, "El valor False debe preservarse como False"

    # Caso D: Campo explícitamente True
    data_true = {**base_event, "is_own_goal": True}
    ev_true = MatchEventItem.model_validate(data_true)
    assert ev_true.is_own_goal is True, "El valor True debe preservarse como True"


def test_form_normalization_and_derr_preservation():
    """
    Verifica que form normalice códigos estándar (W, D, L) y sus variantes (V, E),
    y que preserve el código 'DERR' como 'DERR' sin asumir derrota sin evidencia.
    """
    base_form = {
        "match_id": 1932,
        "team_id": 5,
        "is_home": True
    }

    # Códigos estándar y variantes en español
    item_norm = MatchPregameFormItem.model_validate({
        **base_form,
        "form": ["w", "d", "l", "v", "e"]
    })
    assert item_norm.form == ["W", "D", "L", "W", "D"], "Debe normalizar a mayúsculas y mapear V->W, E->D"

    # Prueba obligatoria: DERR debe preservarse como 'DERR', NO como 'L'
    item_derr = MatchPregameFormItem.model_validate({
        **base_form,
        "form": ["W", "DERR", "L"]
    })
    assert item_derr.form == ["W", "DERR", "L"], "El código 'DERR' debe preservarse intacto sin mapearse a derrota"

    # Códigos inesperados arbitrarios
    item_unexpected = MatchPregameFormItem.model_validate({
        **base_form,
        "form": ["W", "P", "UNKNOWN_TOKEN"]
    })
    assert item_unexpected.form == ["W", "P", "UNKNOWN_TOKEN"], \
        "Los códigos inesperados deben preservarse en mayúsculas sin descarte"


def test_id_coercion_and_safeguards():
    """
    Verifica la política de coerción en identificadores:
    - Admite enteros y cadenas numéricas enteras ("144" -> 144).
    - Admite floats exactos (144.0 -> 144).
    - Rechaza floats con decimales (144.5).
    - Rechaza cadenas alfanuméricas ("abc", "144.5").
    - Rechaza valores no positivos (0, -5).
    """
    # 1. Cadenas numéricas enteras aceptadas
    p_str = PlayerProfile.model_validate({"id": "214"})
    assert p_str.id == 214 and isinstance(p_str.id, int)

    # 2. Floats exactos aceptados
    p_flt = PlayerProfile.model_validate({"id": 214.0})
    assert p_flt.id == 214 and isinstance(p_flt.id, int)

    # 3. Floats con parte fraccionaria rechazados
    with pytest.raises(ValidationError):
        PlayerProfile.model_validate({"id": 214.5})

    # 4. Cadenas con decimales o texto rechazadas
    with pytest.raises(ValidationError):
        PlayerProfile.model_validate({"id": "214.5"})
    with pytest.raises(ValidationError):
        PlayerProfile.model_validate({"id": "invalid_id"})

    # 5. Valores <= 0 rechazados
    with pytest.raises(ValidationError):
        PlayerProfile.model_validate({"id": 0})
    with pytest.raises(ValidationError):
        PlayerProfile.model_validate({"id": -10})

    # 6. Comprobación en modelo de estadísticas de equipo
    team_str = TeamMatchStatsItem.model_validate({"match_id": "1932", "team_id": "5"})
    assert team_str.match_id == 1932 and team_str.team_id == 5

    with pytest.raises(ValidationError):
        TeamMatchStatsItem.model_validate({"match_id": 1932.7, "team_id": 5})
    with pytest.raises(ValidationError):
        TeamMatchStatsItem.model_validate({"match_id": 0, "team_id": 5})


def test_date_of_birth_validation():
    """
    Verifica que date_of_birth admita None y fechas válidas en formato AAAA-MM-DD,
    rechazando fechas inválidas en formato o en calendario.
    """
    # 1. Fecha válida
    p_valid = PlayerProfile.model_validate({"id": 1, "date_of_birth": "1995-12-31"})
    assert p_valid.date_of_birth == "1995-12-31"

    # 2. Fecha nula (None)
    p_none = PlayerProfile.model_validate({"id": 2, "date_of_birth": None})
    assert p_none.date_of_birth is None

    # 3. Formato incorrecto (DD-MM-AAAA)
    with pytest.raises(ValidationError) as exc_info:
        PlayerProfile.model_validate({"id": 3, "date_of_birth": "31-12-1995"})
    assert "formato estricto AAAA-MM-DD" in str(exc_info.value)

    # 4. Formato de texto no fecha
    with pytest.raises(ValidationError) as exc_info:
        PlayerProfile.model_validate({"id": 4, "date_of_birth": "not-a-date"})
    assert "formato estricto AAAA-MM-DD" in str(exc_info.value)

    # 5. Fecha imposible de calendario (30 de febrero)
    with pytest.raises(ValidationError) as exc_info:
        PlayerProfile.model_validate({"id": 5, "date_of_birth": "2023-02-30"})
    assert "no corresponde a una fecha de calendario válida" in str(exc_info.value)


def test_null_vs_zero_preservation_in_stats():
    """
    Verifica que en estadísticas numéricas el valor 0 (ocurrencia nula)
    no se convierta en None, y que None (ausencia de dato) no se convierta en 0.
    """
    stats_payload = {
        "match_id": 100,
        "player_id": 200,
        "team_id": 5,
        "appearances": 0,           # 0 apariciones
        "goals": 0,                 # 0 goles marcados
        "assists": 0,               # 0 asistencias
        "minutes_played": None,     # No registrado (None)
        "rating": None,             # No calificado (None)
        "expected_goals": None      # Métrica xG no disponible
    }
    item = PlayerMatchStatsItem.model_validate(stats_payload)
    
    assert item.appearances == 0
    assert item.goals == 0
    assert item.assists == 0
    assert item.minutes_played is None
    assert item.rating is None
    assert item.expected_goals is None
    
    assert item.goals is not None
    assert item.minutes_played is None


def test_extra_fields_preservation_nested_and_root():
    """
    Verifica que campos no conocidos de la API se preserven tanto en la raíz
    como en objetos anidados gracias a extra='allow'.
    """
    raw_roster = {
        "team_id": 5,
        "season": 2025,
        "extra_roster_field": "FUTURE_EPL_META",
        "player": {
            "id": 999,
            "display_name": "Test Star",
            "extra_player_biometric": "HIGH_SPEED_CAM"
        }
    }
    roster_item = PlayerRosterItem.model_validate(raw_roster)
    assert getattr(roster_item, "extra_roster_field") == "FUTURE_EPL_META"
    assert getattr(roster_item.player, "extra_player_biometric") == "HIGH_SPEED_CAM"


def test_invalid_values_rejection():
    """
    Verifica el rechazo de valores físicamente o lógicamente imposibles:
    períodos fuera de 1..4 y ratings fuera de 0..10.
    """
    # Período de evento fuera de 1..4
    base_event = {"id": 1, "match_id": 1, "team_id": 1, "event_type": "goal", "event_time": 10}
    with pytest.raises(ValidationError):
        MatchEventItem.model_validate({**base_event, "period": 0})
    with pytest.raises(ValidationError):
        MatchEventItem.model_validate({**base_event, "period": 5})

    # Rating mayor a 10.0
    with pytest.raises(ValidationError):
        MatchBestPlayerItem.model_validate({
            "match_id": 1, "player_id": 1, "team_id": 1,
            "is_home": True, "side_rank": 1, "is_man_of_match": False,
            "rating": 10.5
        })
