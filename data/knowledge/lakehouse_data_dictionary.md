# Diccionario de Datos del Lakehouse EPL (Fases 1, 2.1 y 2.2)

## 1. Arquitectura del Lakehouse y Organización de Capas

El Lakehouse analítico del proyecto está implementado sobre DuckDB (`data/lakehouse/epl.duckdb`) y respaldado por almacenamiento columnar en formato Apache Parquet (`data/processed/`). Su diseño sigue una arquitectura de medallas (Bronze/RAW, Silver y Gold), garantizando aislamiento, reproducibilidad e inmutabilidad de los datos históricos.

### 1.1 Capa Fase 1 (Modelado Histórico Original)
- **matches** (1,140 filas): Registro completo de partidos jugados en la Premier League correspondientes a las temporadas 2022-2023, 2023-2024 y 2024-2025 (38 jornadas completas por temporada para las dos primeras, y 38 jornadas proyectadas/registradas para 2024). Incluye marcadores finales, sedes, asistencias y resultado 1X2.
- **matches_features** (1,140 filas): Conjunto de variables de ingeniería de características calculadas retrospectivamente con ventanas rodantes (últimos 5 partidos: puntos, goles a favor, goles en contra, diferencia de gol, días de descanso y promedio de puntos acumulados).
- **teams** (24 filas): Catálogo de los 24 clubes que han participado en la Premier League en el periodo analizado, con sus nombres oficiales, identificadores y abreviaturas.
- **standings** (60 filas): Tablas de posiciones oficiales de fin de temporada (20 clubes por temporada, 3 temporadas).
- **teams_clustered** (60 filas): Perfiles de desempeño derivados del modelado no supervisado con PCA (3 componentes principales) y K-Means ($k=3$), clasificando a los clubes en *Contendientes al Título*, *Zona Media / Aspirantes Europeos* y *Lucha por la Permanencia*.

---

## 2. Capa SILVER (Fase 2.2 Ampliada)

La capa SILVER contiene datos limpios, estandarizados con tipos nativos y validados mediante esquemas Pydantic V2 a partir de los 10 endpoints de la API BALLDONTLIE.

### 2.1 silver_players (301 filas)
- **Descripción**: Catálogo consolidado de jugadores de la Premier League con atributos demográficos y físicos completos.
- **Campos principales**: `player_id` (PK, INTEGER), `first_name` (VARCHAR), `last_name` (VARCHAR), `display_name` (VARCHAR), `short_name` (VARCHAR), `date_of_birth` (VARCHAR), `age` (INTEGER), `height` (VARCHAR), `weight` (VARCHAR), `citizenship` (VARCHAR), `preferred_foot` (VARCHAR), `source_endpoints` (VARCHAR).
- **Cobertura**: 301 jugadores únicos procedentes de plantillas auditadas y de la muestra exploratoria controlada de jugadores.

### 2.2 silver_team_rosters (172 filas)
- **Descripción**: Registros oficiales de plantillas por club y temporada.
- **Campos principales**: `season` (INTEGER), `team_id` (INTEGER), `player_id` (INTEGER), `jersey_number` (INTEGER), `position` (VARCHAR), `position_abbreviation` (VARCHAR), `is_active` (BOOLEAN).
- **Equipos auditados**: Arsenal (2022 y 2023), Bournemouth (2024), Brighton & Hove Albion (2025) y Manchester United (2025).

### 2.3 silver_team_match_stats (8 filas)
- **Descripción**: Estadísticas colectivas avanzadas de partido para los dos clubes contendientes (2 registros por partido en 4 partidos auditados).
- **Campos principales**: `match_id` (INTEGER), `team_id` (INTEGER), `possession_pct` (FLOAT), `passes` (INTEGER), `pass_accuracy_pct` (FLOAT), `shots` (INTEGER), `shots_on_target` (INTEGER), `shots_inside_box` (INTEGER), `expected_goals` (FLOAT), `big_chances` (INTEGER), `corners` (INTEGER), `fouls` (INTEGER), `yellow_cards` (INTEGER), `red_cards` (INTEGER), `tackles` (INTEGER), `saves` (INTEGER).

### 2.4 silver_match_events (59 filas)
- **Descripción**: Cronología exacta de sucesos clave de los partidos auditados.
- **Campos principales**: `event_id` (BIGINT), `match_id` (INTEGER), `team_id` (INTEGER), `event_type` (VARCHAR: goal, card, substitution, etc.), `event_time` (INTEGER: minuto), `period` (INTEGER: 1 o 2), `player_id` (INTEGER), `secondary_player_id` (INTEGER: asistidor o sustituto), `goal_type` (VARCHAR), `is_own_goal` (BOOLEAN).

### 2.5 silver_match_lineups (160 filas)
- **Descripción**: Alineaciones titulares (11) y suplentes (9) por club en los 4 partidos auditados ($4 \times 2 \times 20 = 160$).
- **Campos principales**: `match_id` (INTEGER), `team_id` (INTEGER), `player_id` (INTEGER), `is_starter` (BOOLEAN), `position` (VARCHAR), `position_abbreviation` (VARCHAR), `formation_position` (INTEGER), `jersey_number` (INTEGER).

### 2.6 silver_player_match_stats (160 filas)
- **Descripción**: Desempeño individual de los 20 jugadores convocados por equipo en los 4 partidos auditados.
- **Campos principales**: `match_id`, `player_id`, `team_id`, `minutes_played`, `goals`, `assists`, `shots_total`, `shots_on_target`, `expected_goals` (xG), `expected_assists` (xA), `passes_total`, `passes_accuracy_pct`, `key_passes`, `tackles_total`, `ground_duels_won`.

### 2.7 silver_match_shots (23 filas)
- **Descripción**: Disparos espaciales registrados con geolocalización y métricas de probabilidad de gol para el partido 1932 (Brighton vs Man United, temporada 2025).
- **Campos principales**: `id`, `match_id`, `player_id`, `team_id`, `is_home`, `shot_type`, `situation`, `body_part`, `goal_type`, `xg` (FLOAT), `xgot` (FLOAT), `player_x`, `player_y`, `goal_mouth_x`, `goal_mouth_y`, `time_minute`.

### 2.8 silver_match_momentum (92 filas)
- **Descripción**: Serie temporal de presión ofensiva minuto a minuto (1 a 90+2) del partido 1932.
- **Campos principales**: `match_id`, `minute` (FLOAT), `value` (FLOAT: positivo indica presión local, negativo indica presión visitante), `seq_id`.

### 2.9 silver_match_best_players (14 filas)
- **Descripción**: Calificaciones individuales y designación de Jugador del Partido (MVP/Man of the Match).
- **Campos principales**: `match_id`, `player_id`, `team_id`, `is_home`, `side_rank`, `is_man_of_match`, `rating` (FLOAT).

### 2.10 silver_match_pregame_forms (2 filas)
- **Descripción**: Estado de forma previo al encuentro para Brighton y Manchester United antes del partido 1932.
- **Campos principales**: `match_id`, `team_id`, `is_home`, `avg_rating`, `position`, `value`, `form_sequence` (ej. 'WDWLW').

### 2.11 silver_matches (1,141 filas)
- **Descripción**: Consolidación de los 1,140 partidos de la Fase 1 más el partido 1932 de la temporada 2025.

---

## 3. Capa GOLD (Consumo Analítico Especializado)

### 3.1 gold_player_performance_summary (148 filas)
- **Propósito**: Vista agregada del rendimiento individual de los 148 jugadores únicos analizados en los 4 partidos auditados.
- **Métricas**: `matches_analyzed`, `total_minutes`, `total_goals`, `total_assists`, `total_shots`, `total_shots_on_target`, `total_xg`, `total_xa`, `total_passes`, `total_passes_accurate`, `avg_rating`, `coverage_scope`.
- **Regla Metodológica**: Etiquetada explícitamente con `Muestra Auditada EPL (1-4 partidos)`. Nunca debe presentarse como acumulado de una temporada completa de 38 jornadas.

### 3.2 gold_match_deep_analytics (4 filas)
- **Propósito**: Tablero unificado de análisis avanzado para los 4 partidos auditados: 6590 (2022), 8141 (2023), 371 (2024) y 1932 (2025).
- **Métricas**: Posesión local/visita, tiros totales, tiros al arco, xG local y visita, total de disparos avanzados, observaciones de momentum e índice promedio de presión.

### 3.3 gold_tactical_lineups_events (160 filas)
- **Propósito**: Alineaciones tácticas cruzadas con los eventos del partido, identificando titulares, suplentes, dorsales, posiciones y goles anotados por cada futbolista en el encuentro.
