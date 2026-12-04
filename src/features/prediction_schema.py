"""Contrato único de variables para los modelos 1X2 prepartido.

Las columnas son causales: cada valor debe estar disponible antes del saque
inicial.  Mantener este contrato fuera de módulos de entrenamiento evita que
la interfaz del agente construya un vector distinto al usado por el modelo.
"""

PREDICTION_FEATURE_COLS = (
    "home_pts_ult5", "home_gf_ult5", "home_ga_ult5", "home_gd_ult5",
    "away_pts_ult5", "away_gf_ult5", "away_ga_ult5", "away_gd_ult5",
    "diff_pts_ult5", "diff_gd_ult5", "home_cum_ppg", "away_cum_ppg",
    "diff_cum_ppg", "home_home_ppg_ult5", "away_away_ppg_ult5",
    "diff_venue_ppg_ult5", "home_home_gd_ult5", "away_away_gd_ult5",
    "diff_venue_gd_ult5", "h2h_home_games_tracked", "h2h_home_ppg_ult5",
    "h2h_home_gd_ult5", "home_elo_pre", "away_elo_pre", "elo_diff_pre",
    "home_rest_days", "away_rest_days", "diff_rest_days",
)


def ordered_feature_frame(frame):
    """Return a frame in the strict serialized-model feature order."""
    missing = [column for column in PREDICTION_FEATURE_COLS if column not in frame.columns]
    if missing:
        raise ValueError(f"Faltan variables requeridas por el modelo: {missing}")
    return frame.loc[:, list(PREDICTION_FEATURE_COLS)]
