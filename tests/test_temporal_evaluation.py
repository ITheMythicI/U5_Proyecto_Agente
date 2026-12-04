"""Pruebas de contrato para la evaluación 1X2 causal."""

from src.features.feature_pipeline import generate_match_features
from src.models.evaluate_temporal import FEATURES


def test_enhanced_features_are_available_and_pre_match_only():
    frame, _ = generate_match_features(persist=False)

    assert len(frame) == 1140
    assert set(FEATURES).issubset(frame.columns)
    assert "home_score" not in FEATURES
    assert "away_score" not in FEATURES
    assert frame.loc[frame["season"] == 2024, "split_set"].eq("test").all()


def test_elo_starts_neutral_and_is_not_the_target():
    frame, _ = generate_match_features(persist=False)
    first = frame.iloc[0]

    assert first["home_elo_pre"] == 1500.0
    assert first["away_elo_pre"] == 1500.0
    assert "resultado_1x2" not in FEATURES
