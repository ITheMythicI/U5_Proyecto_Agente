"""Regression checks for the independent O12 closure verifier."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import close_o12_experiment as close


def test_real_o12_predictions_and_inventory_are_complete():
    inventory = close.integrity()
    assert inventory['files'] == inventory['identical_before_after_current'] == 16
    results = close.json.loads((close.O12 / 'results.json').read_text(encoding='utf-8'))
    assert len(results) == 9
    for result in results:
        score, _ = close.score_prediction(close.O12 / f"predictions_{result['id']}.csv", result['mode'])
        assert score['matches'] == 1140
        assert score['coverage'] == 1
        assert score['accuracy'] == pytest.approx(result['accuracy'])


def test_duplicate_or_invalid_probability_is_rejected(tmp_path):
    source = close.O12 / 'predictions_1x2_o9_players_full.csv'
    data = pd.read_csv(source)
    duplicate = tmp_path / 'duplicate.csv'
    data.loc[1, 'match_id'] = data.loc[0, 'match_id']
    data.to_csv(duplicate, index=False)
    with pytest.raises(ValueError, match='incomplete_or_duplicate'):
        close.score_prediction(duplicate, '1x2')
    data = pd.read_csv(source)
    data.loc[0, 'p_local'] = 2.0
    invalid = tmp_path / 'invalid.csv'
    data.to_csv(invalid, index=False)
    with pytest.raises(ValueError, match='bad_probabilities'):
        close.score_prediction(invalid, '1x2')


def test_o12_double_chance_matches_existing_independent_export():
    stored = {row['id']: row for row in close.json.loads((close.O12 / 'results_double_chance.json').read_text(encoding='utf-8'))}
    for identifier in stored:
        data = pd.read_csv(close.O12 / f'predictions_{identifier}.csv')
        fresh = close.double_chance(data)
        assert fresh['correct'] == stored[identifier]['correct']
        assert fresh['accuracy'] == pytest.approx(stored[identifier]['coverage_accuracy'])


def test_export_labels_match_hashed_snapshot_and_tampering_is_rejected():
    manifest = close.json.loads((close.ROOT / 'data/experimental/o12_lr_position/manifest.json').read_text(encoding='utf-8'))
    snapshot_path = close.ROOT / 'data/experimental/o12_lr_position/features_o12.parquet'
    assert close.sha(snapshot_path) == manifest['sha256']
    snapshot = pd.read_parquet(snapshot_path)
    exported = pd.read_csv(close.O12 / 'predictions_1x2_o9_players_full.csv')
    close.verify_against_snapshot(exported, snapshot, '1x2')
    altered = exported.copy()
    altered.loc[0, 'actual'] = 'Empate' if altered.loc[0, 'actual'] != 'Empate' else 'Local'
    with pytest.raises(ValueError, match='export_label_or_match_mismatch'):
        close.verify_against_snapshot(altered, snapshot, '1x2')


def test_selected_procedures_have_one_fixed_hyperparameter_set():
    for mode, (stage, identifier) in close.SELECTED.items():
        procedure = close.selected_procedure(mode, stage, identifier, {})
        assert procedure['class_weight'] == 'balanced'
        assert procedure['fixed_hyperparameters']
        assert set(procedure['outer_fold_parameters_observed']) == {'2021', '2022', '2023'}
        assert all(setting == procedure['fixed_hyperparameters'] for setting in procedure['outer_fold_parameters_observed'].values())
