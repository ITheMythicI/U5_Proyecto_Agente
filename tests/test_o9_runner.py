import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'docker'/'deterministic'))
import o9_runner,o7_runner

def test_o9_balanced_and_no_target_features():
    frame=pd.read_parquet(Path(__file__).resolve().parents[1]/'data/experimental/o9_lr_advanced/features_o9.parquet')
    assert len(frame)==1900 and frame.match_id.nunique()==1900 and set(frame.season)==set(range(2019,2024))
    assert len(o9_runner.configs())==36
    for variants in o9_runner.VARIANTS.values():
        for variant in variants:
            columns=o9_runner.features(frame,variant)
            assert not set(columns)&{'resultado_1x2','target_btts','target_over_under','home_score','away_score'}
    assert all(o7_runner.model(config)[-1].class_weight=='balanced' for config in o9_runner.configs())
