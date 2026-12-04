import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'docker'/'deterministic'))
import o8_runner,o7_runner

def test_o8_all_variants_are_balanced_logistic_and_causal_fields_only():
    frame=pd.read_parquet(Path(__file__).resolve().parents[1]/'data/experimental/o8_lr_advanced/features_o8_v2.parquet')
    assert len(frame)==1900 and set(frame.season)==set(range(2019,2024))
    for variants in o8_runner.VARIANTS.values():
        for variant in variants:
            columns=o8_runner.features(frame,variant)
            assert columns and not set(columns)&{'home_score','away_score','target_over_under','target_btts','resultado_1x2'}
    assert all(o7_runner.model(config)[-1].class_weight=='balanced' for config in o8_runner.configs())
