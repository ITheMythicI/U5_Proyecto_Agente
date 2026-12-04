import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'docker'/'deterministic'))
import o7_runner,o11_runner

def test_o11_context_only_allowed_and_balanced():
 frame=pd.read_parquet(Path(__file__).resolve().parents[1]/'data/experimental/o11_lr_context/features_o11.parquet')
 assert len(frame)==1900 and frame.match_id.nunique()==1900 and set(frame.season)==set(range(2019,2024))
 for variants in o11_runner.VARIANTS.values():
  for variant in variants:
   assert not set(o11_runner.features(frame,variant))&{'home_score','away_score','resultado_1x2','target_btts','target_over_under'}
 assert all(o7_runner.model(config)[-1].class_weight=='balanced' and o7_runner.model(config)[-1].max_iter>=5000 for config in o11_runner.configs())
