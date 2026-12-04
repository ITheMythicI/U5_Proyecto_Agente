import sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'docker'/'deterministic'))
import o7_runner,o12_runner

def test_temporal_weights_and_balanced_only():
 train=pd.DataFrame({'season':[2019,2019,2019,2020,2020,2020],'match_date':['2019-01-01','2019-04-01','2019-07-01','2020-01-01','2020-04-01','2020-07-01'],'resultado_1x2':['Empate','Local','Visita']*2})
 held=pd.DataFrame({'match_date':['2021-01-01']})
 recent,weights=o7_runner.temporal_training(train,held,{'half_life':180})
 assert len(recent)==6 and weights[0]<weights[-1] and abs(weights.mean()-1)<1e-12
 assert o12_runner.policy('o12_position_recent365')=={'recent_days':365}
 assert all(o7_runner.model(config)[-1].class_weight=='balanced' for config in o12_runner.configs())

def test_redundancy_filter_uses_fit_data_only():
 train=np.array([[1.,1.,0.],[2.,2.,1.],[3.,3.,0.],[4.,4.,1.]])
 transformer=o7_runner.RedundancyFilter(.95).fit(train)
 assert transformer.keep_indices_==[0,2]
 holdout=np.array([[10.,-10.,1.]])
 assert transformer.transform(holdout).shape==(1,2)
