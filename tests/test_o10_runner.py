import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'docker'/'deterministic'))
import o10_runner,o7_runner

def test_known_weight_correction_and_temperature():
    original=np.array([[.2,.5,.3]])
    weights=np.array([2.,1.,1.])
    assert np.allclose(o10_runner.corrected(original,weights,0),original)
    assert np.allclose(o10_runner.corrected(original,weights,1),[[.111111111111,.555555555556,.333333333333]])
    assert np.allclose(o10_runner.corrected(original,weights,.5).sum(axis=1),1)
    assert np.array_equal(o10_runner.temperature(original,2).argmax(axis=1),original.argmax(axis=1))

def test_balanced_only_and_bounded_search():
    assert all(o7_runner.model(config)[-1].class_weight=='balanced' for config in o10_runner.configs(44))
    assert len(o10_runner.configs(44))<400

def test_mutual_information_and_pca_fit_only_on_given_training():
    x=np.tile(np.arange(30,dtype=float).reshape(-1,1),(1,12)) + np.arange(12)
    y=np.array(['Empate','Local','Visita']*10)
    for setting in ({'C':.1,'penalty':'l2','scaler':'standard','interaction':False,'select_k':5,'selection':'mutual'}, {'C':.1,'penalty':'l2','scaler':'standard','interaction':False,'pca':5}):
        fitted=o7_runner.model(setting).fit(x[:24],y[:24])
        assert fitted[-1].class_weight=='balanced'
        assert fitted.predict_proba(x[24:]).shape==(6,3)
