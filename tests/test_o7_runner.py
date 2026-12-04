import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "deterministic"))
import o7_runner
from sklearn.linear_model import LogisticRegression

def test_all_candidates_remain_balanced_logistic():
    for config in o7_runner.configs():
        fitted = o7_runner.model(config)
        assert isinstance(fitted[-1], LogisticRegression)
        assert fitted[-1].class_weight == "balanced"
    assert len(o7_runner.configs()) == 24
