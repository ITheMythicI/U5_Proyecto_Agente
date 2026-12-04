import pandas as pd
import pytest
from src.o5_engine import evaluate,pareto,Ledger,inner_select,SPACES,poisson_1x2,soft_vote,temperature_scale,fit_temperature,temporal_oof,temporal_stack,ACCEPTANCE
from src.o5_statistics import dixon_coles_1x2,PoissonStrength,EloThreeWay
def frame():
 rows=[]
 for y in range(2019,2024):
  for i,label in enumerate(['Local','Empate','Visita']*3): rows.append({'season':y,'resultado_1x2':label,'x':float(i),'z':float((i+y)%4)})
 return pd.DataFrame(rows)
def test_temporal_metrics_and_reserved_guard():
 r=evaluate(frame(),['x','z'],'LogisticRegression',{'C':1.0});assert [x['year'] for x in r['folds']]==[2021,2022,2023] and r['draw_recall']>=0
 bad=frame();bad.loc[0,'season']=2024
 with pytest.raises(ValueError,match='reserved_season'):evaluate(bad,['x','z'],'LogisticRegression',{})
def test_pareto_and_incremental_ledger(tmp_path):
 assert pareto([{'f1_macro':.4,'balanced_accuracy':.4,'draw_recall':0,'accuracy':.6,'accuracy_std':.1},{'f1_macro':.5,'balanced_accuracy':.4,'draw_recall':0,'accuracy':.5,'accuracy_std':.1}])[0]['f1_macro']==.5
 l=Ledger(tmp_path/'r.jsonl');l.add({'id':'a'});assert l.seen()=={'a'}
def test_inner_selection_and_probability_models_are_valid():
 f=frame(); p=inner_select(f[f.season<2023],['x','z'],'LogisticRegression',SPACES['LogisticRegression']);assert p in SPACES['LogisticRegression']
 q=poisson_1x2(1.2,.9);assert q.shape==(3,) and abs(q.sum()-1)<1e-9
 assert abs(soft_vote([[[.2,.3,.5]],[[.4,.3,.3]]]).sum()-1)<1e-9
def test_statistical_models_are_normalized_and_prequential():
 assert abs(dixon_coles_1x2(1.1,.8).sum()-1)<1e-9
 p=PoissonStrength(); before=p.predict('A','B');p.update('A','B',2,0);assert abs(before.sum()-1)<1e-9 and abs(p.predict('A','B').sum()-1)<1e-9
 e=EloThreeWay(); before=e.predict('A','B');e.update('A','B','Local');assert abs(before.sum()-1)<1e-9 and e.ratings['A']>e.initial
def test_temporal_calibration_and_stacking_are_oof():
 f=frame();idx,p=temporal_oof(f,['x','z'],'LogisticRegression',{'C':1.0});t=fit_temperature(p,f.loc[idx,'resultado_1x2']);assert abs(temperature_scale(p,t).sum(axis=1)-1).max()<1e-9
 stack=temporal_stack([p,p],f.loc[idx,'resultado_1x2']);assert set(stack.classes_)=={'Local','Empate','Visita'} and ACCEPTANCE['accuracy_min']==.70
