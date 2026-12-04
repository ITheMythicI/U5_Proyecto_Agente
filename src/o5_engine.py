"""O5-2 deterministic experiment engine. It is inert until a later service invokes it."""
from __future__ import annotations
import hashlib,json,time,uuid
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score,log_loss,classification_report,confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
try: from lightgbm import LGBMClassifier
except ImportError: LGBMClassifier=None
LABELS=['Empate','Local','Visita']; ALLOWED={2019,2020,2021,2022,2023}; MAX_INITIAL=45; MAX_TOTAL=500
def outer_splits(frame):
 for year in (2021,2022,2023): yield year,frame[frame.season<year],frame[frame.season==year]
def estimator(name,params,seed):
 if name=='LogisticRegression': return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler()),('model',LogisticRegression(max_iter=1200,random_state=seed,**params))])
 if name=='RandomForest': return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('model',RandomForestClassifier(random_state=seed,n_jobs=6,**params))])
 if name=='ExtraTrees': return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('model',ExtraTreesClassifier(random_state=seed,n_jobs=6,**params))])
 if name=='HistGradientBoosting': return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('model',HistGradientBoostingClassifier(random_state=seed,**params))])
 if name=='LightGBM' and LGBMClassifier: return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('model',LGBMClassifier(random_state=seed,n_jobs=6,verbosity=-1,**params))])
 raise ValueError('unsupported_algorithm')
def metric(y,p,proba,classes):
 full=pd.DataFrame(0.,index=range(len(y)),columns=LABELS);full.loc[:,classes]=proba; r=classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0)
 return {'accuracy':accuracy_score(y,p),'f1_macro':f1_score(y,p,average='macro',zero_division=0),'f1_weighted':f1_score(y,p,average='weighted',zero_division=0),'balanced_accuracy':balanced_accuracy_score(y,p),'log_loss':log_loss(y,full,labels=LABELS),'per_class':{x:{k:r[x][k] for k in ('precision','recall','f1-score','support')} for x in LABELS},'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist(),'coverage':1.0}
def evaluate(frame,features,name,params,seed=42):
 if set(frame.season)-ALLOWED: raise ValueError('reserved_season')
 out=[]
 for year,tr,va in outer_splits(frame):
  m=estimator(name,params,seed);m.fit(tr[features],tr.resultado_1x2);out.append({'year':year,**metric(va.resultado_1x2,m.predict(va[features]),m.predict_proba(va[features]),m.classes_)})
 return {'id':str(uuid.uuid4()),'algorithm':name,'parameters':params,'seed':seed,'folds':out,'accuracy':float(np.mean([x['accuracy'] for x in out])),'f1_macro':float(np.mean([x['f1_macro'] for x in out])),'balanced_accuracy':float(np.mean([x['balanced_accuracy'] for x in out])),'draw_recall':float(np.mean([x['per_class']['Empate']['recall'] for x in out])),'accuracy_std':float(np.std([x['accuracy'] for x in out]))}
def pareto(results):
 return sorted(results,key=lambda x:(-x['f1_macro'],-x['balanced_accuracy'],-x['draw_recall'],-x['accuracy'],x['accuracy_std']))
class Ledger:
 def __init__(self,path): self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
 def add(self,row):
  with self.path.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
 def seen(self): return {json.loads(x)['id'] for x in self.path.read_text(encoding='utf8').splitlines()} if self.path.exists() else set()

# Fixed before productive execution: inner folds choose configurations, never outer labels.
SPACES={'LogisticRegression':[{'C':x,'class_weight':w} for x in (.1,1.) for w in (None,'balanced')],'RandomForest':[{'n_estimators':200,'max_depth':d,'min_samples_leaf':l,'class_weight':w} for d in (4,8) for l in (2,8) for w in (None,'balanced')],'ExtraTrees':[{'n_estimators':200,'max_depth':d,'min_samples_leaf':l,'class_weight':w} for d in (4,8) for l in (1,4) for w in (None,'balanced')],'HistGradientBoosting':[{'learning_rate':lr,'max_iter':n,'max_leaf_nodes':leaf} for lr in (.03,.1) for n in (100,250) for leaf in (7,15)]}
def inner_select(train,features,name,space,seed=42):
 """Select only on expanding inner validation years, returning no outer metrics."""
 candidates=[]
 for params in space:
  scores=[]
  for year in sorted(train.season.unique())[1:]:
   tr,va=train[train.season<year],train[train.season==year]
   if tr.empty or va.empty: continue
   m=estimator(name,params,seed);m.fit(tr[features],tr.resultado_1x2);scores.append(f1_score(va.resultado_1x2,m.predict(va[features]),average='macro',zero_division=0))
  if scores:candidates.append((float(np.mean(scores)),params))
 if not candidates: raise ValueError('no_inner_folds')
 return max(candidates,key=lambda x:x[0])[1]
def normalize_prob(prob,classes):
 out=np.zeros((len(prob),3));
 for i,c in enumerate(classes): out[:,LABELS.index(c)]=prob[:,i]
 return out/out.sum(axis=1,keepdims=True)
def soft_vote(probabilities,weights=None):
 a=np.asarray(probabilities); w=np.ones(len(a)) if weights is None else np.asarray(weights); out=np.average(a,axis=0,weights=w); return out/out.sum(axis=1,keepdims=True)
def hierarchical_prob(x,draw_model,side_model):
 """Two-stage draw/not-draw then Local/Visita; returns LABELS order."""
 d=draw_model.predict_proba(x); dp=d[:,list(draw_model.classes_).index('Empate')]
 s=side_model.predict_proba(x); local=s[:,list(side_model.classes_).index('Local')]
 return np.column_stack([dp,(1-dp)*local,(1-dp)*(1-local)])
def poisson_1x2(home_rate,away_rate,max_goals=8):
 from scipy.stats import poisson
 h=poisson.pmf(np.arange(max_goals+1),max(home_rate,1e-6));a=poisson.pmf(np.arange(max_goals+1),max(away_rate,1e-6));grid=np.outer(h,a);return np.array([np.tril(grid,-1).sum(),np.trace(grid),np.triu(grid,1).sum()])/grid.sum()

ACCEPTANCE={'accuracy_min':.70,'f1_macro_min':.50,'class_recall_min':.20,'coverage_min':1.,'accuracy_std_max':.06}
def temperature_scale(prob,temperature):
 if temperature<=0: raise ValueError('invalid_temperature')
 logits=np.log(np.clip(np.asarray(prob),1e-12,1))/temperature; out=np.exp(logits-logits.max(axis=1,keepdims=True));return out/out.sum(axis=1,keepdims=True)
def fit_temperature(oof_prob,y,grid=(.5,.75,1.,1.5,2.)):
 y=np.asarray(y);return min(grid,key=lambda t:log_loss(y,temperature_scale(oof_prob,t),labels=LABELS))
def temporal_oof(frame,features,name,params,seed=42):
 """OOF probabilities; each row is predicted only by an earlier-time fit."""
 rows=[]
 for year in sorted(frame.season.unique())[1:]:
  tr,va=frame[frame.season<year],frame[frame.season==year]
  if tr.empty or va.empty: continue
  m=estimator(name,params,seed);m.fit(tr[features],tr.resultado_1x2); rows.append((va.index.to_numpy(),normalize_prob(m.predict_proba(va[features]),m.classes_)))
 if not rows: raise ValueError('insufficient_oof')
 idx=np.concatenate([x[0] for x in rows]);return idx,np.vstack([x[1] for x in rows])
def temporal_stack(oof_probabilities,y,seed=42):
 x=np.hstack(oof_probabilities);m=LogisticRegression(C=.3,max_iter=1200,random_state=seed).fit(x,y);return m
