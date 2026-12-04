"""Balanced logistic only: conventional, training-OOF weight correction, temperature."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score,confusion_matrix,log_loss,classification_report
import o7_runner as base
import o9_runner as prior

VARIANTS={'1x2':('o7_reference','o9_players','o9_combined'),'over_under':('o9_combined',),'btts':('o9_combined',)}
ALPHAS=np.linspace(0,1,11)
TEMPERATURES=(.5,.75,1.,1.5,2.)

def weight_vector(labels,classes):
 counts=pd.Series(labels).value_counts()
 return np.array([len(labels)/(len(classes)*counts[c]) for c in classes],dtype=float)

def corrected(prob,weights,alpha):
 adjusted=np.asarray(prob,dtype=float)/np.asarray(weights,dtype=float)**alpha
 return adjusted/adjusted.sum(axis=1,keepdims=True)

def temperature(prob,value):
 logits=np.log(np.maximum(prob,1e-12))/value
 scaled=np.exp(logits-logits.max(axis=1,keepdims=True))
 return scaled/scaled.sum(axis=1,keepdims=True)

def oof(train,features,target,config,classes):
 pieces=[]
 for year in sorted(train.season.unique())[1:]:
  fit=train[train.season<year];val=train[train.season==year]
  model=base.model(config).fit(fit[features],fit[target])
  probs=model.predict_proba(val[features])
  ordered=np.column_stack([probs[:,list(model.classes_).index(c)] for c in classes])
  pieces.append((val[target].to_numpy(),ordered,weight_vector(fit[target],classes)))
 if not pieces:raise ValueError('no_internal_oof')
 return pieces

def choose_alpha(pieces,classes):
 scored=[]
 for alpha in ALPHAS:
  actual=np.concatenate([p[0] for p in pieces]);predicted=np.concatenate([[classes[i] for i in corrected(p[1],p[2],alpha).argmax(axis=1)] for p in pieces])
  scored.append((f1_score(actual,predicted,labels=classes,average='macro',zero_division=0),accuracy_score(actual,predicted),-alpha,float(alpha)))
 return max(scored)[-1]

def choose_temperature(pieces,classes):
 actual=np.concatenate([p[0] for p in pieces]);prob=np.vstack([p[1] for p in pieces])
 return min(TEMPERATURES,key=lambda value:log_loss(actual,temperature(prob,value),labels=classes))

def configs(feature_count):
 baseline=[{'C':c,'penalty':'l2','scaler':'standard','interaction':False} for c in (.01,.1,1.,10.)]
 selected=[{'C':c,'penalty':'l2','scaler':'standard','interaction':False,'select_k':k,'selection':method} for c in (.1,1.) for k in (10,20,30) for method in ('f','mutual') if k<=feature_count]
 pca=[{'C':c,'penalty':'l2','scaler':'standard','interaction':False,'pca':k} for c in (.1,1.) for k in (5,10) if k<=feature_count]
 elastic=[{'C':c,'penalty':'elasticnet','l1_ratio':.5,'scaler':'robust','interaction':False} for c in (.1,1.)]
 return baseline+selected+pca+elastic

def metrics(actual,prob,classes):
 pred=np.array(classes)[prob.argmax(axis=1)]
 report=classification_report(actual,pred,labels=classes,output_dict=True,zero_division=0)
 return {'accuracy':float(accuracy_score(actual,pred)),'f1_macro':float(f1_score(actual,pred,labels=classes,average='macro',zero_division=0)),'balanced_accuracy':float(balanced_accuracy_score(actual,pred)),'log_loss':float(log_loss(actual,prob,labels=classes)),'brier_multiclass':float(np.mean(np.sum((prob-np.eye(len(classes))[[classes.index(v) for v in actual]])**2,axis=1))),'confusion_matrix':confusion_matrix(actual,pred,labels=classes).tolist(),'per_class':{c:{k:report[c][k] for k in ('precision','recall','f1-score','support')} for c in classes},'predicted':pred}

def run(source,output,limit):
 manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'));path=source/'features_o9.parquet'
 if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['sha256']:raise ValueError('snapshot_hash_mismatch')
 frame=pd.read_parquet(path)
 if len(frame)!=1900 or set(frame.season)!=set(range(2019,2024)):raise ValueError('reserved_or_incomplete_seasons')
 output.mkdir(parents=True,exist_ok=True);start=time.monotonic();results=[]
 for mode,variants in VARIANTS.items():
  target=base.TARGETS[mode];classes=base.LABELS[mode]
  for variant in variants:
   if time.monotonic()-start>limit:break
   features=prior.features(frame,variant);grid=configs(len(features)) if mode=='1x2' else configs(len(features))[:8]
   evidence={strategy:[] for strategy in ('conventional','corrected','temperature')};folds={strategy:[] for strategy in evidence}
   for year in (2021,2022,2023):
    if time.monotonic()-start>limit:break
    train=frame[frame.season<year];held=frame[frame.season==year]
    chosen=base.inner(train,features,target,grid)
    internal=oof(train,features,target,chosen,classes)
    alpha=choose_alpha(internal,classes);temp=choose_temperature(internal,classes)
    fitted=base.model(chosen).fit(train[features],train[target]);p=fitted.predict_proba(held[features]);original=np.column_stack([p[:,list(fitted.classes_).index(c)] for c in classes]);w=weight_vector(train[target],classes)
    selected_features=[features[i] for i in fitted.named_steps['select'].get_support(indices=True)] if 'select' in fitted.named_steps else features
    probabilities={'conventional':original,'corrected':corrected(original,w,alpha),'temperature':temperature(original,temp)}
    for strategy,prob in probabilities.items():
     result=metrics(held[target].to_numpy(),prob,classes);pred=result.pop('predicted')
     folds[strategy].append({'year':year,'parameters':chosen,'class_weight':'balanced','alpha':alpha if strategy=='corrected' else None,'temperature':temp if strategy=='temperature' else None,'selected_features':selected_features,'coefficients':fitted.named_steps['model'].coef_.tolist(),'intercept':fitted.named_steps['model'].intercept_.tolist(),**result})
     for item,actual,guess,row,raw in zip(held.itertuples(),held[target],pred,prob,original):
      record={'match_id':int(item.match_id),'season':year,'match_date':str(item.match_date),'home_score':int(item.home_score),'away_score':int(item.away_score),'actual':actual,'predicted':guess,'correct':bool(actual==guess)}
      record.update({'p_'+c.lower():float(row[i]) for i,c in enumerate(classes)})
      record.update({'p_original_'+c.lower():float(raw[i]) for i,c in enumerate(classes)})
      evidence[strategy].append(record)
   if any(len(folds[strategy])!=3 for strategy in evidence):break
   for strategy in evidence:
    identifier=f'{mode}_{variant}_{strategy}'
    pd.DataFrame(evidence[strategy]).to_csv(output/f'predictions_{identifier}.csv',index=False)
    results.append({'id':identifier,'mode':mode,'variant':variant,'strategy':strategy,'features':features,'folds':folds[strategy],'accuracy':float(np.mean([f['accuracy'] for f in folds[strategy]])),'f1_macro':float(np.mean([f['f1_macro'] for f in folds[strategy]]))})
   base.atomic_json(output/'results.json',results)
   pd.DataFrame([{k:v for k,v in r.items() if k not in ('features','folds')} for r in results]).to_csv(output/'results.csv',index=False)
   base.atomic_json(output/'state.json',{'state':'RUNNING','completed':len(results),'elapsed_seconds':time.monotonic()-start})
 base.atomic_json(output/'state.json',{'state':'COMPLETED' if len(results)==15 else 'TIME_LIMIT','completed':len(results),'elapsed_seconds':time.monotonic()-start})

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--max-seconds',type=int,default=1200)
 args=parser.parse_args();run(args.input,args.output,args.max_seconds)
