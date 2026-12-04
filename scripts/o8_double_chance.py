"""Evaluate Double Chance from completed O8 balanced logistic 1X2 predictions."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd

CHOICES={'1X':{'Local','Empate'},'X2':{'Empate','Visita'},'12':{'Local','Visita'}}

def evaluate(directory:Path):
 results=json.loads((directory/'results.json').read_text(encoding='utf-8'))
 output=[]
 for row in results:
  if row['mode']!='1x2':continue
  if any(fold['parameters'].get('class_weight','balanced')!='balanced' for fold in row['folds']):raise ValueError('not_balanced')
  frame=pd.read_csv(directory/f"predictions_{row['id']}.csv")
  if len(frame)!=1140 or frame.match_id.duplicated().any():raise ValueError('incomplete_1x2')
  probs=np.column_stack([frame.p_local+frame.p_empate,frame.p_empate+frame.p_visita,frame.p_local+frame.p_visita])
  chosen=np.array(list(CHOICES))[np.argmax(probs,axis=1)]
  correct=np.array([actual in CHOICES[choice] for actual,choice in zip(frame.actual,chosen)])
  output.append({'id':row['id'],'matches':1140,'correct':int(correct.sum()),'coverage_accuracy':float(correct.mean()),'constant_baselines':{key:float(frame.actual.isin(classes).mean()) for key,classes in CHOICES.items()},'selection_frequency':{key:int(sum(chosen==key)) for key in CHOICES},'by_season':{str(year):float(correct[frame.season.to_numpy()==year].mean()) for year in (2021,2022,2023)}})
 (directory/'results_double_chance.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
 pd.DataFrame(output).to_csv(directory/'results_double_chance.csv',index=False)
 return output

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);print(json.dumps(evaluate(parser.parse_args().directory),ensure_ascii=False,indent=2))
