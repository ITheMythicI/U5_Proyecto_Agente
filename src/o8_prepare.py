"""Independent O8 features; update all same-date matches after their features."""
from __future__ import annotations
import hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np,pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def prepare(root=ROOT):
 root=Path(root)
 prior=root/'data/experimental/o7_lr_balanced/features_o7.parquet'
 frame=pd.read_parquet(prior)
 original=[]
 for season in range(2019,2024):
  original.extend(json.loads((root/f'data/raw/matches_{season}.json').read_text(encoding='utf-8'))['data'])
 matches=pd.DataFrame(original).drop_duplicates('id')
 matches=matches[matches.id.isin(frame.match_id)].sort_values(['date','id'])
 elo=frame.set_index('match_id')[['home_elo_pre','away_elo_pre']]
 history=defaultdict(list); derived=[]
 matches['calendar_day']=matches['date'].str[:10]
 for date,group in matches.groupby('calendar_day',sort=True):
  pending=[]
  for match in group.itertuples():
   home,away=int(match.home_team_id),int(match.away_team_id)
   record={'match_id':int(match.id)}
   for side,team in (('home',home),('away',away)):
    past=history[team]
    for window in (5,):
     recent=past[-window:]
     for metric in ('gf','ga','points','draw','btts','over','opp_elo'):
      record[f'{side}_{metric}_r{window}']=float(np.mean([r[metric] for r in recent])) if recent else np.nan
     record[f'{side}_gf_std_r{window}']=float(np.std([r['gf'] for r in recent])) if len(recent)>1 else np.nan
    if past:
     weights=np.exp(np.linspace(-1.5,0,min(10,len(past))))
     recent=past[-len(weights):]
     record[f'{side}_gf_ema']=float(np.average([r['gf'] for r in recent],weights=weights))
     record[f'{side}_points_ema']=float(np.average([r['points'] for r in recent],weights=weights))
    else:
     record[f'{side}_gf_ema']=np.nan;record[f'{side}_points_ema']=np.nan
   derived.append(record)
   hs,aw=int(match.home_score),int(match.away_score)
   e=elo.loc[int(match.id)]
   pending.append((home,{'gf':hs,'ga':aw,'points':3 if hs>aw else 1 if hs==aw else 0,'draw':int(hs==aw),'btts':int(hs>0 and aw>0),'over':int(hs+aw>=3),'opp_elo':float(e.away_elo_pre)}))
   pending.append((away,{'gf':aw,'ga':hs,'points':3 if aw>hs else 1 if hs==aw else 0,'draw':int(hs==aw),'btts':int(hs>0 and aw>0),'over':int(hs+aw>=3),'opp_elo':float(e.home_elo_pre)}))
  for team,result in pending:history[team].append(result)
 combined=frame.merge(pd.DataFrame(derived),on='match_id',validate='one_to_one')
 if len(combined)!=1900 or set(combined.season)!=set(range(2019,2024)):raise ValueError('invalid_o8_coverage')
 for side in ('home','away'):
  combined[f'{side}_gf_trend_3_10']=combined[f'{side}_gf_r3']-combined[f'{side}_gf_r10']
  combined[f'{side}_shot_accuracy_pre']=combined[f'{side}_shots_on_target_r5']/combined[f'{side}_shots_r5'].replace(0,np.nan)
  combined[f'{side}_goal_efficiency_pre']=combined[f'{side}_gf_r5']/combined[f'{side}_shots_on_target_r5'].replace(0,np.nan)
 combined['absolute_elo_gap']=abs(combined.home_elo_pre-combined.away_elo_pre)
 combined['absolute_form_gap']=abs(combined.home_points_r5-combined.away_points_r5)
 combined['attack_defence_gap']=combined.home_gf_r5-combined.away_ga_r5
 combined['draw_similarity']=abs(combined.home_draw_r5-combined.away_draw_r5)
 out=root/'data/experimental/o8_lr_advanced';out.mkdir(parents=True,exist_ok=True)
 path=out/'features_o8_v2.parquet'
 if path.exists():raise FileExistsError('o8 snapshot already exists')
 combined.to_parquet(path,index=False)
 fields=[c for c in combined if c not in frame.columns]
 manifest={'rows':1900,'seasons':list(range(2019,2024)),'features_added':fields,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'causal':'history updated after date group; all feature inputs are earlier matches'}
 (out/'manifest_v2.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 return manifest

if __name__=='__main__':print(json.dumps(prepare(),ensure_ascii=False,indent=2))
