"""O5-0/O5-1 isolated inventory and causal feature-family preparation."""
from __future__ import annotations
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from src.orchestration.historical_snapshot import E4_FEATURES, build_historical_snapshot

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'data'/'experimental'/'o5'
MODELS=ROOT/'models'; ALLOWED={2019,2020,2021,2022,2023}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def inventory():
 rows=[]
 for p in sorted(MODELS.glob('*')):
  if p.is_file(): rows.append({'relative_path':str(p.relative_to(ROOT)),'name':p.name,'size_bytes':p.stat().st_size,'sha256':sha(p),'type':p.suffix.lstrip('.'),'inventoried_at_utc':datetime.now(timezone.utc).isoformat()})
 OUT.mkdir(parents=True,exist_ok=True); (OUT/'operational_models_inventory.json').write_text(json.dumps(rows,indent=2),encoding='utf8'); return rows
def prepare():
 before=inventory(); base=pd.read_parquet(ROOT/'data'/'experimental'/'phase1'/'features_team_r5.parquet'); base=base[base.season.isin(ALLOWED)].copy()
 p1=pd.read_parquet(ROOT/'data'/'experimental'/'phase3'/'p1'/'p1_features.parquet'); p1=p1[p1.season.isin(ALLOWED)]
 players=[c for c in p1 if ('players_' in c or 'top_scorer' in c or 'top_creator' in c or 'contributors' in c or 'habitual' in c) and c not in base]
 # O4 causal feature snapshots are generated from downloaded raw records.
 snap={}
 for phase,alg in [('D2_lineups','LightGBM'),('D3_events','LightGBM'),('D4_combined','LightGBM')]:
  pq,_=build_historical_snapshot(ROOT,phase,alg,OUT/'source'); snap[phase]=pd.read_parquet(pq)
 lineup=[c for c in snap['D2_lineups'] if 'lineup_' in c]; events=[c for c in snap['D3_events'] if 'events_' in c]
 advanced=[]
 for pair in [('home_shots_r5','away_shots_r5'),('home_shots_on_target_r5','away_shots_on_target_r5'),('home_pts_ult5','away_pts_ult5'),('home_gd_ult5','away_gd_ult5')]:
  n=pair[0].replace('home_','abs_').replace('_r5','_gap'); base[n]=(base[pair[0]]-base[pair[1]]).abs(); advanced.append(n)
 base['draw_balance_elo']=base['elo_diff_pre'].abs(); base['draw_balance_form']=base['diff_pts_ult5'].abs(); advanced += ['draw_balance_elo','draw_balance_form']
 playerframe=p1[['match_id',*players]]; frames={'F0':(base,E4_FEATURES),'F1':(base,E4_FEATURES+advanced),'F2':(base.merge(playerframe,on='match_id',how='left'),E4_FEATURES+players),'F3':(base.merge(snap['D2_lineups'][['match_id',*lineup]],on='match_id',how='left'),E4_FEATURES+lineup),'F4':(base.merge(snap['D3_events'][['match_id',*events]],on='match_id',how='left'),E4_FEATURES+events),'F5':(base.merge(playerframe,on='match_id',how='left').merge(snap['D2_lineups'][['match_id',*lineup]],on='match_id',how='left'),E4_FEATURES+players+lineup),'F6':(base.merge(snap['D3_events'][['match_id',*events]],on='match_id',how='left'),E4_FEATURES+advanced+events),'F7':(base.merge(playerframe,on='match_id',how='left').merge(snap['D4_combined'][['match_id',*lineup,*events]],on='match_id',how='left'),E4_FEATURES+advanced+players+lineup+events),'F8':(base,E4_FEATURES+advanced)}
 report={}
 for key,(df,cols) in frames.items():
  out=OUT/'families'; out.mkdir(parents=True,exist_ok=True); path=out/f'{key}.parquet'; df[['match_id','season','match_date','resultado_1x2',*cols]].to_parquet(path,index=False)
  meta={'id':key,'features':cols,'rows':len(df),'seasons':sorted(map(int,df.season.unique())),'duplicates':int(df.match_id.duplicated().sum()),'missing':df[cols].isna().sum().to_dict(),'class_distribution':df.resultado_1x2.value_counts().to_dict(),'sha256':sha(path),'causal':'target match excluded by source rolling constructors'}; (out/f'{key}.manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8'); report[key]=meta
 after=inventory(); fingerprint=lambda rows:[(x['relative_path'],x['size_bytes'],x['sha256']) for x in rows]; integrity=fingerprint(before)==fingerprint(after); (OUT/'families_report.json').write_text(json.dumps({'families':report,'operational_integrity':integrity},indent=2),encoding='utf8'); return report,integrity
if __name__=='__main__':
 r,ok=prepare(); print(json.dumps({'families':{k:len(v['features']) for k,v in r.items()},'operational_integrity':ok}))
