"""O11 compact context, computed before updating results from the same day."""
from pathlib import Path
from collections import defaultdict
import hashlib,json
import numpy as np,pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def prepare(root=ROOT):
 root=Path(root);source=root/'data/experimental/o9_lr_advanced/features_o9.parquet';frame=pd.read_parquet(source)
 raw=[]
 for season in range(2019,2024):raw.extend(json.loads((root/f'data/raw/matches_{season}.json').read_text(encoding='utf-8'))['data'])
 games=pd.DataFrame(raw).drop_duplicates('id');games=games[games.id.isin(frame.match_id)].sort_values(['date','id']).copy()
 games['day']=games.date.str[:10]
 teams={int(year):set(group.home_team_id.astype(int))|set(group.away_team_id.astype(int)) for year,group in games.groupby('season')}
 points=defaultdict(int);gd=defaultdict(int);played=defaultdict(int);history=defaultdict(list);features=[]
 for (season,day),group in games.groupby(['season','day'],sort=True):
  standing=sorted(teams[int(season)],key=lambda team:(-points[(int(season),team)],-gd[(int(season),team)],team))
  rank={team:i+1 for i,team in enumerate(standing)};leader=max(points[(int(season),team)] for team in teams[int(season)])
  pending=[]
  for match in group.itertuples():
   home,away=int(match.home_team_id),int(match.away_team_id)
   row={'match_id':int(match.id),'home_rank_pre':rank[home],'away_rank_pre':rank[away],'rank_gap_pre':rank[home]-rank[away],'points_gap_pre':points[(int(season),home)]-points[(int(season),away)],'home_leader_gap_pre':leader-points[(int(season),home)],'away_leader_gap_pre':leader-points[(int(season),away)],'home_season_games_pre':played[(int(season),home)],'away_season_games_pre':played[(int(season),away)]}
   for side,team in (('home',home),('away',away)):
    past=history[(int(season),team)][-5:]
    row[f'{side}_clean_sheet_r5']=float(np.mean([x['clean'] for x in past])) if past else np.nan
    row[f'{side}_no_goal_r5']=float(np.mean([x['blank'] for x in past])) if past else np.nan
   features.append(row)
   hs,aw=int(match.home_score),int(match.away_score)
   pending.extend([(home,hs,aw),(away,aw,hs)])
  for team,scored,conceded in pending:
   key=(int(season),team);points[key]+=3 if scored>conceded else 1 if scored==conceded else 0;gd[key]+=scored-conceded;played[key]+=1;history[key].append({'clean':int(conceded==0),'blank':int(scored==0)})
 joined=frame.merge(pd.DataFrame(features),on='match_id',validate='one_to_one')
 if len(joined)!=1900 or set(joined.season)!=set(range(2019,2024)):raise ValueError('invalid_o11_coverage')
 out=root/'data/experimental/o11_lr_context';out.mkdir(parents=True,exist_ok=True);path=out/'features_o11.parquet'
 if path.exists():raise FileExistsError('o11_snapshot_exists')
 joined.to_parquet(path,index=False)
 manifest={'rows':1900,'seasons':list(range(2019,2024)),'added_features':[c for c in joined if c not in frame],'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'causal':'team table and history snapshot before all same-day results'}
 (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 return manifest

if __name__=='__main__':print(json.dumps(prepare(),ensure_ascii=False,indent=2))
