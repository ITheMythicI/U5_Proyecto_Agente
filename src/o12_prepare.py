"""Independent position aggregates from prior matches, joined by real IDs."""
from pathlib import Path
from collections import defaultdict
import hashlib,json
import numpy as np,pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def category(text):
 word=str(text or '').lower()
 if 'goalkeeper' in word or 'keeper' in word:return 'GK'
 if 'defen' in word or 'back' in word:return 'DEF'
 if 'midfield' in word:return 'MID'
 if 'forward' in word or 'striker' in word or 'winger' in word:return 'FWD'
 return None

def records(root,endpoint):
 for season in range(2019,2024):
  for path in (root/f'data/raw/extended/{endpoint}/season_{season}').glob('*.json'):
   for item in json.loads(path.read_text(encoding='utf-8')).get('data',[]):yield item

def prepare(root=ROOT):
 root=Path(root);source=root/'data/experimental/o11_lr_context/features_o11.parquet';frame=pd.read_parquet(source)
 lineups=pd.DataFrame(records(root,'match_lineups'))
 lineups['player_id']=lineups.player.map(lambda item:item.get('id') if isinstance(item,dict) else None)
 lineups['category']=lineups.position.map(category)
 lineups=lineups.drop_duplicates(['match_id','team_id','player_id'])[['match_id','team_id','player_id','category']]
 stats=pd.DataFrame(records(root,'player_match_stats')).drop_duplicates(['match_id','team_id','player_id'])
 joined=stats.merge(lineups,on=['match_id','team_id','player_id'],how='inner',validate='one_to_one')
 joined=joined[joined.category.notna()].copy()
 columns=['minutes_played','goals','assists','shots_total','saves','tackles','clearances']
 for field in columns:joined[field]=pd.to_numeric(joined[field],errors='coerce')
 per=joined.groupby(['match_id','team_id','category'])[columns].sum(min_count=1).reset_index()
 lookup={(int(r.match_id),int(r.team_id),r.category):r for r in per.itertuples()}
 raw=[]
 for season in range(2019,2024):raw.extend(json.loads((root/f'data/raw/matches_{season}.json').read_text(encoding='utf-8'))['data'])
 matches=pd.DataFrame(raw).drop_duplicates('id');matches=matches[matches.id.isin(frame.match_id)].sort_values(['date','id']).copy();matches['day']=matches.date.str[:10]
 history=defaultdict(list);rows=[]
 measures={'FWD':('goals','shots_total'),'MID':('assists','goals'),'DEF':('tackles','clearances'),'GK':('saves','minutes_played')}
 for day,group in matches.groupby('day',sort=True):
  pending=[]
  for match in group.itertuples():
   row={'match_id':int(match.id)}
   for side,team in (('home',int(match.home_team_id)),('away',int(match.away_team_id))):
    for position,fields in measures.items():
     past=history[(team,position)][-5:]
     for field in fields:
      valid=[r for r in past if pd.notna(getattr(r,'minutes_played')) and pd.notna(getattr(r,field))]
      minutes=sum(float(r.minutes_played) for r in valid)
      row[f'{side}_{position.lower()}_{field}_per90_r5']=sum(float(getattr(r,field)) for r in valid)*90/minutes if minutes>=90 else np.nan
     item=lookup.get((int(match.id),team,position))
     if item is not None:pending.append((team,position,item))
   rows.append(row)
  for team,position,item in pending:history[(team,position)].append(item)
 combined=frame.merge(pd.DataFrame(rows),on='match_id',validate='one_to_one')
 if len(combined)!=1900 or combined.match_id.duplicated().any():raise ValueError('invalid_o12_join')
 added=[c for c in combined if c not in frame]
 coverage={c:float(combined[c].notna().mean()) for c in added}
 selected=[c for c in added if coverage[c]>=.5]
 output=root/'data/experimental/o12_lr_position';output.mkdir(parents=True,exist_ok=True);path=output/'features_o12.parquet'
 if path.exists():raise FileExistsError('o12_snapshot_exists')
 combined[frame.columns.tolist()+selected].to_parquet(path,index=False)
 manifest={'rows':1900,'seasons':list(range(2019,2024)),'matched_player_rows':len(joined),'position_counts':joined.category.value_counts().to_dict(),'coverage':coverage,'selected_features':selected,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'causal':'position match aggregates enter team histories only after that date group'}
 (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 return manifest

if __name__=='__main__':print(json.dumps(prepare(),ensure_ascii=False,indent=2))
