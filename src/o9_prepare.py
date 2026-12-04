"""Create independent O9 snapshot by joining previously audited causal families."""
from pathlib import Path
import hashlib,json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
PLAYER_FIELDS=['players_minutes_played_r5','players_goals_r5','players_assists_r5','players_shots_total_r5','players_shots_on_target_r5','top_scorer_share_r5','top_creator_share_r5','habitual_players_r5']

def prepare(root=ROOT):
 root=Path(root)
 prior=root/'data/experimental/o8_lr_advanced/features_o8_v2.parquet'
 players=root/'data/experimental/o5/families/F2.parquet'
 report=json.loads((root/'data/experimental/o5/families_report.json').read_text(encoding='utf-8'))
 if hashlib.sha256(players.read_bytes()).hexdigest()!=report['families']['F2']['sha256']:raise ValueError('player_family_hash_mismatch')
 left=pd.read_parquet(prior)
 names=[f'{side}_{field}' for side in ('home','away') for field in PLAYER_FIELDS]
 right=pd.read_parquet(players,columns=['match_id','season']+names)
 frame=left.merge(right,on=['match_id','season'],validate='one_to_one')
 if len(frame)!=1900 or frame.match_id.duplicated().any() or set(frame.season)!=set(range(2019,2024)):raise ValueError('invalid_o9_join')
 out=root/'data/experimental/o9_lr_advanced';out.mkdir(parents=True,exist_ok=True)
 path=out/'features_o9.parquet'
 if path.exists():raise FileExistsError('o9_snapshot_exists')
 frame.to_parquet(path,index=False)
 manifest={'rows':1900,'seasons':list(range(2019,2024)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'player_features':names,'source_hashes':{'o8':hashlib.sha256(prior.read_bytes()).hexdigest(),'F2':hashlib.sha256(players.read_bytes()).hexdigest()},'causal':'O8 historical snapshot and O5 F2 rolling pre-match player aggregates'}
 (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 return manifest

if __name__=='__main__':print(json.dumps(prepare(),ensure_ascii=False,indent=2))
