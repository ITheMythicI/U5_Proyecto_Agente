"""O12 balanced logistic position ablation and temporal training policies."""
import argparse
from pathlib import Path
import o7_runner as base
import o9_runner as prior

VARIANTS={'1x2':('o9_players_full','o12_position_full','o12_position_recent365','o12_position_recent730','o12_position_decay180','o12_position_decay365','o12_position_decay730'),'over_under':('o12_position_full',),'btts':('o12_position_full',)}
POSITION=[f'{side}_{position}_{field}_per90_r5' for side in ('home','away') for position,fields in (('fwd',('goals','shots_total')),('mid',('assists','goals')),('gk',('saves',))) for field in fields]

def features(frame,variant):
 original=prior.features(frame,'o9_players')
 if variant=='o9_players_full':return original
 if not set(POSITION).issubset(frame.columns):raise ValueError('missing_position_features')
 return list(dict.fromkeys(original+POSITION))

def policy(variant):
 if variant.endswith('recent365'):return {'recent_days':365}
 if variant.endswith('recent730'):return {'recent_days':730}
 for half in (180,365,730):
  if variant.endswith(f'decay{half}'):return {'half_life':half}
 return None

def configs():
 base=[{'C':value,'penalty':'l2','scaler':'standard','interaction':False,'max_iter':5000} for value in (.03,.1,.3,1.,3.)]
 compact=[{'C':.3,'penalty':'l2','scaler':'standard','interaction':False,'max_iter':5000,'correlation_threshold':threshold} for threshold in (.90,.95)]
 return base+compact

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--max-seconds',type=int,default=600)
 args=parser.parse_args()
 base.run(args.input,args.output,args.max_seconds,snapshot_name='features_o12.parquet',variants_by_mode=VARIANTS,feature_builder=features,configuration_grid=configs,strict_convergence=True,policy_builder=policy)
