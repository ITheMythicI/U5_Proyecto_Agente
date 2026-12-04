"""O11 compact context ablations with strict balanced-logistic convergence."""
import argparse
from pathlib import Path
import o7_runner as base
import o9_runner as prior

CONTEXT=['home_rank_pre','away_rank_pre','rank_gap_pre','points_gap_pre','home_leader_gap_pre','away_leader_gap_pre','home_season_games_pre','away_season_games_pre','home_clean_sheet_r5','home_no_goal_r5','away_clean_sheet_r5','away_no_goal_r5']
VARIANTS={'1x2':('o7_reference','o9_players','o11_context','o11_players_context'),'over_under':('o11_context',),'btts':('o11_context',)}

def features(frame,variant):
 if variant in ('o7_reference','o9_players'):return prior.features(frame,variant)
 if variant=='o11_context':return list(dict.fromkeys(prior.BASE+prior.TEAM+CONTEXT))
 if variant=='o11_players_context':return list(dict.fromkeys(prior.BASE+prior.TEAM+prior.PLAYER+CONTEXT))
 raise ValueError('unknown_variant')

def configs():
 return [{'C':C,'penalty':penalty,'scaler':'standard','interaction':False,'max_iter':iterations} for C,penalty,iterations in ((.03,'l2',5000),(.3,'l2',5000),(3.,'l2',5000),(.1,'l1',5000),(.3,'l2',10000))]

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--max-seconds',type=int,default=900)
 args=parser.parse_args()
 base.run(args.input,args.output,args.max_seconds,snapshot_name='features_o11.parquet',variants_by_mode=VARIANTS,feature_builder=features,configuration_grid=configs,strict_convergence=True)
