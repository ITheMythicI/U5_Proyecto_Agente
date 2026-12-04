"""O9 fixed balanced-logistic search with player aggregates and fold-local selection."""
import argparse
from pathlib import Path
import o7_runner as base

VARIANTS={"1x2":("o7_reference","o8_team","o9_players","o9_combined"),"over_under":("o8_team","o9_combined"),"btts":("o8_team","o9_combined")}
BASE=["home_elo_pre","away_elo_pre","home_pts_ult5","away_pts_ult5","home_gf_r3","away_gf_r3","home_ga_r3","away_ga_r3","home_gf_r10","away_gf_r10","home_draw_r3","away_draw_r3","home_over_r10","away_over_r10"]
TEAM=["home_gf_r5","away_gf_r5","home_ga_r5","away_ga_r5","home_points_r5","away_points_r5","home_opp_elo_r5","away_opp_elo_r5","home_gf_ema","away_gf_ema","absolute_elo_gap","absolute_form_gap","attack_defence_gap","draw_similarity"]
PLAYER=[f"{side}_{field}" for side in ("home","away") for field in ("players_minutes_played_r5","players_goals_r5","players_assists_r5","players_shots_total_r5","players_shots_on_target_r5","top_scorer_share_r5","top_creator_share_r5","habitual_players_r5")]

def features(frame,variant):
    fields={"o7_reference":BASE,"o8_team":BASE+TEAM,"o9_players":BASE+PLAYER,"o9_combined":BASE+TEAM+PLAYER}[variant]
    if not set(fields).issubset(frame.columns):raise ValueError('missing_features')
    return list(dict.fromkeys(fields))

def configs():
    baseline=[{"C":C,"penalty":penalty,"scaler":"standard","interaction":False} for C in (.003,.03,.3,3.,30.) for penalty in ("l1","l2")]
    subsets=[{"C":C,"penalty":"l2","scaler":"standard","interaction":False,"select_k":k,"selection":"f"} for C in (.03,.3,3.) for k in (10,15,20,25,30)]
    elastic=[{"C":C,"penalty":"elasticnet","l1_ratio":ratio,"scaler":"robust","interaction":False} for C in (.03,.3,3.) for ratio in (.1,.5,.9)]
    nonlinear=[{"C":C,"penalty":"l2","scaler":"standard","interaction":False,"select_k":10,"selection":"f","spline":True} for C in (.03,.3)]
    return baseline+subsets+elastic+nonlinear

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--max-seconds',type=int,default=1200)
    args=parser.parse_args()
    base.run(args.input,args.output,args.max_seconds,snapshot_name='features_o9.parquet',variants_by_mode=VARIANTS,feature_builder=features,configuration_grid=configs)
