"""O8 fixed finalist protocol; balanced logistic regression only."""
import argparse
from pathlib import Path
import o7_runner as base

VARIANTS={"1x2":("o7_new","o8_compact","o8_full","o8_draw"),"over_under":("o8_compact","o8_full"),"btts":("o8_compact","o8_full")}

def features(frame, variant):
    o7=["home_elo_pre","away_elo_pre","home_pts_ult5","away_pts_ult5","home_gf_r3","away_gf_r3","home_ga_r3","away_ga_r3","home_gf_r10","away_gf_r10","home_draw_r3","away_draw_r3","home_over_r10","away_over_r10"]
    fresh=["home_gf_r5","away_gf_r5","home_ga_r5","away_ga_r5","home_points_r5","away_points_r5","home_opp_elo_r5","away_opp_elo_r5","home_gf_ema","away_gf_ema","absolute_elo_gap","absolute_form_gap","attack_defence_gap","draw_similarity","home_shot_accuracy_pre","away_shot_accuracy_pre","home_goal_efficiency_pre","away_goal_efficiency_pre","home_gf_trend_3_10","away_gf_trend_3_10"]
    if variant=="o7_new":return o7
    if variant=="o8_compact":return list(dict.fromkeys(o7+fresh[:10]))
    if variant=="o8_draw":return list(dict.fromkeys(o7+fresh[10:]+["home_draw_r5","away_draw_r5","home_gf_std_r5","away_gf_std_r5"]))
    if variant=="o8_full":return list(dict.fromkeys(o7+fresh))
    raise ValueError("unknown_variant")

def configs():
    linear=[{"C":C,"penalty":penalty,"scaler":scaler,"interaction":False} for C in (.003,.03,.3,3.,30.) for penalty in ("l1","l2") for scaler in ("standard","robust")]
    interaction=[{"C":C,"penalty":"l2","scaler":"standard","interaction":True} for C in (.03,.3,3.)]
    return linear+interaction

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--input",type=Path,required=True);parser.add_argument("--output",type=Path,required=True);parser.add_argument("--max-seconds",type=int,default=1500)
    args=parser.parse_args()
    base.run(args.input,args.output,args.max_seconds,snapshot_name="features_o8_v2.parquet",variants_by_mode=VARIANTS,feature_builder=features,configuration_grid=configs,manifest_name="manifest_v2.json")
