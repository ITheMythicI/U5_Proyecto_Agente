"""Prepare independent O7 snapshots from authorized completed matches."""
from __future__ import annotations
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"Local", "Empate", "Visita"}

def prepare(root: Path = ROOT) -> dict:
    root = Path(root)
    base = pd.read_parquet(root / "data/experimental/o5/families/F0.parquet")
    raw = []
    for season in range(2019, 2024):
        payload = json.loads((root / f"data/raw/matches_{season}.json").read_text(encoding="utf-8"))
        raw.extend(item for item in payload["data"] if item.get("season") == season)
    matches = pd.DataFrame(raw).drop_duplicates("id").sort_values(["date", "id"])
    history = defaultdict(list)
    features = []
    for match in matches.itertuples():
        if pd.isna(match.home_score) or pd.isna(match.away_score):
            continue
        record = {"match_id": int(match.id), "home_score": int(match.home_score), "away_score": int(match.away_score)}
        for side, team in (("home", match.home_team_id), ("away", match.away_team_id)):
            past = history[int(team)]
            for window in (3, 10):
                recent = past[-window:]
                for field in ("gf", "ga", "points", "draw", "btts", "over"):
                    record[f"{side}_{field}_r{window}"] = sum(item[field] for item in recent) / len(recent) if recent else float("nan")
        features.append(record)
        home, away = int(match.home_score), int(match.away_score)
        history[int(match.home_team_id)].append({"gf": home, "ga": away, "points": 3 if home > away else 1 if home == away else 0, "draw": int(home == away), "btts": int(home > 0 and away > 0), "over": int(home + away >= 3)})
        history[int(match.away_team_id)].append({"gf": away, "ga": home, "points": 3 if away > home else 1 if away == home else 0, "draw": int(home == away), "btts": int(home > 0 and away > 0), "over": int(home + away >= 3)})
    joined = base.merge(pd.DataFrame(features), on="match_id", validate="one_to_one")
    if len(joined) != 1900 or set(joined.season) != set(range(2019, 2024)) or joined.match_id.duplicated().any():
        raise ValueError("incomplete_o7_join")
    expected = joined.apply(lambda row: "Local" if row.home_score > row.away_score else "Visita" if row.home_score < row.away_score else "Empate", axis=1)
    if not expected.eq(joined.resultado_1x2).all():
        raise ValueError("score_label_mismatch")
    joined["target_over_under"] = joined.apply(lambda row: "Over" if row.home_score + row.away_score >= 3 else "Under", axis=1)
    joined["target_btts"] = joined.apply(lambda row: "Si" if row.home_score > 0 and row.away_score > 0 else "No", axis=1)
    added = [column for column in joined if column not in base.columns and column not in {"home_score", "away_score", "target_over_under", "target_btts"}]
    output = root / "data/experimental/o7_lr_balanced"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "features_o7.parquet"
    if path.exists():
        raise FileExistsError("o7_snapshot_exists; refusing to overwrite")
    joined.to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"rows": len(joined), "seasons": sorted(joined.season.unique().tolist()), "source": "O5 F0 and raw completed match scores 2019-2023", "added_features": added, "sha256": digest, "target_columns": ["resultado_1x2", "target_over_under", "target_btts"], "causal": "team history read before updating with target match"}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest

if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2))
