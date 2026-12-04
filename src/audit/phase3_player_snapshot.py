"""Create an isolated audit snapshot from only closed player-stat tasks.

This utility never writes to raw ingestion folders or checkpoints.  It is safe
to run while ingestion continues because it accepts a page only when its task
is marked completed, its cursor is null and its declared page count is present.
"""
from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from src.config import RAW_DATA_DIR, ROOT_DIR

CHECKPOINT = RAW_DATA_DIR / "extended" / "checkpoints" / "checkpoint_player_match_stats.json"
SOURCE_ROOT = RAW_DATA_DIR / "extended" / "player_match_stats"
DESTINATION = ROOT_DIR / "data" / "experimental" / "phase3" / "player_snapshot_2019_2024"
REPORT = ROOT_DIR / "reports" / "experimental_phase3" / "player_snapshot_2019_2024_coverage.json"


def closed_pages() -> list[tuple[str, Path]]:
    checkpoint = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    pages: list[tuple[str, Path]] = []
    for task_id, task in checkpoint["tasks"].items():
        if task.get("endpoint") != "player_match_stats" or task.get("status") != "completed":
            continue
        # One-off adopted seed samples are not part of the bulk acquisition and
        # may duplicate a later closed seasonal batch.  Keep their originals in
        # raw storage, but exclude them from the canonical experimental copy.
        if task.get("adopted_from"):
            continue
        # The final 2025 test period is deliberately outside P1 acquisition.
        import re
        season_match = re.search(r"_s(\d{4})_b", task_id)
        if not season_match or not 2019 <= int(season_match.group(1)) <= 2024:
            continue
        declared = task.get("page_files", [])
        if task.get("next_cursor") is not None or task.get("pages_downloaded") != len(declared):
            continue
        for page in declared:
            source = Path(page)
            if not source.exists():
                # Older adopted pages may keep an obsolete absolute path.
                candidates = list(SOURCE_ROOT.rglob(source.name))
                if len(candidates) != 1:
                    continue
                source = candidates[0]
            pages.append((task_id, source))
    return pages


def run() -> dict:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    rows, seen_pages, copied = [], set(), []
    incomplete_tasks = set()
    for task_id, source in closed_pages():
        if source in seen_pages:
            continue
        seen_pages.add(source)
        relative = source.relative_to(SOURCE_ROOT)
        target = DESTINATION / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(str(relative))
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload.get("data"), list):
            incomplete_tasks.add(task_id)
            continue
        rows.extend(payload["data"])
    fields = defaultdict(int)
    match_ids, player_ids = set(), set()
    duplicates = Counter()
    for row in rows:
        match_ids.add(row.get("match_id")); player_ids.add(row.get("player_id"))
        duplicates[(row.get("match_id"), row.get("player_id"), row.get("team_id"))] += 1
        for field, value in row.items():
            fields[field] += value is not None
    report = {
        "snapshot_policy": "Only completed tasks with null cursor and all declared pages present.",
        "pages_copied": len(copied), "records": len(rows), "unique_matches": len(match_ids),
        "unique_players": len(player_ids), "incomplete_tasks": sorted(incomplete_tasks),
        "duplicate_player_match_team_rows": sum(count - 1 for count in duplicates.values() if count > 1),
        "field_coverage": {name: {"non_null": value, "records": len(rows), "rate": round(value / len(rows), 6)} for name, value in sorted(fields.items())},
        "copied_pages": copied,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run()
    print(json.dumps({key: summary[key] for key in ("pages_copied", "records", "unique_matches", "unique_players", "duplicate_player_match_team_rows")}))
