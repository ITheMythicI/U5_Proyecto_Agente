"""Consulta manual de estadísticas de jugadores; no se ejecuta durante pytest."""

import os
from collections import Counter

import requests
from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    api_key = os.getenv("BALLDONTLIE_API_KEY")
    if not api_key:
        raise RuntimeError("BALLDONTLIE_API_KEY no está configurada.")
    headers = {"Authorization": api_key}
    base = "https://api.balldontlie.io/epl/v2"
    response = requests.get(f"{base}/matches", headers=headers, params={"season": 2025, "per_page": 10}, timeout=20)
    response.raise_for_status()
    match_ids = [match["id"] for match in response.json()["data"]]
    stats, cursor = [], None
    while True:
        params = [("match_ids[]", match_id) for match_id in match_ids] + [("per_page", 100)]
        if cursor is not None:
            params.append(("cursor", cursor))
        response = requests.get(f"{base}/player_match_stats", headers=headers, params=params, timeout=20)
        response.raise_for_status()
        payload = response.json()
        stats.extend(payload.get("data", []))
        cursor = payload.get("meta", {}).get("next_cursor")
        if not cursor:
            break
    active = [stat for stat in stats if (stat.get("appearances") or 0) > 0]
    print("TOTAL DE REGISTROS:", len(stats))
    print("Jugadores con participación:", len(active))
    print(Counter(stat["match_id"] for stat in stats))


if __name__ == "__main__":
    main()
