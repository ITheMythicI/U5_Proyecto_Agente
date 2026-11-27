
import os
import requests
from collections import Counter
from dotenv import load_dotenv

load_dotenv()

headers = {
    "Authorization": os.getenv("BALLDONTLIE_API_KEY")
}

base = "https://api.balldontlie.io/epl/v2"

# Recuperar 10 partidos
response = requests.get(
    f"{base}/matches",
    headers=headers,
    params={"season": 2025, "per_page": 10},
    timeout=20
)
response.raise_for_status()

matches = response.json()["data"]
match_ids = [m["id"] for m in matches]

# Recuperar estadísticas con paginación
stats = []
cursor = None

while True:
    params = [("match_ids[]", mid) for mid in match_ids]
    params.append(("per_page", 100))

    if cursor is not None:
        params.append(("cursor", cursor))

    response = requests.get(
        f"{base}/player_match_stats",
        headers=headers,
        params=params,
        timeout=20
    )
    response.raise_for_status()

    payload = response.json()
    batch = payload.get("data", [])
    stats.extend(batch)

    meta = payload.get("meta", {})
    cursor = meta.get("next_cursor")

    print("Lote:", len(batch), "| Total:", len(stats))

    if not cursor:
        break

print("\nTOTAL DE REGISTROS:", len(stats))

# Participación
active = [
    s for s in stats
    if (s.get("appearances") or 0) > 0
]

print("Jugadores con participación:", len(active))

# Campos disponibles
fields = [
    "goals", "assists", "rating",
    "minutes_played", "expected_goals",
    "expected_assists", "passes_total",
    "tackles", "interceptions"
]

print("\nCOBERTURA DE CAMPOS:")
for field in fields:
    available = sum(
        s.get(field) is not None for s in active
    )
    print(f"{field}: {available}/{len(active)}")

# Distribución de registros por partido
print("\nREGISTROS POR PARTIDO:")
print(Counter(s["match_id"] for s in stats))
