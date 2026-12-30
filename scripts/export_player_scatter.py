"""Export season player stats for the scatter explorer.

Writes site/data/player_scatter.json from the player_stats table.
Each row is one player in one season, including PlayerID, per-game rates,
and league summaries for players with at least one game.
"""

from __future__ import annotations

import json
from pathlib import Path

from live_win_prob.db import read_table
from live_win_prob.explorer_stats import build_player_export

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "data" / "player_scatter.json"


def main() -> None:
    frame = read_table("player_stats")
    before = len(frame)
    payload = build_player_export(frame)
    kept = len(payload["rows"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"source_rows={before}  exported={kept}  dropped={before - kept}")
    print(f"columns={len(payload['columns'])}  per_game={payload['perGameKeys']}")
    print(f"years={payload['years']}  league_min_games={payload['league']['minGames']}")
    for col in payload["columns"]:
        print(f"  {col['kind']:7}  {col['key']}  — {col['label']}")


if __name__ == "__main__":
    main()
