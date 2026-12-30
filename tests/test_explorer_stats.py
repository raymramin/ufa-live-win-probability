"""Per-game rates, league summaries, and player-season export."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from live_win_prob.explorer_stats import (
    DEFAULT_MIN_GAMES,
    ORIGINAL_FIVE,
    add_per_game,
    build_player_export,
    closeness_summary,
    dedupe_player_seasons,
    eligible_mask,
    ease_out_cubic,
    league_summary,
    paired_population,
    profile_players,
    radar_profiles,
    rank_most_average,
    resolve_ranking_columns,
    summarize_values,
    z_to_display_radius,
)


def _players(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_per_game_divides_each_counting_stat_by_games():
    frame = add_per_game(
        _players(
            [
                {"Games": 4, "Goals": 8, "Assists": 2, "Blocks": 0},
                {"Games": 2, "Goals": 3, "Assists": 0, "Blocks": 1},
            ]
        )
    )
    assert frame["Goals_per_game"].tolist() == [2.0, 1.5]
    assert frame["Assists_per_game"].tolist() == [0.5, 0.0]
    assert frame["Blocks_per_game"].tolist() == [0.0, 0.5]


def test_per_game_null_when_games_zero_missing_or_invalid():
    frame = add_per_game(
        _players(
            [
                {"Games": 0, "Goals": 5},
                {"Games": np.nan, "Goals": 5},
                {"Games": np.inf, "Goals": 5},
                {"Games": -2, "Goals": 5},
                {"Games": 4, "Goals": np.nan},
                {"Games": 2, "Goals": 4},
            ]
        )
    )
    rates = frame["Goals_per_game"].tolist()
    assert all(math.isnan(value) for value in rates[:5])
    assert rates[5] == 2.0


def test_league_mean_is_the_unweighted_average_of_player_rates():
    frame = add_per_game(
        _players(
            [
                {"Year": 2024, "Games": 2, "Goals": 10},
                {"Year": 2024, "Games": 10, "Goals": 0},
            ]
        )
    )
    summary = league_summary(frame, ["Goals_per_game"])
    # Mean of 5 and 0, not 10 goals / 12 games.
    assert summary["2024"]["Goals_per_game"]["mean"] == 2.5
    assert summary["2024"]["Goals_per_game"]["mean"] != 10 / 12


def test_league_std_is_population_standard_deviation():
    summary = summarize_values([1, 2, 3])
    assert summary["mean"] == 2
    assert summary["std"] == float(np.std([1, 2, 3], ddof=0))
    assert summary["std"] != float(np.std([1, 2, 3], ddof=1))


def test_league_mean_skips_missing_and_non_finite_values():
    frame = _players(
        [
            {"Year": 2024, "Games": 1, "Goals": 1},
            {"Year": 2024, "Games": 1, "Goals": np.nan},
            {"Year": 2024, "Games": 1, "Goals": np.inf},
            {"Year": 2024, "Games": 1, "Goals": 3},
        ]
    )
    summary = league_summary(frame, ["Goals"])["2024"]["Goals"]
    assert summary["mean"] == 2
    assert summary["count"] == 2
    assert summary["min"] == 1
    assert summary["max"] == 3


def test_zero_games_are_excluded_from_the_default_league_population():
    frame = add_per_game(
        _players(
            [
                {"Year": 2024, "Games": 0, "Goals": 100},
                {"Year": 2024, "Games": 1, "Goals": 2},
                {"Year": 2024, "Games": 1, "Goals": 4},
            ]
        )
    )
    assert math.isnan(frame["Goals_per_game"].iloc[0])
    summary = league_summary(frame, ["Goals", "Goals_per_game"])["2024"]
    assert summary["Goals"]["mean"] == 3
    assert summary["Goals"]["count"] == 2
    assert summary["Goals_per_game"]["mean"] == 3
    assert summary["Goals_per_game"]["count"] == 2


def test_dedupe_keeps_the_row_with_more_throw_attempts():
    frame = _players(
        [
            {"PlayerID": "a", "Year": 2024, "ThrowAttempts": 1, "Goals": 9, "TeamID": "early"},
            {"PlayerID": "a", "Year": 2024, "ThrowAttempts": 8, "Goals": 2, "TeamID": "later"},
            {"PlayerID": "a", "Year": 2025, "ThrowAttempts": 3, "Goals": 1, "TeamID": "only"},
        ]
    )
    kept = dedupe_player_seasons(frame)
    season = kept[kept["Year"] == 2024].iloc[0]
    assert season["Goals"] == 2
    assert season["TeamID"] == "later"
    assert len(kept) == 2


def test_dedupe_tie_keeps_the_later_source_row():
    frame = _players(
        [
            {"PlayerID": "a", "Year": 2024, "ThrowAttempts": 4, "TeamID": "first"},
            {"PlayerID": "a", "Year": 2024, "ThrowAttempts": 4, "TeamID": "second"},
        ]
    )
    kept = dedupe_player_seasons(frame)
    assert kept.iloc[0]["TeamID"] == "second"


def test_league_summaries_do_not_mix_seasons():
    frame = _players(
        [
            {"Year": 2024, "Games": 1, "Goals": 10},
            {"Year": 2024, "Games": 1, "Goals": 30},
            {"Year": 2025, "Games": 1, "Goals": 1},
        ]
    )
    summary = league_summary(frame, ["Goals"])
    assert summary["2024"]["Goals"]["mean"] == 20
    assert summary["2024"]["Goals"]["count"] == 2
    assert summary["2025"]["Goals"]["mean"] == 1
    assert summary["2025"]["Goals"]["count"] == 1


def test_export_includes_player_id_lookup_and_recomputable_league():
    frame = _players(
        [
            {
                "PlayerID": "p1",
                "full_name": "Pat One",
                "TeamID": "empire",
                "Year": 2024,
                "Games": 2,
                "Goals": 4,
                "ThrowAttempts": 10,
            },
            {
                "PlayerID": "p1",
                "full_name": "Pat One",
                "TeamID": "breeze",
                "Year": 2024,
                "Games": 2,
                "Goals": 9,
                "ThrowAttempts": 3,
            },
            {
                "PlayerID": "p2",
                "full_name": "Pat Two",
                "TeamID": "sol",
                "Year": 2024,
                "Games": 0,
                "Goals": 7,
                "ThrowAttempts": 1,
            },
        ]
    )
    payload = build_player_export(frame)
    row_index = payload["lookup"]["p1"]["2024"]
    row = payload["rows"][row_index]
    assert row[payload["playerIdIndex"]] == "p1"
    assert row[payload["nameIndex"]] == "Pat One"
    assert row[payload["teamIndex"]] == "empire"
    assert row[payload["yearIndex"]] == 2024
    goals_index = next(i for i, col in enumerate(payload["columns"]) if col["key"] == "Goals")
    per_game_index = next(i for i, col in enumerate(payload["columns"]) if col["key"] == "Goals_per_game")
    assert row[payload["statOffset"] + goals_index] == 4
    assert row[payload["statOffset"] + per_game_index] == 2
    assert payload["league"]["minGames"] == 1
    assert payload["league"]["byYear"]["2024"]["Goals"]["count"] == 1
    assert payload["league"]["byYear"]["2024"]["Goals"]["mean"] == 4
    assert "Goals_per_game" in payload["perGameKeys"]


def test_default_minimum_games_is_one():
    assert DEFAULT_MIN_GAMES == 1


def test_missing_and_invalid_games_are_ineligible():
    frame = _players(
        [
            {"Year": 2024, "Games": np.nan, "Goals": 5, "Assists": 1},
            {"Year": 2024, "Games": np.inf, "Goals": 5, "Assists": 1},
            {"Year": 2024, "Games": -3, "Goals": 5, "Assists": 1},
            {"Year": 2024, "Games": 0, "Goals": 9, "Assists": 1},
            {"Year": 2024, "Games": 2, "Goals": 4, "Assists": 2},
        ]
    )
    assert int(eligible_mask(frame).sum()) == 1
    kept = paired_population(frame, ["Goals", "Assists"])
    assert kept["Goals"].tolist() == [4]
    assert kept["Assists"].tolist() == [2]


def test_paired_summary_matches_players_drawn_on_both_axes():
    frame = _players(
        [
            {"Year": 2024, "Games": 1, "Goals": 10, "Assists": 1},
            {"Year": 2024, "Games": 1, "Goals": 0, "Assists": np.nan},
            {"Year": 2024, "Games": 1, "Goals": 100, "Assists": 3},
            {"Year": 2025, "Games": 4, "Goals": 8, "Assists": 2},
        ]
    )
    drawn = paired_population(frame[frame["Year"] == 2024], ["Goals", "Assists"])
    summary = league_summary(drawn, ["Goals", "Assists"])["2024"]
    assert summary["Goals"]["count"] == 2
    assert summary["Assists"]["count"] == 2
    assert summary["Goals"]["mean"] == 55
    assert summary["Goals"] == summarize_values(drawn["Goals"].tolist())
    marginal = league_summary(frame, ["Goals"])["2024"]["Goals"]
    assert marginal["count"] == 3
    assert marginal["mean"] != summary["Goals"]["mean"]


def test_raising_minimum_changes_the_paired_population_and_its_mean():
    frame = _players(
        [
            {"Year": 2025, "Games": 1, "Goals_per_game": 0.2, "Assists": 1},
            {"Year": 2025, "Games": 16, "Goals_per_game": 1.5, "Assists": 4},
        ]
    )
    low = paired_population(frame, ["Goals_per_game", "Assists"], min_games=1)
    high = paired_population(frame, ["Goals_per_game", "Assists"], min_games=12)
    low_mean = league_summary(low, ["Goals_per_game"])["2025"]["Goals_per_game"]["mean"]
    high_mean = league_summary(high, ["Goals_per_game"])["2025"]["Goals_per_game"]["mean"]
    assert len(low) == 2
    assert low_mean == 0.85
    assert len(high) == 1
    assert high_mean == 1.5
    assert low_mean != high_mean


def test_raising_min_games_recalculates_mean_and_std():
    frame = _players(
        [
            {"Year": 2024, "Games": 1, "Goals": 0},
            {"Year": 2024, "Games": 1, "Goals": 10},
            {"Year": 2024, "Games": 12, "Goals": 10},
            {"Year": 2024, "Games": 12, "Goals": 10},
        ]
    )
    loose = league_summary(frame, ["Goals"], min_games=1)["2024"]["Goals"]
    tight = league_summary(frame, ["Goals"], min_games=12)["2024"]["Goals"]
    assert loose["count"] == 4
    assert loose["mean"] == 7.5
    assert tight["count"] == 2
    assert tight["mean"] == 10
    assert tight["std"] == 0


def _season(rows):
    return _players(rows)


def test_closest_player_is_the_one_on_the_means():
    frame = _season(
        [
            {"PlayerID": "avg", "full_name": "Average", "TeamID": "union", "Year": 2025, "Games": 12, "A": 0, "B": 0},
            {"PlayerID": "high", "full_name": "High", "TeamID": "union", "Year": 2025, "Games": 12, "A": 2, "B": 2},
            {"PlayerID": "low", "full_name": "Low", "TeamID": "union", "Year": 2025, "Games": 12, "A": -2, "B": -2},
        ]
    )
    result = rank_most_average(frame, ["A", "B"], year=2025, min_games=1)
    assert result["rankings"][0]["playerId"] == "avg"
    assert result["rankings"][0]["distance"] == 0
    assert result["rankings"][0]["rank"] == 1
    assert closeness_summary(result["rankings"][0]["z"]) == (
        "This player is within 0.3 standard deviations of the league average in all 2 selected statistics."
    )


def test_z_score_uses_population_mean_and_std():
    frame = _season(
        [
            {"PlayerID": "p1", "full_name": "One", "Year": 2025, "Games": 10, "A": 1},
            {"PlayerID": "p2", "full_name": "Two", "Year": 2025, "Games": 10, "A": 2},
            {"PlayerID": "p3", "full_name": "Three", "Year": 2025, "Games": 10, "A": 3},
        ]
    )
    result = rank_most_average(frame, ["A"], year=2025)
    std = math.sqrt(sum((value - 2) ** 2 for value in (1, 2, 3)) / 3)
    by_id = {row["playerId"]: row for row in result["rankings"]}
    assert math.isclose(by_id["p3"]["z"]["A"], (3 - 2) / std)
    assert by_id["p2"]["z"]["A"] == 0
    assert math.isclose(by_id["p1"]["z"]["A"], (1 - 2) / std)


def test_distance_is_the_root_mean_square_of_z_scores():
    frame = _season(
        [
            {"PlayerID": "p1", "full_name": "One", "Year": 2025, "Games": 10, "A": 1, "B": 1},
            {"PlayerID": "p2", "full_name": "Two", "Year": 2025, "Games": 10, "A": 2, "B": 2},
            {"PlayerID": "p3", "full_name": "Three", "Year": 2025, "Games": 10, "A": 3, "B": 3},
        ]
    )
    result = rank_most_average(frame, ["A", "B"], year=2025)
    top = {row["playerId"]: row for row in result["rankings"]}["p3"]
    expected = math.sqrt(sum(score * score for score in top["z"].values()) / len(top["z"]))
    assert top["distance"] == expected
    assert math.isclose(top["distance"], math.sqrt(3 / 2))
    assert not math.isclose(top["distance"], math.sqrt(sum(score * score for score in top["z"].values())))


def test_zero_standard_deviation_is_excluded_from_distance():
    frame = _season(
        [
            {"PlayerID": "mid", "full_name": "Mid", "Year": 2025, "Games": 10, "A": 0, "B": 5},
            {"PlayerID": "high", "full_name": "High", "Year": 2025, "Games": 10, "A": 2, "B": 5},
            {"PlayerID": "low", "full_name": "Low", "Year": 2025, "Games": 10, "A": -2, "B": 5},
        ]
    )
    result = rank_most_average(frame, ["A", "B"], year=2025)
    assert [item["key"] for item in result["excludedConstant"]] == ["B"]
    assert [item["key"] for item in result["dimensions"]] == ["A"]
    assert result["rankings"][0]["playerId"] == "mid"
    assert result["rankings"][0]["distance"] == 0
    assert "B" not in result["rankings"][0]["z"]
    flat = _season(
        [
            {"PlayerID": "a", "full_name": "A", "Year": 2025, "Games": 10, "A": 4},
            {"PlayerID": "b", "full_name": "B", "Year": 2025, "Games": 10, "A": 4},
        ]
    )
    empty = rank_most_average(flat, ["A"], year=2025)
    assert empty["rankings"] == []
    assert "no distance" in empty["message"]


def test_missing_values_are_dropped_before_the_mean():
    frame = _season(
        [
            {"PlayerID": "keep", "full_name": "Keep", "Year": 2025, "Games": 12, "A": 1, "B": 1},
            {"PlayerID": "also", "full_name": "Also", "Year": 2025, "Games": 12, "A": 3, "B": 3},
            {"PlayerID": "gap", "full_name": "Gap", "Year": 2025, "Games": 12, "A": np.nan, "B": 100},
        ]
    )
    result = rank_most_average(frame, ["A", "B"], year=2025, min_games=12)
    assert result["eligible"] == 2
    assert {row["playerId"] for row in result["rankings"]} == {"keep", "also"}
    assert result["dimensions"][0]["mean"] == 2
    assert result["dimensions"][1]["mean"] == 2


def test_minimum_games_filters_the_ranking_population():
    frame = _season(
        [
            {"PlayerID": "short", "full_name": "Short", "Year": 2025, "Games": 1, "A": 100, "B": 100},
            {"PlayerID": "long1", "full_name": "Long One", "Year": 2025, "Games": 12, "A": 0, "B": 0},
            {"PlayerID": "long2", "full_name": "Long Two", "Year": 2025, "Games": 14, "A": 2, "B": 2},
        ]
    )
    result = rank_most_average(frame, ["A", "B"], year=2025, min_games=12)
    assert result["eligible"] == 2
    assert "short" not in {row["playerId"] for row in result["rankings"]}
    assert result["dimensions"][0]["mean"] == 1


def test_different_years_produce_separate_rankings():
    frame = _season(
        [
            {"PlayerID": "old", "full_name": "Old", "Year": 2024, "Games": 12, "A": 0, "B": 0},
            {"PlayerID": "old-out", "full_name": "Old Out", "Year": 2024, "Games": 12, "A": 4, "B": 4},
            {"PlayerID": "new", "full_name": "New", "Year": 2025, "Games": 12, "A": 0, "B": 0},
            {"PlayerID": "new-out", "full_name": "New Out", "Year": 2025, "Games": 12, "A": 9, "B": -9},
        ]
    )
    earlier = rank_most_average(frame, ["A", "B"], year=2024, min_games=12)
    later = rank_most_average(frame, ["A", "B"], year=2025, min_games=12)
    assert earlier["rankings"][0]["playerId"] == "old"
    assert later["rankings"][0]["playerId"] == "new"
    assert {row["playerId"] for row in earlier["rankings"]} == {"old", "old-out"}
    assert {row["playerId"] for row in later["rankings"]} == {"new", "new-out"}
    assert earlier["dimensions"][0]["mean"] != later["dimensions"][0]["mean"]


def test_ties_break_by_player_id():
    frame = _season(
        [
            {"PlayerID": "m", "full_name": "M", "Year": 2025, "Games": 10, "A": 0, "B": 0},
            {"PlayerID": "a", "full_name": "A", "Year": 2025, "Games": 10, "A": 0, "B": 0},
            {"PlayerID": "z", "full_name": "Z", "Year": 2025, "Games": 10, "A": 5, "B": 5},
        ]
    )
    result = rank_most_average(frame, ["A", "B"], year=2025)
    assert [row["playerId"] for row in result["rankings"]] == ["a", "m", "z"]
    assert result["rankings"][0]["distance"] == result["rankings"][1]["distance"]
    assert result["rankings"][0]["rank"] == 1
    assert result["rankings"][1]["rank"] == 2


def test_per_game_and_season_total_modes_use_different_columns():
    frame = add_per_game(
        _season(
            [
                {"PlayerID": "p1", "full_name": "One", "Year": 2025, "Games": 2, "Goals": 2},
                {"PlayerID": "p2", "full_name": "Two", "Year": 2025, "Games": 10, "Goals": 20},
                {"PlayerID": "p3", "full_name": "Three", "Year": 2025, "Games": 4, "Goals": 4},
            ]
        )
    )
    available = list(frame.columns)
    per_game = resolve_ranking_columns(["Goals"], "per_game", available)
    totals = resolve_ranking_columns(["Goals"], "season_total", available)
    blocked = resolve_ranking_columns(["OE"], "per_game", available)
    not_swapped = resolve_ranking_columns(["Goals_per_game"], "season_total", available)
    assert per_game["columns"] == ["Goals_per_game"]
    assert totals["columns"] == ["Goals"]
    assert blocked["columns"] == []
    assert "no per-game equivalent" in blocked["unavailable"][0]["reason"]
    assert not_swapped["columns"] == []
    assert "does not substitute" in not_swapped["unavailable"][0]["reason"]
    by_rate = rank_most_average(frame, per_game["columns"], year=2025)
    by_total = rank_most_average(frame, totals["columns"], year=2025)
    assert by_rate["rankings"][0]["playerId"] == "p1"
    assert by_total["rankings"][0]["playerId"] == "p3"
    assert ORIGINAL_FIVE == ["Goals", "Assists", "HockeyAssists", "YardsThrown", "YardsReceived"]


def test_ranking_mean_matches_the_complete_case_league_summary():
    frame = _season(
        [
            {"PlayerID": "p1", "full_name": "One", "Year": 2025, "Games": 10, "Goals": 1, "Assists": 1},
            {"PlayerID": "p2", "full_name": "Two", "Year": 2025, "Games": 10, "Goals": 3, "Assists": 3},
            {"PlayerID": "gap", "full_name": "Gap", "Year": 2025, "Games": 10, "Goals": 100, "Assists": np.nan},
        ]
    )
    result = rank_most_average(frame, ["Goals", "Assists"], year=2025, min_games=1)
    population = paired_population(frame, ["Goals", "Assists"], min_games=1)
    paired = league_summary(population, ["Goals", "Assists"], min_games=1)["2025"]
    marginal = league_summary(frame, ["Goals"], min_games=1)["2025"]["Goals"]
    goals = next(dim for dim in result["dimensions"] if dim["key"] == "Goals")
    assists = next(dim for dim in result["dimensions"] if dim["key"] == "Assists")
    assert result["eligible"] == 2
    assert goals["mean"] == paired["Goals"]["mean"] == 2
    assert goals["std"] == paired["Goals"]["std"]
    assert assists["mean"] == paired["Assists"]["mean"]
    assert assists["std"] == paired["Assists"]["std"]
    assert marginal["mean"] != goals["mean"]
    assert marginal["count"] == 3


def test_javascript_ranking_matches_python_on_the_same_fixture(tmp_path):
    node = shutil.which("node")
    if node is None:
        import pytest

        pytest.skip("node is required to compare the browser ranking")
    frame = _season(
        [
            {"PlayerID": "m", "full_name": "M", "TeamID": "union", "Year": 2025, "Games": 10, "A": 0, "B": 5},
            {"PlayerID": "a", "full_name": "A", "TeamID": "union", "Year": 2025, "Games": 10, "A": 0, "B": 5},
            {"PlayerID": "z", "full_name": "Z", "TeamID": "empire", "Year": 2025, "Games": 10, "A": 3, "B": 5},
            {"PlayerID": "gap", "full_name": "Gap", "TeamID": "empire", "Year": 2025, "Games": 10, "A": None, "B": 5},
        ]
    )
    result = rank_most_average(frame, ["A", "B"], year=2025, min_games=1)
    records = []
    for row in frame.to_dict("records"):
        def plain(value):
            if value is None or (isinstance(value, float) and math.isnan(value)):
                return None
            return value

        records.append(
            {
                "playerId": row["PlayerID"],
                "name": row["full_name"],
                "team": row["TeamID"],
                "year": int(row["Year"]),
                "games": plain(row["Games"]),
                "values": {"A": plain(row["A"]), "B": plain(row["B"])},
            }
        )
    payload = {
        "records": records,
        "keys": ["A", "B"],
        "expected": [
            {"playerId": row["playerId"], "distance": row["distance"], "z": row["z"]}
            for row in result["rankings"]
        ],
        "excluded": [item["key"] for item in result["excludedConstant"]],
        "resolveSelected": ["Goals", "OE", "Goals_per_game"],
        "resolveMode": "per_game",
        "resolveAvailable": ["Goals", "Goals_per_game", "OE"],
        "resolveColumns": resolve_ranking_columns(
            ["Goals", "OE", "Goals_per_game"], "per_game", ["Goals", "Goals_per_game", "OE"]
        )["columns"],
    }
    payload_path = tmp_path / "payload.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    script = tmp_path / "compare.js"
    script.write_text(
        """
const fs = require("fs");
const rank = require(process.argv[2]);
const payload = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const result = rank.rankMostAverage(payload.records, payload.keys);
if (result.excludedConstant.map((item) => item.key).join(",") !== payload.excluded.join(",")) {
  console.error("excluded", JSON.stringify(result.excludedConstant));
  process.exit(2);
}
if (result.rankings.length !== payload.expected.length) {
  console.error("length", result.rankings.length, payload.expected.length);
  process.exit(3);
}
for (let i = 0; i < payload.expected.length; i++) {
  const got = result.rankings[i];
  const expected = payload.expected[i];
  if (got.playerId !== expected.playerId) {
    console.error("id", got.playerId, expected.playerId);
    process.exit(4);
  }
  if (Math.abs(got.distance - expected.distance) > 1e-9) {
    console.error("distance", got.distance, expected.distance);
    process.exit(5);
  }
  for (const key of Object.keys(expected.z)) {
    if (Math.abs(got.z[key] - expected.z[key]) > 1e-9) {
      console.error("z", key, got.z[key], expected.z[key]);
      process.exit(6);
    }
  }
}
const resolved = rank.resolveRankingColumns(payload.resolveSelected, payload.resolveMode, payload.resolveAvailable);
if (JSON.stringify(resolved.columns) !== JSON.stringify(payload.resolveColumns)) {
  console.error("resolve", JSON.stringify(resolved));
  process.exit(7);
}
const summary = rank.closenessSummary(result.rankings[0].z);
if (!summary.includes("standard deviations")) {
  console.error(summary);
  process.exit(8);
}
""",
        encoding="utf-8",
    )
    js_path = Path(__file__).resolve().parents[1] / "site" / "average_rank.js"
    completed = subprocess.run(
        [node, str(script), str(js_path), str(payload_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_radar_scale_centers_the_mean_and_clamps_only_the_radius():
    center, center_clipped = z_to_display_radius(0)
    high, high_clipped = z_to_display_radius(2)
    low, low_clipped = z_to_display_radius(-2)
    above, above_clipped = z_to_display_radius(4)
    below, below_clipped = z_to_display_radius(-3)
    assert center == 0.5 and center_clipped is False
    assert high == 1 and high_clipped is False
    assert low == 0 and low_clipped is False
    assert above == 1 and above_clipped is True
    assert below == 0 and below_clipped is True
    assert ease_out_cubic(0) == 0
    assert ease_out_cubic(1) == 1
    assert ease_out_cubic(0.5) == 0.875


def test_radar_profiles_match_ranking_z_scores_and_map_above_and_below_average():
    frame = _players(
        [
            {"PlayerID": "low", "full_name": "Low", "TeamID": "union", "Year": 2025, "Games": 12, "A": -2, "B": 0},
            {"PlayerID": "mid", "full_name": "Mid", "TeamID": "union", "Year": 2025, "Games": 12, "A": 0, "B": 0},
            {"PlayerID": "high", "full_name": "High", "TeamID": "empire", "Year": 2025, "Games": 12, "A": 2, "B": 0},
        ]
    )
    ranked = rank_most_average(frame, ["A", "B"], year=2025, min_games=12)
    radar = radar_profiles(frame, ["A", "B"], ["high", "mid", "low"], year=2025, min_games=12)
    assert radar["eligible"] == ranked["eligible"] == 3
    assert radar["dimensions"] == ranked["dimensions"]
    assert radar["meanRadius"] == 0.5
    by_id = {player["playerId"]: player for player in radar["players"]}
    ranked_by_id = {row["playerId"]: row for row in ranked["rankings"]}
    for player_id in ("high", "mid", "low"):
        assert by_id[player_id]["z"] == ranked_by_id[player_id]["z"]
        for axis in by_id[player_id]["axes"]:
            radius, clipped = z_to_display_radius(axis["z"])
            assert axis["radius"] == radius
            assert axis["clipped"] is clipped
            assert axis["z"] == ranked_by_id[player_id]["z"][axis["key"]]
    assert by_id["mid"]["axes"][0]["radius"] == 0.5
    assert by_id["high"]["axes"][0]["radius"] > 0.5
    assert by_id["low"]["axes"][0]["radius"] < 0.5
    assert [player["playerId"] for player in radar["players"]] == ["high", "mid", "low"]


def test_radar_omits_constant_stats_and_explains_missing_players():
    frame = _players(
        [
            {"PlayerID": "keep", "full_name": "Keep", "TeamID": "union", "Year": 2025, "Games": 12, "A": 1, "B": 5},
            {"PlayerID": "also", "full_name": "Also", "TeamID": "union", "Year": 2025, "Games": 14, "A": 3, "B": 5},
            {"PlayerID": "gap", "full_name": "Gap", "TeamID": "empire", "Year": 2025, "Games": 12, "A": np.nan, "B": 5},
            {"PlayerID": "short", "full_name": "Short", "TeamID": "empire", "Year": 2025, "Games": 2, "A": 9, "B": 5},
            {"PlayerID": "other", "full_name": "Other Year", "TeamID": "empire", "Year": 2024, "Games": 12, "A": 100, "B": 5},
        ]
    )
    radar = radar_profiles(frame, ["A", "B"], ["keep", "gap", "short", "missing"], year=2025, min_games=12)
    assert [item["key"] for item in radar["excludedConstant"]] == ["B"]
    assert [item["key"] for item in radar["dimensions"]] == ["A"]
    assert radar["eligible"] == 2
    keep = radar["players"][0]
    assert keep["eligible"] is True
    assert "B" not in keep["z"]
    gap = next(player for player in radar["players"] if player["playerId"] == "gap")
    short = next(player for player in radar["players"] if player["playerId"] == "short")
    missing = next(player for player in radar["players"] if player["playerId"] == "missing")
    assert gap["eligible"] is False and "missing A" in gap["reason"]
    assert short["eligible"] is False and "minimum" in short["reason"]
    assert missing["eligible"] is False and "2025" in missing["reason"]
    assert radar["dimensions"][0]["mean"] == 2


def test_radar_player_selection_uses_player_id_and_year():
    frame = _players(
        [
            {"PlayerID": "p", "full_name": "Old Season", "TeamID": "union", "Year": 2024, "Games": 10, "A": 10},
            {"PlayerID": "r", "full_name": "Old Other", "TeamID": "union", "Year": 2024, "Games": 10, "A": 0},
            {"PlayerID": "p", "full_name": "This Season", "TeamID": "empire", "Year": 2025, "Games": 10, "A": 0},
            {"PlayerID": "q", "full_name": "Other", "TeamID": "empire", "Year": 2025, "Games": 10, "A": 4},
        ]
    )
    radar = radar_profiles(frame, ["A"], ["p"], year=2025, min_games=1)
    player = radar["players"][0]
    assert player["eligible"] is True
    assert player["name"] == "This Season"
    assert player["values"]["A"] == 0
    assert player["year"] == 2025
    earlier = radar_profiles(frame, ["A"], ["p"], year=2024, min_games=1)
    assert earlier["players"][0]["values"]["A"] == 10
    assert earlier["players"][0]["name"] == "Old Season"


def test_javascript_radar_matches_python(tmp_path):
    node = shutil.which("node")
    if node is None:
        import pytest

        pytest.skip("node is required to compare the browser radar")
    frame = _players(
        [
            {"PlayerID": "low", "full_name": "Low", "TeamID": "union", "Year": 2025, "Games": 12, "A": -2},
            {"PlayerID": "mid", "full_name": "Mid", "TeamID": "union", "Year": 2025, "Games": 12, "A": 0},
            {"PlayerID": "high", "full_name": "High", "TeamID": "empire", "Year": 2025, "Games": 12, "A": 2},
            {"PlayerID": "gap", "full_name": "Gap", "TeamID": "empire", "Year": 2025, "Games": 12, "A": None},
        ]
    )
    radar = radar_profiles(frame, ["A"], ["high", "mid", "low"], year=2025, min_games=12)
    rows = []
    for record in frame.to_dict("records"):
        value = record["A"]
        if isinstance(value, float) and math.isnan(value):
            value = None
        rows.append(
            {
                "playerId": record["PlayerID"],
                "name": record["full_name"],
                "team": record["TeamID"],
                "year": int(record["Year"]),
                "games": record["Games"],
                "values": {"A": value},
            }
        )
    payload = {
        "rows": rows,
        "players": [
            {
                "playerId": player["playerId"],
                "z": player["z"].get("A"),
                "radius": player["axes"][0]["radius"] if player["axes"] else None,
                "eligible": player["eligible"],
            }
            for player in radar["players"]
        ],
        "mean": radar["dimensions"][0]["mean"],
        "std": radar["dimensions"][0]["std"],
        "meanRadius": radar["meanRadius"],
    }
    payload_path = tmp_path / "radar.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    script = tmp_path / "compare_radar.js"
    script.write_text(
        """
const fs = require("fs");
const radar = require(process.argv[2]);
const payload = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const center = radar.zToDisplayRadius(0);
if (center.radius !== 0.5 || center.clipped) process.exit(2);
const clipped = radar.zToDisplayRadius(4);
if (clipped.radius !== 1 || !clipped.clipped) process.exit(3);
if (radar.easeOutCubic(0.5) !== 0.875) process.exit(4);
const result = radar.radarProfiles(payload.rows, ["A"], ["high", "mid", "low"], { year: 2025, minGames: 12 });
if (Math.abs(result.dimensions[0].mean - payload.mean) > 1e-9) process.exit(5);
if (Math.abs(result.dimensions[0].std - payload.std) > 1e-9) process.exit(6);
if (result.meanRadius !== payload.meanRadius) process.exit(7);
for (let i = 0; i < payload.players.length; i++) {
  const got = result.players[i];
  const expected = payload.players[i];
  if (got.playerId !== expected.playerId || got.eligible !== expected.eligible) process.exit(8);
  if (Math.abs(got.z.A - expected.z) > 1e-9) process.exit(9);
  if (Math.abs(got.axes[0].radius - expected.radius) > 1e-9) process.exit(10);
}
""",
        encoding="utf-8",
    )
    js_path = Path(__file__).resolve().parents[1] / "site" / "radar_chart.js"
    completed = subprocess.run(
        [node, str(script), str(js_path), str(payload_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_javascript_story_timeline_matches_the_ranking(tmp_path):
    node = shutil.which("node")
    if node is None:
        import pytest

        pytest.skip("node is required to compare the story timeline")
    script = tmp_path / "story.js"
    script.write_text(
        """
const story = require(process.argv[2]);
function fail(message) {
  console.error(message);
  process.exit(1);
}
const players = [];
for (let i = 0; i < 20; i++) {
  players.push({
    playerId: "p" + String(i).padStart(2, "0"),
    name: i === 0 ? "Far" : "Player " + (i + 1),
    team: "union",
    rank: i + 1,
    distance: (i + 1) / 100,
    x: i === 0 ? 100 : i,
    y: i === 0 ? 100 : i,
    plottable: true,
    missing: [],
  });
}
const model = story.buildStoryModel({
  year: 2025,
  minGames: 12,
  xLabel: "Goals",
  yLabel: "Assists",
  players,
  scatterCount: 20,
  eligible: 20,
  statCount: 5,
});
const ids = ["grid", "players", "average", "field", "top50", "top20", "top10", "top5", "top3", "winner"];
const expectedMs = [800, 2600, 1500, 1200, 1400, 1400, 1400, 1500, 1500, 2600];
if (model.stages.map((stage) => stage.id).join() !== ids.join()) fail("stages");
if (model.stages.map((stage) => stage.ms).join() !== expectedMs.join()) fail("durations");
if (model.duration !== 15900) fail("duration " + model.duration);
const gridEnd = story.frameAt(model, model.stages[0].end - 1);
if (gridEnd.grid.opacity < 0.9) fail("grid");
if (gridEnd.points.some((point) => point.opacity > 0)) fail("dots before entrance");
const playersStage = model.stages.find((stage) => stage.id === "players");
const earlyPlayers = story.frameAt(model, playersStage.start + (playersStage.end - playersStage.start) * 0.15);
const seen = earlyPlayers.points.map((point) => point.opacity);
if (!seen.some((value) => value > 0.8) || !seen.some((value) => value < 0.05)) fail("stagger " + seen.join(","));
const average = model.stages.find((stage) => stage.id === "average");
if (story.frameAt(model, average.start).lines.progress !== 0) fail("lines early");
if (story.frameAt(model, average.end).lines.progress !== 1) fail("lines late");
const top10 = model.stages.find((stage) => stage.id === "top10");
const span = top10.end - top10.start;
const early = story.frameAt(model, top10.start + span * 0.05);
const late = story.frameAt(model, top10.start + span * 0.95);
const byRank = (frame, rank) => frame.points.find((point) => point.rank === rank);
if (early.points.length !== 20 || late.points.length !== 20) fail("deleted points");
if (byRank(early, 15).opacity < 0.7) fail("rank 15 still in " + byRank(early, 15).opacity);
if (byRank(late, 15).opacity > 0.25) fail("rank 15 faded " + byRank(late, 15).opacity);
if (byRank(late, 1).opacity < 0.95) fail("leader faded");
const end = story.frameAt(model, model.duration);
if (end.winner.name !== "Far" || end.winner.opacity < 0.99) fail("winner");
if (byRank(end, 1).ring < 0.99) fail("ring");
if (byRank(end, 2).opacity > 0.2) fail("runner opacity");
const meanX = end.points.reduce((sum, point) => sum + point.x, 0) / end.points.length;
const meanY = end.points.reduce((sum, point) => sum + point.y, 0) / end.points.length;
let closest = end.points[0];
for (const point of end.points) {
  const distance = Math.abs(point.x - meanX) + Math.abs(point.y - meanY);
  const best = Math.abs(closest.x - meanX) + Math.abs(closest.y - meanY);
  if (distance < best) closest = point;
}
if (closest.rank === 1) fail("axis proximity picked the winner");
if (byRank(end, 1).opacity <= closest.opacity) fail("elimination followed the axes");
const field = model.stages.find((stage) => stage.id === "field");
const midField = story.frameAt(model, (field.start + field.end) / 2);
const ranks = midField.leaderboard.rows.map((row) => row.rank);
if (JSON.stringify(ranks) !== JSON.stringify([1, 2, 3, 4, 5, 6])) fail("leaderboard " + ranks.join(","));
if (midField.leaderboard.rows[0].name !== "Far") fail("leader");
for (const row of midField.leaderboard.rows) {
  if (row.y + 56 > midField.safeBottom) fail("safe area");
}
const once = story.frameAt(model, 4321);
const twice = story.frameAt(model, 4321);
const pack = (frame) => frame.points.map((point) => [point.playerId, point.opacity, point.sx, point.sy]);
if (JSON.stringify(pack(once)) !== JSON.stringify(pack(twice))) fail("deterministic");
let state = story.createPlayback();
state = story.stepPlayback(state, { type: "play", now: 1000 }, model);
state = story.stepPlayback(state, { type: "tick", now: 1600 }, model);
if (Math.abs(state.time - 600) > 1e-6) fail("tick " + state.time);
state = story.stepPlayback(state, { type: "pause" }, model);
const frozen = state.time;
state = story.stepPlayback(state, { type: "tick", now: 9000 }, model);
if (state.time !== frozen || state.playing) fail("pause");
state = story.stepPlayback(state, { type: "speed", speed: 2 }, model);
state = story.stepPlayback(state, { type: "play", now: 0 }, model);
state = story.stepPlayback(state, { type: "tick", now: 500 }, model);
if (Math.abs(state.time - (frozen + 1000)) > 1e-6) fail("speed " + state.time);
state = story.stepPlayback(state, { type: "seek", time: 8000 }, model);
if (state.playing || state.time !== 8000) fail("seek state");
const sought = story.frameAt(model, state.time);
const direct = story.frameAt(model, 8000);
if (sought.stageId !== direct.stageId || sought.points[0].opacity !== direct.points[0].opacity) fail("seek frame");
const located = model.stages.find((stage) => stage.start <= 8000 && 8000 < stage.end);
state = story.stepPlayback(state, { type: "replayStage", now: 5 }, model);
if (state.time !== located.start || !state.playing) fail("replay");
let reduced = story.createPlayback();
reduced = story.stepPlayback(reduced, { type: "reduced", value: true }, model);
reduced = story.stepPlayback(reduced, { type: "play", now: 0 }, model);
reduced = story.stepPlayback(reduced, { type: "tick", now: 16 }, model);
if (reduced.playing) fail("reduced playing");
if (reduced.time <= model.stages[0].start || reduced.time >= model.stages[0].end) fail("reduced time " + reduced.time);
const reducedFrame = story.frameAt(model, reduced.time);
if (reducedFrame.stageId !== "grid" || reducedFrame.grid.opacity < 0.99) fail("reduced grid");
if (reducedFrame.points.some((point) => point.opacity !== 0)) fail("reduced dots");
const population = story.buildStoryModel({
  year: 2025,
  minGames: 12,
  xLabel: "Goals",
  yLabel: "Assists",
  scatterCount: 4,
  eligible: 3,
  players: [
    { playerId: "far", name: "Far", team: "aviators", rank: 1, distance: 0.1, x: 0, y: 0, plottable: true },
    { playerId: "near", name: "Near", team: "empire", rank: 2, distance: 0.9, x: 10, y: 10, plottable: true },
    { playerId: "gap", name: "Gap", team: "steel", rank: 3, distance: 1.2, x: null, y: null, plottable: false, missing: ["Goals"] },
  ],
});
if (population.plotted.length !== 2 || population.meanX !== 5 || population.meanY !== 5) fail("mean");
if (!population.unplottedNote.includes("Gap")) fail(population.unplottedNote);
if (!population.populationNote.includes("4") || !population.populationNote.includes("2")) fail(population.populationNote);
const aligned = story.frameAt(population, population.stages.find((stage) => stage.id === "average").end);
const left = aligned.points.find((point) => point.playerId === "far");
const right = aligned.points.find((point) => point.playerId === "near");
if (Math.abs(aligned.lines.x - (left.sx + right.sx) / 2) > 0.001) fail("mean line");
if (aligned.points.some((point) => point.playerId === "gap")) fail("gap drawn");
const flipped = story.buildStoryModel({
  year: 2025,
  minGames: 12,
  xLabel: "Goals",
  yLabel: "Assists",
  scatterCount: 2,
  eligible: 2,
  players: [
    { playerId: "far", name: "Far", team: "aviators", rank: 2, distance: 0.9, x: 0, y: 0, plottable: true },
    { playerId: "near", name: "Near", team: "empire", rank: 1, distance: 0.1, x: 10, y: 10, plottable: true },
  ],
});
if (story.frameAt(flipped, flipped.duration).winner.name !== "Near") fail("winner did not follow the new ranking");
const blank = story.buildStoryModel({
  players: [{ playerId: "b", name: "Blank", team: "union", rank: 1, distance: 0.2, x: null, y: 0, plottable: true }],
  scatterCount: 1,
  eligible: 1,
});
if (blank.plotted.length !== 0 || blank.meanX !== null) fail("null became zero");
""",
        encoding="utf-8",
    )
    js_path = Path(__file__).resolve().parents[1] / "site" / "scatter_story.js"
    completed = subprocess.run(
        [node, str(script), str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _profile_frame(rows):
    return pd.DataFrame(rows)


def test_career_totals_follow_player_id_and_skip_incomplete_seasons():
    frame = _profile_frame(
        [
            {"PlayerID": "a", "full_name": "Alex Alpha", "TeamID": "union", "Year": 2024, "Games": 10, "Assists": 1, "Goals": 2, "Blocks": 3, "HockeyAssists": 4, "total_points": 100, "OPointsPlayed": 60, "DPointsPlayed": 40},
            {"PlayerID": "a", "full_name": "Alex Alpha (a)", "TeamID": "empire", "Year": 2025, "Games": 12, "Assists": 5, "Goals": 6, "Blocks": 7, "HockeyAssists": 8, "total_points": 80, "OPointsPlayed": 50, "DPointsPlayed": 30},
            {"PlayerID": "a", "full_name": "Alex Alpha", "TeamID": "union", "Year": 2023, "Games": 8, "Assists": None, "Goals": 1, "Blocks": 1, "HockeyAssists": 1, "total_points": 10, "OPointsPlayed": 5, "DPointsPlayed": 5},
            {"PlayerID": "b", "full_name": "Alex Alpha", "TeamID": "steel", "Year": 2025, "Games": 9, "Assists": 9, "Goals": 9, "Blocks": 9, "HockeyAssists": 9, "total_points": 90, "OPointsPlayed": 45, "DPointsPlayed": 45},
        ]
    )
    result = profile_players(frame, scope="career", rate="total", min_games=1)
    by_id = {row["playerId"]: row for row in result["rankings"]}
    assert result["seasonsDropped"] == 1
    assert by_id["a"]["values"] == {"Assists": 6, "Goals": 8, "Blocks": 10, "HockeyAssists": 12}
    assert by_id["a"]["games"] == 22
    assert by_id["a"]["points"] == 180
    assert by_id["a"]["team"] == "empire"
    assert by_id["a"]["name"] == "Alex Alpha"
    assert by_id["a"]["seasons"] == 2
    assert by_id["b"]["playerId"] == "b"
    assert result["eligible"] == 2


def test_season_and_player_season_scopes_do_not_collapse_years():
    frame = _profile_frame(
        [
            {"PlayerID": "a", "full_name": "Ann", "TeamID": "union", "Year": 2024, "Games": 10, "Assists": 1, "Goals": 1, "Blocks": 1, "HockeyAssists": 1},
            {"PlayerID": "a", "full_name": "Ann", "TeamID": "empire", "Year": 2025, "Games": 10, "Assists": 4, "Goals": 4, "Blocks": 4, "HockeyAssists": 4},
            {"PlayerID": "b", "full_name": "Bea", "TeamID": "steel", "Year": 2025, "Games": 10, "Assists": 2, "Goals": 3, "Blocks": 2, "HockeyAssists": 3},
        ]
    )
    season = profile_players(frame, scope="season", rate="total", year=2025, min_games=1)
    assert {row["playerId"] for row in season["rankings"]} == {"a", "b"}
    assert next(row for row in season["rankings"] if row["playerId"] == "a")["values"]["Assists"] == 4
    every = profile_players(frame, scope="player_season", rate="total", min_games=1)
    assert every["eligible"] == 3
    assert "not career totals" in every["scopeNote"]


def test_rates_use_the_named_denominator_and_reject_zero_or_missing():
    frame = _profile_frame(
        [
            {"PlayerID": "ok", "full_name": "Okay", "TeamID": "union", "Year": 2025, "Games": 10, "Assists": 5, "Goals": 10, "Blocks": 2, "HockeyAssists": 1, "total_points": 50, "OPointsPlayed": 40, "DPointsPlayed": 10},
            {"PlayerID": "zero", "full_name": "Zero", "TeamID": "union", "Year": 2025, "Games": 0, "Assists": 5, "Goals": 5, "Blocks": 5, "HockeyAssists": 5, "total_points": 0, "OPointsPlayed": 0, "DPointsPlayed": 0},
            {"PlayerID": "low", "full_name": "Low", "TeamID": "empire", "Year": 2025, "Games": 10, "Assists": 0, "Goals": 0, "Blocks": 0, "HockeyAssists": 0, "total_points": 40, "OPointsPlayed": 20, "DPointsPlayed": 20},
        ]
    )
    per_game = profile_players(frame, scope="season", rate="per_game", year=2025, min_games=1)
    assert "zero" not in {row["playerId"] for row in per_game["rankings"]}
    assert next(row for row in per_game["rankings"] if row["playerId"] == "ok")["values"]["Goals"] == 1
    per_point = profile_players(frame, scope="season", rate="per_point", year=2025, min_games=1, min_points=40)
    assert next(row for row in per_point["rankings"] if row["playerId"] == "ok")["values"]["Assists"] == 10
    per_side = profile_players(frame, scope="season", rate="per_side", year=2025, min_games=1, min_points=10)
    side = next(row for row in per_side["rankings"] if row["playerId"] == "ok")["values"]
    assert side["Goals"] == 25
    assert side["Blocks"] == 20
    assert "offensive" in per_side["rateNote"]
    blocked = profile_players(frame.drop(columns=["total_points"]), scope="season", rate="per_point", year=2025)
    assert blocked["rankings"] == []
    assert "not added together" in blocked["message"]
    no_split = profile_players(frame.drop(columns=["OPointsPlayed", "DPointsPlayed"]), scope="season", rate="per_side", year=2025)
    assert "not both in this dataset" in no_split["message"]


def test_mean_distance_median_center_and_tie_break():
    frame = _profile_frame(
        [
            {"PlayerID": "m", "full_name": "Mid", "TeamID": "union", "Year": 2025, "Games": 10, "Assists": 0, "Goals": 0, "Blocks": 0, "HockeyAssists": 0},
            {"PlayerID": "z", "full_name": "High", "TeamID": "empire", "Year": 2025, "Games": 10, "Assists": 0, "Goals": 0, "Blocks": 0, "HockeyAssists": 3},
            {"PlayerID": "a", "full_name": "Also High", "TeamID": "steel", "Year": 2025, "Games": 10, "Assists": 0, "Goals": 0, "Blocks": 0, "HockeyAssists": 3},
        ]
    )
    result = profile_players(frame, scope="season", rate="total", year=2025, center="mean")
    hockey = next(dim for dim in result["dimensions"] if dim["key"] == "HockeyAssists")
    assert hockey["mean"] == 2
    assert hockey["median"] == 3
    assert result["excludedConstant"][0]["key"] == "Assists"
    assert [row["playerId"] for row in result["rankings"]] == ["a", "z", "m"]
    high = next(row for row in result["rankings"] if row["playerId"] == "a")
    assert abs(high["z"]["HockeyAssists"] - (1 / math.sqrt(2))) < 1e-9
    assert abs(high["distance"] - abs(high["z"]["HockeyAssists"])) < 1e-9
    median = profile_players(frame, scope="season", rate="total", year=2025, center="median")
    assert median["rankings"][0]["playerId"] in {"a", "z"}
    assert median["rankings"][-1]["playerId"] == "m"
    assert median["alternate"]["center"] == "mean"
    assert "median" in median["centerNote"]
    team = profile_players(frame, scope="season", rate="total", year=2025, team="UNION")
    assert team["eligible"] == 1
    assert team["rankings"] == []
    assert "constant" in team["message"]


def test_javascript_profile_matches_python(tmp_path):
    node = shutil.which("node")
    if node is None:
        import pytest

        pytest.skip("node is required to compare the browser profile")
    frame = _profile_frame(
        [
            {"PlayerID": "a", "full_name": "Ann (a)", "TeamID": "union", "Year": 2024, "Games": 10, "Assists": 2, "Goals": 4, "Blocks": 1, "HockeyAssists": 3, "total_points": 40, "OPointsPlayed": 30, "DPointsPlayed": 10},
            {"PlayerID": "a", "full_name": "Ann", "TeamID": "empire", "Year": 2025, "Games": 8, "Assists": 2, "Goals": 0, "Blocks": 3, "HockeyAssists": 1, "total_points": 20, "OPointsPlayed": 10, "DPointsPlayed": 10},
            {"PlayerID": "b", "full_name": "Bea", "TeamID": "steel", "Year": 2025, "Games": 0, "Assists": 1, "Goals": 1, "Blocks": 1, "HockeyAssists": 1, "total_points": 0, "OPointsPlayed": 0, "DPointsPlayed": 5},
            {"PlayerID": "c", "full_name": "Cam", "TeamID": "union", "Year": 2025, "Games": 12, "Assists": 6, "Goals": 2, "Blocks": 4, "HockeyAssists": 2, "total_points": 30, "OPointsPlayed": 20, "DPointsPlayed": 10},
        ]
    )
    expected = profile_players(frame, scope="career", rate="per_point", min_games=1, min_points=1, center="mean")
    seasons = []
    for row in frame.to_dict("records"):
        seasons.append(
            {
                "playerId": row["PlayerID"],
                "name": row["full_name"],
                "team": row["TeamID"],
                "year": int(row["Year"]),
                "games": row["Games"],
                "points": row["total_points"],
                "oPoints": row["OPointsPlayed"],
                "dPoints": row["DPointsPlayed"],
                "values": {key: row[key] for key in ["Assists", "Goals", "Blocks", "HockeyAssists"]},
            }
        )
    payload = {
        "seasons": seasons,
        "eligible": expected["eligible"],
        "closest": expected["rankings"][0]["playerId"],
        "distance": expected["rankings"][0]["distance"],
        "assists": expected["rankings"][0]["values"]["Assists"],
        "name": expected["rankings"][0]["name"],
        "team": expected["rankings"][0]["team"],
    }
    payload_path = tmp_path / "profile.json"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    script = tmp_path / "profile.js"
    script.write_text(
        """
const fs = require("fs");
const profile = require(process.argv[2]);
const payload = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const result = profile.profilePlayers(payload.seasons, { scope: "career", rate: "per_point", minGames: 1, minPoints: 1, center: "mean" });
if (result.eligible !== payload.eligible) process.exit(2);
if (result.rankings[0].playerId !== payload.closest) process.exit(3);
if (Math.abs(result.rankings[0].distance - payload.distance) > 1e-9) process.exit(4);
if (Math.abs(result.rankings[0].values.Assists - payload.assists) > 1e-9) process.exit(5);
if (result.rankings[0].name !== payload.name || result.rankings[0].team !== payload.team) process.exit(6);
const missing = profile.profilePlayers(payload.seasons.map((row) => {
  const copy = Object.assign({}, row);
  delete copy.points;
  return copy;
}), { scope: "career", rate: "per_point", availability: { points: false, offense: true, defense: true } });
if (!missing.message.includes("not added together")) process.exit(7);
""",
        encoding="utf-8",
    )
    js_path = Path(__file__).resolve().parents[1] / "site" / "average_profile.js"
    completed = subprocess.run(
        [node, str(script), str(js_path), str(payload_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_axis_story_starts_at_the_mean_and_reveals_the_ranked_winner(tmp_path):
    node = shutil.which("node")
    if not node:
        return
    script = tmp_path / "axis_story_check.js"
    script.write_text(
        """
const story = require(process.argv[2]);
function fail(message) { console.error(message); process.exit(1); }
const profile = {
  year: 2026,
  eligible: 3,
  minGames: 1,
  rankings: [
    { playerId: "near", name: "Near", team: "empire", year: 2026, games: 2, rank: 1, distance: 0.1, values: { Assists: 1, Goals: 1, Blocks: 0.5, HockeyAssists: 1 } },
    { playerId: "far", name: "Far", team: "union", year: 2026, games: 1, rank: 2, distance: 0.8, values: { Assists: 3, Goals: 0, Blocks: 2, HockeyAssists: 0 } },
    { playerId: "mid", name: "Mid", team: "breeze", year: 2026, games: 2, rank: 3, distance: 0.4, values: { Assists: 0, Goals: 2, Blocks: 1, HockeyAssists: 2 } },
  ],
  dimensions: [
    { key: "Assists", mean: 1.3333333333 },
    { key: "Goals", mean: 1 },
    { key: "Blocks", mean: 1.1666666667 },
    { key: "HockeyAssists", mean: 1 },
  ],
};
const model = story.buildAxisModel(profile);
if (model.winner.playerId !== "near") fail("winner was not rank 1");
const start = story.frameAt(model, 2000);
const end = story.frameAt(model, 5600);
const again = story.frameAt(model, 5600);
if (start.stageId !== "players") fail("players stage missing");
const meanX = (model.means.assists - model.scales.assists.min) / (model.scales.assists.max - model.scales.assists.min);
for (const point of start.points) {
  if (Math.abs(point.x - meanX) > 1e-9) fail("point did not start at the average");
}
const far = end.points.find((point) => point.playerId === "far");
const farEnd = (3 - model.scales.assists.min) / (model.scales.assists.max - model.scales.assists.min);
if (Math.abs(far.x - farEnd) > 1e-9) fail("point did not reach the player rate");
if (JSON.stringify(end.points) !== JSON.stringify(again.points)) fail("same timestamp differed");
const reveal = story.frameAt(model, story.DURATION);
if (reveal.winner.name !== "Near" || reveal.stageId !== "reveal") fail("reveal did not name the winner");
if (reveal.tied.length !== 1) fail("a unique winner was treated as a tie");
const near = reveal.points.find((point) => point.playerId === "near");
const other = reveal.points.find((point) => point.playerId === "far");
if (!(near.opacity > other.opacity)) fail("winner was not kept visible");
""",
        encoding="utf-8",
    )
    js_path = Path(__file__).resolve().parents[1] / "site" / "axis_story.js"
    completed = subprocess.run(
        [node, str(script), str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
