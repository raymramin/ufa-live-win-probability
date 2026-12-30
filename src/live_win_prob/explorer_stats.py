"""Season player-stat export: per-game rates and league summaries.

League summaries describe the average eligible player in one year.
Per-game rates are averaged across players, not weighted by games played.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

DEFAULT_MIN_GAMES = 1

# Counting stats first, then the other numeric columns stored on player_stats.
PREFERRED = [
    "Goals",
    "Assists",
    "HockeyAssists",
    "Completions",
    "ThrowAttempts",
    "Throwaways",
    "Stalls",
    "CallahansThrown",
    "YardsReceived",
    "YardsThrown",
    "Catches",
    "Drops",
    "Blocks",
    "Callahans",
    "Pulls",
    "OBPulls",
    "RecordedPulls",
    "RecordedPullsHangtime",
    "HucksAttempted",
    "HucksCompleted",
    "hucks_thrown",
    "hucks_completed",
    "hucks_caught",
    "hucks_dropped",
    "OPointsPlayed",
    "OPointsScored",
    "DPointsPlayed",
    "DPointsScored",
    "SecondsPlayed",
    "Games",
    "OOpportunities",
    "OOpportunityScores",
    "DOpportunities",
    "DOpportunityStops",
    "offensive_possessions",
    "offensive_possessions_involved",
    "offensive_possessions_scored",
    "offensive_possessions_involved_scored",
    "defensive_possessions",
    "defensive_possessions_stopped",
    "completion_percentage",
    "huck_completion_percentage",
    "cpoe",
    "cpoe_completions",
    "cpoe_attempts",
    "xcp",
    "OE",
    "DE",
    "thrower_ec",
    "thrower_aec",
    "receiver_ec",
    "receiver_aec",
    "total_aec",
    "total_possession_aec",
    "team_total_aec",
    "lag_contribution",
    "player_impact",
    "player_impact_possession",
    "total_points",
]

ORIGINAL_FIVE = ["Goals", "Assists", "HockeyAssists", "YardsThrown", "YardsReceived"]
OVERALL_EIGHT = ORIGINAL_FIVE + ["Completions", "Blocks", "Throwaways"]

PER_GAME_FIELDS = [
    ("Goals", "Goals_per_game", "Goals per game"),
    ("Assists", "Assists_per_game", "Assists per game"),
    ("HockeyAssists", "HockeyAssists_per_game", "Hockey assists per game"),
    ("YardsThrown", "YardsThrown_per_game", "Yards thrown per game"),
    ("YardsReceived", "YardsReceived_per_game", "Yards received per game"),
    ("Completions", "Completions_per_game", "Completions per game"),
    ("ThrowAttempts", "ThrowAttempts_per_game", "Throw attempts per game"),
    ("Throwaways", "Throwaways_per_game", "Throwaways per game"),
    ("Blocks", "Blocks_per_game", "Blocks per game"),
    ("Catches", "Catches_per_game", "Catches per game"),
    ("Drops", "Drops_per_game", "Drops per game"),
]

LABELS = {
    "HockeyAssists": "Hockey assists",
    "ThrowAttempts": "Throw attempts",
    "CallahansThrown": "Callahans thrown",
    "YardsReceived": "Yards received",
    "YardsThrown": "Yards thrown",
    "HucksAttempted": "Hucks attempted",
    "HucksCompleted": "Hucks completed",
    "OBPulls": "OB pulls",
    "RecordedPulls": "Recorded pulls",
    "RecordedPullsHangtime": "Recorded pull hangtime",
    "OPointsPlayed": "O-points played",
    "OPointsScored": "O-points scored",
    "DPointsPlayed": "D-points played",
    "DPointsScored": "D-points scored",
    "SecondsPlayed": "Seconds played",
    "OOpportunities": "O opportunities",
    "OOpportunityScores": "O opportunity scores",
    "DOpportunities": "D opportunities",
    "DOpportunityStops": "D opportunity stops",
    "hucks_thrown": "Hucks thrown",
    "hucks_completed": "Hucks completed (tracked)",
    "hucks_caught": "Hucks caught",
    "hucks_dropped": "Hucks dropped",
    "offensive_possessions": "Offensive possessions",
    "offensive_possessions_involved": "Offensive possessions involved",
    "offensive_possessions_scored": "Offensive possessions scored",
    "offensive_possessions_involved_scored": "Offensive possessions involved and scored",
    "defensive_possessions": "Defensive possessions",
    "defensive_possessions_stopped": "Defensive possessions stopped",
    "completion_percentage": "Completion %",
    "huck_completion_percentage": "Huck completion %",
    "cpoe": "Completion % over expected",
    "cpoe_completions": "CPOE completions",
    "cpoe_attempts": "CPOE attempts",
    "xcp": "Expected completion %",
    "OE": "Offensive efficiency (OE)",
    "DE": "Defensive efficiency (DE)",
    "thrower_ec": "Thrower expected completions",
    "thrower_aec": "Thrower added expected completions",
    "receiver_ec": "Receiver expected completions",
    "receiver_aec": "Receiver added expected completions",
    "total_aec": "Total added expected completions",
    "total_possession_aec": "Possession added expected completions",
    "team_total_aec": "Team total added expected completions",
    "lag_contribution": "Lag contribution",
    "player_impact": "Player impact",
    "player_impact_possession": "Player impact (possession)",
    "total_points": "Total points",
}
LABELS.update({dest: label for _, dest, label in PER_GAME_FIELDS})

FRACTION_KEYS = {
    "completion_percentage",
    "huck_completion_percentage",
    "cpoe",
    "xcp",
}

NAME_INDEX = 0
TEAM_INDEX = 1
YEAR_INDEX = 2
PLAYER_ID_INDEX = 3
STAT_OFFSET = 4


def humanize(key: str) -> str:
    if key in LABELS:
        return LABELS[key]
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", key).replace("_", " ")
    return spaced[:1].upper() + spaced[1:]


def kind_for(key: str, series: pd.Series) -> str:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if key in FRACTION_KEYS or "percentage" in key.lower():
        if values.empty or float(values.abs().quantile(0.95)) <= 1.5:
            return "percent"
    if not values.empty and np.all(np.isclose(values.to_numpy(dtype=float), np.round(values.to_numpy(dtype=float)))):
        return "int"
    return "float"


def _finite_number(value):
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def cell(value, kind: str):
    number = _finite_number(value)
    if number is None:
        return None
    if kind == "int":
        return int(round(number))
    return round(number, 4)


def dedupe_player_seasons(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per PlayerID and Year.

    The live table's duplicate groups are the same counting line stored twice.
    ThrowAttempts matches inside each group; TeamID usually does not. Missing
    throw totals sort first, and the greatest ThrowAttempts is kept. Ties keep
    the later source row. The sort is stable so that tie does not change
    between runs the way an unstable quicksort did.
    """
    if frame.empty or "PlayerID" not in frame.columns or "Year" not in frame.columns:
        return frame.copy()
    work = frame.copy()
    if "ThrowAttempts" not in work.columns:
        work["ThrowAttempts"] = np.nan
    work = work.sort_values(
        ["PlayerID", "Year", "ThrowAttempts"],
        na_position="first",
        kind="mergesort",
    )
    return work.drop_duplicates(["PlayerID", "Year"], keep="last").reset_index(drop=True)


def add_per_game(frame: pd.DataFrame) -> pd.DataFrame:
    """Add counting-stat rates. Games must be finite and greater than zero."""
    work = frame.copy()
    if "Games" not in work.columns:
        return work
    games = pd.to_numeric(work["Games"], errors="coerce").to_numpy(dtype=float)
    games_ok = np.isfinite(games) & (games > 0)
    for source, dest, _label in PER_GAME_FIELDS:
        if source not in work.columns:
            continue
        counting = pd.to_numeric(work[source], errors="coerce").to_numpy(dtype=float)
        result = np.full(len(work), np.nan)
        ok = games_ok & np.isfinite(counting)
        result[ok] = counting[ok] / games[ok]
        work[dest] = result
    return work


def summarize_values(values) -> dict:
    """Mean, median, population standard deviation, min, max, and count."""
    array = np.asarray(list(values), dtype=float)
    if array.size:
        array = array[np.isfinite(array)]
    if array.size == 0:
        return {"mean": None, "median": None, "std": None, "min": None, "max": None, "count": 0}
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": float(np.std(array, ddof=0)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "count": int(array.size),
    }


def eligible_mask(frame: pd.DataFrame, min_games: float = DEFAULT_MIN_GAMES) -> pd.Series:
    """Players with a finite Games value at or above the threshold.

    A missing Games column cannot be filtered, so every row stays eligible.
    """
    if "Games" not in frame.columns:
        return pd.Series(True, index=frame.index)
    games = pd.to_numeric(frame["Games"], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(games) & (games >= float(min_games))
    return pd.Series(mask, index=frame.index)


def paired_population(
    frame: pd.DataFrame,
    stat_columns: list[str],
    *,
    min_games: float = DEFAULT_MIN_GAMES,
) -> pd.DataFrame:
    """Eligible players who have a finite value for every requested stat.

    Scatter reference lines use this set, so the mean describes the same
    players who are drawn. A player missing either axis is left out of both.
    """
    if frame.empty or any(col not in frame.columns for col in stat_columns):
        return frame.iloc[0:0].copy()
    mask = eligible_mask(frame, min_games).to_numpy()
    for col in stat_columns:
        values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
        mask = mask & np.isfinite(values)
    return frame.loc[mask].copy()


PER_GAME_BY_SOURCE = {source: dest for source, dest, _label in PER_GAME_FIELDS}
PER_GAME_BY_DEST = {dest: source for source, dest, _label in PER_GAME_FIELDS}
CLOSE_THRESHOLD = 0.3


def preset_bases(preset: str) -> list[str]:
    """Counting-stat bases for a ranking preset. Custom has no fixed list."""
    if preset == "original_five":
        return list(ORIGINAL_FIVE)
    if preset == "overall_eight":
        return list(OVERALL_EIGHT)
    return []


def resolve_ranking_columns(selected: list[str], mode: str, available) -> dict:
    """Map checked stats to the columns a ranking mode can actually use.

    Per-game mode uses a ``*_per_game`` column when that player rate exists.
    A stat with no per-game equivalent is left out rather than replaced by its
    season total. Season-total mode does not replace a per-game column with the
    raw total either.
    """
    available_set = set(available)
    per_game = mode == "per_game"
    columns: list[str] = []
    unavailable: list[dict] = []
    seen: set[str] = set()
    for key in selected:
        if per_game:
            if key in PER_GAME_BY_DEST:
                resolved = key
                if resolved not in available_set:
                    unavailable.append(
                        {"requested": key, "reason": f"{key} is not in this dataset."}
                    )
                    continue
            elif key in PER_GAME_BY_SOURCE:
                resolved = PER_GAME_BY_SOURCE[key]
                if resolved not in available_set:
                    unavailable.append(
                        {
                            "requested": key,
                            "reason": (
                                f"{key} has no per-game column in this dataset, so it was left out. "
                                "The season total was not substituted."
                            ),
                        }
                    )
                    continue
            else:
                unavailable.append(
                    {
                        "requested": key,
                        "reason": (
                            f"{key} has no per-game equivalent, so it was left out. "
                            "The season total was not substituted."
                        ),
                    }
                )
                continue
        else:
            if key in PER_GAME_BY_DEST:
                unavailable.append(
                    {
                        "requested": key,
                        "reason": (
                            f"{key} is a per-game rate. Season-total mode does not substitute the raw total."
                        ),
                    }
                )
                continue
            resolved = key
            if resolved not in available_set:
                unavailable.append({"requested": key, "reason": f"{key} is not in this dataset."})
                continue
        if resolved in seen:
            continue
        seen.add(resolved)
        columns.append(resolved)
    return {"columns": columns, "unavailable": unavailable}


def closeness_summary(z_values: dict, threshold: float = CLOSE_THRESHOLD) -> str:
    """Factual count of stats within ``threshold`` standard deviations."""
    scores = list(z_values.values())
    count = len(scores)
    if count == 0:
        return "No statistics were used in this ranking."
    close = sum(1 for score in scores if abs(float(score)) <= float(threshold) + 1e-9)
    shown = f"{float(threshold):g}"
    if close == count:
        noun = "statistic" if count == 1 else "statistics"
        return (
            f"This player is within {shown} standard deviations of the league average "
            f"in all {count} selected {noun}."
        )
    if close == 0:
        return (
            f"This player is not within {shown} standard deviations of the league average "
            f"on any of the {count} selected statistics."
        )
    return (
        f"This player is within {shown} standard deviations of the league average "
        f"in {close} of the {count} selected statistics."
    )


def _ranking_name(record: dict) -> str:
    name = record.get("full_name")
    if name is not None and not (isinstance(name, float) and math.isnan(name)):
        text = re.sub(r"\s+", " ", str(name)).strip()
        if text and text != "nan":
            return text
    first = "" if record.get("FirstName") is None else str(record.get("FirstName")).strip()
    last = "" if record.get("LastName") is None else str(record.get("LastName")).strip()
    if first == "nan":
        first = ""
    if last == "nan":
        last = ""
    return re.sub(r"\s+", " ", f"{first} {last}").strip()


def _ranking_text(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def rank_most_average(
    frame: pd.DataFrame,
    stat_columns: list[str],
    *,
    year: int,
    min_games: float = DEFAULT_MIN_GAMES,
) -> dict:
    """Rank players by RMS distance of z-scores from one complete-case population.

    The population is the selected season, the games minimum, and a finite value
    on every requested stat. Means and population standard deviations come from
    that same set. ``distance = sqrt(mean(z^2))``. A constant stat is dropped
    instead of dividing by zero. This is distance from average, not player quality.
    Ties break by PlayerID ascending.
    """
    year_number = int(year)
    requested = [key for key in stat_columns if key]
    result = {
        "year": year_number,
        "minGames": float(min_games),
        "eligible": 0,
        "columns": requested,
        "dimensions": [],
        "excludedConstant": [],
        "rankings": [],
        "message": "",
    }
    if not requested:
        result["message"] = "Select at least one statistic."
        return result
    work = frame
    if not frame.empty and "Year" in frame.columns:
        years = pd.to_numeric(frame["Year"], errors="coerce")
        work = frame.loc[years == year_number].copy()
    present = [key for key in requested if key in work.columns]
    if not present:
        result["message"] = "None of the selected statistics are in this dataset."
        return result
    population = paired_population(work, present, min_games=min_games)
    result["eligible"] = int(len(population))
    games_word = "game" if float(min_games) == 1 else "games"
    if population.empty:
        result["message"] = (
            f"No players in {year_number} have at least {float(min_games):g} {games_word} "
            "and a finite value for every selected statistic."
        )
        return result
    dimensions = []
    excluded = []
    for key in present:
        summary = summarize_values(pd.to_numeric(population[key], errors="coerce").tolist())
        if summary["std"] is None or summary["std"] == 0:
            excluded.append({"key": key, "mean": summary["mean"], "std": summary["std"]})
            continue
        dimensions.append(
            {"key": key, "mean": summary["mean"], "std": summary["std"], "count": summary["count"]}
        )
    result["dimensions"] = dimensions
    result["excludedConstant"] = excluded
    if not dimensions:
        result["message"] = (
            f"Every selected statistic is constant for the {result['eligible']} eligible players, "
            "so there is no distance to compute."
        )
        return result
    rankings = []
    for record in population.to_dict("records"):
        scores = {}
        values = {}
        sum_sq = 0.0
        for dim in dimensions:
            value = float(record[dim["key"]])
            score = (value - dim["mean"]) / dim["std"]
            scores[dim["key"]] = score
            values[dim["key"]] = value
            sum_sq += score * score
        rankings.append(
            {
                "playerId": _ranking_text(record.get("PlayerID")).strip(),
                "name": _ranking_name(record),
                "team": _ranking_text(record.get("TeamID")),
                "year": year_number,
                "games": _finite_number(record.get("Games")),
                "distance": math.sqrt(sum_sq / len(dimensions)),
                "z": scores,
                "values": values,
            }
        )
    rankings.sort(key=lambda row: (row["distance"], row["playerId"]))
    for index, row in enumerate(rankings, start=1):
        row["rank"] = index
    result["rankings"] = rankings
    return result


RADAR_Z_MIN = -2.0
RADAR_Z_MAX = 2.0


def ease_out_cubic(t: float) -> float:
    """Animation easing. 0 stays at the start and 1 lands on the end."""
    clamped = min(1.0, max(0.0, float(t)))
    return 1.0 - (1.0 - clamped) ** 3


def z_to_display_radius(
    z: float,
    *,
    z_min: float = RADAR_Z_MIN,
    z_max: float = RADAR_Z_MAX,
) -> tuple[float, bool]:
    """Map a z-score onto the radar radius without changing the z-score itself.

    The default range is -2 to +2 standard deviations. Radius 0 is the center,
    radius 1 is the outer ring, and a z-score of 0 sits at radius 0.5. Values
    outside the range keep their real z-score; only the drawn radius is clamped.
    """
    span = float(z_max) - float(z_min)
    if span <= 0:
        raise ValueError("z_max must be greater than z_min")
    raw = (float(z) - float(z_min)) / span
    clipped = raw < 0.0 or raw > 1.0
    return min(1.0, max(0.0, raw)), clipped


def _radar_rows(frame: pd.DataFrame, year: int) -> list[dict]:
    if frame.empty or "Year" not in frame.columns:
        return []
    years = pd.to_numeric(frame["Year"], errors="coerce")
    return frame.loc[years == int(year)].to_dict("records")


def _radar_reason(record: dict | None, present: list[str], *, year: int, min_games: float, empty_message: str) -> str:
    if record is None:
        return f"No {int(year)} row exists for this player."
    name = _ranking_name(record) or "This player"
    games = _finite_number(record.get("Games"))
    if games is None or games < float(min_games):
        shown = "no valid games value" if games is None else f"{games:g} game" + ("" if games == 1 else "s")
        return f"{name} has {shown}. The minimum is {float(min_games):g}."
    missing = [key for key in present if _finite_number(record.get(key)) is None]
    if missing:
        joined = ", ".join(missing)
        return f"{name} is missing {joined}, so they are outside this comparison."
    return empty_message or f"{name} is outside this comparison."


def radar_profiles(
    frame: pd.DataFrame,
    stat_columns: list[str],
    player_ids: list[str],
    *,
    year: int,
    min_games: float = DEFAULT_MIN_GAMES,
    z_min: float = RADAR_Z_MIN,
    z_max: float = RADAR_Z_MAX,
) -> dict:
    """Radar profiles for one complete-case population.

    Means, standard deviations, and z-scores come from the same players
    ``rank_most_average`` would rank. A larger radius is above the league
    average on that axis, not a better player.
    """
    ranked = rank_most_average(frame, stat_columns, year=int(year), min_games=min_games)
    present = [key for key in ranked["columns"] if key in frame.columns] if not frame.empty else []
    rows = _radar_rows(frame, int(year))
    by_player: dict[str, dict] = {}
    for record in rows:
        player_id = _ranking_text(record.get("PlayerID")).strip()
        if player_id and player_id not in by_player:
            by_player[player_id] = record
    ranked_by_id = {row["playerId"]: row for row in ranked["rankings"]}
    mean_radius, _mean_clipped = z_to_display_radius(0.0, z_min=z_min, z_max=z_max)
    profiles = []
    seen: set[str] = set()
    for raw_id in player_ids:
        player_id = str(raw_id or "").strip()
        if not player_id or player_id in seen:
            continue
        seen.add(player_id)
        source = ranked_by_id.get(player_id)
        record = by_player.get(player_id)
        if source is None:
            profiles.append(
                {
                    "playerId": player_id,
                    "name": _ranking_name(record) if record else "",
                    "team": _ranking_text(record.get("TeamID")) if record else "",
                    "year": int(year),
                    "games": _finite_number(record.get("Games")) if record else None,
                    "eligible": False,
                    "reason": _radar_reason(
                        record,
                        present,
                        year=int(year),
                        min_games=min_games,
                        empty_message=ranked["message"],
                    ),
                    "z": {},
                    "values": {},
                    "axes": [],
                }
            )
            continue
        axes = []
        for dim in ranked["dimensions"]:
            score = float(source["z"][dim["key"]])
            radius, clipped = z_to_display_radius(score, z_min=z_min, z_max=z_max)
            axes.append(
                {
                    "key": dim["key"],
                    "value": source["values"][dim["key"]],
                    "mean": dim["mean"],
                    "std": dim["std"],
                    "z": score,
                    "radius": radius,
                    "clipped": clipped,
                }
            )
        profiles.append(
            {
                "playerId": source["playerId"],
                "name": source["name"],
                "team": source["team"],
                "year": source["year"],
                "games": source["games"],
                "eligible": True,
                "reason": "",
                "z": dict(source["z"]),
                "values": dict(source["values"]),
                "axes": axes,
            }
        )
    return {
        "year": ranked["year"],
        "minGames": ranked["minGames"],
        "eligible": ranked["eligible"],
        "columns": ranked["columns"],
        "dimensions": ranked["dimensions"],
        "excludedConstant": ranked["excludedConstant"],
        "message": ranked["message"],
        "zMin": float(z_min),
        "zMax": float(z_max),
        "meanRadius": mean_radius,
        "players": profiles,
    }


FOUR_STAT_KEYS = ["Assists", "Goals", "Blocks", "HockeyAssists"]
OFFENSE_RATE_KEYS = ["Assists", "Goals", "HockeyAssists"]
DEFENSE_RATE_KEYS = ["Blocks"]


def _display_name(value) -> str:
    """Player name for the profile. A trailing parenthetical id is display noise."""
    text = re.sub(r"\s+", " ", "" if value is None else str(value)).strip()
    if text.lower() == "nan":
        return ""
    return re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()


def _axis_label(key: str, rate: str) -> str:
    base = {"Assists": "Assists", "Goals": "Goals", "Blocks": "Blocks", "HockeyAssists": "Hockey assists"}[key]
    if rate == "per_game":
        return f"{base} per game"
    if rate == "per_point":
        return f"{base} per 100 points"
    if rate == "per_side":
        if key == "Blocks":
            return "Blocks per 100 defensive points"
        return f"{base} per 100 offensive points"
    return base


def _season_records(frame: pd.DataFrame) -> tuple[list[dict], dict]:
    """One deduped player-season, with missing counting stats left missing."""
    work = dedupe_player_seasons(_clean_identity(frame))
    availability = {
        "points": "total_points" in work.columns,
        "offense": "OPointsPlayed" in work.columns,
        "defense": "DPointsPlayed" in work.columns,
    }
    seasons = []
    for record in work.to_dict("records"):
        values = {key: _finite_number(record.get(key)) for key in FOUR_STAT_KEYS}
        seasons.append(
            {
                "playerId": str(record.get("PlayerID") or ""),
                "name": _display_name(record.get("full_name")),
                "team": str(record.get("TeamID") or ""),
                "year": int(record["Year"]),
                "games": _finite_number(record.get("Games")) if "Games" in work.columns else None,
                "points": _finite_number(record.get("total_points")) if availability["points"] else None,
                "oPoints": _finite_number(record.get("OPointsPlayed")) if availability["offense"] else None,
                "dPoints": _finite_number(record.get("DPointsPlayed")) if availability["defense"] else None,
                "values": values,
                "complete": all(value is not None for value in values.values()),
            }
        )
    return seasons, availability


def _sum_numbers(rows: list[dict], field: str):
    numbers = [row[field] for row in rows]
    if any(number is None for number in numbers):
        return None
    return float(sum(numbers))


def _career_record(rows: list[dict]) -> dict:
    latest = max(rows, key=lambda row: (row["year"], row["playerId"]))
    values = {key: float(sum(row["values"][key] for row in rows)) for key in FOUR_STAT_KEYS}
    return {
        "playerId": latest["playerId"],
        "name": latest["name"],
        "team": latest["team"],
        "year": latest["year"],
        "seasons": len(rows),
        "games": _sum_numbers(rows, "games"),
        "points": _sum_numbers(rows, "points"),
        "oPoints": _sum_numbers(rows, "oPoints"),
        "dPoints": _sum_numbers(rows, "dPoints"),
        "values": values,
    }


def _single_record(row: dict) -> dict:
    return {
        "playerId": row["playerId"],
        "name": row["name"],
        "team": row["team"],
        "year": row["year"],
        "seasons": 1,
        "games": row["games"],
        "points": row["points"],
        "oPoints": row["oPoints"],
        "dPoints": row["dPoints"],
        "values": {key: float(row["values"][key]) for key in FOUR_STAT_KEYS},
    }


def _scoped_records(seasons: list[dict], scope: str, year) -> tuple[list[dict], int]:
    if scope == "season":
        if year is None:
            return [], 0
        chosen = [row for row in seasons if row["year"] == int(year) and row["complete"] and row["playerId"]]
        return [_single_record(row) for row in chosen], 0
    if scope == "player_season":
        dropped = sum(1 for row in seasons if not row["complete"])
        chosen = [row for row in seasons if row["complete"] and row["playerId"]]
        return [_single_record(row) for row in chosen], dropped
    grouped: dict[str, list[dict]] = {}
    dropped = 0
    for row in seasons:
        if not row["playerId"]:
            continue
        if not row["complete"]:
            dropped += 1
            continue
        grouped.setdefault(row["playerId"], []).append(row)
    return [_career_record(rows) for rows in grouped.values()], dropped


def _rated_values(record: dict, rate: str):
    """Return the four displayed metrics, or a short reason the row cannot use this rate."""
    totals = record["values"]
    if rate == "total":
        return dict(totals), ""
    if rate == "per_game":
        games = record["games"]
        if games is None or games <= 0:
            return None, "games"
        return {key: totals[key] / games for key in FOUR_STAT_KEYS}, ""
    if rate == "per_point":
        points = record["points"]
        if points is None:
            return None, "points"
        if points <= 0:
            return None, "zero_points"
        return {key: 100.0 * totals[key] / points for key in FOUR_STAT_KEYS}, ""
    if rate == "per_side":
        offense = record["oPoints"]
        defense = record["dPoints"]
        if offense is None or defense is None:
            return None, "side"
        if offense <= 0 or defense <= 0:
            return None, "zero_side"
        values = {key: 100.0 * totals[key] / offense for key in OFFENSE_RATE_KEYS}
        values["Blocks"] = 100.0 * totals["Blocks"] / defense
        return values, ""
    return None, "rate"


def _passes_threshold(record: dict, rate: str, min_games: float, min_points: float, team: str) -> bool:
    if team and record["team"].casefold() != team.casefold():
        return False
    games = record["games"]
    if games is None or games < min_games:
        return False
    if rate == "per_point":
        points = record["points"]
        if points is None or points < min_points:
            return False
    if rate == "per_side":
        offense = record["oPoints"]
        defense = record["dPoints"]
        if offense is None or defense is None or offense < min_points or defense < min_points:
            return False
    return True


def _rank_profile(records: list[dict], rate: str, center: str) -> dict:
    summaries = {key: summarize_values([row["values"][key] for row in records]) for key in FOUR_STAT_KEYS}
    dimensions = []
    excluded = []
    for key in FOUR_STAT_KEYS:
        summary = summaries[key]
        if summary["std"] is None or summary["std"] == 0:
            excluded.append(
                {"key": key, "mean": summary["mean"], "median": summary["median"], "std": summary["std"]}
            )
            continue
        center_value = summary["mean"] if center == "mean" else summary["median"]
        dimensions.append(
            {
                "key": key,
                "label": _axis_label(key, rate),
                "mean": summary["mean"],
                "median": summary["median"],
                "std": summary["std"],
                "min": summary["min"],
                "max": summary["max"],
                "count": summary["count"],
                "center": center_value,
            }
        )
    rankings = []
    if dimensions:
        width = len(dimensions)
        for record in records:
            scores = {}
            sum_sq = 0.0
            for dim in dimensions:
                score = (record["values"][dim["key"]] - dim["center"]) / dim["std"]
                scores[dim["key"]] = score
                sum_sq += score * score
            rankings.append(
                {
                    "playerId": record["playerId"],
                    "name": record["name"],
                    "team": record["team"],
                    "year": record["year"],
                    "seasons": record["seasons"],
                    "games": record["games"],
                    "points": record["points"],
                    "oPoints": record["oPoints"],
                    "dPoints": record["dPoints"],
                    "values": dict(record["values"]),
                    "z": scores,
                    "distance": math.sqrt(sum_sq / width),
                }
            )
        rankings.sort(key=lambda row: (row["distance"], row["playerId"], row["year"]))
        for index, row in enumerate(rankings):
            row["rank"] = index + 1
    return {"dimensions": dimensions, "excludedConstant": excluded, "rankings": rankings}


def profile_players(
    frame: pd.DataFrame,
    *,
    scope: str = "career",
    rate: str = "total",
    year: int | None = None,
    min_games: float = 1,
    min_points: float = 0,
    team: str | None = None,
    center: str = "mean",
) -> dict:
    """Closest players to the four-stat average.

    The four metrics are assists, goals, blocks, and hockey assists. Career
    scope sums complete seasons for one PlayerID. Season scope keeps one year.
    Player-season scope keeps every player-year as its own record. Rates divide
    those totals by games, by points played, or by offensive and defensive
    points. A missing denominator is left missing. Distance is the root mean
    square of z-scores. Mean centering and median centering are separate
    definitions and share the same population standard deviation.
    """
    scope_name = scope if scope in {"career", "season", "player_season"} else "career"
    rate_name = rate if rate in {"total", "per_game", "per_point", "per_side"} else "total"
    center_name = "median" if center == "median" else "mean"
    minimum_games = max(0.0, float(min_games))
    minimum_points = max(0.0, float(min_points))
    team_name = "" if team is None else str(team).strip()
    seasons, availability = _season_records(frame)
    result = {
        "scope": scope_name,
        "rate": rate_name,
        "center": center_name,
        "year": None if year is None else int(year),
        "minGames": minimum_games,
        "minPoints": minimum_points,
        "team": team_name,
        "eligible": 0,
        "seasonsDropped": 0,
        "dimensions": [],
        "excludedConstant": [],
        "rankings": [],
        "alternate": {"center": "median" if center_name == "mean" else "mean", "closest": None},
        "availability": availability,
        "message": "",
        "scopeNote": "",
        "rateNote": "",
        "centerNote": "",
    }
    if scope_name == "career":
        result["scopeNote"] = (
            "Each player is one career. The four totals add every complete season for that PlayerID. "
            "A longer career accumulates more of each counting stat. Team is the most recent season."
        )
    elif scope_name == "season":
        result["scopeNote"] = (
            f"Each player is one {int(year) if year is not None else ''} season. "
            "Career totals are not used in this view."
        ).replace("  ", " ")
    else:
        result["scopeNote"] = (
            "Each record is one player-season. A player who appears in more than one year is counted "
            "once per year. These are not career totals."
        )
    rate_notes = {
        "total": "The four metrics are counting totals.",
        "per_game": "Each metric is the counting total divided by games played. Games must be greater than zero.",
        "per_point": "Each metric is the counting total per 100 points played. Points played must be greater than zero.",
        "per_side": (
            "Assists, goals, and hockey assists are per 100 offensive points played. "
            "Blocks are per 100 defensive points played."
        ),
    }
    result["rateNote"] = rate_notes[rate_name]
    if center_name == "median":
        result["centerNote"] = (
            "This distance is centered on the median. Each z-score is (value − median) / population "
            "standard deviation. It is a different definition from distance to the arithmetic mean."
        )
    else:
        result["centerNote"] = (
            "This distance is centered on the arithmetic mean. Each z-score is (value − mean) / "
            "population standard deviation, and distance = sqrt(mean(z²))."
        )
    if team_name:
        result["scopeNote"] += " Means and distances use only the selected team."
    if rate_name == "per_point" and not availability["points"]:
        result["message"] = (
            "Points played (total_points) is not in this dataset, so there is no per-point rate. "
            "Offensive and defensive points were not added together as a substitute."
        )
        return result
    if rate_name == "per_side" and not (availability["offense"] and availability["defense"]):
        result["message"] = (
            "Offensive and defensive points played are not both in this dataset, so the split "
            "per-point rates are unavailable. Total points were not used as a substitute."
        )
        return result
    if scope_name == "season" and year is None:
        result["message"] = "Select a season."
        return result
    records, dropped = _scoped_records(seasons, scope_name, year)
    result["seasonsDropped"] = dropped
    eligible = []
    for record in records:
        rated, _reason = _rated_values(record, rate_name)
        if rated is None:
            continue
        if not _passes_threshold(record, rate_name, minimum_games, minimum_points, team_name):
            continue
        eligible.append({**record, "values": rated})
    result["eligible"] = len(eligible)
    if not eligible:
        result["message"] = "No players are eligible for this scope, rate, and minimum."
        return result
    primary = _rank_profile(eligible, rate_name, center_name)
    other = "median" if center_name == "mean" else "mean"
    alternate = _rank_profile(eligible, rate_name, other)
    result["dimensions"] = primary["dimensions"]
    result["excludedConstant"] = primary["excludedConstant"]
    result["rankings"] = primary["rankings"]
    if alternate["rankings"]:
        closest = alternate["rankings"][0]
        result["alternate"] = {
            "center": other,
            "closest": {
                "playerId": closest["playerId"],
                "name": closest["name"],
                "team": closest["team"],
                "year": closest["year"],
                "distance": closest["distance"],
                "rank": closest["rank"],
            },
        }
    if not primary["dimensions"]:
        result["message"] = (
            f"Every selected statistic is constant for the {result['eligible']} eligible players, "
            "so there is no distance to compute."
        )
    return result


def league_summary(
    frame: pd.DataFrame,
    stat_columns: list[str],
    *,
    min_games: float = DEFAULT_MIN_GAMES,
) -> dict[str, dict[str, dict]]:
    """League stats for each year and column. Years are never pooled.

    Per-game columns must already be player rates. This function averages those
    rates. It does not divide a season's total counting stat by total games.
    Null and non-finite observations are left out of that column's summary.
    Raising min_games drops rows first, so the mean and standard deviation
    describe the newly eligible population.
    """
    if frame.empty or "Year" not in frame.columns:
        return {}
    years = pd.to_numeric(frame["Year"], errors="coerce")
    mask = eligible_mask(frame, min_games).to_numpy()
    summaries: dict[str, dict[str, dict]] = {}
    for year in sorted(int(year) for year in years.dropna().unique()):
        year_rows = frame.loc[(years == year).to_numpy() & mask]
        column_summary = {}
        for key in stat_columns:
            if key not in year_rows.columns:
                column_summary[key] = summarize_values([])
                continue
            column_summary[key] = summarize_values(
                pd.to_numeric(year_rows[key], errors="coerce").tolist()
            )
        summaries[str(year)] = column_summary
    return summaries


def _clean_identity(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["Year"] = pd.to_numeric(work["Year"], errors="coerce") if "Year" in work.columns else np.nan
    work = work[work["Year"].notna()].copy()
    work["Year"] = work["Year"].astype(int)
    if "full_name" not in work.columns:
        first = work["FirstName"] if "FirstName" in work.columns else ""
        last = work["LastName"] if "LastName" in work.columns else ""
        work["full_name"] = first.astype(str).str.strip() + " " + last.astype(str).str.strip()
    work["full_name"] = (
        work["full_name"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    )
    work = work[work["full_name"].ne("") & work["full_name"].ne("nan")]
    if "TeamID" not in work.columns:
        work["TeamID"] = ""
    work["TeamID"] = work["TeamID"].fillna("").astype(str)
    if "PlayerID" not in work.columns:
        work["PlayerID"] = ""
    work["PlayerID"] = work["PlayerID"].fillna("").astype(str).str.strip()
    return work


def _ordered_stat_columns(frame: pd.DataFrame) -> list[str]:
    per_game_keys = {dest for _source, dest, _label in PER_GAME_FIELDS}
    numeric = [
        col
        for col in frame.select_dtypes(include="number").columns
        if col != "Year" and col not in per_game_keys
    ]
    ordered = [col for col in PREFERRED if col in numeric]
    ordered += [col for col in numeric if col not in ordered]
    ordered += [dest for _source, dest, _label in PER_GAME_FIELDS if dest in frame.columns]
    return ordered


def build_player_export(frame: pd.DataFrame, *, min_games: float = DEFAULT_MIN_GAMES) -> dict:
    """JSON-ready player-season export. One row per player per year."""
    prepared = add_per_game(dedupe_player_seasons(_clean_identity(frame)))
    ordered = _ordered_stat_columns(prepared)
    columns = []
    per_game_sources = {dest: source for source, dest, _label in PER_GAME_FIELDS}
    for key in ordered:
        kind = "float" if key in per_game_sources else kind_for(key, prepared[key])
        meta = {"key": key, "label": humanize(key), "kind": kind}
        if key in per_game_sources:
            meta["derived"] = "per_game"
            meta["source"] = per_game_sources[key]
        columns.append(meta)

    rows = []
    lookup: dict[str, dict[str, int]] = {}
    names = prepared["full_name"].tolist()
    teams = prepared["TeamID"].tolist()
    years = prepared["Year"].tolist()
    player_ids = prepared["PlayerID"].tolist()
    stat_values = [prepared[col["key"]].tolist() for col in columns]
    for i in range(len(prepared)):
        stats = [cell(stat_values[c][i], columns[c]["kind"]) for c in range(len(columns))]
        row = [names[i], teams[i] or "", int(years[i]), player_ids[i] or "", *stats]
        lookup.setdefault(row[PLAYER_ID_INDEX], {})[str(row[YEAR_INDEX])] = i
        rows.append(row)

    games_index = next((i for i, col in enumerate(columns) if col["key"] == "Games"), None)
    league = _league_from_rows(rows, columns, games_index, min_games)
    return {
        "columns": columns,
        "nameIndex": NAME_INDEX,
        "teamIndex": TEAM_INDEX,
        "yearIndex": YEAR_INDEX,
        "playerIdIndex": PLAYER_ID_INDEX,
        "statOffset": STAT_OFFSET,
        "years": sorted({row[YEAR_INDEX] for row in rows}),
        "perGameKeys": [col["key"] for col in columns if col.get("derived") == "per_game"],
        "rows": rows,
        "lookup": lookup,
        "league": league,
    }


def _league_from_rows(rows: list, columns: list[dict], games_index: int | None, min_games: float) -> dict:
    """Summaries of the exported values, so a later filter can recompute them."""
    stat_keys = [col["key"] for col in columns]
    buckets: dict[int, dict[str, list]] = {}
    years = sorted({int(row[YEAR_INDEX]) for row in rows})
    for year in years:
        buckets[year] = {key: [] for key in stat_keys}
    for row in rows:
        year = int(row[YEAR_INDEX])
        if games_index is not None:
            games = _finite_number(row[STAT_OFFSET + games_index])
            if games is None or games < float(min_games):
                continue
        for index, key in enumerate(stat_keys):
            value = _finite_number(row[STAT_OFFSET + index])
            if value is not None:
                buckets[year][key].append(value)
    return {
        "minGames": min_games,
        "byYear": {str(year): {key: summarize_values(values) for key, values in stats.items()} for year, stats in buckets.items()},
    }
