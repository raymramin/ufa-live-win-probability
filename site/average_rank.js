/* Distance from the league average. Not a measure of skill or quality.
   The same RMS formula lives in src/live_win_prob/explorer_stats.py. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.averageRank = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const ORIGINAL_FIVE = ["Goals", "Assists", "HockeyAssists", "YardsThrown", "YardsReceived"];
  const OVERALL_EIGHT = ORIGINAL_FIVE.concat(["Completions", "Blocks", "Throwaways"]);
  const PER_GAME_SOURCES = [
    "Goals",
    "Assists",
    "HockeyAssists",
    "YardsThrown",
    "YardsReceived",
    "Completions",
    "ThrowAttempts",
    "Throwaways",
    "Blocks",
    "Catches",
    "Drops",
  ];
  const PER_GAME_BY_SOURCE = {};
  const PER_GAME_BY_DEST = {};
  PER_GAME_SOURCES.forEach((source) => {
    const dest = source + "_per_game";
    PER_GAME_BY_SOURCE[source] = dest;
    PER_GAME_BY_DEST[dest] = source;
  });

  function presetBases(preset) {
    if (preset === "original_five") return ORIGINAL_FIVE.slice();
    if (preset === "overall_eight") return OVERALL_EIGHT.slice();
    return [];
  }

  function resolveRankingColumns(selected, mode, available) {
    const availableSet = new Set(available);
    const perGame = mode === "per_game";
    const columns = [];
    const unavailable = [];
    const seen = new Set();
    for (const key of selected) {
      let resolved = key;
      if (perGame) {
        if (Object.prototype.hasOwnProperty.call(PER_GAME_BY_DEST, key)) {
          resolved = key;
          if (!availableSet.has(resolved)) {
            unavailable.push({ requested: key, reason: key + " is not in this dataset." });
            continue;
          }
        } else if (Object.prototype.hasOwnProperty.call(PER_GAME_BY_SOURCE, key)) {
          resolved = PER_GAME_BY_SOURCE[key];
          if (!availableSet.has(resolved)) {
            unavailable.push({
              requested: key,
              reason: key + " has no per-game column in this dataset, so it was left out. The season total was not substituted.",
            });
            continue;
          }
        } else {
          unavailable.push({
            requested: key,
            reason: key + " has no per-game equivalent, so it was left out. The season total was not substituted.",
          });
          continue;
        }
      } else if (Object.prototype.hasOwnProperty.call(PER_GAME_BY_DEST, key)) {
        unavailable.push({
          requested: key,
          reason: key + " is a per-game rate. Season-total mode does not substitute the raw total.",
        });
        continue;
      } else if (!availableSet.has(key)) {
        unavailable.push({ requested: key, reason: key + " is not in this dataset." });
        continue;
      }
      if (seen.has(resolved)) continue;
      seen.add(resolved);
      columns.push(resolved);
    }
    return { columns, unavailable };
  }

  function closenessSummary(zValues, threshold) {
    const limit = threshold == null ? 0.3 : threshold;
    const scores = Object.values(zValues);
    const count = scores.length;
    if (!count) return "No statistics were used in this ranking.";
    const close = scores.filter((score) => Math.abs(score) <= limit + 1e-9).length;
    const shown = String(limit);
    if (close === count) {
      const noun = count === 1 ? "statistic" : "statistics";
      return "This player is within " + shown + " standard deviations of the league average in all " + count + " selected " + noun + ".";
    }
    if (close === 0) {
      return "This player is not within " + shown + " standard deviations of the league average on any of the " + count + " selected statistics.";
    }
    return "This player is within " + shown + " standard deviations of the league average in " + close + " of the " + count + " selected statistics.";
  }

  function rankMostAverage(records, statKeys) {
    const keys = [];
    const seen = new Set();
    for (const key of statKeys || []) {
      if (!key || seen.has(key)) continue;
      seen.add(key);
      keys.push(key);
    }
    const result = {
      eligible: 0,
      columns: keys,
      dimensions: [],
      excludedConstant: [],
      rankings: [],
      message: "",
    };
    if (!keys.length) {
      result.message = "Select at least one statistic.";
      return result;
    }
    const complete = [];
    for (const record of records || []) {
      const values = {};
      let ok = true;
      for (const key of keys) {
        const raw = record.values ? record.values[key] : null;
        if (raw == null || raw === "") {
          ok = false;
          break;
        }
        const value = Number(raw);
        if (!Number.isFinite(value)) {
          ok = false;
          break;
        }
        values[key] = value;
      }
      if (!ok) continue;
      complete.push({
        playerId: String(record.playerId || ""),
        name: record.name || "",
        team: record.team || "",
        year: record.year,
        games: record.games,
        values,
      });
    }
    result.eligible = complete.length;
    if (!complete.length) {
      result.message = "No players have a finite value for every selected statistic.";
      return result;
    }
    const dimensions = [];
    for (const key of keys) {
      const nums = complete.map((record) => record.values[key]);
      const count = nums.length;
      const mean = nums.reduce((sum, value) => sum + value, 0) / count;
      const variance = nums.reduce((sum, value) => sum + (value - mean) ** 2, 0) / count;
      const std = Math.sqrt(variance);
      if (std === 0) {
        result.excludedConstant.push({ key, mean, std });
        continue;
      }
      dimensions.push({ key, mean, std, count });
    }
    result.dimensions = dimensions;
    if (!dimensions.length) {
      result.message = "Every selected statistic is constant for the " + result.eligible + " eligible players, so there is no distance to compute.";
      return result;
    }
    const rankings = complete.map((record) => {
      const z = {};
      let sumSq = 0;
      for (const dim of dimensions) {
        const score = (record.values[dim.key] - dim.mean) / dim.std;
        z[dim.key] = score;
        sumSq += score * score;
      }
      return {
        playerId: record.playerId,
        name: record.name,
        team: record.team,
        year: record.year,
        games: record.games,
        values: record.values,
        z,
        distance: Math.sqrt(sumSq / dimensions.length),
      };
    });
    rankings.sort((a, b) => {
      if (a.distance < b.distance) return -1;
      if (a.distance > b.distance) return 1;
      if (a.playerId < b.playerId) return -1;
      if (a.playerId > b.playerId) return 1;
      return 0;
    });
    rankings.forEach((row, index) => {
      row.rank = index + 1;
    });
    result.rankings = rankings;
    return result;
  }

  return {
    ORIGINAL_FIVE,
    OVERALL_EIGHT,
    PER_GAME_SOURCES,
    presetBases,
    resolveRankingColumns,
    closenessSummary,
    rankMostAverage,
  };
});
