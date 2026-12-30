/* Four-stat distance from average.
   The same career, season, rate, and RMS rules live in explorer_stats.py.
   distance = sqrt(mean(z^2)). Median centering uses the same population SD. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (root) root.averageProfile = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const FOUR_STATS = ["Assists", "Goals", "Blocks", "HockeyAssists"];
  const OFFENSE = ["Assists", "Goals", "HockeyAssists"];

  function finite(value) {
    if (value == null || value === "") return null;
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  }

  function displayName(value) {
    const text = String(value == null ? "" : value).replace(/\s+/g, " ").trim();
    if (text.toLowerCase() === "nan") return "";
    return text.replace(/\s*\([^)]*\)\s*$/, "").trim();
  }

  function axisLabel(key, rate) {
    const base = key === "HockeyAssists" ? "Hockey assists" : key;
    if (rate === "per_game") return base + " per game";
    if (rate === "per_point") return base + " per 100 points";
    if (rate === "per_side") {
      return key === "Blocks" ? "Blocks per 100 defensive points" : base + " per 100 offensive points";
    }
    return base;
  }

  function summarize(values) {
    const nums = values.filter((value) => Number.isFinite(value));
    if (!nums.length) return { mean: null, median: null, std: null, min: null, max: null, count: 0 };
    const sorted = nums.slice().sort((a, b) => a - b);
    const count = sorted.length;
    const mean = sorted.reduce((sum, value) => sum + value, 0) / count;
    const mid = Math.floor(count / 2);
    const median = count % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    const variance = sorted.reduce((sum, value) => sum + (value - mean) ** 2, 0) / count;
    return { mean, median, std: Math.sqrt(variance), min: sorted[0], max: sorted[count - 1], count };
  }

  function sumField(rows, field) {
    if (rows.some((row) => row[field] == null)) return null;
    return rows.reduce((sum, row) => sum + row[field], 0);
  }

  function careerRecord(rows) {
    const latest = rows.slice().sort((a, b) => a.year - b.year || String(a.playerId).localeCompare(String(b.playerId))).pop();
    const values = {};
    for (const key of FOUR_STATS) values[key] = rows.reduce((sum, row) => sum + row.values[key], 0);
    return {
      playerId: latest.playerId,
      name: latest.name,
      team: latest.team,
      year: latest.year,
      seasons: rows.length,
      games: sumField(rows, "games"),
      points: sumField(rows, "points"),
      oPoints: sumField(rows, "oPoints"),
      dPoints: sumField(rows, "dPoints"),
      values,
    };
  }

  function singleRecord(row) {
    const values = {};
    for (const key of FOUR_STATS) values[key] = row.values[key];
    return {
      playerId: row.playerId,
      name: row.name,
      team: row.team,
      year: row.year,
      seasons: 1,
      games: row.games,
      points: row.points,
      oPoints: row.oPoints,
      dPoints: row.dPoints,
      values,
    };
  }

  function scopedRecords(seasons, scope, year) {
    if (scope === "season") {
      if (year == null) return { records: [], dropped: 0 };
      return {
        records: seasons.filter((row) => row.year === Number(year) && row.complete && row.playerId).map(singleRecord),
        dropped: 0,
      };
    }
    if (scope === "player_season") {
      return {
        records: seasons.filter((row) => row.complete && row.playerId).map(singleRecord),
        dropped: seasons.filter((row) => !row.complete).length,
      };
    }
    const grouped = new Map();
    let dropped = 0;
    for (const row of seasons) {
      if (!row.playerId) continue;
      if (!row.complete) {
        dropped += 1;
        continue;
      }
      if (!grouped.has(row.playerId)) grouped.set(row.playerId, []);
      grouped.get(row.playerId).push(row);
    }
    return { records: [...grouped.values()].map(careerRecord), dropped };
  }

  function ratedValues(record, rate) {
    const totals = record.values;
    if (rate === "total") return { values: Object.assign({}, totals), reason: "" };
    if (rate === "per_game") {
      if (record.games == null || record.games <= 0) return { values: null, reason: "games" };
      const values = {};
      for (const key of FOUR_STATS) values[key] = totals[key] / record.games;
      return { values, reason: "" };
    }
    if (rate === "per_point") {
      if (record.points == null) return { values: null, reason: "points" };
      if (record.points <= 0) return { values: null, reason: "zero_points" };
      const values = {};
      for (const key of FOUR_STATS) values[key] = 100 * totals[key] / record.points;
      return { values, reason: "" };
    }
    if (rate === "per_side") {
      if (record.oPoints == null || record.dPoints == null) return { values: null, reason: "side" };
      if (record.oPoints <= 0 || record.dPoints <= 0) return { values: null, reason: "zero_side" };
      const values = {};
      for (const key of OFFENSE) values[key] = 100 * totals[key] / record.oPoints;
      values.Blocks = 100 * totals.Blocks / record.dPoints;
      return { values, reason: "" };
    }
    return { values: null, reason: "rate" };
  }

  function passesThreshold(record, rate, minGames, minPoints, team) {
    if (team && String(record.team).toLowerCase() !== team.toLowerCase()) return false;
    if (record.games == null || record.games < minGames) return false;
    if (rate === "per_point" && (record.points == null || record.points < minPoints)) return false;
    if (rate === "per_side" && (record.oPoints == null || record.dPoints == null || record.oPoints < minPoints || record.dPoints < minPoints)) {
      return false;
    }
    return true;
  }

  function rankProfile(records, rate, center) {
    const dimensions = [];
    const excludedConstant = [];
    for (const key of FOUR_STATS) {
      const summary = summarize(records.map((row) => row.values[key]));
      if (summary.std == null || summary.std === 0) {
        excludedConstant.push({ key, mean: summary.mean, median: summary.median, std: summary.std });
        continue;
      }
      dimensions.push({
        key,
        label: axisLabel(key, rate),
        mean: summary.mean,
        median: summary.median,
        std: summary.std,
        min: summary.min,
        max: summary.max,
        count: summary.count,
        center: center === "median" ? summary.median : summary.mean,
      });
    }
    const rankings = [];
    if (dimensions.length) {
      for (const record of records) {
        const z = {};
        let sumSq = 0;
        for (const dim of dimensions) {
          const score = (record.values[dim.key] - dim.center) / dim.std;
          z[dim.key] = score;
          sumSq += score * score;
        }
        rankings.push({
          playerId: record.playerId,
          name: record.name,
          team: record.team,
          year: record.year,
          seasons: record.seasons,
          games: record.games,
          points: record.points,
          oPoints: record.oPoints,
          dPoints: record.dPoints,
          values: Object.assign({}, record.values),
          z,
          distance: Math.sqrt(sumSq / dimensions.length),
        });
      }
      rankings.sort((a, b) => {
        if (a.distance < b.distance) return -1;
        if (a.distance > b.distance) return 1;
        if (a.playerId < b.playerId) return -1;
        if (a.playerId > b.playerId) return 1;
        return a.year - b.year;
      });
      rankings.forEach((row, index) => {
        row.rank = index + 1;
      });
    }
    return { dimensions, excludedConstant, rankings };
  }

  function profilePlayers(seasons, options) {
    const settings = options || {};
    const scope = ["career", "season", "player_season"].includes(settings.scope) ? settings.scope : "career";
    const rate = ["total", "per_game", "per_point", "per_side"].includes(settings.rate) ? settings.rate : "total";
    const center = settings.center === "median" ? "median" : "mean";
    const minGames = Math.max(0, Number(settings.minGames) || 0);
    const minPoints = Math.max(0, Number(settings.minPoints) || 0);
    const team = String(settings.team || "").trim();
    const year = settings.year == null || settings.year === "" ? null : Number(settings.year);
    const rows = (seasons || []).map((row) => {
      const values = {};
      for (const key of FOUR_STATS) values[key] = finite(row.values && row.values[key]);
      return {
        playerId: String(row.playerId || ""),
        name: displayName(row.name),
        team: String(row.team || ""),
        year: Number(row.year),
        games: finite(row.games),
        points: row.points === undefined ? null : finite(row.points),
        oPoints: row.oPoints === undefined ? null : finite(row.oPoints),
        dPoints: row.dPoints === undefined ? null : finite(row.dPoints),
        values,
        complete: FOUR_STATS.every((key) => values[key] != null),
      };
    });
    const availability = {
      points: (seasons || []).some((row) => row.points !== undefined) || rows.some((row) => row.points != null),
      offense: (seasons || []).some((row) => row.oPoints !== undefined) || rows.some((row) => row.oPoints != null),
      defense: (seasons || []).some((row) => row.dPoints !== undefined) || rows.some((row) => row.dPoints != null),
    };
    if (settings.availability) {
      availability.points = !!settings.availability.points;
      availability.offense = !!settings.availability.offense;
      availability.defense = !!settings.availability.defense;
    }
    const result = {
      scope,
      rate,
      center,
      year,
      minGames,
      minPoints,
      team,
      eligible: 0,
      seasonsDropped: 0,
      dimensions: [],
      excludedConstant: [],
      rankings: [],
      alternate: { center: center === "mean" ? "median" : "mean", closest: null },
      availability,
      message: "",
      scopeNote: "",
      rateNote: "",
      centerNote: "",
    };
    if (scope === "career") {
      result.scopeNote = "Each player is one career. The four totals add every complete season for that PlayerID. A longer career accumulates more of each counting stat. Team is the most recent season.";
    } else if (scope === "season") {
      result.scopeNote = "Each player is one " + (year == null ? "" : year + " ") + "season. Career totals are not used in this view.";
    } else {
      result.scopeNote = "Each record is one player-season. A player who appears in more than one year is counted once per year. These are not career totals.";
    }
    const rateNotes = {
      total: "The four metrics are counting totals.",
      per_game: "Each metric is the counting total divided by games played. Games must be greater than zero.",
      per_point: "Each metric is the counting total per 100 points played. Points played must be greater than zero.",
      per_side: "Assists, goals, and hockey assists are per 100 offensive points played. Blocks are per 100 defensive points played.",
    };
    result.rateNote = rateNotes[rate];
    result.centerNote = center === "median"
      ? "This distance is centered on the median. Each z-score is (value − median) / population standard deviation. It is a different definition from distance to the arithmetic mean."
      : "This distance is centered on the arithmetic mean. Each z-score is (value − mean) / population standard deviation, and distance = sqrt(mean(z²)).";
    if (team) result.scopeNote += " Means and distances use only the selected team.";
    if (rate === "per_point" && !availability.points) {
      result.message = "Points played (total_points) is not in this dataset, so there is no per-point rate. Offensive and defensive points were not added together as a substitute.";
      return result;
    }
    if (rate === "per_side" && !(availability.offense && availability.defense)) {
      result.message = "Offensive and defensive points played are not both in this dataset, so the split per-point rates are unavailable. Total points were not used as a substitute.";
      return result;
    }
    if (scope === "season" && year == null) {
      result.message = "Select a season.";
      return result;
    }
    const scoped = scopedRecords(rows, scope, year);
    result.seasonsDropped = scoped.dropped;
    const eligible = [];
    for (const record of scoped.records) {
      const rated = ratedValues(record, rate);
      if (!rated.values) continue;
      if (!passesThreshold(record, rate, minGames, minPoints, team)) continue;
      eligible.push(Object.assign({}, record, { values: rated.values }));
    }
    result.eligible = eligible.length;
    if (!eligible.length) {
      result.message = "No players are eligible for this scope, rate, and minimum.";
      return result;
    }
    const primary = rankProfile(eligible, rate, center);
    const other = center === "mean" ? "median" : "mean";
    const alternate = rankProfile(eligible, rate, other);
    result.dimensions = primary.dimensions;
    result.excludedConstant = primary.excludedConstant;
    result.rankings = primary.rankings;
    if (alternate.rankings.length) {
      const closest = alternate.rankings[0];
      result.alternate = {
        center: other,
        closest: {
          playerId: closest.playerId,
          name: closest.name,
          team: closest.team,
          year: closest.year,
          distance: closest.distance,
          rank: closest.rank,
        },
      };
    }
    if (!primary.dimensions.length) {
      result.message = "Every selected statistic is constant for the " + result.eligible + " eligible players, so there is no distance to compute.";
    }
    return result;
  }

  return { FOUR_STATS, axisLabel, displayName, profilePlayers, summarize };
});
