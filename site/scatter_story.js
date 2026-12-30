/* Story Mode timeline for the player scatter.
   Elimination follows the ranking order passed in. It does not recompute
   distance and it does not rank players by their two scatter axes.
   frameAt(model, time) is pure: the same timestamp always returns the same frame.
   The canvas is laid out in a 1080×1920 coordinate system. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (root) root.scatterStory = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const VIEW = { width: 1080, height: 1920 };
  const DIM_OPACITY = 0.14;
  const WINNER_DIM_OPACITY = 0.07;
  const STAGES = [
    { id: "grid", label: "Chart", ms: 800 },
    { id: "players", label: "Players", ms: 2600 },
    { id: "average", label: "League average", ms: 1500 },
    { id: "field", label: "Full field", ms: 1200, keep: Infinity },
    { id: "top50", label: "Top 50", ms: 1400, keep: 50 },
    { id: "top20", label: "Top 20", ms: 1400, keep: 20 },
    { id: "top10", label: "Top 10", ms: 1400, keep: 10 },
    { id: "top5", label: "Top 5", ms: 1500, keep: 5 },
    { id: "top3", label: "Top 3", ms: 1500, keep: 3 },
    { id: "winner", label: "Winner", ms: 2600, keep: 1 },
  ];

  function clamp01(value) {
    return Math.min(1, Math.max(0, value));
  }

  function lerp(from, to, t) {
    return from + (to - from) * t;
  }

  function easeOutCubic(t) {
    const x = clamp01(t);
    return 1 - (1 - x) ** 3;
  }

  function easeInOut(t) {
    const x = clamp01(t);
    return x < 0.5 ? 4 * x * x * x : 1 - ((-2 * x + 2) ** 3) / 2;
  }

  function storyTimeline(stages) {
    let cursor = 0;
    return (stages || STAGES).map((stage) => {
      const start = cursor;
      const ms = Math.max(0, Number(stage.ms) || 0);
      cursor += ms;
      return {
        id: stage.id,
        label: stage.label,
        ms,
        keep: stage.keep,
        start,
        end: cursor,
      };
    });
  }

  function stageAt(stages, time) {
    const last = stages.length - 1;
    const limit = stages[last].end;
    const t = Math.min(Math.max(0, time), limit);
    for (let i = 0; i < stages.length; i++) {
      const stage = stages[i];
      if (t < stage.end || i === last) {
        const span = stage.end - stage.start;
        const local = span === 0 ? 1 : clamp01((t - stage.start) / span);
        return { index: i, stage, local };
      }
    }
    return { index: last, stage: stages[last], local: 1 };
  }

  function stageProgress(stage, time) {
    if (!stage) return 0;
    if (time <= stage.start) return 0;
    if (time >= stage.end) return 1;
    const span = stage.end - stage.start;
    return span === 0 ? 1 : (time - stage.start) / span;
  }

  function defaultFormat(value) {
    if (!Number.isFinite(value)) return "—";
    const abs = Math.abs(value);
    if (abs >= 100) return value.toFixed(1).replace(/\.0$/, "");
    if (abs >= 10) return value.toFixed(2).replace(/0$/, "").replace(/\.0$/, "");
    return value.toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
  }

  function formatDistance(value) {
    return Number.isFinite(value) ? value.toFixed(4) : "—";
  }

  function teamLabel(team) {
    if (!team) return "Unknown team";
    return team.charAt(0).toUpperCase() + team.slice(1);
  }

  function niceStep(range, targetCount) {
    const rough = range / Math.max(targetCount, 1);
    if (!(rough > 0)) return 1;
    const exp = Math.floor(Math.log10(rough));
    const base = 10 ** exp;
    const error = rough / base;
    const factor = error <= 1.5 ? 1 : error <= 3 ? 2 : error <= 7 ? 5 : 10;
    return factor * base;
  }

  function axisScale(min, max) {
    if (!Number.isFinite(min) || !Number.isFinite(max)) return { min: 0, max: 1, ticks: [0, 1] };
    let low = min;
    let high = max;
    if (low === high) {
      const pad = low === 0 ? 1 : Math.abs(low) * 0.12;
      low -= pad;
      high += pad;
    } else {
      const pad = (high - low) * 0.08;
      low -= pad;
      high += pad;
    }
    const step = niceStep(high - low, 4);
    let start = Math.floor(low / step) * step;
    let end = Math.ceil(high / step) * step;
    if (end <= start) end = start + step;
    const ticks = [];
    const guard = start + step * 8;
    const decimals = Math.min(6, Math.max(0, -Math.floor(Math.log10(step)) + 1));
    for (let value = start; value <= end + step * 0.01 && value <= guard; value += step) {
      const snapped = Number(value.toFixed(decimals));
      ticks.push(Object.is(snapped, -0) ? 0 : snapped);
    }
    return { min: start, max: ticks[ticks.length - 1], ticks };
  }

  function project(scale, value, origin, span, invert) {
    const spanScale = scale.max - scale.min;
    const t = spanScale === 0 ? 0.5 : (value - scale.min) / spanScale;
    return invert ? origin + (1 - t) * span : origin + t * span;
  }

  function listNames(players) {
    return players.map((player) => player.name || player.playerId);
  }

  function populationCopy(plotted, eligible, scatterCount, xLabel, yLabel) {
    const same = plotted === scatterCount;
    let note = "League-average lines use the "
      + plotted.toLocaleString()
      + " plotted players from the ranking population of "
      + eligible.toLocaleString()
      + ".";
    if (!same) {
      note += " The scatter chart draws "
        + scatterCount.toLocaleString()
        + " players who have both "
        + xLabel
        + " and "
        + yLabel
        + ".";
    } else {
      note += " That is the same plotted field as the scatter chart.";
    }
    return note;
  }

  function unplottedCopy(missing, xLabel, yLabel) {
    if (!missing.length) return "";
    const axes = xLabel + " or " + yLabel;
    if (missing.length > 5) {
      return missing.length
        + " ranked players have no "
        + axes
        + ", so they stay in the elimination order and are not drawn.";
    }
    const names = listNames(missing);
    const noun = missing.length === 1 ? "is" : "are";
    const pronoun = missing.length === 1 ? "that player stays" : "they stay";
    return names.join(", ")
      + " "
      + noun
      + " in the ranking and "
      + (missing.length === 1 ? "has" : "have")
      + " no "
      + axes
      + ", so "
      + pronoun
      + " in the elimination order without a dot.";
  }

  function buildStoryModel(input) {
    const options = input || {};
    const stages = storyTimeline(options.stages || STAGES);
    const formatX = options.formatX || options.format || defaultFormat;
    const formatY = options.formatY || options.format || defaultFormat;
    const xLabel = options.xLabel || "X";
    const yLabel = options.yLabel || "Y";
    const year = options.year;
    const minGames = Number(options.minGames) || 0;
    const ordered = (options.players || []).slice().sort((a, b) => {
      if (a.rank !== b.rank) return a.rank - b.rank;
      return String(a.playerId).localeCompare(String(b.playerId));
    });
    const plotted = [];
    const missing = [];
    for (const player of ordered) {
      const x = player.x == null || player.x === "" ? null : Number(player.x);
      const y = player.y == null || player.y === "" ? null : Number(player.y);
      const canPlot = player.plottable !== false && Number.isFinite(x) && Number.isFinite(y);
      if (canPlot) plotted.push(player);
      else missing.push(player);
    }
    const stagger = plotted.slice().sort((a, b) => String(a.playerId).localeCompare(String(b.playerId)));
    const staggerIndex = new Map(stagger.map((player, index) => [String(player.playerId), index]));
    const eligible = options.eligible == null ? ordered.length : Number(options.eligible);
    const scatterCount = options.scatterCount == null ? plotted.length : Number(options.scatterCount);
    const meanX = plotted.length ? plotted.reduce((sum, player) => sum + Number(player.x), 0) / plotted.length : null;
    const meanY = plotted.length ? plotted.reduce((sum, player) => sum + Number(player.y), 0) / plotted.length : null;
    const xScale = axisScale(
      plotted.length ? Math.min(...plotted.map((player) => Number(player.x))) : 0,
      plotted.length ? Math.max(...plotted.map((player) => Number(player.x))) : 1
    );
    const yScale = axisScale(
      plotted.length ? Math.min(...plotted.map((player) => Number(player.y))) : 0,
      plotted.length ? Math.max(...plotted.map((player) => Number(player.y))) : 1
    );
    const plot = { x: 168, y: 268, w: 840, h: 700 };
    return {
      view: VIEW,
      stages,
      duration: stages.length ? stages[stages.length - 1].end : 0,
      year,
      minGames,
      xLabel,
      yLabel,
      formatX,
      formatY,
      statCount: Number(options.statCount) || 0,
      players: ordered,
      plotted,
      missing,
      staggerIndex,
      eligible,
      scatterCount,
      meanX,
      meanY,
      meanXLabel: formatX(meanX),
      meanYLabel: formatY(meanY),
      xScale,
      yScale,
      plot,
      populationNote: populationCopy(plotted.length, eligible, scatterCount, xLabel, yLabel),
      unplottedNote: unplottedCopy(missing, xLabel, yLabel),
      message: ordered.length ? "" : "No ranking is available for these filters.",
    };
  }

  function appearProgress(index, count, stage, time) {
    if (!stage || time <= stage.start) return 0;
    if (time >= stage.end) return 1;
    const local = stageProgress(stage, time);
    const groups = Math.min(12, Math.max(1, count));
    const group = count <= 1 ? 0 : Math.min(groups - 1, Math.floor((index / count) * groups));
    const start = (group / groups) * 0.72;
    return easeOutCubic((local - start) / 0.2);
  }

  function eliminationBlend(stages, time) {
    const indexed = stages.filter((stage) => stage.keep != null);
    let previous = Infinity;
    let current = Infinity;
    let t = 0;
    let dim = DIM_OPACITY;
    for (let i = 0; i < indexed.length; i++) {
      const stage = indexed[i];
      if (time < stage.start) break;
      previous = i === 0 ? Infinity : indexed[i - 1].keep;
      current = stage.keep;
      const local = time >= stage.end ? 1 : stageProgress(stage, time);
      t = easeInOut(local);
      dim = stage.id === "winner" ? WINNER_DIM_OPACITY : DIM_OPACITY;
      if (time < stage.end) break;
    }
    return { previous, current, t, dim };
  }

  function keptOpacity(rank, blend) {
    const from = rank <= blend.previous ? 1 : DIM_OPACITY;
    const to = rank <= blend.current ? 1 : blend.dim;
    return lerp(from, to, blend.t);
  }

  function captionFor(stage, local, keep, eligible) {
    if (!stage) return "";
    if (stage.id === "grid") return "Building the chart";
    if (stage.id === "players") return "Eligible players enter";
    if (stage.id === "average") return "League average";
    if (stage.id === "field") return "Ranked by distance from the average";
    if (stage.id === "winner") return local > 0.35 ? "Closest to the league average" : "The last player left";
    const cutoff = Math.min(keep, eligible);
    if (eligible <= keep) return "All " + eligible + " players remain";
    return local > 0.92 ? "Top " + cutoff + " remain" : "Narrowing to the top " + cutoff;
  }

  function frameAt(model, timeMs) {
    const time = Math.min(Math.max(0, Number(timeMs) || 0), model.duration || 0);
    const located = stageAt(model.stages, time);
    const byId = (id) => model.stages.find((stage) => stage.id === id);
    const gridP = stageProgress(byId("grid"), time);
    const playersStage = byId("players");
    const averageP = stageProgress(byId("average"), time);
    const fieldP = stageProgress(byId("field"), time);
    const winnerP = easeOutCubic(stageProgress(byId("winner"), time));
    const blend = eliminationBlend(model.stages, time);
    const count = model.plotted.length;
    const points = model.plotted.map((player) => {
      const appear = appearProgress(model.staggerIndex.get(String(player.playerId)) || 0, count, playersStage, time);
      const kept = keptOpacity(player.rank, blend);
      const opacity = appear * kept;
      let radius = 9;
      if (player.rank === 1 && fieldP > 0) radius = lerp(9, 14, Math.max(fieldP, winnerP));
      if (player.rank === 1) radius = lerp(radius, 22, winnerP);
      return {
        playerId: String(player.playerId),
        name: player.name,
        team: player.team,
        rank: player.rank,
        distance: player.distance,
        x: Number(player.x),
        y: Number(player.y),
        sx: project(model.xScale, Number(player.x), model.plot.x, model.plot.w, false),
        sy: project(model.yScale, Number(player.y), model.plot.y, model.plot.h, true),
        opacity,
        radius,
        ring: player.rank === 1 ? winnerP : 0,
      };
    });
    const meanReady = model.meanX != null && model.meanY != null;
    const lines = {
      progress: meanReady ? averageP : 0,
      crossOpacity: meanReady ? easeOutCubic(averageP) : 0,
      x: meanReady ? project(model.xScale, model.meanX, model.plot.x, model.plot.w, false) : 0,
      y: meanReady ? project(model.yScale, model.meanY, model.plot.y, model.plot.h, true) : 0,
      xLabel: model.xLabel + " avg " + model.meanXLabel,
      yLabel: model.yLabel + " avg " + model.meanYLabel,
    };
    const boardIn = easeOutCubic(fieldP);
    const maxRows = 6;
    const fromCap = Math.min(blend.previous, maxRows);
    const toCap = Math.min(blend.current, maxRows);
    const rows = [];
    for (const player of model.players) {
      if (player.rank > Math.max(fromCap, toCap)) continue;
      const fromSlot = player.rank <= fromCap ? player.rank - 1 : maxRows;
      const toSlot = player.rank <= toCap ? player.rank - 1 : maxRows;
      const slot = lerp(fromSlot, toSlot, blend.t);
      const visible = player.rank <= Math.max(fromCap, toCap);
      if (!visible) continue;
      const leaving = player.rank > blend.current;
      const rowOpacity = boardIn * (leaving ? 1 - blend.t : 1) * (1 - winnerP);
      if (rowOpacity <= 0 && winnerP > 0.99) continue;
      rows.push({
        playerId: String(player.playerId),
        rank: player.rank,
        name: player.name,
        team: teamLabel(player.team),
        distance: player.distance,
        distanceLabel: formatDistance(player.distance),
        unplotted: player.plottable === false || player.x == null || player.x === "" || player.y == null || player.y === "" || !Number.isFinite(Number(player.x)) || !Number.isFinite(Number(player.y)),
        opacity: Math.max(0, rowOpacity),
        y: 1188 + slot * 64,
        highlight: player.rank === 1,
      });
    }
    const winnerPlayer = model.players.find((player) => player.rank === 1) || null;
    const winner = winnerPlayer
      ? {
          opacity: winnerP,
          name: winnerPlayer.name,
          team: teamLabel(winnerPlayer.team),
          distance: winnerPlayer.distance,
          distanceLabel: formatDistance(winnerPlayer.distance),
          eligible: model.eligible,
          missingNote: winnerPlayer.plottable === false || winnerPlayer.x == null || winnerPlayer.y == null || !Number.isFinite(Number(winnerPlayer.x)) || !Number.isFinite(Number(winnerPlayer.y))
            ? winnerPlayer.name + " has no " + ((winnerPlayer.missing || []).join(" or ") || model.xLabel + " or " + model.yLabel) + ", so no point is drawn."
            : "",
          line: winnerPlayer.name + " is the closest of " + model.eligible.toLocaleString() + " eligible players to the league average.",
          explanation: "A distance of " + formatDistance(winnerPlayer.distance) + " is the root-mean-square of standardized differences from the league average across the selected statistics. A smaller score is closer to that average.",
        }
      : null;
    const gamesLabel = model.minGames === 1 ? "1+ game" : model.minGames + "+ games";
    const statLabel = model.statCount
      ? " · " + model.statCount + " statistic" + (model.statCount === 1 ? "" : "s")
      : "";
    return {
      time,
      duration: model.duration,
      stageId: located.stage.id,
      stageIndex: located.index,
      stageLabel: located.stage.label,
      local: located.local,
      view: model.view,
      plot: model.plot,
      title: "Most average",
      subtitle: (model.year == null ? "" : model.year + " · ") + gamesLabel + " · " + model.eligible.toLocaleString() + " eligible" + statLabel,
      caption: model.message || captionFor(located.stage, located.local, located.stage.keep, model.eligible),
      message: model.message,
      grid: {
        opacity: gridP,
        labelOpacity: clamp01((gridP - 0.15) / 0.85),
        ticksX: model.xScale.ticks.map((value) => ({
          value,
          x: project(model.xScale, value, model.plot.x, model.plot.w, false),
          label: model.formatX(value),
        })),
        ticksY: model.yScale.ticks.map((value) => ({
          value,
          y: project(model.yScale, value, model.plot.y, model.plot.h, true),
          label: model.formatY(value),
        })),
        xLabel: model.xLabel,
        yLabel: model.yLabel,
      },
      points,
      lines,
      leaderboard: {
        opacity: boardIn * (1 - winnerP * 0.15),
        rows,
      },
      winner,
      populationNote: model.populationNote,
      unplottedNote: model.unplottedNote,
      safeBottom: 1640,
    };
  }

  function createPlayback() {
    return { time: 0, playing: false, speed: 1, anchor: null, reduced: false };
  }

  function reducedTarget(model, time) {
    const located = stageAt(model.stages, time);
    const span = Math.max(1, located.stage.end - located.stage.start);
    if (located.local < 0.999) return located.stage.end - span * 0.0005;
    const next = model.stages[located.index + 1];
    if (!next) return model.duration;
    const nextSpan = Math.max(1, next.end - next.start);
    return next.end - nextSpan * 0.0005;
  }

  function stepPlayback(state, action, model) {
    const current = state || createPlayback();
    const duration = model && Number.isFinite(model.duration) ? model.duration : 0;
    const type = action && action.type;
    if (type === "speed") {
      const speed = Number(action.speed);
      return Object.assign({}, current, {
        speed: Number.isFinite(speed) ? Math.min(4, Math.max(0.25, speed)) : current.speed,
      });
    }
    if (type === "reduced") return Object.assign({}, current, { reduced: !!action.value });
    if (type === "seek") {
      const time = Math.min(duration, Math.max(0, Number(action.time) || 0));
      return Object.assign({}, current, { time, playing: false, anchor: null });
    }
    if (type === "pause") return Object.assign({}, current, { playing: false, anchor: null });
    if (type === "play") {
      return Object.assign({}, current, {
        time: current.time >= duration ? 0 : current.time,
        playing: true,
        anchor: action.now,
      });
    }
    if (type === "restart") return Object.assign({}, current, { time: 0, playing: true, anchor: action.now });
    if (type === "replayStage") {
      if (!model || !model.stages || !model.stages.length) return current;
      const located = stageAt(model.stages, current.time);
      return Object.assign({}, current, { time: located.stage.start, playing: true, anchor: action.now });
    }
    if (type === "tick") {
      if (!current.playing) return current;
      if (!model || !model.stages || !model.stages.length) return Object.assign({}, current, { playing: false, anchor: null });
      if (current.reduced) {
        return Object.assign({}, current, { time: reducedTarget(model, current.time), playing: false, anchor: null });
      }
      if (current.anchor == null) return Object.assign({}, current, { anchor: action.now });
      const dt = Math.max(0, Number(action.now) - current.anchor);
      const time = Math.min(duration, current.time + dt * current.speed);
      return Object.assign({}, current, { time, anchor: action.now, playing: time < duration });
    }
    return current;
  }

  function roundRect(context, x, y, width, height, radius) {
    context.beginPath();
    context.moveTo(x + radius, y);
    context.arcTo(x + width, y, x + width, y + height, radius);
    context.arcTo(x + width, y + height, x, y + height, radius);
    context.arcTo(x, y + height, x, y, radius);
    context.arcTo(x, y, x + width, y, radius);
    context.closePath();
  }

  function wrapText(context, text, maxWidth) {
    const words = String(text || "").split(/\s+/).filter(Boolean);
    const lines = [];
    let line = "";
    for (const word of words) {
      const next = line ? line + " " + word : word;
      if (line && context.measureText(next).width > maxWidth) {
        lines.push(line);
        line = word;
      } else {
        line = next;
      }
    }
    if (line) lines.push(line);
    return lines;
  }

  function fitText(context, text, maxWidth) {
    const value = String(text || "");
    if (context.measureText(value).width <= maxWidth) return value;
    let out = value;
    while (out.length > 1 && context.measureText(out + "…").width > maxWidth) out = out.slice(0, -1);
    return out + "…";
  }

  function drawFrame(context, frame) {
    const width = frame.view.width;
    const height = frame.view.height;
    const plot = frame.plot;
    context.clearRect(0, 0, width, height);
    context.fillStyle = "#0e1726";
    context.fillRect(0, 0, width, height);
    context.textAlign = "left";
    context.textBaseline = "top";
    context.fillStyle = "#f4f7fb";
    context.font = "700 64px Segoe UI, system-ui, sans-serif";
    context.fillText(frame.title, 72, 78);
    context.fillStyle = "#9fb0c3";
    context.font = "600 28px Segoe UI, system-ui, sans-serif";
    context.fillText(fitText(context, frame.subtitle, width - 144), 72, 156);

    roundRect(context, plot.x - 28, plot.y - 24, plot.w + 56, plot.h + 56, 28);
    context.fillStyle = "#132033";
    context.fill();

    context.save();
    context.globalAlpha = frame.grid.opacity;
    context.strokeStyle = "rgba(159, 176, 195, 0.28)";
    context.lineWidth = 2;
    context.font = "600 22px Segoe UI, system-ui, sans-serif";
    context.fillStyle = "#9fb0c3";
    context.textAlign = "right";
    context.textBaseline = "middle";
    for (const tick of frame.grid.ticksY) {
      context.beginPath();
      context.moveTo(plot.x, tick.y);
      context.lineTo(plot.x + plot.w, tick.y);
      context.stroke();
      context.globalAlpha = frame.grid.labelOpacity * frame.grid.opacity;
      context.fillText(tick.label, plot.x - 16, tick.y);
      context.globalAlpha = frame.grid.opacity;
    }
    context.textAlign = "center";
    context.textBaseline = "top";
    for (const tick of frame.grid.ticksX) {
      context.beginPath();
      context.moveTo(tick.x, plot.y);
      context.lineTo(tick.x, plot.y + plot.h);
      context.stroke();
      context.globalAlpha = frame.grid.labelOpacity * frame.grid.opacity;
      context.fillText(tick.label, tick.x, plot.y + plot.h + 16);
      context.globalAlpha = frame.grid.opacity;
    }
    context.strokeStyle = "rgba(244, 247, 251, 0.85)";
    context.lineWidth = 3;
    context.beginPath();
    context.moveTo(plot.x, plot.y);
    context.lineTo(plot.x, plot.y + plot.h);
    context.lineTo(plot.x + plot.w, plot.y + plot.h);
    context.stroke();
    context.globalAlpha = frame.grid.labelOpacity * frame.grid.opacity;
    context.fillStyle = "#f4f7fb";
    context.font = "700 26px Segoe UI, system-ui, sans-serif";
    context.textAlign = "center";
    context.fillText(frame.grid.xLabel, plot.x + plot.w / 2, plot.y + plot.h + 48);
    context.save();
    context.translate(58, plot.y + plot.h / 2);
    context.rotate(-Math.PI / 2);
    context.textBaseline = "middle";
    context.fillText(frame.grid.yLabel, 0, 0);
    context.restore();
    context.restore();

    const ordered = frame.points.slice().sort((a, b) => a.opacity - b.opacity);
    for (const point of ordered) {
      if (point.opacity <= 0.01) continue;
      context.beginPath();
      context.fillStyle = point.rank === 1 ? "rgba(245, 215, 110, " + point.opacity + ")" : "rgba(158, 201, 255, " + point.opacity + ")";
      context.arc(point.sx, point.sy, point.radius, 0, Math.PI * 2);
      context.fill();
      if (point.ring > 0) {
        context.beginPath();
        context.strokeStyle = "rgba(245, 215, 110, " + point.ring + ")";
        context.lineWidth = 6;
        context.arc(point.sx, point.sy, 34, 0, Math.PI * 2);
        context.stroke();
      }
    }

    if (frame.lines.progress > 0) {
      const reach = easeOutCubic(frame.lines.progress);
      context.save();
      context.strokeStyle = "#f5d76e";
      context.lineWidth = 4;
      context.setLineDash([14, 10]);
      context.beginPath();
      context.moveTo(frame.lines.x, frame.lines.y - (frame.lines.y - plot.y) * reach);
      context.lineTo(frame.lines.x, frame.lines.y + (plot.y + plot.h - frame.lines.y) * reach);
      context.moveTo(frame.lines.x - (frame.lines.x - plot.x) * reach, frame.lines.y);
      context.lineTo(frame.lines.x + (plot.x + plot.w - frame.lines.x) * reach, frame.lines.y);
      context.stroke();
      context.restore();
      context.beginPath();
      context.fillStyle = "rgba(245, 215, 110, " + (0.22 * frame.lines.crossOpacity) + ")";
      context.arc(frame.lines.x, frame.lines.y, 28, 0, Math.PI * 2);
      context.fill();
      context.beginPath();
      context.strokeStyle = "rgba(245, 215, 110, " + frame.lines.crossOpacity + ")";
      context.lineWidth = 4;
      context.arc(frame.lines.x, frame.lines.y, 16, 0, Math.PI * 2);
      context.stroke();
      const pillX = Math.min(plot.x + plot.w - 250, Math.max(plot.x + 12, frame.lines.x + 36));
      const pillY = Math.min(plot.y + plot.h - 96, Math.max(plot.y + 12, frame.lines.y - 88));
      paintPill(context, frame.lines.xLabel, pillX, pillY, frame.lines.crossOpacity);
      paintPill(context, frame.lines.yLabel, pillX, pillY + 52, frame.lines.crossOpacity);
    }

    context.fillStyle = "#f4f7fb";
    context.font = "700 32px Segoe UI, system-ui, sans-serif";
    context.textAlign = "left";
    context.textBaseline = "top";
    context.fillText(fitText(context, frame.caption, width - 144), 72, 1068);

    drawLeaderboard(context, frame.leaderboard);
    if (frame.winner && frame.winner.opacity > 0.02) drawWinner(context, frame.winner);

    if (frame.message) {
      context.fillStyle = "#f4f7fb";
      context.font = "600 28px Segoe UI, system-ui, sans-serif";
      context.textAlign = "center";
      const lines = wrapText(context, frame.message, plot.w - 40);
      lines.forEach((line, index) => context.fillText(line, plot.x + plot.w / 2, plot.y + plot.h / 2 - 20 + index * 40));
    }
  }

  function paintPill(context, text, x, y, alpha) {
    context.save();
    context.globalAlpha = alpha;
    context.font = "700 22px Segoe UI, system-ui, sans-serif";
    const width = Math.min(420, context.measureText(text).width + 24);
    const shown = fitText(context, text, width - 24);
    context.fillStyle = "rgba(14, 23, 38, 0.92)";
    context.strokeStyle = "#f5d76e";
    context.lineWidth = 2;
    roundRect(context, x, y, width, 36, 10);
    context.fill();
    context.stroke();
    context.fillStyle = "#f5d76e";
    context.textAlign = "left";
    context.textBaseline = "middle";
    context.fillText(shown, x + 12, y + 18);
    context.restore();
  }

  function drawLeaderboard(context, board) {
    if (!board || board.opacity <= 0.01) return;
    const headerAlpha = board.rows.reduce((max, row) => Math.max(max, row.opacity), 0);
    if (headerAlpha <= 0.02) return;
    context.save();
    context.globalAlpha = headerAlpha;
    context.fillStyle = "#9fb0c3";
    context.font = "700 24px Segoe UI, system-ui, sans-serif";
    context.textAlign = "left";
    context.textBaseline = "top";
    context.fillText("Still in contention", 72, 1116);
    context.restore();
    const rows = board.rows.slice().sort((a, b) => a.y - b.y);
    for (const row of rows) {
      if (row.opacity <= 0.02) continue;
      context.save();
      context.globalAlpha = row.opacity;
      roundRect(context, 72, row.y, 936, 56, 14);
      context.fillStyle = row.highlight ? "rgba(245, 215, 110, 0.16)" : "rgba(244, 247, 251, 0.06)";
      context.fill();
      if (row.highlight) {
        context.fillStyle = "#f5d76e";
        context.fillRect(72, row.y + 10, 6, 36);
      }
      context.fillStyle = row.highlight ? "#f5d76e" : "#9ec9ff";
      context.font = "700 28px Segoe UI, system-ui, sans-serif";
      context.textAlign = "left";
      context.textBaseline = "middle";
      context.fillText(String(row.rank), 96, row.y + 28);
      context.fillStyle = "#f4f7fb";
      context.font = "700 28px Segoe UI, system-ui, sans-serif";
      context.fillText(fitText(context, row.name, 430), 156, row.y + 28);
      context.fillStyle = "#9fb0c3";
      context.font = "600 22px Segoe UI, system-ui, sans-serif";
      const team = row.unplotted ? row.team + " · no point" : row.team;
      context.fillText(fitText(context, team, 240), 620, row.y + 28);
      context.fillStyle = "#f4f7fb";
      context.textAlign = "right";
      context.fillText(row.distanceLabel, 980, row.y + 28);
      context.restore();
    }
  }

  function drawWinner(context, winner) {
    const boxY = 1168;
    context.save();
    context.globalAlpha = winner.opacity;
    roundRect(context, 72, boxY, 936, 430, 28);
    context.fillStyle = "#15283d";
    context.fill();
    context.strokeStyle = "#f5d76e";
    context.lineWidth = 3;
    context.stroke();
    context.textAlign = "left";
    context.textBaseline = "top";
    context.fillStyle = "#f5d76e";
    context.font = "700 24px Segoe UI, system-ui, sans-serif";
    context.fillText("CLOSEST TO AVERAGE", 108, boxY + 28);
    context.fillStyle = "#f4f7fb";
    context.font = "700 64px Segoe UI, system-ui, sans-serif";
    context.fillText(fitText(context, winner.name, 860), 108, boxY + 68);
    context.fillStyle = "#9fb0c3";
    context.font = "600 32px Segoe UI, system-ui, sans-serif";
    context.fillText(winner.team, 108, boxY + 146);
    context.fillStyle = "#f5d76e";
    context.font = "700 40px Segoe UI, system-ui, sans-serif";
    context.fillText("Distance " + winner.distanceLabel, 108, boxY + 196);
    context.fillStyle = "#f4f7fb";
    context.font = "600 26px Segoe UI, system-ui, sans-serif";
    const lines = wrapText(context, winner.line + " " + winner.explanation, 860);
    lines.slice(0, 4).forEach((line, index) => context.fillText(line, 108, boxY + 256 + index * 34));
    if (winner.missingNote) {
      context.fillStyle = "#f5d76e";
      context.font = "600 22px Segoe UI, system-ui, sans-serif";
      context.fillText(fitText(context, winner.missingNote, 860), 108, boxY + 392);
    }
    context.restore();
  }

  function mountStory(canvas, hooks) {
    const context = canvas.getContext("2d");
    let model = null;
    let playback = createPlayback();
    let raf = 0;
    let bitmap = { width: 0, height: 0 };
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => paint()) : null;
    if (observer) observer.observe(canvas);

    function paint() {
      if (!model || !context) return;
      const dpr = Math.min((typeof window !== "undefined" && window.devicePixelRatio) || 1, 3);
      const targetW = Math.round(VIEW.width * dpr);
      const targetH = Math.round(VIEW.height * dpr);
      if (bitmap.width !== targetW || bitmap.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
        bitmap = { width: targetW, height: targetH };
      }
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      const frame = frameAt(model, playback.time);
      drawFrame(context, frame);
      if (hooks && hooks.onFrame) hooks.onFrame(frame, playback);
    }

    function kick() {
      if (raf) return;
      raf = requestAnimationFrame(tick);
    }

    function tick(now) {
      raf = 0;
      playback = stepPlayback(playback, { type: "tick", now }, model);
      paint();
      if (playback.playing) raf = requestAnimationFrame(tick);
    }

    function stop() {
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
    }

    return {
      setModel(next, options) {
        model = next;
        if (!options || options.reset !== false) {
          playback = stepPlayback(playback, { type: "seek", time: 0 }, model);
        }
        paint();
      },
      play() {
        playback = stepPlayback(playback, { type: "play", now: performance.now() }, model);
        kick();
      },
      pause() {
        stop();
        playback = stepPlayback(playback, { type: "pause" }, model);
        paint();
      },
      restart() {
        playback = stepPlayback(playback, { type: "restart", now: performance.now() }, model);
        kick();
      },
      replayStage() {
        playback = stepPlayback(playback, { type: "replayStage", now: performance.now() }, model);
        kick();
      },
      seek(time) {
        stop();
        playback = stepPlayback(playback, { type: "seek", time }, model);
        paint();
      },
      setSpeed(speed) {
        playback = stepPlayback(playback, { type: "speed", speed }, model);
      },
      setReduced(value) {
        playback = stepPlayback(playback, { type: "reduced", value }, model);
      },
      frame() {
        return model ? frameAt(model, playback.time) : null;
      },
      time() {
        return playback.time;
      },
      duration() {
        return model ? model.duration : 0;
      },
      model() {
        return model;
      },
      destroy() {
        stop();
        if (observer) observer.disconnect();
      },
    };
  }

  return {
    VIEW,
    STAGES,
    DIM_OPACITY,
    storyTimeline,
    buildStoryModel,
    frameAt,
    createPlayback,
    stepPlayback,
    mountStory,
    easeOutCubic,
  };
});
