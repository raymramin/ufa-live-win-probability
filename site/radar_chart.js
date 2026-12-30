/* Radar scale for the player explorer.
   Radius 0 is z = -2, radius 1 is z = +2, and the league mean (z = 0) is radius 0.5.
   Clamping applies only to the drawn radius. The same scale lives in explorer_stats.py.
   A larger radius is above the league average on that axis, not a better player. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.radarChart = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const Z_MIN = -2;
  const Z_MAX = 2;
  const COLORS = ["#1f4b99", "#0f766e", "#a15c07"];

  function easeOutCubic(t) {
    const clamped = Math.min(1, Math.max(0, t));
    return 1 - (1 - clamped) ** 3;
  }

  function zToDisplayRadius(z, zMin, zMax) {
    const low = zMin == null ? Z_MIN : zMin;
    const high = zMax == null ? Z_MAX : zMax;
    const span = high - low;
    if (!(span > 0)) throw new Error("zMax must be greater than zMin");
    const raw = (Number(z) - low) / span;
    return { radius: Math.min(1, Math.max(0, raw)), clipped: raw < 0 || raw > 1 };
  }

  function finiteValue(value) {
    if (value == null || value === "") return null;
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  }

  function radarProfiles(rows, statKeys, playerIds, options) {
    const settings = options || {};
    const minGames = Number(settings.minGames);
    const year = settings.year == null ? null : Number(settings.year);
    const zMin = settings.zMin == null ? Z_MIN : settings.zMin;
    const zMax = settings.zMax == null ? Z_MAX : settings.zMax;
    const labels = settings.labels || {};
    const labelOf = (key) => labels[key] || key;
    const keys = [];
    const seenKey = new Set();
    for (const key of statKeys || []) {
      if (!key || seenKey.has(key)) continue;
      seenKey.add(key);
      keys.push(key);
    }
    const scoped = (rows || []).filter((row) => year == null || Number(row.year) === year);
    const complete = [];
    for (const row of scoped) {
      const games = finiteValue(row.games);
      if (games == null || games < minGames) continue;
      const values = {};
      let ok = true;
      for (const key of keys) {
        const value = finiteValue(row.values && row.values[key]);
        if (value == null) {
          ok = false;
          break;
        }
        values[key] = value;
      }
      if (!ok) continue;
      complete.push({
        playerId: String(row.playerId || ""),
        name: row.name || "",
        team: row.team || "",
        year: Number(row.year),
        games,
        values,
      });
    }
    const result = {
      year,
      minGames,
      eligible: complete.length,
      columns: keys,
      dimensions: [],
      excludedConstant: [],
      message: "",
      zMin,
      zMax,
      meanRadius: zToDisplayRadius(0, zMin, zMax).radius,
      players: [],
    };
    if (!keys.length) {
      result.message = "Select at least one statistic.";
      return result;
    }
    if (!complete.length) {
      result.message = "No players have a finite value for every selected statistic.";
    } else {
      for (const key of keys) {
        const nums = complete.map((row) => row.values[key]);
        const mean = nums.reduce((sum, value) => sum + value, 0) / nums.length;
        const variance = nums.reduce((sum, value) => sum + (value - mean) ** 2, 0) / nums.length;
        const std = Math.sqrt(variance);
        if (std === 0) result.excludedConstant.push({ key, mean, std });
        else result.dimensions.push({ key, mean, std, count: nums.length });
      }
      if (!result.dimensions.length) {
        result.message = "Every selected statistic is constant for the " + result.eligible + " eligible players, so there is no radar shape to draw.";
      }
    }
    const byId = new Map(complete.map((row) => [row.playerId, row]));
    const sourceById = new Map();
    for (const row of scoped) {
      const id = String(row.playerId || "");
      if (id && !sourceById.has(id)) sourceById.set(id, row);
    }
    const seen = new Set();
    for (const rawId of playerIds || []) {
      const playerId = String(rawId || "").trim();
      if (!playerId || seen.has(playerId)) continue;
      seen.add(playerId);
      const source = byId.get(playerId);
      const record = sourceById.get(playerId);
      if (!source || !result.dimensions.length) {
        result.players.push({
          playerId,
          name: (source && source.name) || (record && record.name) || "",
          team: (source && source.team) || (record && record.team) || "",
          year,
          games: source ? source.games : finiteValue(record && record.games),
          eligible: false,
          reason: ineligibleReason(record, keys, labelOf, minGames, year, result.message),
          z: {},
          values: {},
          axes: [],
        });
        continue;
      }
      const z = {};
      const axes = result.dimensions.map((dim) => {
        const score = (source.values[dim.key] - dim.mean) / dim.std;
        const display = zToDisplayRadius(score, zMin, zMax);
        z[dim.key] = score;
        return {
          key: dim.key,
          value: source.values[dim.key],
          mean: dim.mean,
          std: dim.std,
          z: score,
          radius: display.radius,
          clipped: display.clipped,
        };
      });
      result.players.push({
        playerId,
        name: source.name,
        team: source.team,
        year: source.year,
        games: source.games,
        eligible: true,
        reason: "",
        z,
        values: source.values,
        axes,
      });
    }
    return result;
  }

  function ineligibleReason(record, keys, labelOf, minGames, year, emptyMessage) {
    if (!record) return "No " + year + " row exists for this player.";
    const name = record.name || "This player";
    const games = finiteValue(record.games);
    if (games == null) return name + " has no valid games value. The minimum is " + minGames + ".";
    if (games < minGames) {
      const noun = games === 1 ? "game" : "games";
      return name + " played " + games + " " + noun + ". The minimum is " + minGames + ".";
    }
    const missing = keys.filter((key) => finiteValue(record.values && record.values[key]) == null);
    if (missing.length) {
      return name + " is missing " + missing.map(labelOf).join(", ") + ", so they are outside this comparison.";
    }
    return emptyMessage || name + " is outside this comparison.";
  }

  function mountRadar(canvas, hooks) {
    const state = {
      model: null,
      players: [],
      showAverage: true,
      vertical: false,
      duration: 700,
      hover: null,
      vertices: [],
      raf: 0,
      reduced: reducedMotion(),
    };
    const onHover = hooks && hooks.onHover;
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => kick()) : null;
    if (observer) observer.observe(canvas);

    function setOptions(options) {
      const next = options || {};
      if (next.showAverage != null) state.showAverage = !!next.showAverage;
      if (next.vertical != null) state.vertical = !!next.vertical;
      if (next.duration != null) state.duration = Math.max(0, Number(next.duration) || 0);
      if (next.reduced != null) state.reduced = !!next.reduced;
      kick();
    }

    function setModel(model, options) {
      const settings = options || {};
      const replay = !!settings.replay;
      const animate = settings.animate !== false && !state.reduced && state.duration > 0;
      const previous = new Map(state.players.map((player) => [player.playerId, player]));
      const nextIds = new Set();
      const now = nowMs();
      const keys = (model.dimensions || []).map((dim) => dim.key);
      const keySignature = keys.join("|");
      const nextPlayers = [];
      for (const profile of model.players || []) {
        if (!profile.eligible) continue;
        nextIds.add(profile.playerId);
        const prior = previous.get(profile.playerId);
        const sameShape = prior && prior.keySignature === keySignature && !replay;
        const from = {};
        const to = {};
        for (const axis of profile.axes) {
          to[axis.key] = axis.radius;
          if (sameShape && prior.current) from[axis.key] = prior.current[axis.key];
          else from[axis.key] = state.model && state.model.meanRadius != null ? state.model.meanRadius : 0.5;
          if (from[axis.key] == null) from[axis.key] = 0.5;
        }
        nextPlayers.push({
          playerId: profile.playerId,
          name: profile.name,
          team: profile.team,
          color: profile.color,
          axes: profile.axes,
          keySignature,
          from,
          to,
          current: Object.assign({}, from),
          start: now,
          duration: animate ? state.duration : 0,
          removing: false,
        });
      }
      for (const prior of state.players) {
        if (nextIds.has(prior.playerId) || prior.removing) continue;
        const from = {};
        const to = {};
        for (const key of Object.keys(prior.current || prior.to || {})) {
          from[key] = prior.current ? prior.current[key] : prior.to[key];
          to[key] = state.model && state.model.meanRadius != null ? state.model.meanRadius : 0.5;
        }
        nextPlayers.push({
          playerId: prior.playerId,
          name: prior.name,
          team: prior.team,
          color: prior.color,
          axes: prior.axes,
          keySignature: prior.keySignature,
          from,
          to,
          current: Object.assign({}, from),
          start: now,
          duration: animate ? state.duration : 0,
          removing: true,
        });
      }
      state.model = model;
      state.players = nextPlayers.filter((player) => player.duration > 0 || !player.removing);
      snapFinished(nowMs());
      kick();
    }

    function replay() {
      if (!state.model) return;
      setModel(state.model, { replay: true, animate: true });
    }

    function hover(x, y) {
      let best = null;
      let bestDistance = 16 * 16;
      for (const vertex of state.vertices) {
        const dx = vertex.x - x;
        const dy = vertex.y - y;
        const distance = dx * dx + dy * dy;
        if (distance <= bestDistance) {
          bestDistance = distance;
          best = vertex;
        }
      }
      state.hover = best;
      if (onHover) onHover(best, x, y);
      kick();
    }

    function sample() {
      const now = nowMs();
      return {
        animating: state.players.some((player) => progress(player, now) < 1),
        players: state.players.map((player) => ({
          playerId: player.playerId,
          removing: player.removing,
          radii: Object.assign({}, radiiAt(player, now)),
          targets: Object.assign({}, player.to),
        })),
      };
    }

    function tick() {
      state.raf = 0;
      const now = nowMs();
      snapFinished(now);
      paint(now);
      if (state.players.some((player) => progress(player, now) < 1)) kick();
    }

    function kick() {
      if (state.raf) return;
      state.raf = requestAnimationFrame(tick);
    }

    function progress(player, now) {
      if (!player.duration) return 1;
      return Math.min(1, Math.max(0, (now - player.start) / player.duration));
    }

    function radiiAt(player, now) {
      const eased = easeOutCubic(progress(player, now));
      const radii = {};
      const keys = new Set(Object.keys(player.from || {}).concat(Object.keys(player.to || {})));
      keys.forEach((key) => {
        const start = player.from[key] == null ? 0.5 : player.from[key];
        const end = player.to[key] == null ? start : player.to[key];
        radii[key] = start + (end - start) * eased;
      });
      return radii;
    }

    function snapFinished(now) {
      state.players = state.players.filter((player) => !(player.removing && progress(player, now) >= 1));
      for (const player of state.players) player.current = radiiAt(player, now);
    }

    function paint(now) {
      const model = state.model;
      const context = canvas.getContext("2d");
      const width = canvas.clientWidth || 320;
      const height = canvas.clientHeight || 320;
      const dpr = window.devicePixelRatio || 1;
      const pixelWidth = Math.max(1, Math.round(width * dpr));
      const pixelHeight = Math.max(1, Math.round(height * dpr));
      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth;
        canvas.height = pixelHeight;
      }
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      const vertical = state.vertical;
      context.fillStyle = vertical ? "#0e1726" : "#ffffff";
      context.fillRect(0, 0, width, height);
      state.vertices = [];
      if (!model || !model.dimensions || !model.dimensions.length) {
        context.fillStyle = vertical ? "#d5deea" : "#5b6b7c";
        context.font = "600 15px Segoe UI, system-ui, sans-serif";
        context.textAlign = "center";
        context.textBaseline = "middle";
        const message = model && model.message ? model.message : "Choose statistics to draw a radar chart.";
        wrapText(context, message, width / 2, height / 2, Math.min(420, width - 48), 20);
        return;
      }
      const margin = vertical ? Math.max(28, Math.min(width, height) * 0.08) : 16;
      const titleBlock = vertical ? 72 : 0;
      const legendBlock = vertical ? 86 : 0;
      const dims = model.dimensions;
      const fontSize = (vertical ? 15 : 12) - (dims.length > 8 ? 1 : 0);
      context.font = "600 " + fontSize + "px Segoe UI, system-ui, sans-serif";
      const labelWidth = vertical ? 132 : Math.max(92, Math.min(140, width * 0.26));
      const widest = Math.max.apply(null, dims.map((dim) => {
        const lines = wrapLabel(context, dim.label || dim.key, labelWidth);
        return Math.max.apply(null, lines.map((line) => context.measureText(line).width).concat(0));
      }));
      const labelPad = Math.max(vertical ? 88 : 62, Math.min(width * 0.3, widest + 16));
      const chartTop = margin + titleBlock;
      const chartHeight = Math.max(80, height - chartTop - legendBlock - margin);
      const chartWidth = width - margin * 2;
      const cx = margin + chartWidth / 2;
      const cy = chartTop + chartHeight / 2;
      const plotR = Math.max(48, Math.min(chartWidth, chartHeight) / 2 - labelPad);
      const angles = dims.map((_, index) => -Math.PI / 2 + (index * 2 * Math.PI) / dims.length);
      const ink = vertical ? "#f4f7fb" : "#142033";
      const muted = vertical ? "#b7c3d4" : "#5b6b7c";
      const grid = vertical ? "rgba(255,255,255,0.18)" : "#d7dee7";

      if (vertical) {
        context.fillStyle = ink;
        context.textAlign = "center";
        context.textBaseline = "top";
        context.font = "700 20px Georgia, serif";
        context.fillText(model.title || "Radar comparison", width / 2, margin);
        context.font = "600 13px Segoe UI, system-ui, sans-serif";
        context.fillStyle = muted;
        context.fillText(model.subtitle || "", width / 2, margin + 28);
      }

      context.strokeStyle = grid;
      context.lineWidth = 1;
      context.setLineDash([]);
      for (const fraction of [0.25, 0.5, 0.75, 1]) {
        context.beginPath();
        context.arc(cx, cy, plotR * fraction, 0, Math.PI * 2);
        context.stroke();
      }
      context.strokeStyle = vertical ? "rgba(255,255,255,0.28)" : "#c5d0de";
      for (const angle of angles) {
        const end = polar(cx, cy, angle, plotR);
        context.beginPath();
        context.moveTo(cx, cy);
        context.lineTo(end.x, end.y);
        context.stroke();
      }
      context.fillStyle = muted;
      context.font = "600 11px Segoe UI, system-ui, sans-serif";
      context.textAlign = "left";
      context.textBaseline = "middle";
      const ringLabels = [["−1", 0.25], ["avg", 0.5], ["+1", 0.75], ["+2", 0.9]];
      for (const [text, fraction] of ringLabels) {
        const mark = polar(cx, cy, -Math.PI / 2 + 0.38, plotR * fraction);
        context.fillText(text, mark.x + 4, mark.y);
      }

      if (state.showAverage) {
        tracePolygon(context, cx, cy, angles, dims.map(() => model.meanRadius == null ? 0.5 : model.meanRadius), plotR);
        context.setLineDash([6, 4]);
        context.strokeStyle = vertical ? "#f5d76e" : "#5b6b7c";
        context.lineWidth = 2;
        context.stroke();
        context.setLineDash([]);
      }

      const drawn = state.players.filter((player) => player.keySignature === dims.map((dim) => dim.key).join("|") || !player.removing);
      for (const player of state.players) {
        if (player.removing && player.keySignature !== dims.map((dim) => dim.key).join("|")) continue;
        const eased = easeOutCubic(progress(player, now));
        const radii = radiiAt(player, now);
        const alpha = player.removing ? 1 - eased : 1;
        if (alpha <= 0) continue;
        context.save();
        context.globalAlpha = alpha;
        tracePolygon(context, cx, cy, angles, dims.map((dim) => radii[dim.key] == null ? model.meanRadius : radii[dim.key]), plotR);
        context.fillStyle = hexAlpha(player.color || COLORS[0], 0.16);
        context.strokeStyle = player.color || COLORS[0];
        context.lineWidth = 2.25;
        context.fill();
        context.stroke();
        dims.forEach((dim, index) => {
          const radius = radii[dim.key] == null ? model.meanRadius : radii[dim.key];
          const point = polar(cx, cy, angles[index], plotR * radius);
          const axis = (player.axes || []).find((item) => item.key === dim.key);
          const hovered = state.hover && state.hover.playerId === player.playerId && state.hover.key === dim.key;
          context.beginPath();
          context.fillStyle = player.color || COLORS[0];
          context.strokeStyle = vertical ? "#0e1726" : "#ffffff";
          context.lineWidth = 2;
          context.arc(point.x, point.y, hovered ? 7 : 4.5, 0, Math.PI * 2);
          context.fill();
          context.stroke();
          if (axis && axis.clipped) {
            context.beginPath();
            context.strokeStyle = player.color || COLORS[0];
            context.lineWidth = 1.5;
            context.arc(point.x, point.y, 9, 0, Math.PI * 2);
            context.stroke();
          }
          if (!player.removing) {
            state.vertices.push({
              x: point.x,
              y: point.y,
              playerId: player.playerId,
              name: player.name,
              team: player.team,
              key: dim.key,
              label: dim.label || dim.key,
              value: axis ? axis.value : null,
              mean: dim.mean,
              z: axis ? axis.z : null,
              clipped: !!(axis && axis.clipped),
            });
          }
        });
        context.restore();
      }

      context.font = "600 " + fontSize + "px Segoe UI, system-ui, sans-serif";
      context.fillStyle = ink;
      dims.forEach((dim, index) => {
        const lines = wrapLabel(context, dim.label || dim.key, labelWidth);
        const anchor = polar(cx, cy, angles[index], plotR + 16);
        const textWidth = Math.max.apply(null, lines.map((line) => context.measureText(line).width));
        const cosine = Math.cos(angles[index]);
        const sine = Math.sin(angles[index]);
        let x = anchor.x;
        let y = anchor.y;
        if (cosine > 0.35) x = Math.min(x, width - margin - textWidth);
        else if (cosine < -0.35) x = Math.max(x, margin + textWidth);
        else x = Math.min(width - margin - textWidth / 2, Math.max(margin + textWidth / 2, x));
        const block = lines.length * (fontSize + 3);
        if (sine < -0.35) y = Math.max(chartTop + block / 2, y);
        if (sine > 0.35) y = Math.min(chartTop + chartHeight - block / 2, y);
        drawAnchorText(context, lines, x, y, angles[index], fontSize + 3);
      });

      if (vertical) {
        const legendY = height - margin - legendBlock + 8;
        context.font = "600 14px Segoe UI, system-ui, sans-serif";
        context.textBaseline = "middle";
        const names = (model.players || []).filter((player) => player.eligible).slice(0, 3);
        names.forEach((player, index) => {
          const y = legendY + index * 22;
          context.fillStyle = player.color || COLORS[index % COLORS.length];
          context.beginPath();
          context.arc(margin + 8, y, 5, 0, Math.PI * 2);
          context.fill();
          context.fillStyle = ink;
          context.textAlign = "left";
          const team = player.team ? player.team.charAt(0).toUpperCase() + player.team.slice(1) : "";
          context.fillText(player.name + (team ? " · " + team : ""), margin + 20, y);
        });
      }
    }

    function destroy() {
      if (observer) observer.disconnect();
      if (state.raf) cancelAnimationFrame(state.raf);
      state.raf = 0;
    }

    return { setOptions, setModel, replay, hover, sample, destroy };
  }

  function polar(cx, cy, angle, radius) {
    return { x: cx + Math.cos(angle) * radius, y: cy + Math.sin(angle) * radius };
  }

  function tracePolygon(context, cx, cy, angles, radii, plotR) {
    context.beginPath();
    angles.forEach((angle, index) => {
      const point = polar(cx, cy, angle, plotR * radii[index]);
      if (index === 0) context.moveTo(point.x, point.y);
      else context.lineTo(point.x, point.y);
    });
    context.closePath();
  }

  function wrapLabel(context, text, maxWidth) {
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
    return lines.slice(0, 3);
  }

  function drawAnchorText(context, lines, x, y, angle, lineHeight) {
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    context.textAlign = cosine > 0.35 ? "left" : cosine < -0.35 ? "right" : "center";
    context.textBaseline = "middle";
    const block = lines.length * lineHeight;
    let offset = sine < -0.45 ? -block / 2 : sine > 0.45 ? block / 2 : 0;
    if (Math.abs(cosine) <= 0.35) offset = sine < 0 ? -4 : 4;
    lines.forEach((line, index) => {
      context.fillText(line, x, y + offset + (index - (lines.length - 1) / 2) * lineHeight);
    });
  }

  function wrapText(context, text, x, y, maxWidth, lineHeight) {
    const lines = wrapLabel(context, text, maxWidth);
    context.textAlign = "center";
    context.textBaseline = "middle";
    lines.forEach((line, index) => {
      context.fillText(line, x, y + (index - (lines.length - 1) / 2) * lineHeight);
    });
  }

  function hexAlpha(hex, alpha) {
    const value = hex.replace("#", "");
    const number = parseInt(value, 16);
    const r = (number >> 16) & 255;
    const g = (number >> 8) & 255;
    const b = number & 255;
    return "rgba(" + r + ", " + g + ", " + b + ", " + alpha + ")";
  }

  function reducedMotion() {
    return typeof window !== "undefined" && !!window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  function nowMs() {
    return typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
  }

  return {
    Z_MIN,
    Z_MAX,
    COLORS,
    easeOutCubic,
    zToDisplayRadius,
    radarProfiles,
    mountRadar,
  };
});
