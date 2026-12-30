/* Three-axis season animation for the four-stat average.
   Axes are assists, goals, and blocks. Hockey assists set the point color.
   The ranking that chooses the closest player still uses all four stats.
   frameAt(model, time) is deterministic. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (root) root.axisStory = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const DURATION = 12000;
  const STAGES = [
    { id: "axes", label: "Axes", start: 0, end: 900 },
    { id: "average", label: "League average", start: 900, end: 2000 },
    { id: "players", label: "Players", start: 2000, end: 5600 },
    { id: "field", label: "Full field", start: 5600, end: 7200 },
    { id: "reveal", label: "Closest player", start: 7200, end: 12000 },
  ];

  function clamp01(value) {
    return Math.min(1, Math.max(0, value));
  }

  function ease(t) {
    const x = clamp01(t);
    return 1 - (1 - x) ** 3;
  }

  function mix(t) {
    const x = clamp01(t);
    const from = [186, 206, 232];
    const to = [109, 40, 217];
    return "rgb(" + from.map((channel, index) => Math.round(channel + (to[index] - channel) * x)).join(",") + ")";
  }

  function span(values) {
    const low = Math.min(...values);
    const high = Math.max(...values);
    if (!(high > low)) return { min: low - 1, max: high + 1 };
    const pad = (high - low) * 0.08;
    return { min: low - pad, max: high + pad };
  }

  function norm(value, scale) {
    return (value - scale.min) / (scale.max - scale.min);
  }

  function buildAxisModel(profile) {
    const rankings = (profile && profile.rankings) || [];
    const players = rankings.map((row) => ({
      playerId: row.playerId,
      name: row.name,
      team: row.team,
      year: row.year,
      games: row.games,
      rank: row.rank,
      distance: row.distance,
      assists: row.values.Assists,
      goals: row.values.Goals,
      blocks: row.values.Blocks,
      hockey: row.values.HockeyAssists,
    }));
    const dim = (key) => (profile.dimensions || []).find((item) => item.key === key) || { mean: 0 };
    return {
      year: profile && profile.year,
      eligible: profile ? profile.eligible : 0,
      minGames: profile && profile.minGames != null ? profile.minGames : 1,
      maxGames: players.reduce((high, player) => Math.max(high, player.games || 0), 0),
      players,
      winner: players[0] || null,
      tied: players.length ? players.filter((player) => Math.abs(player.distance - players[0].distance) < 1e-12) : [],
      means: {
        assists: dim("Assists").mean,
        goals: dim("Goals").mean,
        blocks: dim("Blocks").mean,
        hockey: dim("HockeyAssists").mean,
      },
      scales: {
        assists: span(players.map((player) => player.assists).concat([dim("Assists").mean || 0])),
        goals: span(players.map((player) => player.goals).concat([dim("Goals").mean || 0])),
        blocks: span(players.map((player) => player.blocks).concat([dim("Blocks").mean || 0])),
      },
      message: profile && profile.message ? profile.message : "",
    };
  }

  function stageAt(time) {
    const t = Math.min(DURATION, Math.max(0, time));
    for (let i = 0; i < STAGES.length; i++) {
      if (t < STAGES[i].end || i === STAGES.length - 1) {
        const stage = STAGES[i];
        const local = clamp01((t - stage.start) / (stage.end - stage.start));
        return { index: i, stage, local };
      }
    }
    return { index: STAGES.length - 1, stage: STAGES[STAGES.length - 1], local: 1 };
  }

  function project(x, y, z, yaw, pitch) {
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y1 = y * cp - z1 * sp;
    return { x: x1, y: y1, depth: z1 };
  }

  function frameAt(model, timeMs) {
    const time = Math.min(DURATION, Math.max(0, Number(timeMs) || 0));
    const located = stageAt(time);
    const axes = 1;
    const average = time <= 900 ? 0 : time >= 2000 ? 1 : ease((time - 900) / 1100);
    const yaw = -0.7 + (time / DURATION) * 0.55;
    const pitch = 0.42;
    const order = model.players.slice().sort((a, b) => String(a.playerId).localeCompare(String(b.playerId)));
    const indexOf = new Map(order.map((player, index) => [player.playerId, index]));
    const hockeys = model.players.map((player) => player.hockey);
    const hockeyMin = hockeys.length ? Math.min(...hockeys) : 0;
    const hockeyMax = hockeys.length ? Math.max(...hockeys) : 1;
    const reveal = time <= 7200 ? 0 : ease((time - 7200) / 1400);
    const points = model.players.map((player) => {
      const index = indexOf.get(player.playerId) || 0;
      const local = time <= 2000 ? 0 : time >= 5600 ? 1 : (time - 2000) / 3600;
      const start = model.players.length <= 1 ? 0 : (index / model.players.length) * 0.72;
      const appear = time >= 5600 ? 1 : ease((local - start) / 0.22);
      const ax = norm(model.means.assists, model.scales.assists);
      const ay = norm(model.means.goals, model.scales.goals);
      const az = norm(model.means.blocks, model.scales.blocks);
      const px = norm(player.assists, model.scales.assists);
      const py = norm(player.goals, model.scales.goals);
      const pz = norm(player.blocks, model.scales.blocks);
      const x = ax + (px - ax) * appear;
      const y = ay + (py - ay) * appear;
      const z = az + (pz - az) * appear;
      const projected = project(x - 0.5, y - 0.5, z - 0.5, yaw, pitch);
      const winner = (model.tied || []).some((item) => item.playerId === player.playerId && item.year === player.year);
      const fade = winner ? 1 : 1 - reveal * 0.78;
      return {
        playerId: player.playerId,
        name: player.name,
        team: player.team,
        rank: player.rank,
        games: player.games,
        distance: player.distance,
        assists: player.assists,
        goals: player.goals,
        blocks: player.blocks,
        hockey: player.hockey,
        x,
        y,
        z,
        px: projected.x,
        py: projected.y,
        depth: projected.depth,
        opacity: appear * fade,
        color: mix(hockeyMax > hockeyMin ? (player.hockey - hockeyMin) / (hockeyMax - hockeyMin) : 0.5),
        winner,
      };
    });
    const meanPoint = project(
      norm(model.means.assists, model.scales.assists) - 0.5,
      norm(model.means.goals, model.scales.goals) - 0.5,
      norm(model.means.blocks, model.scales.blocks) - 0.5,
      yaw,
      pitch
    );
    let caption = "Assists, goals, and blocks per game.";
    if (located.stage.id === "average") caption = "Orange point: league average.";
    if (located.stage.id === "players") caption = "Players move out from the league average.";
    if (located.stage.id === "field") caption = model.eligible.toLocaleString() + " players from " + model.year + ".";
    if (located.stage.id === "reveal" && model.winner) {
      const tied = model.tied || [model.winner];
      caption = tied.length > 1
        ? tied.length + " players share the closest distance."
        : model.winner.name + " is closest on all four stats.";
    }
    if (model.message) caption = model.message;
    return {
      time,
      duration: DURATION,
      stageId: located.stage.id,
      stageLabel: located.stage.label,
      axes,
      average,
      yaw,
      pitch,
      points,
      mean: meanPoint,
      caption,
      reveal,
      winner: model.winner,
      tied: model.tied || [],
      year: model.year,
      eligible: model.eligible,
      minGames: model.minGames,
      maxGames: model.maxGames,
      means: model.means,
    };
  }

  function drawAxes(context, frame, cx, cy, scale, width, height) {
    const corners = [
      [-0.5, -0.5, -0.5],
      [0.5, -0.5, -0.5],
      [-0.5, 0.5, -0.5],
      [-0.5, -0.5, 0.5],
    ];
    const labels = ["Assists per game", "Goals per game", "Blocks per game"];
    context.save();
    context.globalAlpha = frame.axes;
    context.strokeStyle = "#9aabbd";
    context.lineWidth = 2;
    context.fillStyle = "#142033";
    context.font = "600 14px Segoe UI, system-ui, sans-serif";
    for (let i = 1; i < corners.length; i++) {
      const from = project(corners[0][0], corners[0][1], corners[0][2], frame.yaw, frame.pitch);
      const to = project(corners[i][0], corners[i][1], corners[i][2], frame.yaw, frame.pitch);
      context.beginPath();
      context.moveTo(cx + from.x * scale, cy - from.y * scale);
      context.lineTo(cx + to.x * scale, cy - to.y * scale);
      context.stroke();
      const labelX = Math.min(width - context.measureText(labels[i - 1]).width - 12, Math.max(12, cx + to.x * scale + 8));
      const labelY = Math.min(height - 52, Math.max(72, cy - to.y * scale));
      context.fillText(labels[i - 1], labelX, labelY);
    }
    context.restore();
  }

  function formatRef(value) {
    if (!Number.isFinite(value)) return "—";
    return (Math.round(value * 100) / 100).toFixed(2);
  }

  function drawFrame(context, canvas, frame) {
    const exported = canvas.dataset && canvas.dataset.export === "1";
    const width = exported ? canvas.width : (canvas.clientWidth || 640);
    const height = exported ? canvas.height : (canvas.clientHeight || 420);
    const dpr = exported ? 1 : Math.min((typeof window !== "undefined" && window.devicePixelRatio) || 1, 2);
    const bitmapW = Math.max(1, Math.round(width * dpr));
    const bitmapH = Math.max(1, Math.round(height * dpr));
    if (!exported && (canvas.width !== bitmapW || canvas.height !== bitmapH)) {
      canvas.width = bitmapW;
      canvas.height = bitmapH;
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, width, height);
    const cx = width * 0.46;
    const cy = height * 0.56;
    const scale = Math.min(width, height) * 0.42;
    drawAxes(context, frame, cx, cy, scale, width, height);
    const ordered = frame.points.slice().sort((a, b) => a.depth - b.depth);
    for (const point of ordered) {
      if (point.opacity <= 0.02) continue;
      const x = cx + point.px * scale;
      const y = cy - point.py * scale;
      context.beginPath();
      context.fillStyle = point.color;
      context.globalAlpha = point.opacity;
      context.arc(x, y, point.winner && frame.reveal > 0.4 ? 7 : 4.5, 0, Math.PI * 2);
      context.fill();
      context.globalAlpha = 1;
      if (point.winner && frame.reveal > 0.2) {
        context.beginPath();
        context.strokeStyle = "#0f766e";
        context.lineWidth = 2.5;
        context.globalAlpha = frame.reveal;
        context.arc(x, y, 12, 0, Math.PI * 2);
        context.stroke();
        context.globalAlpha = 1;
      }
    }
    if (frame.reveal > 0.2 && frame.tied && frame.tied.length) {
      context.globalAlpha = frame.reveal;
      context.fillStyle = "#0f766e";
      context.font = "700 14px Segoe UI, system-ui, sans-serif";
      frame.tied.forEach((player, index) => {
        context.fillText(player.name, width - 168, 78 + index * 18);
      });
      context.globalAlpha = 1;
    }
    if (frame.average > 0) {
      const x = cx + frame.mean.x * scale;
      const y = cy - frame.mean.y * scale;
      context.save();
      context.globalAlpha = frame.average;
      context.translate(x, y);
      context.rotate(Math.PI / 4);
      context.fillStyle = "#c45c26";
      context.fillRect(-6, -6, 12, 12);
      context.restore();
      context.globalAlpha = frame.average;
      context.fillStyle = "#9a3412";
      context.font = "700 13px Segoe UI, system-ui, sans-serif";
      context.fillText("League average", Math.min(width - 120, x + 12), Math.min(height - 16, y + 22));
      context.globalAlpha = 1;
    }
    context.fillStyle = "#142033";
    context.font = "700 16px Segoe UI, system-ui, sans-serif";
    context.fillText(frame.caption, 16, 28, width - 32);
    context.fillStyle = "#5b6b7c";
    context.font = "600 13px Segoe UI, system-ui, sans-serif";
    const gamesNote = frame.maxGames
      ? "at least " + frame.minGames + " game, at most " + frame.maxGames + " so far"
      : "at least " + frame.minGames + " game";
    context.fillText(frame.year + " · " + gamesNote + " · color = hockey assists", 16, 48, width - 32);
    const means = frame.means || {};
    context.fillStyle = "#5b6b7c";
    context.font = "600 12px Segoe UI, system-ui, sans-serif";
    const averageLine = "League avg  A " + formatRef(means.assists) + "  G " + formatRef(means.goals) + "  B " + formatRef(means.blocks) + "  HA " + formatRef(means.hockey);
    context.fillText(averageLine, 16, height - 28, width - 32);
    if (frame.reveal > 0.35 && frame.winner) {
      context.fillStyle = "#0f766e";
      const rates = "Closest  " + (Math.round(frame.winner.distance * 1000) / 1000).toFixed(3)
        + "   rates  A " + formatRef(frame.winner.assists)
        + "  G " + formatRef(frame.winner.goals)
        + "  B " + formatRef(frame.winner.blocks)
        + "  HA " + formatRef(frame.winner.hockey);
      context.fillText(rates, 16, height - 12, width - 32);
    }
  }

  function mountAxisStory(canvas) {
    const context = canvas.getContext("2d");
    let model = null;
    let time = 0;
    let playing = false;
    let anchor = 0;
    let raf = 0;
    let reduced = false;
    const resize = typeof ResizeObserver === "function" ? new ResizeObserver(() => paint()) : null;
    if (resize) resize.observe(canvas);

    function paint() {
      if (!model) return;
      drawFrame(context, canvas, frameAt(model, time));
    }

    function tick(now) {
      raf = 0;
      if (!playing) return;
      if (reduced) {
        time = DURATION;
        playing = false;
        paint();
        return;
      }
      const dt = anchor ? now - anchor : 0;
      anchor = now;
      time = Math.min(DURATION, time + dt);
      paint();
      if (time >= DURATION) {
        playing = false;
        return;
      }
      raf = requestAnimationFrame(tick);
    }

    return {
      setModel(next) {
        model = next;
        time = 0;
        playing = false;
        paint();
      },
      play() {
        if (!model) return;
        if (time >= DURATION) time = 0;
        playing = true;
        anchor = 0;
        if (!raf) raf = requestAnimationFrame(tick);
      },
      pause() {
        playing = false;
        if (raf) cancelAnimationFrame(raf);
        raf = 0;
        paint();
      },
      seek(next) {
        playing = false;
        if (raf) cancelAnimationFrame(raf);
        raf = 0;
        time = Math.min(DURATION, Math.max(0, Number(next) || 0));
        paint();
      },
      setReduced(value) { reduced = !!value; },
      frame() { return model ? frameAt(model, time) : null; },
      time() { return time; },
    };
  }

  return { DURATION, STAGES, buildAxisModel, frameAt, drawFrame, mountAxisStory, project };
});
