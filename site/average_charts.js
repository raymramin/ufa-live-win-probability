/* Scatter and histograms for the four-stat average profile.
   Screen positions are display coordinates. They are not z-scores. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (root) root.averageCharts = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  function clamp01(value) {
    return Math.min(1, Math.max(0, value));
  }

  function ease(t) {
    const x = clamp01(t);
    return 1 - (1 - x) ** 3;
  }

  function mixColor(t) {
    const x = clamp01(t);
    const from = [197, 212, 234];
    const to = [109, 40, 217];
    const rgb = from.map((channel, index) => Math.round(channel + (to[index] - channel) * x));
    return "rgb(" + rgb.join(",") + ")";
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
      const pad = (high - low) * 0.06;
      low -= pad;
      high += pad;
    }
    const step = niceStep(high - low, 4);
    let start = Math.floor(low / step) * step;
    let end = Math.ceil(high / step) * step;
    if (end <= start) end = start + step;
    const ticks = [];
    const decimals = Math.min(6, Math.max(0, -Math.floor(Math.log10(step)) + 1));
    for (let value = start; value <= end + step * 0.01 && ticks.length < 8; value += step) {
      const snapped = Number(value.toFixed(decimals));
      ticks.push(Object.is(snapped, -0) ? 0 : snapped);
    }
    return { min: ticks[0], max: ticks[ticks.length - 1], ticks };
  }

  function formatTick(value) {
    if (!Number.isFinite(value)) return "";
    const abs = Math.abs(value);
    if (abs >= 100) return value.toFixed(0);
    if (abs >= 10) return value.toFixed(1).replace(/\.0$/, "");
    return value.toFixed(2).replace(/0$/, "").replace(/\.0$/, "");
  }

  function fit(context, text, maxWidth) {
    const value = String(text || "");
    if (context.measureText(value).width <= maxWidth) return value;
    let out = value;
    while (out.length > 1 && context.measureText(out + "…").width > maxWidth) out = out.slice(0, -1);
    return out + "…";
  }

  function mountScatter(canvas, hooks) {
    const context = canvas.getContext("2d");
    let model = null;
    let reduced = false;
    let duration = 650;
    let raf = 0;
    let placed = new Map();
    let hoverKey = "";
    const callbacks = hooks || {};

    function resize() {
      const width = canvas.clientWidth || 320;
      const height = canvas.clientHeight || 320;
      const dpr = Math.min((typeof window !== "undefined" && window.devicePixelRatio) || 1, 2);
      const bitmapW = Math.max(1, Math.round(width * dpr));
      const bitmapH = Math.max(1, Math.round(height * dpr));
      if (canvas.width !== bitmapW || canvas.height !== bitmapH) {
        canvas.width = bitmapW;
        canvas.height = bitmapH;
      }
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      return { width, height, pad: { l: 58, r: 18, t: 16, b: 46 } };
    }

    function project(next) {
      const box = resize();
      const plotW = box.width - box.pad.l - box.pad.r;
      const plotH = box.height - box.pad.t - box.pad.b;
      const xs = next.points.map((point) => point.x);
      const ys = next.points.map((point) => point.y);
      const xScale = axisScale(Math.min(...xs, next.xCenter), Math.max(...xs, next.xCenter));
      const yScale = axisScale(Math.min(...ys, next.yCenter), Math.max(...ys, next.yCenter));
      const sx = (value) => box.pad.l + ((value - xScale.min) / (xScale.max - xScale.min)) * plotW;
      const sy = (value) => box.pad.t + (1 - (value - yScale.min) / (yScale.max - yScale.min)) * plotH;
      const sizes = next.points.map((point) => point.size);
      const colors = next.points.map((point) => point.colorValue);
      const sizeMin = Math.min(...sizes);
      const sizeMax = Math.max(...sizes);
      const colorMin = Math.min(...colors);
      const colorMax = Math.max(...colors);
      const radius = (value) => {
        if (!(sizeMax > sizeMin)) return 5;
        return 3.5 + 10 * Math.sqrt((value - sizeMin) / (sizeMax - sizeMin));
      };
      const color = (value) => mixColor(colorMax > colorMin ? (value - colorMin) / (colorMax - colorMin) : 0.5);
      return {
        box,
        xScale,
        yScale,
        points: next.points.map((point) => ({
          ...point,
          sx: sx(point.x),
          sy: sy(point.y),
          radius: radius(point.size),
          fill: color(point.colorValue),
        })),
        center: { x: sx(next.xCenter), y: sy(next.yCenter), radius: radius(next.sizeCenter) },
      };
    }

    function draw(frame, blend) {
      const { width, height, pad } = frame.box;
      context.clearRect(0, 0, width, height);
      context.fillStyle = "#ffffff";
      context.fillRect(0, 0, width, height);
      context.strokeStyle = "#e4ebf3";
      context.lineWidth = 1;
      context.fillStyle = "#5b6b7c";
      context.font = "12px Segoe UI, system-ui, sans-serif";
      context.textAlign = "right";
      context.textBaseline = "middle";
      for (const tick of frame.yScale.ticks) {
        const y = frame.points.length
          ? frame.box.pad.t + (1 - (tick - frame.yScale.min) / (frame.yScale.max - frame.yScale.min)) * (height - pad.t - pad.b)
          : pad.t;
        context.beginPath();
        context.moveTo(pad.l, y);
        context.lineTo(width - pad.r, y);
        context.stroke();
        context.fillText(formatTick(tick), pad.l - 8, y);
      }
      context.textAlign = "center";
      context.textBaseline = "top";
      for (const tick of frame.xScale.ticks) {
        const x = pad.l + ((tick - frame.xScale.min) / (frame.xScale.max - frame.xScale.min)) * (width - pad.l - pad.r);
        context.beginPath();
        context.moveTo(x, pad.t);
        context.lineTo(x, height - pad.b);
        context.stroke();
        context.fillText(formatTick(tick), x, height - pad.b + 8);
      }
      context.strokeStyle = "#9aabbd";
      context.lineWidth = 1.25;
      context.beginPath();
      context.moveTo(pad.l, pad.t);
      context.lineTo(pad.l, height - pad.b);
      context.lineTo(width - pad.r, height - pad.b);
      context.stroke();
      context.fillStyle = "#142033";
      context.font = "600 13px Segoe UI, system-ui, sans-serif";
      context.fillText(model.xLabel, pad.l + (width - pad.l - pad.r) / 2, height - 6);
      context.save();
      context.translate(14, pad.t + (height - pad.t - pad.b) / 2);
      context.rotate(-Math.PI / 2);
      context.textAlign = "center";
      context.textBaseline = "middle";
      context.fillText(model.yLabel, 0, 0);
      context.restore();

      const previous = placed;
      for (const point of frame.points) {
        const prior = previous.get(point.key);
        const x = prior ? prior.x + (point.sx - prior.x) * blend : point.sx;
        const y = prior ? prior.y + (point.sy - prior.y) * blend : point.sy;
        point.drawX = x;
        point.drawY = y;
        if (point.key === model.selectedKey || point.key === model.closestKey || point.key === hoverKey) continue;
        context.beginPath();
        context.fillStyle = point.fill;
        context.globalAlpha = 0.82;
        context.arc(x, y, point.radius, 0, Math.PI * 2);
        context.fill();
        context.globalAlpha = 1;
      }
      context.strokeStyle = "#c45c26";
      context.lineWidth = 1.5;
      context.setLineDash([5, 4]);
      context.beginPath();
      context.moveTo(frame.center.x, pad.t);
      context.lineTo(frame.center.x, height - pad.b);
      context.moveTo(pad.l, frame.center.y);
      context.lineTo(width - pad.r, frame.center.y);
      context.stroke();
      context.setLineDash([]);
      context.beginPath();
      context.arc(frame.center.x, frame.center.y, Math.max(frame.center.radius, 6), 0, Math.PI * 2);
      context.stroke();

      const closest = frame.points.find((point) => point.key === model.closestKey);
      const selected = frame.points.find((point) => point.key === model.selectedKey);
      if (closest) ring(closest, "#0f766e", closest.radius + 5);
      if (selected && (!closest || selected.key !== closest.key)) ring(selected, "#1f4b99", selected.radius + 6);
      if (hoverKey && hoverKey !== model.selectedKey) {
        const hovered = frame.points.find((point) => point.key === hoverKey);
        if (hovered) ring(hovered, "#c45c26", hovered.radius + 4);
      }
      labelPoint(closest, width);
      if (selected && (!closest || selected.key !== closest.key)) labelPoint(selected, width);
    }

    function ring(point, color, radius) {
      context.beginPath();
      context.fillStyle = point.fill;
      context.strokeStyle = color;
      context.lineWidth = 2.5;
      context.arc(point.drawX, point.drawY, point.radius, 0, Math.PI * 2);
      context.fill();
      context.beginPath();
      context.arc(point.drawX, point.drawY, radius, 0, Math.PI * 2);
      context.stroke();
    }

    function labelPoint(point, width) {
      if (!point) return;
      context.font = "700 12px Segoe UI, system-ui, sans-serif";
      context.textAlign = "left";
      context.textBaseline = "bottom";
      const text = fit(context, point.name, 140);
      const x = Math.min(width - 150, point.drawX + point.radius + 4);
      context.fillStyle = "#142033";
      context.fillText(text, x, point.drawY - 4);
    }

    let frame = null;

    function paint(blend) {
      if (!model || !model.points.length) {
        const box = resize();
        context.clearRect(0, 0, box.width, box.height);
        context.fillStyle = "#5b6b7c";
        context.font = "600 14px Segoe UI, system-ui, sans-serif";
        context.textAlign = "center";
        context.fillText(model && model.empty ? model.empty : "No eligible players", box.width / 2, box.height / 2);
        return;
      }
      frame = project(model);
      draw(frame, blend);
    }

    function commit() {
      if (!frame) return;
      placed = new Map(frame.points.map((point) => [point.key, { x: point.sx, y: point.sy }]));
    }

    function setModel(next) {
      model = next;
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      if (!next || reduced || duration <= 0 || !placed.size) {
        paint(1);
        commit();
        return;
      }
      const start = performance.now();
      const step = (now) => {
        const t = ease((now - start) / duration);
        paint(t);
        if (t < 1) raf = requestAnimationFrame(step);
        else commit();
      };
      raf = requestAnimationFrame(step);
    }

    function keyAt(x, y) {
      if (!frame) return "";
      let best = "";
      let bestD = 18 * 18;
      for (const point of frame.points) {
        const dx = (point.drawX || point.sx) - x;
        const dy = (point.drawY || point.sy) - y;
        const d = dx * dx + dy * dy;
        if (d <= bestD) {
          bestD = d;
          best = point.key;
        }
      }
      return best;
    }

    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => { paint(1); commit(); }) : null;
    if (observer) observer.observe(canvas);
    canvas.addEventListener("pointermove", (event) => {
      const bounds = canvas.getBoundingClientRect();
      const key = keyAt(event.clientX - bounds.left, event.clientY - bounds.top);
      if (key === hoverKey) return;
      hoverKey = key;
      paint(1);
      if (callbacks.onHover) callbacks.onHover(key);
    });
    canvas.addEventListener("pointerleave", () => {
      hoverKey = "";
      paint(1);
      if (callbacks.onHover) callbacks.onHover("");
    });
    canvas.addEventListener("click", (event) => {
      const bounds = canvas.getBoundingClientRect();
      const key = keyAt(event.clientX - bounds.left, event.clientY - bounds.top);
      if (key && callbacks.onSelect) callbacks.onSelect(key);
    });

    return {
      setModel,
      setReduced(value) { reduced = !!value; },
      setDuration(value) { duration = Math.max(0, Number(value) || 0); },
    };
  }

  function mountHistogram(canvas) {
    const context = canvas.getContext("2d");
    let model = null;
    let reduced = false;
    let duration = 650;
    let raf = 0;
    let fromHeights = [];

    function resize() {
      const width = canvas.clientWidth || 240;
      const height = canvas.clientHeight || 160;
      const dpr = Math.min((typeof window !== "undefined" && window.devicePixelRatio) || 1, 2);
      const bitmapW = Math.max(1, Math.round(width * dpr));
      const bitmapH = Math.max(1, Math.round(height * dpr));
      if (canvas.width !== bitmapW || canvas.height !== bitmapH) {
        canvas.width = bitmapW;
        canvas.height = bitmapH;
      }
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      return { width, height };
    }

    function bins(values) {
      const count = 18;
      const low = Math.min(...values);
      const high = Math.max(...values);
      const span = high > low ? high - low : 1;
      const tallies = new Array(count).fill(0);
      for (const value of values) {
        let index = Math.floor(((value - low) / span) * count);
        if (index >= count) index = count - 1;
        if (index < 0) index = 0;
        tallies[index] += 1;
      }
      return { low, high, span, tallies };
    }

    function paint(blend) {
      const box = resize();
      context.clearRect(0, 0, box.width, box.height);
      context.fillStyle = "#ffffff";
      context.fillRect(0, 0, box.width, box.height);
      if (!model || !model.values.length) return;
      const grouped = bins(model.values);
      const max = Math.max(...grouped.tallies, 1);
      const pad = { l: 8, r: 8, t: 16, b: 22 };
      const plotW = box.width - pad.l - pad.r;
      const plotH = box.height - pad.t - pad.b;
      const gap = 2;
      const barW = Math.max(1, (plotW - gap * grouped.tallies.length) / grouped.tallies.length);
      grouped.tallies.forEach((tally, index) => {
        const target = (tally / max) * plotH;
        const prior = fromHeights[index] == null ? 0 : fromHeights[index];
        const height = prior + (target - prior) * blend;
        const x = pad.l + index * (barW + gap);
        const start = grouped.low + (index / grouped.tallies.length) * grouped.span;
        const end = grouped.low + ((index + 1) / grouped.tallies.length) * grouped.span;
        const selected = model.selected != null && model.selected >= start && (index === grouped.tallies.length - 1 ? model.selected <= end + 1e-9 : model.selected < end);
        context.fillStyle = selected ? "#0f766e" : "rgba(31, 75, 153, 0.72)";
        context.fillRect(x, pad.t + plotH - height, barW, height);
      });
      const mark = (value, color, dash) => {
        if (!Number.isFinite(value)) return;
        const t = (value - grouped.low) / grouped.span;
        const x = pad.l + Math.min(1, Math.max(0, t)) * plotW;
        context.save();
        context.strokeStyle = color;
        context.lineWidth = 1.5;
        context.setLineDash(dash);
        context.beginPath();
        context.moveTo(x, pad.t);
        context.lineTo(x, pad.t + plotH);
        context.stroke();
        context.restore();
      };
      mark(model.mean, "#c45c26", []);
      mark(model.median, "#1f4b99", [4, 3]);
      context.fillStyle = "#5b6b7c";
      context.font = "11px Segoe UI, system-ui, sans-serif";
      context.textAlign = "left";
      context.fillText(formatTick(grouped.low), pad.l, box.height - 6);
      context.textAlign = "right";
      context.fillText(formatTick(grouped.high), box.width - pad.r, box.height - 6);
      fromHeights = grouped.tallies.map((tally) => (tally / max) * plotH);
    }

    function setModel(next) {
      const previous = fromHeights.slice();
      model = next;
      if (raf) cancelAnimationFrame(raf);
      if (reduced || duration <= 0) {
        fromHeights = [];
        paint(1);
        return;
      }
      fromHeights = previous;
      const start = performance.now();
      const step = (now) => {
        const t = ease((now - start) / duration);
        const snapshot = fromHeights.slice();
        paint(t);
        if (t < 1) {
          fromHeights = snapshot;
          raf = requestAnimationFrame(step);
        }
      };
      raf = requestAnimationFrame(step);
    }

    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => paint(1)) : null;
    if (observer) observer.observe(canvas);
    return {
      setModel,
      setReduced(value) { reduced = !!value; },
    };
  }

  return { mountScatter, mountHistogram, mixColor };
});
