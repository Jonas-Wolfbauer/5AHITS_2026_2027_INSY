// Interactive radon dashboard. Reads the JSON block written by
// radon_analysis.dashboard and derives the state at a chosen "now" from the
// hourly series; everything after "now" is hidden, so the data set behaves
// like a live system. Needs Plotly as a global (loaded in the page header).
(() => {
  "use strict";

  const root = document.getElementById("radon-dashboard");
  const dataBlock = document.getElementById("radon-data");
  if (!root || !dataBlock || typeof Plotly === "undefined") {
    return;
  }
  const D = JSON.parse(dataBlock.textContent);
  const HOUR = D.step;
  const WHO = D.thresholds.who;
  const AT = D.thresholds.at;
  // Hours a "current" value may be old before it counts as missing
  const MAX_AGE_H = 3;
  // Rise within 6 h that is worth a notice (Bq/m³), and its minimum level
  const RISE_BQ = 50;
  const RISE_MIN_BQ = 50;
  // Pressure change over 3 h that counts as falling / rising (hPa)
  const PRESSURE_STEP_HPA = 1;
  const PLAY_TICK_MS = 120;
  const SPARK_MAX_H = 168;
  const PROFILE_MIN_DAYS = 7;
  const FLOOR_LABELS = Object.fromEntries(D.floors.map((f) => [f.key, f.label]));
  const RISK = {
    green: { icon: "●", text: `unter ${WHO} Bq/m³` },
    yellow: { icon: "▲", text: `${WHO}–${AT} Bq/m³` },
    red: { icon: "■", text: `ab ${AT} Bq/m³` },
  };

  // ---- Time axis -------------------------------------------------------
  // Local (Vienna) wall-clock labels, computed once: Plotly shows naive date
  // strings as they are, so every viewer sees house time.
  const keyFormat = new Intl.DateTimeFormat("sv-SE", {
    timeZone: "Europe/Vienna",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    hourCycle: "h23",
  });
  const localKey = Array.from({ length: D.length }, (_, i) =>
    keyFormat.format(new Date(D.start + i * HOUR)),
  );
  const xLabel = localKey.map((k) => `${k}:00`);
  const keyIndex = new Map(localKey.map((k, i) => [k.replace(" ", "T"), i]));
  const longFormat = new Intl.DateTimeFormat("de-AT", {
    timeZone: "Europe/Vienna",
    weekday: "short",
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
  const dayFormat = new Intl.DateTimeFormat("de-AT", {
    timeZone: "Europe/Vienna",
    day: "2-digit",
    month: "2-digit",
  });
  const at = (i) => new Date(D.start + i * HOUR);
  const indexOfMs = (ms) => clamp(Math.round((ms - D.start) / HOUR), D.first, D.last);

  // ---- Small helpers ---------------------------------------------------
  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  function num(v, digits = 0) {
    if (v === null || v === undefined || Number.isNaN(v)) {
      return "–";
    }
    return v.toLocaleString("de-AT", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function signed(v, digits = 0) {
    if (v === null || Number.isNaN(v)) {
      return "–";
    }
    return (v >= 0 ? "+" : "−") + num(Math.abs(v), digits);
  }

  function risk(v) {
    if (v >= AT) return "red";
    if (v >= WHO) return "yellow";
    return "green";
  }

  function badge(key) {
    return `<span class="risk-badge risk-${key}"><span aria-hidden="true">${RISK[key].icon}</span> ${RISK[key].text}</span>`;
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }

  // Latest value at or before hour i, at most MAX_AGE_H old
  function valueAt(series, i) {
    for (let k = i; k >= Math.max(0, i - MAX_AGE_H); k -= 1) {
      if (series[k] !== null) return series[k];
    }
    return null;
  }

  function mean(values) {
    const valid = values.filter((v) => v !== null);
    return valid.length ? valid.reduce((a, b) => a + b, 0) / valid.length : null;
  }

  // ---- State and URL hash ----------------------------------------------
  const state = {
    t: D.last,
    window: 168,
    room: "Wohnzimmer",
    playing: null,
  };

  function readHash() {
    const params = new URLSearchParams(location.hash.slice(1));
    const t = keyIndex.get(params.get("t"));
    if (t !== undefined) state.t = clamp(t, D.first, D.last);
    const room = params.get("raum");
    if (room && D.rooms.some((r) => r.label === room)) state.room = room;
    const win = params.get("fenster");
    if (win === "all") state.window = "all";
    else if (["24", "168", "720"].includes(win)) state.window = Number(win);
  }

  function writeHash() {
    const params = new URLSearchParams({
      t: localKey[state.t].replace(" ", "T"),
      raum: state.room,
      fenster: String(state.window),
    });
    history.replaceState(null, "", `#${params}`);
  }

  function windowStart() {
    const hours = state.window === "all" ? Infinity : state.window;
    return Math.max(D.first, state.t - hours + 1);
  }

  // ---- Theme -----------------------------------------------------------
  function theme() {
    const dark = document.body.classList.contains("quarto-dark");
    return dark
      ? { ink2: "#c3c2b7", muted: "#898781", grid: "#2c2c2a", axis: "#383835", band: "rgba(195,194,183,0.14)" }
      : { ink2: "#52514e", muted: "#898781", grid: "#e1e0d9", axis: "#c3c2b7", band: "rgba(137,135,129,0.16)" };
  }

  function baseLayout(th, extra = {}) {
    return {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12, color: th.ink2 },
      separators: ",.",
      margin: { l: 52, r: 16, t: 10, b: 36 },
      showlegend: false,
      hovermode: "x unified",
      xaxis: {
        type: "date",
        tickformat: "%d.%m.",
        hoverformat: "%a %d.%m. %H:00",
        showgrid: false,
        linecolor: th.axis,
        ticks: "outside",
        tickcolor: th.axis,
      },
      yaxis: { gridcolor: th.grid, zeroline: false, linecolor: th.axis },
      ...extra,
    };
  }

  // Traffic-light zones and reference lines as layout shapes
  function zoneShapes(yMax) {
    const zones = [
      ["green", 0, WHO],
      ["yellow", WHO, AT],
      ["red", AT, Math.max(yMax, AT * 1.05)],
    ];
    const shapes = zones.map(([key, y0, y1]) => ({
      type: "rect", xref: "paper", x0: 0, x1: 1, y0, y1,
      fillcolor: D.colors.risk[key], opacity: 0.08, line: { width: 0 }, layer: "below",
    }));
    for (const y of [WHO, AT]) {
      if (y <= yMax) {
        shapes.push({
          type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y,
          line: { width: 1, color: "#898781" },
        });
      }
    }
    return shapes;
  }

  // Grey bands for holiday and KWL inside [from, to], plus the "now" line
  function phaseShapes(from, to, th) {
    const shapes = [];
    const notes = [];
    const lo = D.start + from * HOUR;
    const hi = D.start + to * HOUR;
    for (const p of D.phases) {
      if (p.key === "normal" || p.end <= lo || p.start >= hi) continue;
      const x0 = xLabel[indexOfMs(Math.max(p.start, lo))];
      const x1 = xLabel[indexOfMs(Math.min(p.end, hi))];
      // A band over the whole window only hides the zones; the label suffices
      const covers = p.start <= lo && p.end >= hi;
      if (!covers) {
        shapes.push({
          type: "rect", xref: "x", yref: "paper", x0, x1, y0: 0, y1: 1,
          fillcolor: th.band, line: { width: 0 }, layer: "below",
        });
      }
      notes.push({
        x: x0, xref: "x", y: 1, yref: "paper", yanchor: "top", xanchor: "left",
        text: p.short, showarrow: false, font: { size: 11, color: th.ink2 },
      });
    }
    shapes.push({
      type: "line", xref: "x", yref: "paper", x0: xLabel[to], x1: xLabel[to], y0: 0, y1: 1,
      line: { width: 1.5, color: th.ink2, dash: "dot" },
    });
    notes.push({
      x: xLabel[to], xref: "x", y: 1, yref: "paper", yanchor: "bottom", xanchor: "right",
      text: "jetzt", showarrow: false, font: { size: 11, color: th.ink2 },
    });
    return { shapes, notes };
  }

  const plotConfig = { displaylogo: false, responsive: true, displayModeBar: false };

  // ---- Status cards ----------------------------------------------------
  function roomNow(room) {
    return valueAt(room.values, state.t);
  }

  function renderStatus() {
    const t = state.t;
    const now = D.rooms.map((r) => ({ room: r, v: roomNow(r) })).filter((x) => x.v !== null);
    const worst = now.reduce((a, b) => (b.v > (a ? a.v : -1) ? b : a), null);
    const living = D.rooms.filter((r) => r.living);
    const livingNow = mean(living.map((r) => valueAt(r.values, t)));
    const livingDay = mean(living.map((r) => valueAt(r.values, t - 24)));
    const from = windowStart();
    let hoursWho = 0;
    let hoursAt = 0;
    for (let i = from; i <= t; i += 1) {
      const peak = Math.max(...D.rooms.map((r) => (r.values[i] === null ? -1 : r.values[i])));
      if (peak >= WHO) hoursWho += 1;
      if (peak >= AT) hoursAt += 1;
    }
    const co2 = Object.entries(D.co2)
      .map(([name, s]) => ({ name, v: valueAt(s, t) }))
      .filter((x) => x.v !== null);
    const co2Max = co2.reduce((a, b) => (b.v > (a ? a.v : -1) ? b : a), null);
    const temp = valueAt(D.tempOut, t);
    const p0 = valueAt(D.pressure, t);
    const p3 = valueAt(D.pressure, t - 3);
    const tendency = p0 !== null && p3 !== null ? p0 - p3 : null;
    let trend = "–";
    if (tendency !== null) {
      if (tendency <= -PRESSURE_STEP_HPA) trend = "fallend";
      else if (tendency >= PRESSURE_STEP_HPA) trend = "steigend";
      else trend = "stabil";
    }
    const phase = currentPhase();
    const windowText = state.window === "all" ? "seit Messbeginn" : `letzte ${windowName()}`;

    const cards = [
      {
        title: "Haus jetzt",
        value: worst ? `${num(worst.v)} <small>Bq/m³</small>` : "–",
        body: worst ? `${badge(risk(worst.v))}<div class="rd-sub">höchster Raum: ${escapeHtml(worst.room.label)}</div>` : "",
      },
      {
        title: "Ø Wohnräume",
        value: `${num(livingNow)} <small>Bq/m³</small>`,
        body: `<div class="rd-sub">${livingDay === null || livingNow === null ? "–" : `${signed(livingNow - livingDay)} gegenüber vor 24 h`}</div>`,
      },
      {
        title: `Stunden ≥ ${WHO}`,
        value: `${num(hoursWho)} <small>h</small>`,
        body: `<div class="rd-sub">${windowText}, irgendein Raum; davon ≥ ${AT}: ${num(hoursAt)} h</div>`,
      },
      {
        title: "CO₂ jetzt",
        value: co2Max ? `${num(co2Max.v)} <small>ppm</small>` : "–",
        body: co2Max
          ? `<div class="rd-sub">${escapeHtml(co2Max.name)} · ${co2Max.v >= D.co2Airing ? "Lüften empfohlen" : "Luftqualität gut"}</div>`
          : `<div class="rd-sub">noch kein CO₂-Sensor</div>`,
      },
      {
        title: "Phase",
        value: phase ? `<span class="rd-phase-name">${escapeHtml(phase.label)}</span>` : "–",
        body: phase ? `<div class="rd-sub">seit ${longFormat.format(new Date(phase.start))}</div>` : "",
      },
      {
        title: "Wetter",
        value: `${num(temp, 1)} <small>°C</small>`,
        body: `<div class="rd-sub">Luftdruck ${trend}${tendency === null ? "" : ` (${signed(tendency, 1)} hPa in 3 h)`}</div>`,
      },
    ];
    document.getElementById("rd-status").innerHTML = cards
      .map((c) => `<div class="rd-card rd-kpi"><div class="rd-kpi-title">${c.title}</div><div class="rd-kpi-value">${c.value}</div>${c.body}</div>`)
      .join("");
  }

  function windowName() {
    return { 24: "24 h", 168: "7 Tage", 720: "30 Tage" }[state.window] || "";
  }

  function currentPhase() {
    const ms = D.start + state.t * HOUR;
    return D.phases.find((p) => p.start <= ms && ms < p.end) || null;
  }

  function renderBanner() {
    const phase = currentPhase();
    const el = document.getElementById("rd-phase-banner");
    el.className = `rd-phase-banner rd-phase-${phase ? phase.key : "none"}`;
    el.innerHTML = `<strong>${longFormat.format(at(state.t))}</strong> · ${phase ? escapeHtml(phase.label) : "außerhalb der Phasen"}`;
  }

  // ---- Alerts ----------------------------------------------------------
  function renderAlerts() {
    const t = state.t;
    const items = [];
    for (const room of D.rooms) {
      const v = roomNow(room);
      if (v === null) {
        const seen = room.values.slice(D.first, t + 1).some((x) => x !== null);
        if (seen) items.push({ level: 1, text: `${room.label}: keine aktuellen Messwerte` });
        continue;
      }
      if (v >= WHO) {
        let hours = 0;
        while (t - hours >= 0 && (room.values[t - hours] ?? -1) >= WHO) hours += 1;
        const since = hours > 1 ? ` — seit ${hours} h über ${WHO}` : "";
        items.push({
          level: v >= AT ? 3 : 2,
          text: `${room.label}: ${num(v)} Bq/m³ (Stundenmittel)${since}`,
        });
      }
      const before = valueAt(room.values, t - 6);
      if (before !== null && v - before >= RISE_BQ && v >= RISE_MIN_BQ) {
        items.push({ level: 1, text: `${room.label}: steigt stark (${signed(v - before)} Bq/m³ in 6 h)` });
      }
    }
    for (const [name, series] of Object.entries(D.co2)) {
      const v = valueAt(series, t);
      if (v !== null && v >= D.co2Airing) {
        items.push({ level: 2, text: `CO₂ ${name}: ${num(v)} ppm — Lüften empfohlen` });
      }
    }
    const phase = currentPhase();
    if (phase && phase.key === "holiday") {
      items.push({ level: 1, text: "Haus unbewohnt, Fenster zu: Radon reichert sich ohne Luftwechsel an" });
    }
    items.sort((a, b) => b.level - a.level);
    const icon = { 3: "■", 2: "▲", 1: "ℹ" };
    const cls = { 3: "rd-alert-critical", 2: "rd-alert-warning", 1: "rd-alert-info" };
    document.getElementById("rd-alerts").innerHTML = items.length
      ? items.map((a) => `<li class="${cls[a.level]}"><span aria-hidden="true">${icon[a.level]}</span> ${escapeHtml(a.text)}</li>`).join("")
      : `<li class="rd-alert-ok"><span aria-hidden="true">●</span> Keine Auffälligkeiten: alle Räume unter ${WHO} Bq/m³</li>`;
  }

  // ---- Room cards with sparklines --------------------------------------
  function sparkline(values, from, to) {
    const w = 120;
    const h = 32;
    const slice = values.slice(from, to + 1);
    const valid = slice.filter((v) => v !== null);
    if (valid.length < 2) return "";
    const max = Math.max(WHO, ...valid);
    const step = w / Math.max(1, slice.length - 1);
    let path = "";
    let pen = false;
    slice.forEach((v, k) => {
      if (v === null) {
        pen = false;
        return;
      }
      const x = (k * step).toFixed(1);
      const y = (h - (v / max) * h).toFixed(1);
      path += `${pen ? "L" : "M"}${x} ${y} `;
      pen = true;
    });
    const yWho = (h - (WHO / max) * h).toFixed(1);
    return `<svg class="rd-spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">
      <line x1="0" x2="${w}" y1="${yWho}" y2="${yWho}" class="rd-spark-ref"/>
      <path d="${path}" class="rd-spark-line"/></svg>`;
  }

  function renderRooms() {
    const t = state.t;
    const from = Math.max(windowStart(), t - SPARK_MAX_H + 1);
    document.getElementById("rd-rooms").innerHTML = D.rooms
      .map((room) => {
        const v = roomNow(room);
        const before = valueAt(room.values, t - 24);
        const delta = v !== null && before !== null ? `${signed(v - before)} in 24 h` : "";
        const selected = room.label === state.room ? " rd-selected" : "";
        return `<button type="button" class="rd-card rd-room${selected}" data-room="${escapeHtml(room.label)}" aria-pressed="${room.label === state.room}">
          <span class="rd-room-name">${escapeHtml(room.label)}</span>
          <span class="rd-sub">${FLOOR_LABELS[room.floor]}</span>
          <span class="rd-room-value">${v === null ? "–" : num(v)} <small>Bq/m³</small></span>
          ${v === null ? `<span class="rd-sub">keine Messung</span>` : badge(risk(v))}
          <span class="rd-sub">${delta}</span>
          ${sparkline(room.values, from, t)}
        </button>`;
      })
      .join("");
  }

  // ---- Charts ----------------------------------------------------------
  function seriesSlice(values, from, to) {
    return { x: xLabel.slice(from, to + 1), y: values.slice(from, to + 1) };
  }

  function sliceMax(lists, from, to) {
    let max = 0;
    for (const values of lists) {
      for (let i = from; i <= to; i += 1) {
        if (values[i] !== null && values[i] > max) max = values[i];
      }
    }
    return max;
  }

  function renderFloors(th) {
    const from = windowStart();
    const to = state.t;
    const traces = D.floors.map((f) => ({
      ...seriesSlice(f.values, from, to),
      name: f.label,
      type: "scatter",
      mode: "lines",
      line: { width: 2, color: f.color },
      hovertemplate: `${f.label}: %{y:.0f} Bq/m³<extra></extra>`,
    }));
    const yMax = Math.max(WHO * 1.2, sliceMax(D.floors.map((f) => f.values), from, to) * 1.1);
    const phases = phaseShapes(from, to, th);
    const layout = baseLayout(th, {
      shapes: [...zoneShapes(yMax), ...phases.shapes],
      annotations: phases.notes,
      showlegend: true,
      legend: { orientation: "h", y: -0.18, x: 0 },
      margin: { l: 52, r: 16, t: 18, b: 60 },
    });
    layout.yaxis.range = [0, yMax];
    layout.yaxis.title = { text: "Bq/m³" };
    Plotly.react("rd-chart-floors", traces, layout, plotConfig);
  }

  function selectedRoom() {
    return D.rooms.find((r) => r.label === state.room) || D.rooms[0];
  }

  function renderRoom(th) {
    const room = selectedRoom();
    const from = windowStart();
    const to = state.t;
    document.getElementById("rd-room-title").textContent = `${room.label} (${FLOOR_LABELS[room.floor]})`;
    const yMax = Math.max(WHO * 1.2, sliceMax([room.values], from, to) * 1.1);
    const phases = phaseShapes(from, to, th);
    const layout = baseLayout(th, {
      shapes: [...zoneShapes(yMax), ...phases.shapes],
      annotations: phases.notes,
      margin: { l: 52, r: 16, t: 18, b: 36 },
    });
    layout.yaxis.range = [0, yMax];
    layout.yaxis.title = { text: "Bq/m³" };
    Plotly.react(
      "rd-chart-room",
      [{
        ...seriesSlice(room.values, from, to),
        type: "scatter",
        mode: "lines",
        line: { width: 1.5, color: D.colors.series },
        hovertemplate: `${room.label}: %{y:.0f} Bq/m³<extra></extra>`,
      }],
      layout,
      plotConfig,
    );
  }

  function renderCo2(th) {
    const from = windowStart();
    const to = state.t;
    const traces = Object.entries(D.co2).map(([name, values]) => ({
      ...seriesSlice(values, from, to),
      name,
      type: "scatter",
      mode: "lines",
      line: { width: 2, color: D.colors.co2[name] },
      hovertemplate: `${name}: %{y:.0f} ppm<extra></extra>`,
    }));
    const yMax = Math.max(D.co2Airing * 1.15, sliceMax(Object.values(D.co2), from, to) * 1.05);
    const phases = phaseShapes(from, to, th);
    const refs = [
      [D.co2Airing, "Lüften empfohlen"],
      [D.co2Outdoor, "Außenluft"],
    ];
    const layout = baseLayout(th, {
      shapes: [
        ...phases.shapes,
        ...refs.map(([y]) => ({
          type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y,
          line: { width: 1, color: th.muted },
        })),
      ],
      annotations: [
        ...phases.notes,
        ...refs.map(([y, text]) => ({
          x: 0, xref: "paper", xanchor: "left", y, yref: "y", yanchor: "bottom",
          text, showarrow: false, font: { size: 11, color: th.muted },
        })),
      ],
      showlegend: true,
      legend: { orientation: "h", y: -0.22, x: 0 },
      margin: { l: 52, r: 16, t: 18, b: 60 },
    });
    layout.yaxis.range = [350, yMax];
    layout.yaxis.title = { text: "ppm" };
    Plotly.react("rd-chart-co2", traces, layout, plotConfig);
  }

  function renderProfile(th) {
    const room = selectedRoom();
    const to = state.t;
    const days = Math.max(PROFILE_MIN_DAYS, Math.ceil((to - windowStart() + 1) / 24));
    const from = Math.max(D.first, to - days * 24 + 1);
    const dayKeys = [];
    const z = Array.from({ length: 24 }, () => []);
    let column = -1;
    for (let i = from; i <= to; i += 1) {
      const [day, hour] = localKey[i].split(" ");
      if (dayKeys[dayKeys.length - 1] !== day) {
        dayKeys.push(day);
        column += 1;
        for (const row of z) row.push(null);
      }
      z[Number(hour)][column] = room.values[i];
    }
    document.getElementById("rd-profile-title").textContent =
      `Tagesprofil ${room.label} — letzte ${dayKeys.length} Tage`;
    const scale = D.colors.sequential.map((c, k, all) => [k / (all.length - 1), c]);
    const layout = baseLayout(th, {
      hovermode: "closest",
      margin: { l: 52, r: 16, t: 10, b: 36 },
    });
    layout.xaxis = { ...layout.xaxis, type: "category", tickformat: undefined, hoverformat: undefined, nticks: 12 };
    layout.yaxis = { title: { text: "Uhrzeit" }, autorange: "reversed", dtick: 6, ticksuffix: ":00", showgrid: false };
    Plotly.react(
      "rd-chart-profile",
      [{
        type: "heatmap",
        x: dayKeys.map((k) => dayFormat.format(new Date(`${k}T12:00:00Z`))),
        y: Array.from({ length: 24 }, (_, h) => h),
        z,
        zmin: 0,
        colorscale: scale,
        xgap: 1,
        ygap: 1,
        colorbar: { title: { text: "Bq/m³" }, thickness: 10 },
        hovertemplate: "%{x}, %{y}:00 Uhr: %{z:.0f} Bq/m³<extra></extra>",
      }],
      layout,
      plotConfig,
    );
  }

  // ---- Highlights ------------------------------------------------------
  function renderHighlights() {
    document.getElementById("rd-highlights").innerHTML = D.highlights
      .map((h, k) => {
        const jump = h.jump ? `<button type="button" data-highlight="${k}">Zum Zeitpunkt ↗</button>` : "";
        const link = h.link ? `<a href="${h.link}">Details</a>` : "";
        return `<article class="rd-card rd-highlight">
          <h3>${escapeHtml(h.title)}</h3>
          <div class="rd-kpi-value">${escapeHtml(h.value)}</div>
          <p>${h.text}</p>
          <div class="rd-buttons">${jump}${link}</div>
        </article>`;
      })
      .join("");
  }

  // ---- Rendering loop --------------------------------------------------
  let chartsPending = false;

  function scheduleCharts() {
    if (chartsPending) return;
    chartsPending = true;
    requestAnimationFrame(() => {
      chartsPending = false;
      const th = theme();
      renderFloors(th);
      renderRoom(th);
      renderCo2(th);
      renderProfile(th);
    });
  }

  function render() {
    slider.value = String(state.t);
    document.getElementById("rd-time-label").textContent = longFormat.format(at(state.t));
    for (const b of windowButtons) {
      const active = String(state.window) === b.dataset.window;
      b.classList.toggle("active", active);
      b.setAttribute("aria-checked", String(active));
    }
    roomSelect.value = state.room;
    renderBanner();
    renderStatus();
    renderAlerts();
    renderRooms();
    scheduleCharts();
    writeHash();
  }

  function setTime(i) {
    state.t = clamp(i, D.first, D.last);
    render();
  }

  function stopPlaying() {
    if (state.playing !== null) {
      clearInterval(state.playing);
      state.playing = null;
      playButton.textContent = "▶ Abspielen";
    }
  }

  // ---- Controls --------------------------------------------------------
  const slider = document.getElementById("rd-time");
  slider.min = String(D.first);
  slider.max = String(D.last);
  slider.addEventListener("input", () => {
    stopPlaying();
    setTime(Number(slider.value));
  });

  const playButton = document.getElementById("rd-play");
  playButton.addEventListener("click", () => {
    if (state.playing !== null) {
      stopPlaying();
      return;
    }
    if (state.t >= D.last) state.t = Math.max(D.first, D.last - (state.window === "all" ? 24 * 30 : state.window));
    playButton.textContent = "⏸ Anhalten";
    // Small windows play hour by hour, larger ones in bigger steps
    const step = state.window === 24 ? 1 : 3;
    state.playing = setInterval(() => {
      if (state.t >= D.last) {
        stopPlaying();
        return;
      }
      setTime(state.t + step);
    }, PLAY_TICK_MS);
  });

  const jumps = {
    last: () => D.last,
    holiday: () => {
      const p = D.phases.find((x) => x.key === "holiday");
      return p ? indexOfMs(p.end - 2 * HOUR) : D.last;
    },
    kwl: () => {
      const p = D.phases.find((x) => x.key === "kwl");
      return p ? indexOfMs(p.start + 12 * HOUR) : D.last;
    },
  };
  root.querySelectorAll("[data-jump]").forEach((b) =>
    b.addEventListener("click", () => {
      stopPlaying();
      setTime(jumps[b.dataset.jump]());
    }),
  );

  const windowButtons = [...root.querySelectorAll("#rd-window [data-window]")];
  windowButtons.forEach((b) =>
    b.addEventListener("click", () => {
      state.window = b.dataset.window === "all" ? "all" : Number(b.dataset.window);
      render();
    }),
  );

  const roomSelect = document.getElementById("rd-room");
  roomSelect.innerHTML = D.rooms
    .map((r) => `<option value="${escapeHtml(r.label)}">${escapeHtml(r.label)} (${FLOOR_LABELS[r.floor]})</option>`)
    .join("");
  roomSelect.addEventListener("change", () => {
    state.room = roomSelect.value;
    render();
  });

  // Room cards and highlight buttons are re-rendered, so listen on the parent
  document.getElementById("rd-rooms").addEventListener("click", (event) => {
    const card = event.target.closest("[data-room]");
    if (!card) return;
    state.room = card.dataset.room;
    render();
  });
  document.getElementById("rd-highlights").addEventListener("click", (event) => {
    const button = event.target.closest("[data-highlight]");
    if (!button) return;
    stopPlaying();
    setTime(indexOfMs(D.highlights[Number(button.dataset.highlight)].jump));
    root.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  // Quarto's light/dark toggle changes the body class: redraw the charts
  new MutationObserver(scheduleCharts).observe(document.body, {
    attributes: true,
    attributeFilter: ["class"],
  });

  readHash();
  renderHighlights();
  render();
})();
