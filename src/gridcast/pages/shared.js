const data = JSON.parse(document.getElementById("data").textContent);
const HOUR = 3600e3;
const $ = id => document.getElementById(id);
const time = text => Date.parse(text);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}
function svg(tag, props, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(props)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}
const format = options => {
  const f = new Intl.DateTimeFormat("en-GB", { timeZone: document.body.dataset.zone, ...options });
  return t => f.format(t);
};
const day = format({ day: "numeric", month: "short" });
const clock = format({ hour: "2-digit", minute: "2-digit" });
const stamp = t => `${day(t)}, ${clock(t)}`;
function duration(hours) {
  const minutes = Math.max(0, Math.round(hours * 60));
  if (minutes < 60) return `${minutes} min`;
  if (minutes < 48 * 60) return `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
  return `${Math.floor(minutes / 1440)} days`;
}
const icon = (kind, small) =>
  el("span", { class: `icon ${kind}${small ? " small" : ""}`, "aria-hidden": "true" },
    kind === "good" ? "✓" : "!");
function table(headings, rows, numbers = []) {
  const kind = i => (numbers.includes(i) ? { class: "number" } : {});
  return el("table", {},
    el("thead", {}, el("tr", {}, ...headings.map((h, i) => el("th", kind(i), h)))),
    el("tbody", {}, ...rows.map(row => el("tr", {}, ...row.map((c, i) => el("td", kind(i), c))))));
}
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

const tip = $("tip");
function showTip(x, y, title, lines) {
  tip.replaceChildren(el("div", { class: "muted" }, title), ...lines.map(([color, value, label]) =>
    el("div", {}, ...(color ? [el("span", { class: "key", style: `border-color:${color}` })] : []),
      el("strong", {}, value), ` ${label}`)));
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  tip.style.left = `${Math.min(x + 14, innerWidth - box.width - 8)}px`;
  tip.style.top = `${Math.max(8, y - box.height - 12)}px`;
}
const hideTip = () => { tip.hidden = true; };

// Lines over time, with a shaded range, highlighted periods, a crosshair and arrow keys.
// Each series is { points: [{ at, value, low?, high? }], color, name, dash?, band? }.
function lineChart(box, series, label, marks = []) {
  series = series.map(s => ({ ...s, points: s.points.map(p => ({ ...p, at: time(p.at) })) }));
  const known = series.flatMap(s => s.points).filter(p => p.value !== null && p.value !== undefined);
  if (!known.length) { box.replaceChildren(el("p", {}, "Nothing to show yet.")); return; }

  const width = box.clientWidth, height = 280, left = 40, right = 12, top = 24, bottom = 40;
  const start = Math.min(...known.map(p => p.at)), end = Math.max(...known.map(p => p.at));
  const highest = Math.max(...known.map(p => p.high ?? p.value));
  const step = [10, 20, 25, 50, 100, 200].find(s => highest / s <= 5) || 200;
  const limit = Math.ceil(highest / step) * step;
  const x = t => left + (t - start) / (end - start || 1) * (width - left - right);
  const y = v => height - bottom - v / limit * (height - top - bottom);
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img", tabindex: "0",
    "aria-label": `${label} Use the arrow keys to read values.` });

  for (const mark of marks) {
    const from = Math.max(x(mark.start), left), to = Math.min(x(mark.end), width - right);
    root.append(svg("rect", { x: from, y: top, width: Math.max(to - from, 1), height: height - top - bottom,
      fill: "var(--ink)", "fill-opacity": 0.08 }));
    if (!mark.label) continue;
    const middle = Math.min(Math.max((from + to) / 2, left + 60), width - 60);
    root.append(svg("text", { x: middle, y: top - 6, "text-anchor": "middle" }, mark.label));
  }
  root.append(svg("text", { x: 0, y: 12 }, "gCO2/kWh"));
  for (let v = 0; v <= limit; v += step) {
    root.append(svg("line", { x1: left, x2: width - right, y1: y(v), y2: y(v),
      stroke: v ? "var(--grid)" : "var(--axis)" }));
    root.append(svg("text", { x: left - 8, y: y(v) + 4, "text-anchor": "end" }, v));
  }
  const days = (end - start) / (24 * HOUR), room = (width - left - right) / 52;
  const spacing = days * 2 <= room ? 12 : 24, every = Math.ceil(days / room);
  let count = 0;
  for (let t = Math.ceil(start / HOUR) * HOUR; t <= end; t += HOUR) {
    if (Number(clock(t).slice(0, 2)) % spacing) continue;
    if (spacing === 24 && count++ % every) continue;
    if (x(t) < left + 16 || x(t) > width - 24) continue;
    root.append(svg("text", { x: x(t), y: height - 22, "text-anchor": "middle" }, clock(t)));
    root.append(svg("text", { x: x(t), y: height - 6, "text-anchor": "middle" }, day(t)));
  }
  const empty = p => p.value === null || p.value === undefined;
  for (const s of series.filter(s => s.band)) {
    const corner = side => p => `${x(p.at).toFixed(1)},${y(p[side]).toFixed(1)}`;
    let part = [];
    const fill = () => {
      if (part.length > 1) root.append(svg("path", { fill: s.color, "fill-opacity": 0.14,
        d: `M${part.map(corner("high")).join("L")}L${[...part].reverse().map(corner("low")).join("L")}Z` }));
      part = [];
    };
    for (const p of s.points) { if (empty(p)) fill(); else part.push(p); }
    fill();
  }
  for (const s of series) {
    let path = "", open = false;
    s.points.forEach((p, i) => {
      if (empty(p)) { open = false; return; }
      path += `${open ? "L" : "M"}${x(p.at).toFixed(1)},${y(p.value).toFixed(1)}`;
      const next = s.points[i + 1];
      // A single reading between two gaps would otherwise be invisible.
      if (!open && (!next || empty(next))) path += "h0.01";
      open = true;
    });
    root.append(svg("path", { d: path, fill: "none", stroke: s.color, "stroke-width": 2,
      "stroke-linejoin": "round", "stroke-linecap": "round",
      ...(s.dash ? { "stroke-dasharray": "2 5" } : {}) }));
  }

  const cross = svg("line", { y1: top, y2: height - bottom, stroke: "var(--muted)", visibility: "hidden" });
  root.append(cross);
  const times = [...new Set(series.flatMap(s => s.points.map(p => p.at)))].sort((a, b) => a - b);
  let index = times.length - 1;
  const show = (i, clientY) => {
    index = Math.max(0, Math.min(times.length - 1, i));
    const at = times[index], lines = [];
    for (const s of series) {
      const point = s.points.find(p => p.at === at);
      if (!point) continue;
      const range = s.band && !empty(point) ? ` (${Math.round(point.low)} to ${Math.round(point.high)})` : "";
      lines.push([s.color, empty(point) ? "Missing" : Math.round(point.value), s.name + range]);
    }
    cross.setAttribute("x1", x(at)); cross.setAttribute("x2", x(at));
    cross.setAttribute("visibility", "visible");
    const rect = root.getBoundingClientRect();
    showTip(rect.left + x(at), clientY ?? rect.top + 80, stamp(at), lines);
  };
  const hide = () => { hideTip(); cross.setAttribute("visibility", "hidden"); };
  root.addEventListener("pointermove", event => {
    const at = start + (event.clientX - root.getBoundingClientRect().left - left)
      / (width - left - right) * (end - start);
    let best = 0;
    times.forEach((t, i) => { if (Math.abs(t - at) < Math.abs(times[best] - at)) best = i; });
    show(best, event.clientY);
  });
  root.addEventListener("pointerleave", hide);
  root.addEventListener("focus", () => show(index));
  root.addEventListener("blur", hide);
  root.addEventListener("keydown", event => {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (move) { event.preventDefault(); show(index + move); }
  });
  box.replaceChildren(root);
}
const tile = (label, value, note) => el("div", { class: "card" }, el("div", { class: "muted" }, label),
  el("div", { class: "value" }, value), el("div", { class: "muted" }, note));
const percent = share => `${Math.round(100 * share)}%`;
// Worked out now, in the browser, so that a stopped collector is noticed.
const snapshotAge = () => (data.last_snapshot ? (Date.now() - time(data.last_snapshot)) / HOUR : Infinity);
