// The same choice of half-hours as `choose` in schedule.py. A test compares the two.
function choose(values, count, block) {
  if (block) {
    let best = 0, lowest = Infinity;
    for (let i = 0; i + count <= values.length; i++) {
      const sum = Number(values.slice(i, i + count).reduce((a, b) => a + b, 0).toFixed(6));
      if (sum < lowest) [best, lowest] = [i, sum];
    }
    return Array.from({ length: count }, (_, i) => best + i);
  }
  return values.map((value, i) => [value, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1])
    .slice(0, count).map(pair => pair[1]).sort((a, b) => a - b);
}

// Carbon in kg for charging in these half-hours. If less than a full half-hour is left over, the
// last one is cut short.
function kilograms(values, picked, energy, power) {
  return picked.reduce((sum, i, n) =>
    sum + values[i] * Math.min(power / 2, energy - n * power / 2), 0) / 1000;
}

// `points` are { at, value } with `at` in milliseconds. Returns null if there is too little time.
function plan(points, start, end, energy, power, block) {
  const HALF = 1800e3;
  const open = points.filter(p => p.at >= start && p.at + HALF <= end).sort((a, b) => a.at - b.at);
  const count = Math.ceil(energy / (power / 2) - 1e-9);
  if (!count || open.length < count) return null;
  const values = open.map(p => p.value), picked = choose(values, count, block);
  const spells = [];
  for (const i of picked) {
    const last = spells.at(-1);
    if (last && last.end === open[i].at) last.end += HALF;
    else spells.push({ start: open[i].at, end: open[i].at + HALF });
  }
  return { spells, kg: kilograms(values, picked, energy, power),
    now: kilograms(values, picked.map((_, n) => n), energy, power) };
}
