// The panel beside the field: the network lighting up, its choice next to the coaches', and
// the fourth-down maps.
import { choices, favorite } from './network.js';

const PLAYS = [['Run', '#1f3568'], ['Short', '#5b7fd1'], ['Deep', '#8a4fd6']];
export const FOURTH = [['Go for it', '#c93a22', '#fff'], ['Kick', '#ffdf3d', '#14213a'], ['Punt', '#9fb0cf', '#14213a']];
const COLUMNS = 32, ROWS = 4, ORDINAL = ['', '1st', '2nd', '3rd', '4th'];
const { abs, max, min, round } = Math;

const el = (tag, text, cls) => { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; };
const percent = p => p >= .995 ? '100%' : `${round(p * 100)}%`;
export const signed = v => v.toFixed(2).replace('-', '\u2212');

function fit(canvas, height) {
  const width = canvas.clientWidth, ratio = min(devicePixelRatio || 1, 2);
  if (!width) return null;
  if (canvas.width !== round(width * ratio) || canvas.height !== round(height * ratio)) { canvas.width = round(width * ratio); canvas.height = round(height * ratio); }
  const g = canvas.getContext('2d');
  g.setTransform(ratio, 0, 0, ratio, 0, 0); g.clearRect(0, 0, width, height);
  return { g, width };
}

// Inputs at the top, then both hidden layers, unit by unit. The calls below are the output.
export function drawNetwork(canvas, brain, spot, decision, reveal = 1) {
  const H = 212, box = fit(canvas, H);
  if (!box) return;
  const { g, width } = box, step = width / COLUMNS, r = min(4, step * .36);
  const tops = [62, 146], unit = (layer, i) => [(i % COLUMNS + .5) * step, tops[layer] + (i / COLUMNS | 0) * 11 + 6];
  const inputs = [`${ORDINAL[spot.down]} down`, `${spot.toGo} to go`, `${spot.yardsToGoal} to the goal line`];
  const at = [width * .15, width * .43, width * .78], owners = [0, 0, 0, 0, 1, 1, 1, 2, 2, 1, 2];
  const [first, second] = decision.hidden, layers = brain.agent;
  const shown = [min(1, reveal * 3), min(1, max(0, reveal * 3 - 1)), min(1, max(0, reveal * 3 - 2))];

  // The strongest signals between layers: activity times weight.
  const strongest = (count, rows, columns, signal) => {
    const all = [];
    for (let a = 0; a < rows; a++) for (let b = 0; b < columns; b++) { const s = signal(a, b); if (abs(s) > .02) all.push([s, a, b]); }
    return all.sort((p, q) => abs(q[0]) - abs(p[0])).slice(0, count);
  };
  const wire = (x0, y0, x1, y1, s, top, alpha) => {
    g.strokeStyle = s > 0 ? '#c93a22' : '#5b7fd1'; g.globalAlpha = alpha * (.12 + .5 * abs(s) / top); g.lineWidth = 1;
    g.beginPath(); g.moveTo(x0, y0); g.bezierCurveTo(x0, (y0 + y1) / 2, x1, (y0 + y1) / 2, x1, y1); g.stroke();
  };
  const x = decision.features, pick = favorite(decision.mix);
  const { into, across, out } = decision.wires ??= {
    into: strongest(44, 128, 11, (a, b) => layers[0].weight[a * 11 + b] * x[b]),
    across: strongest(60, 128, 128, (a, b) => layers[1].weight[a * 128 + b] * first[b]),
    out: strongest(26, 128, 1, a => layers[2].weight[pick * 128 + a] * second[a]),
  };
  for (const [s, a, b] of into) wire(at[owners[b]], 30, ...unit(0, a), s, abs(into[0][0]), shown[0]);
  for (const [s, a, b] of across) wire(unit(0, b)[0], tops[0] + 46, unit(1, a)[0], tops[1], s, abs(across[0][0]), shown[1]);
  for (const [s, a] of out) wire(unit(1, a)[0], tops[1] + 46, width / 2, H, s, abs(out[0][0]), shown[2]);
  g.globalAlpha = 1;

  g.textAlign = 'center'; g.textBaseline = 'middle'; g.font = '600 15px Barlow, sans-serif';
  inputs.forEach((text, i) => {
    const w = g.measureText(text).width + 20;
    g.fillStyle = '#1f3568'; g.beginPath(); g.roundRect(at[i] - w / 2, 2, w, 28, 4); g.fill();
    g.fillStyle = '#fff'; g.fillText(text, at[i], 17);
  });
  [first, second].forEach((values, layer) => {
    const top = max(...values);
    values.forEach((v, i) => {
      const [cx, cy] = unit(layer, i), lit = max(0, v) / top * shown[layer];
      g.fillStyle = '#d5dae3'; g.beginPath(); g.arc(cx, cy, r * .72, 0, 7); g.fill();
      if (lit > .03) { g.globalAlpha = .25 + .75 * lit; g.fillStyle = '#c93a22'; g.beginPath(); g.arc(cx, cy, r * (.72 + .5 * lit), 0, 7); g.fill(); g.globalAlpha = 1; }
    });
  });
}

// Two bars: how often the network and real coaches make each choice.
export function drawChoice(home, spot, decision) {
  const fourth = spot.down === 4, names = fourth ? FOURTH : PLAYS;
  home.replaceChildren(...[['Network', decision.mix], ['NFL coaches', decision.coaches]].map(([who, p]) => {
    const row = el('div', undefined, 'vote'), bar = el('div', undefined, 'bar');
    (fourth ? choices(p) : p.slice(0, 3)).forEach((share, i) => {
      if (share < .015) return;
      const part = el('span');
      part.style.cssText = `flex:${share};background:${names[i][1]};color:${names[i][2] || '#fff'}`; part.title = `${names[i][0]} ${percent(share)}`;
      bar.append(part);
    });
    row.append(el('b', who), bar);
    return row;
  }));
  fitLabels(home);
}

// Name and share where they fit, then the share alone, then nothing.
export function fitLabels(home) {
  for (const part of home.querySelectorAll('.bar span')) for (const text of [part.title, part.title.split(' ').pop(), '']) {
    part.textContent = text;
    if (part.scrollWidth <= part.clientWidth) break;
  }
}

const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
export const MAP_ROWS = 10;

// Every fourth down at once. Each cell blends the three choices by how often they are made.
export function paintMap(brain, who) {
  const image = document.createElement('canvas'); image.width = 99; image.height = MAP_ROWS;
  const g = image.getContext('2d'), data = g.createImageData(99, MAP_ROWS), inks = FOURTH.map(f => rgb(f[1]));
  for (let row = 0; row < MAP_ROWS; row++) for (let i = 0; i < 99; i++) {
    const yardsToGoal = 99 - i, toGo = row + 1, o = (row * 99 + i) * 4;
    if (toGo > yardsToGoal) continue;
    const p = choices(brain.decide({ down: 4, toGo, yardsToGoal })[who]);
    for (let k = 0; k < 3; k++) data.data[o + k] = inks.reduce((sum, ink, n) => sum + ink[k] * p[n], 0);
    data.data[o + 3] = 255;
  }
  g.putImageData(data, 0, 0);
  return image;
}

export function drawMap(canvas, image, spot) {
  const H = 104, box = fit(canvas, H);
  if (!box) return;
  const { g, width } = box;
  g.imageSmoothingEnabled = false; g.drawImage(image, 0, 0, width, H);
  g.fillStyle = 'rgba(255,255,255,.55)'; g.fillRect(width / 2 - .5, 0, 1, H);
  if (!spot || spot.down !== 4) return;
  const x = (99.5 - spot.yardsToGoal) / 99 * width, y = (min(spot.toGo, MAP_ROWS) - .5) / MAP_ROWS * H;
  g.lineWidth = 5; g.strokeStyle = '#14213a'; g.beginPath(); g.arc(x, y, 6, 0, 7); g.stroke();
  g.lineWidth = 2.5; g.strokeStyle = '#fff'; g.stroke();
}

// One or two sentences on what drove the decision, all of it read off the network.
export function explain(brain, spot, d) {
  const name = ['a run', 'a short pass', 'a deep pass', 'a field goal', 'a punt'];
  if (spot.down === 4) {
    const kind = favorite(choices(d.mix)), go = max(d.q[0], d.q[1], d.q[2]), worth = [go, d.q[3], d.q[4]];
    const said = ['Going for it', 'A field goal try', 'A punt'], next = [0, 1, 2].filter(k => k !== kind).sort((a, b) => worth[b] - worth[a])[0];
    let text = `${said[kind]} is worth ${signed(worth[kind])} points here, against ${signed(worth[next])} for ${['going for it', 'a field goal', 'a punt'][next]}.`;
    if (worth[kind] < worth[next]) text = `${said[next]} looks worth more, but the network leans toward what coaches do unless the gap is large.`;
    for (let toGo = spot.toGo + 1; toGo <= min(20, spot.yardsToGoal); toGo++) {
      const other = favorite(choices(brain.decide({ ...spot, toGo }).mix));
      if (other !== kind) return `${text} At 4th and ${toGo} it would ${['go for it', 'kick', 'punt'][other]}.`;
    }
    return text;
  }
  const best = favorite(d.q), usual = favorite(d.mix);
  return best === usual ? `${name[best][0].toUpperCase()}${name[best].slice(1)} is worth the most here: ${signed(d.q[best])} points.`
    : `${name[best][0].toUpperCase()}${name[best].slice(1)} is worth the most, but the network calls ${name[usual]} more often. It pays a small penalty for straying from what coaches call.`;
}
