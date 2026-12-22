import { buildPlay, CALLS, describe, RESULT, situation, SNAP } from './plays.js';
import { loadModel } from './player.js';
import { CAMERAS, Stage } from './scene.js';
import { loadStadium } from './stadium.js';

const $ = id => document.getElementById(id);
const el = (tag, text, cls) => { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; };
const REVEAL = 1.15;                // seconds into the huddle when the call is marked
const POLICIES = {
  agent: { name: 'New agent', title: 'What the agent sees', unit: 'Expected points' },
  original: { name: 'First agent', title: 'What the first agent saw', unit: 'Its own reward units' },
  coaches: { name: 'NFL coaches', title: 'What coaches call here', unit: 'Share of calls' },
};
const ENDS = [['td', 'Touchdown', ['touchdown']], ['fg', 'Field goal', ['field goal']], ['punt', 'Punt', ['punt', 'punt returned for a touchdown']], ['lost', 'Lost the ball', null]];
const percent = p => p >= .995 ? '100%' : p < .005 ? '0%' : `${Math.round(p * 100)}%`;
const signed = v => v.toFixed(2).replace('-', '\u2212');

let motion = {};
const state = { row: 0, policy: 'agent', index: 0, time: 0, playing: false, speed: 1, plays: [], marked: null };
let replay, stage, dirty = true, previous = 0;

const drive = () => replay.drives[state.row][state.policy];
const current = () => drive().plays[state.index];

function fail(message) { $('fail').textContent = message; $('fail').hidden = false; }

function choices(id, options, active, pick) {
  const box = $(id);
  for (const [value, label] of options) {
    const b = el('button', label);
    b.setAttribute('aria-pressed', value === active);
    b.onclick = () => { for (const o of box.children) o.setAttribute('aria-pressed', o === b); pick(value); };
    box.append(b);
  }
}

function openDrive(row, policy) {
  Object.assign(state, { row, policy, index: 0, time: 0 });
  const d = drive();
  state.plays = d.plays.map((p, i) => buildPlay(p, d.seed + i, motion[`${row}.${policy}.${i}`]));
  for (const b of $('drives').querySelectorAll('button')) b.setAttribute('aria-pressed', b.dataset.key === `${row}${policy}`);
  $('chips').replaceChildren(...d.plays.map((p, i) => {
    const li = el('li'), b = el('button'), s = situation(p);
    b.append(el('i'), el('span', s.down), el('strong', p.action > 2 ? CALLS[p.action] : p.turnover ? (p.turnover === 'fumble' ? 'Fumble' : 'Intercepted') : `${CALLS[p.action].split(' ')[0]} ${p.yards > 0 ? '+' : ''}${Math.min(p.yards, p.yardsToGoal)}`.replace('-', '\u2212')));
    b.onclick = () => openPlay(i);
    li.append(b);
    return li;
  }));
  openPlay(0);
}

function openPlay(i, time = 0) {
  state.index = i; state.time = time; state.marked = null;
  const p = current(), s = situation(p);
  if (stage) stage.scored = i === drive().plays.length - 1 && /^(touchdown|field goal)$/.test(drive().result);
  $('down').textContent = s.down; $('spot').textContent = `Ball on ${s.where}`;
  [...$('chips').children].forEach((li, n) => {
    const b = li.firstChild;
    n === i ? b.setAttribute('aria-current', 'step') : b.removeAttribute('aria-current');
    if (n === i) $('chips').scrollLeft = li.offsetLeft - 60;
    b.firstChild.style.width = n < i ? '100%' : '0';
  });
  const policy = POLICIES[state.policy], values = p.q || p.mix;
  $('sheetTitle').textContent = policy.title;
  $('unit').textContent = policy.unit;
  const low = Math.min(0, ...values), span = Math.max(0, ...values) - low, zero = -low / span * 100;
  $('q').className = state.policy === 'agent' ? 'q mixed' : 'q';
  $('q').replaceChildren(...values.map((v, a) => {
    const li = el('li'), track = el('div'), bar = el('i'), w = Math.abs(v) / span * 100;
    bar.style.left = `${v < 0 ? zero - w : zero}%`; bar.style.width = `${w}%`;
    track.append(bar);
    li.append(el('span', CALLS[a]), track, el('b', p.q ? signed(v) : percent(v)));
    if (state.policy === 'agent') li.append(el('small', percent(p.mix[a])));
    return li;
  }));
  dirty = true;
}

function why(p) {
  const call = CALLS[p.action].toLowerCase();
  if (state.policy === 'coaches') return `Coaches call a ${call} ${percent(p.mix[p.action])} of the time in this spot.`;
  const best = p.q.indexOf(Math.max(...p.q));
  if (state.policy === 'original') return 'The first agent always takes its highest number. It never learned to kick or punt.';
  return best === p.action ? `The ${call} is worth the most here. The agent calls it ${percent(p.mix[p.action])} of the time.`
    : `The ${CALLS[best].toLowerCase()} is worth more, but the agent mixes its calls and picks a ${call} ${percent(p.mix[p.action])} of the time.`;
}

function paint() {
  const p = current(), play = state.plays[state.index], d = drive();
  const mark = state.time < REVEAL ? 0 : state.time < play.whistle ? 1 : 2;
  if (mark !== state.marked) {
    state.marked = mark;
    [...$('q').children].forEach((li, a) => li.classList.toggle('pick', mark > 0 && a === p.action));
    $('why').textContent = mark ? why(p) : '';
    $('call').textContent = mark === 1 ? CALLS[p.action] : mark ? describe(p, state.index === d.plays.length - 1, d.result) : '';
    $('call').classList.toggle('on', mark > 0);
    board(p, play, mark, state.index === d.plays.length - 1, d.result);
  }
  $('chips').children[state.index].firstChild.firstChild.style.width = `${Math.min(100, state.time / play.duration * 100)}%`;
  stage.show(play, state.time);
}

// The video board shows the down, then the call, then how the play ended.
function board(p, play, mark, last, result) {
  const s = situation(p), score = mark === 2 && last && /^(touchdown|field goal)$/.test(result);
  if (score) stage.stadium.show(result === 'touchdown' ? 'Touchdown' : 'Field goal', describe(p, last, result).split(',')[0], true);
  else stage.stadium.show(s.down, mark === 0 ? `Ball on ${s.where}` : mark === 1 ? CALLS[p.action] : describe(p, last, result));
}

function setPlaying(on) {
  state.playing = on;
  const ended = state.index === state.plays.length - 1 && state.time >= state.plays[state.index].duration;
  $('play').textContent = on ? 'Pause' : ended ? 'Replay' : 'Play';
}

function toggle() {
  if (!state.playing && state.index === state.plays.length - 1 && state.time >= state.plays[state.index].duration) openPlay(0);
  setPlaying(!state.playing);
}

function advance(seconds) {
  state.time += seconds;
  const play = state.plays[state.index];
  if (state.time >= play.duration) {
    if (state.index < state.plays.length - 1) openPlay(state.index + 1);
    else { state.time = play.duration; setPlaying(false); }
  }
}

function tick(now) {
  const passed = Math.min(.1, (now - previous) / 1000); previous = now;
  if (state.playing) { advance(passed * state.speed); dirty = true; }
  if (dirty) { dirty = false; paint(); }
  requestAnimationFrame(tick);
}

function resize() {
  const box = $('view').getBoundingClientRect();
  if (box.width && box.height) stage.resize(box.width, box.height, Math.min(devicePixelRatio, 2));
  dirty = true;
}

function summary() {
  $('recordTitle').textContent = `Over ${replay.summary.agent.drives.toLocaleString('en-US')} drives each`;
  $('record').replaceChildren(...Object.entries(replay.summary).map(([key, s]) => {
    const row = el('div', undefined, 'split'), bar = el('div', undefined, 'bar'), head = el('div', undefined, 'line');
    let left = s.drives;
    for (const [cls, , names] of ENDS) {
      const n = names ? names.reduce((t, r) => t + (s.results[r] || 0), 0) : left;
      left -= n;
      if (!n) continue;
      const part = el('span', `${Math.round(n / s.drives * 100)}%`, cls); part.style.flex = n; bar.append(part);
    }
    head.append(el('span', POLICIES[key].name), el('b', `${signed(s.value)} net points per drive`));
    row.append(head, bar);
    return row;
  }));
  $('keys').replaceChildren(...ENDS.map(([cls, label]) => { const k = el('span'); k.append(el('i', undefined, cls), label); return k; }));
}

async function start() {
  const read = async file => { const r = await fetch(file); if (!r.ok) throw new Error(`${file} did not load`); return r.json(); };
  [replay, motion] = await Promise.all([read('./drives.json'), read('./motion.json')]);
  // Field and jersey numbers are drawn once, so wait briefly for the typeface.
  await Promise.race([document.fonts.load('700 40px "Barlow Condensed"'), new Promise(r => setTimeout(r, 1500))]).catch(() => {});

  $('policies').replaceChildren(...Object.values(POLICIES).map(p => { const th = el('th', p.name); th.scope = 'col'; return th; }));
  $('drives').replaceChildren(...replay.drives.map((set, row) => {
    const tr = el('tr');
    for (const policy of Object.keys(POLICIES)) {
      const td = el('td'), b = el('button', RESULT[set[policy].result]);
      b.dataset.key = `${row}${policy}`;
      b.onclick = () => { openDrive(row, policy); setPlaying(true); };
      td.append(b); tr.append(td);
    }
    return tr;
  }));
  summary();
  const [model, bowl] = await Promise.all([loadModel('./player.glb'), loadStadium('./stadium.glb')]);
  try { stage = new Stage($('view'), model, bowl); }
  catch { fail('This browser could not start WebGL, which the 3D view needs. Try a current version of Chrome, Firefox or Safari.'); return; }

  choices('speed', [[.5, '0.5\u00d7'], [1, '1\u00d7'], [2, '2\u00d7']], 1, v => { state.speed = v; });
  choices('camera', Object.entries(CAMERAS).map(([k, c]) => [k, c.label]), 'behind', v => { stage.setCamera(v); dirty = true; });
  $('play').onclick = toggle;
  $('next').onclick = () => openPlay((state.index + 1) % state.plays.length);
  addEventListener('keydown', e => {
    if (e.target.closest?.('button,a') && e.key === ' ') return;
    if (e.key === ' ') { e.preventDefault(); toggle(); }
    else if (e.key === 'ArrowRight' && state.index < state.plays.length - 1) openPlay(state.index + 1);
    else if (e.key === 'ArrowLeft') openPlay(state.time > SNAP ? state.index : Math.max(0, state.index - 1));
  });
  const view = $('view');
  let drag = null;
  view.onpointerdown = e => { drag = [e.clientX, e.clientY]; view.setPointerCapture(e.pointerId); };
  view.onpointermove = e => { if (drag) { stage.orbit(e.clientX - drag[0], e.clientY - drag[1]); drag = [e.clientX, e.clientY]; dirty = true; } };
  view.onpointerup = view.onpointercancel = () => { drag = null; };

  const film = new URLSearchParams(location.search).has('film'), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  stage.sky.still = film || calm;
  document.body.classList.toggle('film', film);
  new ResizeObserver(resize).observe(view);
  resize();
  openDrive(0, 'agent');
  // tools/record_gif.py and tests step the clock through this handle.
  window.replay = {
    state, stage, plays: () => state.plays, openDrive,
    seek(index, time, camera) { setPlaying(false); if (camera) stage.setCamera(camera); if (index !== state.index) openPlay(index); state.time = time; dirty = false; paint(); },
  };
  if (!film) {
    setPlaying(!calm);
    requestAnimationFrame(now => { previous = now; tick(now); });
  }
}

start().catch(error => { console.error(error); fail('The replay data did not load. If you opened this file directly, serve the folder first: python -m http.server --directory docs'); });
