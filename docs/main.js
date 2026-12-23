import { Brain, draw, favorite } from './network.js';
import { drawChoice, drawMap, drawNetwork, explain, fitLabels, MAP_ROWS, paintMap, signed } from './panel.js';
import { buildPlay, CALLS, describe, RESULT, situation, SNAP } from './plays.js';
import { loadModel } from './player.js';
import { CAMERAS, Stage } from './scene.js';
import { loadStadium } from './stadium.js';

const $ = id => document.getElementById(id);
const el = (tag, text, cls) => { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; };
const REVEAL = 1.15;                // seconds into the huddle when the call is marked
const READY = 2.2;                  // the moment before the snap, shown while you set up a down
const GAMBLE = 3;                   // where the page opens: 4th and 2, and coaches would punt
const NAMES = { agent: 'New agent', original: 'First agent', coaches: 'NFL coaches' };
const DOWNS = ['1st', '2nd', '3rd', '4th'];
const ENDS = [['td', 'Touchdown', ['touchdown']], ['fg', 'Field goal', ['field goal']], ['punt', 'Punt', ['punt', 'punt returned for a touchdown']], ['lost', 'Lost the ball', null]];

let motion = {};
const state = { mode: 'watch', row: 0, policy: 'agent', index: 0, time: 0, playing: false, speed: 1, plays: [], marked: null };
// "Make the call": the down you set up, and the one being played, if any.
const yours = { spot: { down: 4, toGo: 1, yardsToGoal: 65 }, set: null, live: null, seed: 1 };
let replay, brain, stage, maps, seen, decision, dirty = true, previous = 0;

const making = () => state.mode === 'make';
const drive = () => replay.drives[state.row][state.policy];
const current = () => making() ? yours.live?.play || yours.spot : drive().plays[state.index];
const showing = () => state.plays[making() ? 0 : state.index];
const ending = () => making() ? yours.live?.result || null : state.index === drive().plays.length - 1 ? drive().result : null;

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
  [...$('chips').children].forEach((li, n) => {
    const b = li.firstChild;
    n === i ? b.setAttribute('aria-current', 'step') : b.removeAttribute('aria-current');
    if (n === i) $('chips').scrollLeft = li.offsetLeft - 60;
    b.firstChild.style.width = n < i ? '100%' : '0';
  });
  read();
}

// Run the network on the situation in front of us and fill in the panel.
function read() {
  const p = current(), s = situation(p);
  decision = brain.decide(p); seen = null;
  if (stage) stage.scored = /^(touchdown|field goal)$/.test(ending());
  $('down').textContent = s.down; $('spot').textContent = `Ball on ${s.where}`;
  drawChoice($('choice'), p, decision);
  const low = Math.min(0, ...decision.q), span = Math.max(0, ...decision.q) - low, zero = -low / span * 100;
  $('q').replaceChildren(...decision.q.map((v, a) => {
    const li = el('li'), row = el('button'), track = el('div'), bar = el('i'), w = Math.abs(v) / span * 100;
    bar.style.left = `${v < 0 ? zero - w : zero}%`; bar.style.width = `${w}%`;
    track.append(bar); row.append(el('span', CALLS[a]), track, el('b', signed(v)));
    row.disabled = !making() || !!yours.live; row.onclick = () => snap(a);
    li.append(row);
    return li;
  }));
  dirty = true;
}

function why(p) {
  const text = explain(brain, p, decision), top = favorite(decision.mix), name = a => `a ${CALLS[a].toLowerCase()}`;
  if (making() && !yours.live) return text;
  if (making() && yours.live.byYou) return p.action === top ? `You called ${name(top)}, and so would the network. ${text}` : `You called ${name(p.action)}. The network's favorite was ${name(top)}.`;
  if (!making() && state.policy !== 'agent') return `${state.policy === 'coaches' ? 'Coaches' : 'The first agent'} called ${name(p.action)}. ${text}`;
  return p.action === top ? text : `${text} It mixes its calls, and this time it drew ${name(p.action)}.`;
}

function paint() {
  const p = current(), play = showing(), idle = making() && !yours.live, end = ending();
  const mark = idle ? 0 : state.time < REVEAL ? 0 : state.time < play.whistle ? 1 : 2;
  if (mark !== state.marked) {
    state.marked = mark;
    const pick = idle ? favorite(decision.mix) : mark ? p.action : -1;
    [...$('q').children].forEach((li, a) => li.classList.toggle('pick', a === pick));
    $('why').textContent = mark || idle ? why(p) : '';
    $('call').textContent = mark === 1 ? CALLS[p.action] : mark ? describe(p, !!end, end) : '';
    $('call').classList.toggle('on', mark > 0);
    board(p, mark, end);
  }
  // The network lights up from its inputs down, then holds.
  const reveal = idle ? 1 : Math.min(1, state.time / REVEAL);
  if (seen !== reveal) { seen = reveal; drawNetwork($('network'), brain, p, decision, reveal); for (const [canvas, image] of maps) drawMap(canvas, image, p); }
  if (!making()) $('chips').children[state.index].firstChild.firstChild.style.width = `${Math.min(100, state.time / play.duration * 100)}%`;
  stage?.show(play, state.time);
}

// The video board shows the down, then the call, then how the play ended.
function board(p, mark, end) {
  if (!stage) return;
  const s = situation(p), score = mark === 2 && /^(touchdown|field goal)$/.test(end);
  if (score) stage.stadium.show(end === 'touchdown' ? 'Touchdown' : 'Field goal', describe(p, true, end).split(',')[0], true);
  else stage.stadium.show(s.down, mark === 0 ? `Ball on ${s.where}` : mark === 1 ? CALLS[p.action] : describe(p, !!end, end));
}

function setPlaying(on) {
  state.playing = on;
  const ended = state.index === state.plays.length - 1 && state.time >= state.plays[state.index].duration;
  $('play').textContent = on ? 'Pause' : ended ? 'Replay' : 'Play';
}

function toggle() {
  if (making()) { if (yours.live) state.playing = !state.playing; else snap(); return; }
  if (!state.playing && state.index === state.plays.length - 1 && state.time >= state.plays[state.index].duration) openPlay(0);
  setPlaying(!state.playing);
}

function advance(seconds) {
  state.time += seconds;
  if (state.time < showing().duration) return;
  if (making()) settle();
  else if (state.index < state.plays.length - 1) openPlay(state.index + 1);
  else { state.time = showing().duration; setPlaying(false); }
}

function setMode(mode) {
  state.mode = mode;
  document.body.classList.toggle('making', mode === 'make');
  for (const b of $('mode').children) b.setAttribute('aria-pressed', b.dataset.mode === mode);
  if (mode === 'make') { yours.live = null; $('last').textContent = ''; setUp(yours.spot); }
  else { openDrive(state.row, state.policy); setPlaying(true); }
}

// Line the teams up for a down without playing it.
function setUp(spot, chosen = true) {
  const yardsToGoal = Math.min(99, Math.max(1, spot.yardsToGoal)), toGo = Math.min(yardsToGoal, Math.max(1, spot.toGo));
  yours.spot = { down: spot.down, toGo, yardsToGoal }; yours.live = null;
  if (chosen) { yours.set = yours.spot; $('last').textContent = ''; }
  $('toGo').max = Math.min(20, yardsToGoal); $('toGo').value = toGo; $('ball').value = 100 - yardsToGoal;
  $('toGoText').textContent = `${toGo} ${toGo === 1 ? 'yard' : 'yards'}`; $('ballText').textContent = situation(yours.spot).where;
  for (const [i, b] of [...$('downs').children].entries()) b.setAttribute('aria-pressed', i + 1 === spot.down);
  Object.assign(state, { index: 0, time: READY, playing: false, marked: null });
  $('snap').disabled = false;
  read();
  state.plays = [buildPlay({ ...yours.spot, action: favorite(decision.mix), yards: 0, good: true, opponentStart: 80 }, 7)];
}

function snap(call) {
  const byYou = call !== undefined;
  if (!making() || yours.live) return;
  yours.live = { ...brain.play(yours.spot, byYou ? call : draw(decision.mix)), byYou };
  Object.assign(state, { index: 0, time: REVEAL, playing: true, marked: null, plays: [buildPlay(yours.live.play, yours.seed++)] });
  $('snap').disabled = true;
  read();
}

// The down is over: move to the next one, or go back to the spot you set up.
function settle() {
  const { play, result, next } = yours.live, text = describe(play, !!result, result);
  setUp(next || yours.set, false);
  $('last').textContent = next ? `${text}.` : `${text}. Drive over, so here is your spot again.`;
}

function tick(now) {
  const passed = Math.min(.1, (now - previous) / 1000); previous = now;
  if (state.playing) { advance(passed * state.speed); dirty = true; }
  if (dirty) { dirty = false; paint(); }
  requestAnimationFrame(tick);
}

function resize() {
  const box = $('view').getBoundingClientRect();
  if (stage && box.width && box.height) stage.resize(box.width, box.height, Math.min(devicePixelRatio, 2));
  fitLabels($('choice'));
  seen = null; dirty = true;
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
    head.append(el('span', NAMES[key]), el('b', `${signed(s.value)} net points per drive`));
    row.append(head, bar);
    return row;
  }));
  $('keys').replaceChildren(...ENDS.map(([cls, label]) => { const k = el('span'); k.append(el('i', undefined, cls), label); return k; }));
}

async function start() {
  const load = async file => { const r = await fetch(file); if (!r.ok) throw new Error(`${file} did not load`); return r.json(); };
  let network;
  [replay, motion, network] = await Promise.all([load('./drives.json'), load('./motion.json'), load('./network.json')]);
  brain = new Brain(network);
  // Field and jersey numbers are drawn once, so wait briefly for the typeface.
  await Promise.race([document.fonts.load('700 40px "Barlow Condensed"'), new Promise(r => setTimeout(r, 1500))]).catch(() => {});

  $('policies').replaceChildren(...Object.values(NAMES).map(name => { const th = el('th', name); th.scope = 'col'; return th; }));
  $('drives').replaceChildren(...replay.drives.map((set, row) => {
    const tr = el('tr');
    for (const policy of Object.keys(NAMES)) {
      const td = el('td'), b = el('button', RESULT[set[policy].result]);
      b.dataset.key = `${row}${policy}`;
      b.onclick = () => { openDrive(row, policy); setPlaying(true); };
      td.append(b); tr.append(td);
    }
    return tr;
  }));
  summary();
  const g = replay.gambles;
  $('gambles').textContent = `The first row is a gamble that paid off. Out of ${replay.summary.agent.drives.toLocaleString('en-US')} drives, the network went for it where coaches punted, after the same calls, ${g.drives} times. It scored on ${g.scored} of those and turned it over on downs on ${g.stopped}.`;
  const rival = replay.defense, names = [['agent', 'This network'], ['first network', 'Trained without it'], ['coaches', 'NFL coaches']];
  const lead = (name, k) => signed(rival[name][k] - rival.coaches[k]), widest = Math.max(...Object.values(rival).flat());
  $('rivalText').textContent = `The first version of this network never faced a defense that adjusts. It beat coaches by ${lead('first network', 0)} points a drive, mostly on deep passes, and an adjusting defense cuts that to ${lead('first network', 1)}. This one trained against that defense and stays ${lead('agent', 1)} ahead.`;
  $('rival').replaceChildren(...names.map(([key, label]) => {
    const row = el('div', undefined, 'duo'); row.append(el('span', label));
    rival[key].forEach((v, k) => { const bar = el('i', undefined, k ? 'tough' : ''); bar.style.width = `${v / widest * 100}%`; row.append(bar, el('b', signed(v))); });
    return row;
  }));
  maps = [[$('mapNetwork'), paintMap(brain, 'mix')], [$('mapCoaches'), paintMap(brain, 'coaches')]];
  for (const [canvas] of maps) canvas.onclick = e => {
    const box = canvas.getBoundingClientRect(), yardsToGoal = 99 - Math.floor((e.clientX - box.left) / box.width * 99);
    const spot = { down: 4, toGo: 1 + Math.floor((e.clientY - box.top) / box.height * MAP_ROWS), yardsToGoal };
    yours.spot = spot; yours.live = null;
    if (making()) setUp(spot); else setMode('make');
  };
  for (const [mode, label] of [['watch', 'Watch a drive'], ['make', 'Make the call']]) {
    const b = el('button', label); b.dataset.mode = mode; b.setAttribute('aria-pressed', mode === 'watch'); b.onclick = () => { if (state.mode !== mode) setMode(mode); }; $('mode').append(b);
  }
  DOWNS.forEach((label, i) => { const b = el('button', label); b.onclick = () => setUp({ ...yours.spot, down: i + 1 }); $('downs').append(b); });
  $('toGo').oninput = e => setUp({ ...yours.spot, toGo: +e.target.value });
  $('ball').oninput = e => setUp({ ...yours.spot, yardsToGoal: 100 - e.target.value });
  $('snap').onclick = () => snap();
  const [model, bowl] = await Promise.all([loadModel('./player.glb'), loadStadium('./stadium.glb')]);
  try { stage = new Stage($('view'), model, bowl); }
  catch { fail('This browser could not start WebGL, which the 3D view needs. Try a current version of Chrome, Firefox or Safari.'); }

  choices('speed', [[.5, '0.5\u00d7'], [1, '1\u00d7'], [2, '2\u00d7']], 1, v => { state.speed = v; });
  choices('camera', Object.entries(CAMERAS).map(([k, c]) => [k, c.label]), 'behind', v => { stage?.setCamera(v); dirty = true; });
  $('play').onclick = toggle;
  $('next').onclick = () => openPlay((state.index + 1) % state.plays.length);
  addEventListener('keydown', e => {
    if (e.target.closest?.('button,a') && e.key === ' ' || e.target.closest?.('input')) return;
    if (e.key === ' ') { e.preventDefault(); toggle(); }
    else if (making()) return;
    else if (e.key === 'ArrowRight' && state.index < state.plays.length - 1) openPlay(state.index + 1);
    else if (e.key === 'ArrowLeft') openPlay(state.time > SNAP ? state.index : Math.max(0, state.index - 1));
  });
  const view = $('view');
  let drag = null;
  view.onpointerdown = e => { drag = [e.clientX, e.clientY]; view.setPointerCapture(e.pointerId); };
  view.onpointermove = e => { if (drag) { stage?.orbit(e.clientX - drag[0], e.clientY - drag[1]); drag = [e.clientX, e.clientY]; dirty = true; } };
  view.onpointerup = view.onpointercancel = () => { drag = null; };

  const film = new URLSearchParams(location.search).has('film'), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (stage) stage.sky.still = film || calm;
  document.body.classList.toggle('film', film);
  new ResizeObserver(resize).observe(view);
  resize();
  openDrive(0, 'agent');
  openPlay(GAMBLE);
  // tools/record_gif.py and tests step the clock through this handle.
  window.replay = {
    state, yours, stage, brain, plays: () => state.plays, openDrive, setMode, setUp, snap,
    seek(index, time, camera) { setPlaying(false); if (camera) stage.setCamera(camera); if (index !== state.index) openPlay(index); state.time = time; dirty = false; paint(); },
  };
  if (!film) {
    setPlaying(!calm);
    requestAnimationFrame(now => { previous = now; tick(now); });
  }
}

start().catch(error => { console.error(error); fail('The replay data did not load. If you opened this file directly, serve the folder first: python -m http.server --directory docs'); });
