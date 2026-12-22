// Run with: node --test docs/plays.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { buildPlay, DT, FALL, HEADING, STRIDE, WRAP, X, Z } from './plays.js';

const replay = JSON.parse(readFileSync(new URL('./drives.json', import.meta.url)));
const motion = JSON.parse(readFileSync(new URL('./motion.json', import.meta.url)));
const recorded = replay.drives.flatMap((set, row) => Object.entries(set).flatMap(([name, d]) => d.plays.map((p, i) => [p, d.seed + i, motion[`${row}.${name}.${i}`]])));
const sweep = [];
for (const action of [0, 1, 2]) for (const turnover of ['fumble', 'interception']) for (const yardsToGoal of [3, 20, 60, 92]) for (const seed of [1, 2, 3])
  if (action || turnover === 'fumble') sweep.push([{ down: 2, toGo: 3, yardsToGoal, action, yards: 0, turnover, opponentStart: 100 - yardsToGoal }, seed]);
for (const good of [true, false]) sweep.push([{ down: 4, toGo: 5, yardsToGoal: 30, action: 3, yards: 0, good }, 1]);
for (const action of [0, 1, 2, 3, 4]) for (const yardsToGoal of [1, 4, 12, 35, 60, 80, 97])
  for (const yards of [-12, -5, -1, 0, 1, 3, 8, 15, 30, 55, 90]) for (const seed of [1, 2, 3])
    if (action < 3 || yards === 0) if (yardsToGoal - yards <= 99) sweep.push([{ down: 1, toGo: Math.min(10, yardsToGoal), yardsToGoal, action, yards }, seed]);

const at = (p, f, i, k) => p.players[(f * 22 + i) * STRIDE + k];

test('the ball carrier goes down on the recorded yard line', () => {
  for (const [play, seed, motion] of [...recorded, ...sweep]) {
    const p = buildPlay(play, seed, motion);
    if (p.tackled === null || play.turnover) continue;
    const x = at(p, Math.ceil(p.whistle / DT), p.tackled, X), spot = 100 - play.yardsToGoal + play.yards;
    assert.ok(Math.abs(x - spot) < .3, `${JSON.stringify(play)} ended at ${x}, expected ${spot}`);
  }
});

test('touchdowns cross the goal line and nothing else does', () => {
  for (const [play, seed, motion] of [...recorded, ...sweep]) {
    if (play.action > 2) continue;
    const p = buildPlay(play, seed, motion), scored = play.yards >= play.yardsToGoal && !play.turnover;
    assert.equal(p.touchdown, scored);
    if (scored) assert.ok(at(p, p.frames - 1, p.lead, X) > 100);
  }
});

test('players stay finite, in the stadium and at human speed', () => {
  let worst = 0;
  for (const [play, seed, motion] of [...recorded, ...sweep]) {
    const p = buildPlay(play, seed, motion);
    for (const v of p.players) assert.ok(Number.isFinite(v));
    for (const v of p.ball) assert.ok(Number.isFinite(v));
    for (let f = 1; f < p.frames; f++) for (let i = 0; i < 22; i++) {
      const v = Math.hypot(at(p, f, i, X) - at(p, f - 1, i, X), at(p, f, i, Z) - at(p, f - 1, i, Z)) / DT;
      worst = Math.max(worst, v);
      assert.ok(v < 14, `player ${i} moved ${v.toFixed(1)} yd/s at ${(f * DT).toFixed(2)}s in ${JSON.stringify(play)} seed ${seed}`);
      assert.ok(Math.abs(at(p, f, i, Z)) < 30 && at(p, f, i, X) > -11 && at(p, f, i, X) < 113);
    }
  }
  console.log(`top speed ${worst.toFixed(1)} yd/s`);
});

test('a defender is there for every recorded tackle', () => {
  for (const [play, seed, motion] of recorded) {
    const p = buildPlay(play, seed, motion);
    if (p.tackled === null) continue;
    const f = Math.ceil(p.whistle / DT);
    const near = Math.min(...p.tacklers.map(i => Math.hypot(at(p, f, i, X) - at(p, f, p.tackled, X), at(p, f, i, Z) - at(p, f, p.tackled, Z))));
    assert.ok(near < 1.6, `nearest tackler ${near.toFixed(1)} yards away in ${JSON.stringify(play)}`);
    assert.ok(at(p, p.frames - 1, p.tackled, FALL) > .9);
  }
});

test('a completed pass meets the catcher in front of his chest', () => {
  for (const [play, seed, motion] of recorded) {
    const p = buildPlay(play, seed, motion);
    if (!p.passer || p.incomplete) continue;
    const f = Math.round(p.passer.caught / DT), i = p.thief ?? p.lead, h = at(p, f, i, HEADING);
    const x = p.passer.meet[0] - at(p, f, i, X), z = p.passer.meet[2] - at(p, f, i, Z);
    const ahead = x * Math.cos(h) + z * Math.sin(h), across = x * Math.sin(h) - z * Math.cos(h);
    assert.ok(ahead > .1 && ahead < .75 && Math.abs(across) < .35, `ball ${ahead.toFixed(2)} ahead and ${across.toFixed(2)} across in ${JSON.stringify(play)}`);
  }
});

test('tacklers wrap up the carrier and go down with him', () => {
  for (const [play, seed, motion] of recorded) {
    const p = buildPlay(play, seed, motion);
    if (p.tackled === null) continue;
    const down = p.tacklers.filter(i => at(p, p.frames - 1, i, WRAP) > .9 && at(p, p.frames - 1, i, FALL) > .9);
    assert.ok(down.length, `nobody made the tackle in ${JSON.stringify(play)}`);
    for (let f = 1; f < p.frames; f++) for (let i = 0; i < 22; i++) assert.ok(Math.abs(at(p, f, i, FALL) - at(p, f - 1, i, FALL)) < .15, `player ${i} snapped to the ground`);
  }
});

test('every pass uses the movement model, and players follow it', () => {
  for (const [play, seed, motion] of recorded) {
    if (play.action !== 1 && play.action !== 2) continue;
    assert.ok(motion, `no motion for ${JSON.stringify(play)}`);
    const p = buildPlay(play, seed, motion), L = 100 - play.yardsToGoal, f = Math.round((p.snap + 1) / DT);
    const flip = Math.sign(at(p, f, 8, Z)) === Math.sign(motion.tracks[8][21]) ? 1 : -1;
    for (const i of [6, 7, 8, 9, 10, 16, 18, 19, 20, 21]) {
      const [x, z] = motion.tracks[i].slice(20, 22);
      assert.ok(Math.hypot(at(p, f, i, X) - L - x, at(p, f, i, Z) * flip - z) < .8, `player ${i} left the model's path`);
    }
  }
});
