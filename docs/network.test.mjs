// Run with: node --test docs/network.test.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { Brain, choices, draw, favorite } from './network.js';

const read = name => JSON.parse(readFileSync(new URL(name, import.meta.url)));
const replay = read('./drives.json'), brain = new Brain(read('./network.json'));

test('the browser network gives the same answers as the Python one', () => {
  let checked = 0;
  for (const set of replay.drives) for (const [name, drive] of Object.entries(set)) for (const p of drive.plays) {
    const d = brain.decide(p), close = (a, b, room = .002) => a.forEach((v, i) => { checked++; assert.ok(Math.abs(v - b[i]) < room, `${name} ${JSON.stringify(p)}: ${v} vs ${b[i]}`); });
    if (name === 'agent') { close(d.q, p.q); close(d.mix, p.mix, .02); }
    if (name === 'coaches') close(d.coaches, p.mix);
  }
  assert.ok(checked > 200);
});

test('drives played in the browser end like drives in the Python simulator', () => {
  let seed = 1;
  const random = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const count = {}, drives = 4000, { label, ...start } = replay.contexts[0];
  let before = 0, after = 0;
  for (let i = 0; i < drives; i++) {
    let spot = start, step;
    before += brain.decide(spot).chance;
    do {
      step = brain.play(spot, draw(brain.decide(spot).mix, random), random);
      assert.ok(step.left < spot.left && step.chance >= 0 && step.chance <= 1);
      spot = step.next;
    } while (!step.result);
    after += step.chance;
    count[step.result] = (count[step.result] || 0) + 1;
  }
  for (const [name, n] of Object.entries(replay.ends.results)) assert.ok(Math.abs((count[name] || 0) / drives - n / replay.ends.drives) < .03, `${name}: ${count[name] / drives} vs ${n / replay.ends.drives}`);
  // Chances should even out: on average a drive neither gains nor loses against the forecast.
  assert.ok(Math.abs(before - after) / drives < .02, `forecast ${before / drives}, ended ${after / drives}`);
});

test('score and clock change its mind on fourth down', () => {
  const pick = (who, spot) => favorite(choices(brain.decide(spot)[who]));
  const down10 = { down: 4, toGo: 4, yardsToGoal: 62, lead: -10, left: 360, half: 1 };
  assert.equal(pick('mix', down10), 0, 'down 10 late, it should go for it');
  assert.equal(pick('mix', { ...down10, lead: 0, left: 900, half: 0 }), 2, 'tied early, it should punt');
  assert.equal(pick('mix', { down: 4, toGo: 5, yardsToGoal: 15, lead: -2, left: 5, half: 1 }), 1, 'down two on the last play, it should kick');
  assert.equal(pick('mix', { down: 4, toGo: 5, yardsToGoal: 15, lead: -4, left: 5, half: 1 }), 0, 'down four on the last play, it should not');
});
