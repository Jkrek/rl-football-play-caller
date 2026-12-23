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
    const d = brain.decide(p), close = (a, b) => a.forEach((v, i) => { checked++; assert.ok(Math.abs(v - b[i]) < .002, `${name} ${JSON.stringify(p)}: ${v} vs ${b[i]}`); });
    if (name === 'agent') { close(d.q, p.q); close(d.mix, p.mix); }
    if (name === 'coaches') close(d.coaches, p.mix);
  }
  assert.ok(checked > 200);
});

test('drives played in the browser end like drives in the Python simulator', () => {
  let seed = 1;
  const random = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const count = {}, drives = 6000;
  for (let i = 0; i < drives; i++) {
    let spot = { down: 1, toGo: 10, yardsToGoal: 75 }, result = null;
    for (let n = 0; n < 40 && !result; n++) { const step = brain.play(spot, draw(brain.decide(spot).mix, random), random); result = step.result; spot = step.next; }
    count[result] = (count[result] || 0) + 1;
  }
  const { results, drives: total } = replay.summary.agent;
  for (const name of ['touchdown', 'field goal', 'punt', 'interception', 'turnover on downs'])
    assert.ok(Math.abs(count[name] / drives - results[name] / total) < .02, `${name}: ${count[name] / drives} vs ${results[name] / total}`);
});

test('what the page says about fourth down holds', () => {
  const pick = (who, toGo, yardsToGoal) => favorite(choices(brain.decide({ down: 4, toGo, yardsToGoal })[who]));
  for (let y = 1; y <= 90; y++) assert.equal(pick('mix', 1, y), 0, `the network should go for it on 4th and 1 from ${y}`);
  for (let y = 62; y < 100; y++) assert.equal(pick('coaches', 1, y), 2, `coaches should punt on 4th and 1 from ${y}`);
});
