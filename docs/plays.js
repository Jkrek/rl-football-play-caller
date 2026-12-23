// Turns one recorded play into 22 moving players and a ball.
//
// The environment decides the call and the gain. Everything here is animation:
// a scripted ball carrier always finishes on the recorded yard line while the
// other players steer around him. On passes, the quarterback, receivers and coverage follow
// paths from the trained movement model (docs/motion.json) until the ball arrives. No Three.js in this file, so Node can test it.
//
// Units are yards. x runs from the offense's goal line (0) to the far one (100),
// z runs across the field and is positive to the offense's right.

export const DT = 1 / 30;
export const SNAP = 2.4;            // seconds of huddle break before the snap
export const AFTER = 1.6;           // seconds shown after the whistle
export const STRIDE = 13;           // values stored per player per frame
export const X = 0, Z = 1, HEADING = 2, PHASE = 3, SPEED = 4,
  CROUCH = 5, BLOCK = 6, FALL = 7, ARMS_UP = 8, THROW = 9, CATCH = 10, BACKWARD = 11, WRAP = 12;
export const CALLS = ['Run', 'Short pass', 'Deep pass', 'Field goal', 'Punt'];
export const NUMBERS = [72, 65, 58, 66, 77, 7, 28, 84, 11, 81, 15, 94, 97, 91, 55, 52, 45, 59, 24, 21, 33, 36];

const RUN = 0, DEEP = 2, FIELD_GOAL = 3, PUNT = 4;
const QB = 5, RB = 6, TE = 7, WX = 8, WZ = 9, SLOT = 10;
const GRAVITY = 10.7;               // yards per second squared
const EDGE = 25.5;
const DOWN = .5;                    // seconds from first contact to the ground

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = t => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
const dist = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);

function random(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Smooth path through [time, x, z] points, holding still at both ends.
function path(points) {
  const slope = (i, k) => {
    if (i === 0 || i === points.length - 1) return 0;
    const a = points[i - 1], b = points[i + 1];
    return (b[k] - a[k]) / (b[0] - a[0]);
  };
  const first = points[0], last = points[points.length - 1];
  return t => {
    if (t <= first[0]) return { x: first[1], z: first[2] };
    if (t >= last[0]) return { x: last[1], z: last[2] };
    let i = 0;
    while (points[i + 1][0] < t) i++;
    const a = points[i], b = points[i + 1], h = b[0] - a[0], s = (t - a[0]) / h;
    const at = k => {
      const end = i + 1 === points.length - 1, begin = i === 0;
      const straight = (b[k] - a[k]) / h;
      const m0 = begin ? straight * 0.4 : slope(i, k), m1 = end ? straight : slope(i + 1, k);
      return (2 * s ** 3 - 3 * s ** 2 + 1) * a[k] + (s ** 3 - 2 * s ** 2 + s) * h * m0
        + (-2 * s ** 3 + 3 * s ** 2) * b[k] + (s ** 3 - s ** 2) * h * m1;
    };
    return { x: at(1), z: at(2) };
  };
}

function lineUp(L, kicking) {
  const deep = x => Math.min(x, 108.5);
  const offense = kicking
    ? [[-.7, -3], [-.7, -1.5], [-.5, 0], [-.7, 1.5], [-.7, 3], [kicking === PUNT ? -4 : -7, kicking === PUNT ? 2 : .5],
       [kicking === PUNT ? -13 : -9.8, kicking === PUNT ? 0 : -2.2], [-.7, 4.5], [-.7, -4.5], [-1.6, 6], [-1.6, -6]]
    : [[-.7, -3.2], [-.7, -1.6], [-.5, 0], [-.7, 1.6], [-.7, 3.2], [-5, 0], [-5.2, 1.9], [-.8, 4.9], [-.6, -19], [-1.2, 18], [-1.2, -9.5]];
  const defense = kicking
    ? [[.8, -2.3], [.8, -.8], [.8, .8], [.8, 2.3], [.9, -3.8], [2.6, 0], [.9, 3.8], [.9, -5.6], [.9, 5.6], [6, -4], [6, 4]]
    : [[.8, -3.9], [.8, -1.1], [.8, 1.1], [.8, 3.9], [4.6, -5], [4.8, .4], [4.6, 5.2], [6, -18.4], [6, 17.4], [12, -8], [12.5, 7]];
  return [...offense.map(([x, z]) => ({ x: Math.max(L + x, -8), z })),
          ...defense.map(([x, z]) => ({ x: deep(L + x), z }))];
}

// Decide who carries the ball, where, and when the whistle blows.
function script(play, L, start, rnd, motion) {
  const { action, yardsToGoal } = play;
  const gain = Math.min(play.yards, yardsToGoal);
  const touchdown = play.yards >= yardsToGoal && action < FIELD_GOAL;
  const end = L + gain;
  const s = { action, gain, touchdown, end, paths: {}, ball: [], tackle: null, reach: null };
  const qb = start[QB];

  if (action === FIELD_GOAL || action === PUNT) {
    const punt = action === PUNT, home = play.opponentStart ?? 80, kicker = start[RB], spot = punt ? { x: L - 12, z: 0 } : { x: L - 7, z: 0 };
    const kick = punt ? 1.7 : 1.35, good = !punt && (play.good ?? yardsToGoal <= 40);
    const landing = punt ? { x: home === 80 ? 104 : Math.max(home, L + 8), z: 6 } : { x: good ? 113 : 103, z: good ? .4 : 3 };
    const range = landing.x - spot.x, flight = punt ? 3.6 : range / 21;
    s.paths[RB] = path(punt ? [[0, kicker.x, 0], [1, kicker.x, 0], [kick, spot.x, 0], [kick + .5, spot.x + 1, 0]]
      : [[0, kicker.x, kicker.z], [.55, kicker.x, kicker.z], [kick, spot.x - .5, -.35], [kick + .6, spot.x + 1, .1]]);
    s.kickAt = kick;
    s.whistle = kick + flight * (good ? .93 : 1);
    s.good = good;
    s.ball = t => {
      if (t < .42) return { x: lerp(L - .3, spot.x, t / .42), y: .5 + Math.sin(t / .42 * Math.PI) * .5 + (punt ? t : 0), z: 0 };
      if (t < kick) return { x: spot.x, y: punt ? 1.1 : .22, z: 0, upright: !punt };
      const f = (t - kick) / flight, u = Math.min(f, 1);
      // A made kick clears the 3.3 yard crossbar and drops behind the goal.
      const lift = good ? 9.5 : punt ? 14 : 7;
      const y = lerp(punt ? 1 : .22, good ? 1.8 : .2, u) + 4 * lift * u * (1 - u);
      return { x: lerp(spot.x, landing.x, u) + Math.max(0, f - 1) * 4, y: Math.max(.2, y), z: lerp(0, landing.z, u), tumble: true };
    };
    s.focus = kick;
    return s;
  }

  const toEndZone = 100 + Math.min(4 + rnd() * 2, 7), lost = play.turnover;
  if (motion) follow(s, motion, L);
  if (lost === 'fumble') return fumble(s, play, L, start, rnd);

  if (action === RUN) {
    const back = start[RB], hole = (rnd() < .5 ? -1 : 1) * (gain > 7 ? 2.4 + rnd() * 3 : .6 + rnd() * 2);
    const give = .75;
    const points = [[0, back.x, back.z], [.22, back.x, back.z], [give, L - 4.2, .55]];
    s.lead = RB;
    s.paths[QB] = path([[0, qb.x, 0], [.5, qb.x, 0], [give, qb.x + .2, -.1], [2.2, qb.x - 1.6, -hole]]);
    if (gain < 0) {
      s.whistle = give + .5 + Math.min(.7, -gain * .12);
      points.push([s.whistle, end, hole * .8]);
    } else {
      const speed = 5.6 + Math.min(2.7, gain * .1), line = 1.45;
      const drift = clamp(hole + (rnd() - .35) * Math.sign(hole) * Math.min(gain, 30) * .7, -EDGE + 2, EDGE - 2);
      const stop = touchdown ? toEndZone : Math.max(end, L + .15);
      points.push([line, L - .6, hole]);
      const last = line + (stop - L + .6) / speed;
      if (gain > 6) points.push([lerp(line, last, .5), lerp(L - .6, stop, .5), lerp(hole, drift, .5) + (rnd() - .5) * 3]);
      points.push([Math.max(last, line + .3), stop, drift]);
      s.whistle = points[points.length - 1][0];
    }
    s.paths[RB] = path(points);
    s.possession = [[0, 'snap'], [.32, QB], [give, RB]];
    s.hole = hole;
    s.finish = { x: points[points.length - 1][1], z: points[points.length - 1][2] };
    s.tackle = touchdown ? null : RB;
    return s;
  }

  // Passing plays. A loss is drawn as a sack and no gain as an incompletion.
  if (gain < 0) {
    const side = rnd() < .5 ? -1 : 1;
    s.lead = QB;
    s.whistle = 2.5 + Math.min(1.2, -gain * .08);
    s.finish = { x: end, z: side * (1 + rnd() * 2) };
    s.paths[QB] = path([[0, qb.x, 0], [.35, qb.x, 0], [1.5, Math.min(L - 6.5, end + 1.5), side * .4], [s.whistle, end, s.finish.z]]);
    s.possession = [[0, 'snap'], [.32, QB]];
    s.tackle = QB;
    return s;
  }

  const picked = lost === 'interception', incomplete = gain === 0 && !touchdown, deep = action === DEEP;
  const wide = rnd() < .5 ? WX : WZ;
  let target, air;
  if (incomplete) { target = deep ? wide : [SLOT, TE, WZ][Math.floor(rnd() * 3)]; air = deep ? 17 + rnd() * 9 : 6 + rnd() * 5; }
  else if (touchdown && yardsToGoal <= 25) { target = yardsToGoal > 8 ? wide : [SLOT, TE][Math.floor(rnd() * 2)]; air = yardsToGoal + 3 + rnd() * 2.5; }
  else if (gain >= 13) { target = wide; air = gain * (touchdown ? .72 : .78 + rnd() * .12); }
  else if (gain >= 4) { target = rnd() < .5 ? SLOT : TE; air = Math.max(2, gain - 1 - rnd() * 3); }
  else { target = RB; air = Math.max(-1, gain - 1.5); }
  air = Math.min(air, 107 - L);
  if (motion) target = motion.target;

  const from = start[target], inward = -Math.sign(from.z || 1);
  const spot = motion ? { x: L + motion.spot[0], z: motion.spot[1] } : { x: L + air, z: target === RB ? 6.5 : clamp(from.z + inward * (target === TE ? 1 + rnd() * 3 : 1.5 + rnd() * 5), -EDGE, EDGE) };
  const release = motion ? s.track(QB, motion.thrown) : { x: L - 6.5, z: .2 };
  const flight = motion ? motion.caught - motion.thrown : .3 + dist(release, spot) / 25;
  const running = (dist(from, spot) + 1) / (target === RB ? 5.5 : 8.1);
  const caught = motion ? motion.caught : Math.max((deep ? 2.5 : 1.8) + flight, running + .35);
  const thrown = caught - flight;
  const stem = lerp(from.x, spot.x, .62);
  const points = [[0, from.x, from.z], [.12, from.x, from.z], [caught * .64, stem, from.z + inward * .4], [caught, spot.x, spot.z]];

  s.lead = target;
  s.picked = picked;
  s.thrown = thrown; s.caught = caught; s.spot = spot; s.incomplete = incomplete;
  if (motion) s.arrive = { [target]: picked ? null : spot };
  // Meet the ball in front of the chest: ahead of a player on the run, toward the passer otherwise.
  const facing = (a, b, seconds) => {
    const run = dist(a, b) / seconds > 2.4, x = run ? b.x - a.x : release.x - b.x, z = run ? b.z - a.z : release.z - b.z, d = Math.hypot(x, z) || 1;
    return { x: x / d, z: z / d };
  };
  const ahead = motion ? facing(s.track(target, caught - .2), s.track(target, caught), .2) : facing({ x: stem, z: from.z + inward * .4 }, spot, caught * .36);
  const high = s.high = deep ? 1.85 : 1.6;
  s.paths[QB] = path([[0, qb.x, 0], [.3, qb.x, 0], [1.15, L - 7.6, .1], [Math.max(1.5, thrown - .15), release.x, release.z], [thrown + .6, release.x + .5, release.z]]);
  s.face = Math.atan2(ahead.z, ahead.x);
  const reach = incomplete ? 1.3 : .46, lead = s.meet = { x: spot.x + ahead.x * reach, z: spot.z + ahead.z * reach };
  const arc = GRAVITY * flight * flight / 8;
  s.ballFlight = t => {
    const u = (t - thrown) / flight;
    if (u <= 1) return { x: lerp(release.x + .3, lead.x, u), y: lerp(2.1, high, u) + 4 * arc * u * (1 - u), z: lerp(release.z, lead.z, u) };
    const after = t - caught, vx = Math.min(6, (lead.x - release.x) / flight * .35);
    const drop = .42, slide = Math.min(after, 1.1);
    const y = after < drop ? high - (high - .2) * (after / drop) ** 2 : .2 + Math.abs(Math.sin((after - drop) * 7)) * .8 * Math.exp(-(after - drop) * 3);
    return { x: lead.x + vx * slide, y, z: lead.z + inward * .4 * slide, tumble: after > drop };
  };

  if (picked) {
    // The defender covering the target gets there first and brings the ball back a little.
    const thief = s.thief = motion ? motion.nearest : { [WX]: 18, [WZ]: 19, [SLOT]: 15, [TE]: 17 }[target], d = start[thief];
    const at = facing(motion ? s.track(thief, caught - .2) : { x: lerp(d.x, spot.x, .6) + 1, z: lerp(d.z, spot.z, .5) }, motion ? s.track(thief, caught) : spot, motion ? .2 : caught * .5);
    s.face = Math.atan2(at.z, at.x);
    const stand = { x: lead.x - at.x * .46, z: lead.z - at.z * .46 };
    if (motion) s.arrive = { [thief]: stand };
    s.whistle = caught + 1.1;
    s.finish = { x: spot.x - 5, z: spot.z + inward * 3 };
    s.paths[thief] = path([[0, d.x, d.z], [caught * .5, lerp(d.x, spot.x, .6) + 1, lerp(d.z, spot.z, .5)], [caught, stand.x, stand.z], [s.whistle, s.finish.x, s.finish.z]]);
    s.possession = [[0, 'snap'], [.32, QB], [thrown, 'air'], [caught, thief]];
    s.tackle = thief;
    s.release = target;
    points[points.length - 1][1] -= 1.2;
  } else if (incomplete) {
    points.push([caught + .8, Math.min(spot.x + 2.4, 109), spot.z + inward * .8]);
    s.whistle = caught + .45;
    s.possession = [[0, 'snap'], [.32, QB], [thrown, 'air']];
    s.finish = spot;
  } else {
    const stop = touchdown ? Math.max(spot.x + .5, toEndZone) : end;
    const wander = clamp(spot.z + (rnd() - .5) * Math.min(12, (stop - spot.x) * .8), -EDGE + 1, EDGE - 1);
    s.whistle = caught + Math.max(touchdown ? .4 : .65, Math.abs(stop - spot.x) / 7);
    // Give the closest defender time to get there.
    if (motion && !touchdown) s.whistle = Math.max(s.whistle, caught + Math.min(...[15, 16, 17, 18, 19, 20, 21].map(i => dist(s.track(i, caught), { x: stop, z: wander }))) / 7.5 + DOWN / 2);
    points.push([s.whistle, stop, wander]);
    s.possession = [[0, 'snap'], [.32, QB], [thrown, 'air'], [caught, target]];
    s.finish = { x: stop, z: wander };
    s.tackle = touchdown ? null : target;
  }
  s.paths[target] = path(points);

  if (motion) { delete s.paths[QB]; return s; }
  // Without the model, everyone else runs a pattern that suits the call.
  const routes = deep
    ? { [WX]: [30, 1], [WZ]: [24, 9], [SLOT]: [15, 7], [TE]: [11, -1], [RB]: [1, -6] }
    : { [WX]: [8, 1], [WZ]: [6, 7], [SLOT]: [6, -4], [TE]: [6, 2], [RB]: [1, -6] };
  for (const [key, [depth, cut]] of Object.entries(routes)) {
    const i = Number(key);
    if (i === target) continue;
    const a = start[i], inside = -Math.sign(a.z || 1), far = Math.min(L + depth, 107), late = i === RB ? 1.1 : .12;
    const t1 = late + Math.max(.6, (far - a.x) * .75 / 7.4), t2 = t1 + Math.max(.5, Math.hypot((far - a.x) * .25, cut) / 6.6);
    s.paths[i] = path([[0, a.x, a.z], [late, a.x, a.z], [t1, lerp(a.x, far, .75), a.z], [t2, far, clamp(a.z + inside * cut, -EDGE, EDGE)],
      [t2 + 2.5, Math.min(far + 3, 108), clamp(a.z + inside * (cut + 3), -EDGE, EDGE)]]);
  }
  return s;
}

// Read the movement model's paths, which hold ten positions a second relative to scrimmage.
function follow(s, motion, L) {
  const tracks = motion.tracks;
  // The league's data stops following the quarterback once he throws, so he stops there too.
  s.leads = (i, t) => tracks[i] !== undefined && t <= (i === QB ? motion.thrown : motion.caught) && !(i === QB && s.lead === QB);
  s.track = (i, t) => {
    const p = tracks[i], n = p.length / 2, at = clamp(t * 10, 0, n - 1), f = Math.min(Math.floor(at), n - 2), u = at - f;
    const here = { x: L + lerp(p[f * 2], p[f * 2 + 2], u), z: lerp(p[f * 2 + 1], p[f * 2 + 3], u) };
    // Close the last few inches so the ball lands in the right hands.
    const aim = s.arrive?.[i];
    if (aim) { const w = ease(t / motion.caught) ** 2; here.x += (aim.x - L - p[n * 2 - 2]) * w; here.z += (aim.z - p[n * 2 - 1]) * w; }
    return here;
  };
}

// A ball carrier or passer loses the ball, and the nearest defender falls on it.
function fumble(s, play, L, start, rnd) {
  const run = play.action === RUN, side = rnd() < .5 ? -1 : 1, who = run ? RB : QB, a = start[who];
  s.lead = s.tackle = who;
  s.finish = { x: run ? L + 1.5 : L - 6.5, z: side * (1 + rnd()) };
  s.whistle = run ? 1.9 : 2.6;
  s.paths[who] = path(run ? [[0, a.x, a.z], [.22, a.x, a.z], [.75, L - 4.2, .55], [1.45, L - .6, s.finish.z], [s.whistle, s.finish.x, s.finish.z]]
    : [[0, a.x, 0], [.35, a.x, 0], [1.5, L - 7, side * .4], [s.whistle, s.finish.x, s.finish.z]]);
  if (run) s.paths[QB] = path([[0, start[QB].x, 0], [.75, start[QB].x + .2, -.1], [2.2, start[QB].x - 1.6, -side * 2]]);
  s.hole = s.finish.z; s.gain = 0;
  const loose = s.whistle - .12;
  s.possession = run ? [[0, 'snap'], [.32, QB], [.75, RB], [loose, 'loose']] : [[0, 'snap'], [.32, QB], [loose, 'loose']];
  s.looseBall = t => {
    const after = t - loose, roll = 1 - Math.exp(-after * 2.4);
    return { x: s.finish.x - 1.9 * roll, y: .2 + Math.abs(Math.cos(after * 6.5)) * 1.1 * Math.exp(-after * 3.2), z: s.finish.z + side * 1.3 * roll, tumble: after < 1 };
  };
  return s;
}

function pickTacklers(s, start, L) {
  if (s.thief) return [s.lead];
  if (s.tackle === null || s.tackle === undefined) return [];
  const sack = s.tackle === QB, stuffed = s.action === RUN && s.gain <= 2;
  const from = i => s.track && i > 14 && !sack ? s.track(i, s.caught) : start[i];
  const pool = sack ? [11, 12, 13, 14] : stuffed ? [12, 13, 16] : [15, 16, 17, 18, 19, 20, 21];
  return pool.map(i => [i, dist(from(i), s.finish)]).sort((a, b) => a[1] - b[1]).slice(0, 2).map(v => v[0]);
}

// A tackle starts with contact. The carrier then slows to a stop on the recorded spot as he
// goes down, so his path gets half of DOWN longer.
function contact(s) {
  if (s.tackle === null || s.tackle === undefined) return null;
  const run = s.paths[s.tackle], end = s.whistle;
  s.whistle += DOWN / 2;
  const slow = s.whistle - DOWN;
  s.paths[s.tackle] = t => run(t < slow ? t : end - Math.max(0, s.whistle - t) ** 2 / (2 * DOWN));
  const a = run(slow - .1), b = run(slow);
  return { time: slow, heading: Math.atan2(b.z - a.z, b.x - a.x), from: [], back: false };
}

// `motion` holds the movement model's version of a pass play, if there is one.
export function buildPlay(play, seed = 1, motion = null) {
  const rnd = random(seed * 7919 + 17), mirror = rnd() < .5 ? -1 : 1;
  const L = 100 - play.yardsToGoal, kicking = play.action >= FIELD_GOAL ? play.action : 0;
  const start = lineUp(L, kicking);
  if (motion) for (const [i, p] of Object.entries(motion.tracks)) start[i] = { x: L + p[0], z: p[1] };
  const s = script(play, L, start, rnd, motion);
  const tacklers = pickTacklers(s, start, L), hit = contact(s);
  const frames = Math.ceil((SNAP + s.whistle + AFTER) / DT) + 1;
  const players = new Float32Array(frames * 22 * STRIDE), ball = new Float32Array(frames * 6);

  const body = start.map((p, i) => ({
    x: p.x, z: p.z, vx: 0, vz: 0, heading: i < 11 ? 0 : Math.PI, phase: rnd() * 6, fall: 0, block: 0, up: 0,
    crouch: i < 5 || (i > 10 && i < 15) || (kicking && i !== QB && i !== RB && i < 20) ? 1 : i === TE ? .8 : i === QB ? .12 : .3,
  }));
  const lined = body.map(b => b.crouch);
  const huddle = start.map((p, i) => i < 11
    ? { x: Math.max(L - 9, -8) + Math.cos(i * .571) * 1.5, z: Math.sin(i * .571) * 1.9 }
    : { x: Math.min(p.x + 2.5 + rnd() * 2, 109), z: p.z * .8 + (rnd() - .5) * 3 });
  // Players who line up wide have already left the huddle.
  huddle.forEach((h, i) => { const d = dist(h, start[i]); if (d > 5.5) { h.x = lerp(start[i].x, h.x, 5.5 / d); h.z = lerp(start[i].z, h.z, 5.5 / d); } });
  const leave = start.map((_, i) => i < 11 ? .15 + rnd() * .25 : rnd() * .5);
  const lead = s.lead, holderAt = t => {
    let h = 'snap';
    for (const [time, who] of s.possession || []) if (t >= time) h = who;
    return h;
  };
  // Blocker -> defender.
  const blocks = kicking ? [] : s.action === RUN
    ? [[0, 11], [1, 12], [3, 13], [4, 14], [2, 16], [TE, 17], [SLOT, 15], [WX, 18], [WZ, 19]]
    : [[0, 11], [1, 12], [3, 13], [4, 14], [2, 13]];
  const covers = { 18: WX, 19: WZ, 15: SLOT, 17: TE, 16: RB };
  const history = [];
  // Run a tackler to the spot where he meets the carrier, on the side he comes from.
  const meet = n => hit.time + n * .16;
  const chase = (i, t, goal, limit) => {
    const n = tacklers.indexOf(i), b = body[i], c = s.paths[s.tackle](meet(n)), left = meet(n) - t;
    if (left > .45 || !hit.from[n]) {
      let a = Math.atan2(b.z - c.z, b.x - c.x);
      // The second man takes another side.
      if (n && hit.from[0] !== undefined) { const apart = Math.atan2(Math.sin(a - hit.from[0]), Math.cos(a - hit.from[0])); if (Math.abs(apart) < 1.5) a = hit.from[0] + (apart < 0 ? -1.5 : 1.5); }
      hit.from[n] = a;
    }
    const gap = n ? .72 : .6;
    goal[i] = { x: c.x + Math.cos(hit.from[n]) * gap, z: c.z + Math.sin(hit.from[n]) * gap };
    const far = dist(b, goal[i]);
    limit[i] = clamp(far / Math.max(left, DT), .8, 9.6);
    goal[i].exact = true;
  };
  let last = null;

  for (let f = 0; f < frames; f++) {
    const time = f * DT, t = time - SNAP, live = t >= 0, over = t >= s.whistle;
    const carrier = lead === undefined ? null : body[lead];
    const before = body.map(b => ({ x: b.x, z: b.z }));

    if (!live) {
      body.forEach((b, i) => {
        const span = i < 11 ? 1.35 : 1.2, u = ease((time - leave[i]) / span), a = huddle[i], e = start[i];
        b.x = lerp(a.x, e.x, u); b.z = lerp(a.z, e.z, u);
        b.crouch = lined[i] * ease((time - leave[i] - span) / .35);
      });
    } else {
      const goal = body.map(() => null), limit = body.map((_, i) => i < 5 || (i > 10 && i < 15) ? 5.4 : 8.2);
      const free = i => !tacklers.includes(i) || t > s.whistle - (s.tackle === QB ? 1.7 : 1.1);

      if (kicking) {
        for (let i = 11; i < 20; i++) { goal[i] = { x: L - 1.2, z: start[i].z * .8 }; limit[i] = 2.2; body[i].up = t > s.kickAt - .3 && t < s.kickAt + .5 ? 1 : 0; }
        for (let i = 0; i < 11; i++) if (i !== QB && i !== RB) { goal[i] = { x: start[i].x + .2, z: start[i].z }; limit[i] = 1; body[i].block = 1; }
        body[QB].crouch = s.action === FIELD_GOAL ? 1 : .2;
      } else if (!over) {
        const anchor = s.action === RUN ? carrier : body[QB];
        // Defenders first, so blockers can react to them.
        for (let i = 11; i < 22; i++) {
          const b = body[i], man = covers[i];
          if (tacklers.includes(i) && t > .5 && !(s.tackle !== QB && s.action !== RUN && t < s.caught - .9)) { chase(i, t, goal, limit); continue; }
          if (i < 15 || s.action === RUN) {
            goal[i] = t < .25 && i > 14 ? { x: b.x, z: b.z } : { x: anchor.x + (s.touchdown && t > 2 ? -1.5 : 0), z: anchor.z };
            if (i > 14 && t < .9) limit[i] = 3;
          } else if (t > (s.thrown || 9) + .45 * ((s.caught || 9) - (s.thrown || 9)) && !(man === lead)) {
            goal[i] = { x: Math.max(s.spot.x, s.finish.x) + 1, z: s.finish.z };
          } else if (man !== undefined && s.paths[man]) {
            const m = s.paths[man](t + .1), side = -Math.sign(m.z || 1);
            goal[i] = { x: m.x + (t < 1 ? Math.max(1.2, 5 - t * 4) : .9), z: m.z + side * 1.1 };
          } else {
            const deepest = Math.max(...[WX, WZ, SLOT, TE].map(r => body[r].x));
            goal[i] = { x: Math.min(Math.max(deepest + 4, start[i].x), 108.5), z: start[i].z };
            limit[i] = 7.4;
          }
        }
        for (const [o, d] of blocks) {
          if (s.paths[o]) continue;
          const a = body[o], b = body[d], away = Math.max(dist(b, anchor), .01);
          goal[o] = { x: b.x + (anchor.x - b.x) / away * .95, z: b.z + (anchor.z - b.z) / away * .95 };
          if (s.action !== RUN) { goal[o].x = Math.min(goal[o].x, L - .6); limit[o] = 4; }
          const touching = dist(a, b) < 1.5;
          a.block += ((touching ? 1 : .3) - a.block) * .2;
          if (touching && !(tacklers.includes(d) && free(d))) {
            limit[d] = s.action === RUN ? .9 : 1.1;
            b.block += (.8 - b.block) * .2;
            if (s.action === RUN && s.gain > 2) { b.x += .5 * DT; b.z += Math.sign(b.z - s.hole || 1) * 1.1 * DT; }
          }
        }
        if (s.action === RUN && t > 2.2) for (const i of [0, 1, 2, 3, 4]) { limit[i] = 4.6; }
      } else if (s.touchdown) {
        body.forEach((b, i) => { if (i < 11 && i !== lead && dist(b, carrier) < 26) { goal[i] = { x: carrier.x - 1.4 - (i % 3) * .8, z: carrier.z + ((i % 5) - 2) * 1.1 }; limit[i] = 5; } });
      }

      // After an interception the receivers turn into tacklers.
      if (s.thief && t > s.caught && !over) for (let i = 6; i < 11; i++) if (!s.paths[i] || i === s.release) { if (tacklers.includes(i)) chase(i, t, goal, limit); else { const b = body[i], far = Math.max(dist(b, s.finish), .01); goal[i] = { x: s.finish.x + (b.x - s.finish.x) / far * 2, z: s.finish.z + (b.z - s.finish.z) / far * 2 }; } }

      body.forEach((b, i) => {
        const moved = !over && s.leads?.(i, t) ? s.track(i, t) : null;
        const scripted = i === s.release && t > s.caught ? null : s.paths[i];
        if (moved) {
          b.vx = lerp(b.vx, (moved.x - b.x) / DT, .5); b.vz = lerp(b.vz, (moved.z - b.z) / DT, .5);
          b.x = moved.x; b.z = moved.z;
        } else if (scripted && !(over && i !== (s.thief ?? lead))) {
          const p = scripted(t);
          b.x = p.x; b.z = p.z;
        } else {
          const g = goal[i];
          let wx = 0, wz = 0;
          if (g) { const dx = g.x - b.x, dz = g.z - b.z, d = Math.hypot(dx, dz); if (d > .05) { const v = Math.min(limit[i], g.exact ? limit[i] : d * 5); wx = dx / d * v; wz = dz / d * v; } }
          const k = 1 - Math.exp(-(over ? 3.2 : 9) * DT);
          b.vx += (wx - b.vx) * k; b.vz += (wz - b.vz) * k;
          b.x += b.vx * DT; b.z += b.vz * DT;
        }
        // From contact on, a tackler hangs on to the carrier.
        const n = hit ? tacklers.indexOf(i) : -1;
        if (n >= 0 && t >= meet(n) && hit.from[n] !== undefined) {
          const c = s.paths[s.tackle](t), gap = n ? .72 : .6, from = before[i], dx = c.x + Math.cos(hit.from[n]) * gap - from.x, dz = c.z + Math.sin(hit.from[n]) * gap - from.z, d = Math.hypot(dx, dz);
          if (d < 1.4 || b.on) { const step = d > .001 ? Math.min(1, 10 * DT / d) : 0; b.on = true; b.x = from.x + dx * step; b.z = from.z + dz * step; b.vx = b.vz = 0; }
        }
        b.crouch += ((kicking && (i === QB || i === RB) ? b.crouch : i < 5 || (i > 10 && i < 15) ? .22 : 0) - b.crouch) * .16;
        if (over) b.block += -b.block * .15;
      });

      // Nobody but a tackler reaches the ball carrier before the whistle.
      const holder = holderAt(t);
      if (typeof holder === 'number' && !over) for (let i = 11; i < 22; i++) {
        if ((tacklers.includes(i) && free(i)) || s.leads?.(i, t)) continue;
        const b = body[i], c = body[holder], d = dist(b, c), keep = s.touchdown ? 2.6 : 1.7;
        if (d < keep) { const px = d > .01 ? (b.x - c.x) / d : 1, pz = d > .01 ? (b.z - c.z) / d : 0; const push = Math.min(keep - d, 5 * DT); b.x += px * push; b.z += pz * push; }
      }
      // Keep bodies apart.
      const led = i => !over && s.leads?.(i, t);
      for (let i = 0; i < 22; i++) for (let j = i + 1; j < 22; j++) {
        const a = body[i], b = body[j], d = dist(a, b), down = [a, b].map((m, k) => m.on || (m.fall > .1 && [i, j][k] === s.tackle)), one = down[0] !== down[1];
        const pile = [i, j].every(k => k === s.tackle || tacklers.includes(k)), room = pile ? .5 : one ? 1.35 : .82;
        if (d >= room || d < .001 || (down[0] && down[1])) continue;
        const fixA = down[0] || !!s.paths[i] && !over && !(i === s.release && t > s.caught) || led(i), fixB = down[1] || !!s.paths[j] && !over || led(j) || (tacklers.includes(j) && i === s.tackle);
        const px = (b.x - a.x) / d, pz = (b.z - a.z) / d, gap = Math.min(room - d, 4 * DT);
        if (!fixA) { const w = fixB ? 1 : .5; a.x -= px * gap * w; a.z -= pz * gap * w; }
        if (!fixB) { const w = fixA ? 1 : .5; b.x += px * gap * w; b.z += pz * gap * w; }
      }
      if (hit) {
        if (t < hit.time) hit.back = hit.from[0] !== undefined && Math.cos(hit.from[0] - hit.heading) > .45;
        body[s.tackle].fall = ease((t - hit.time - .1) / (DOWN - .02));
        tacklers.forEach((i, n) => {
          const b = body[i];
          // Eased, so a man who gets there late joins in instead of snapping into place.
          const toward = (from, to, seconds) => from + clamp(to - from, -DT / seconds, DT / seconds);
          b.wrap = toward(b.wrap || 0, dist(b, body[s.tackle]) < 1.9 ? ease((t - meet(n) + .26) / .26) : 0, .15);
          if (b.on) b.fall = toward(b.fall, ease((t - meet(n) + .04) / (DOWN + .06)), .27);
        });
      }
      if (s.caught) {
        const reach = ease((t - s.caught + .42) / .3) * (1 - ease((t - s.caught - .1) / .35));
        body[s.thief ?? lead].grab = reach;
        if (s.incomplete) for (let i = 15; i < 22; i++) if (dist(body[i], body[lead]) < 2.6) body[i].up = reach;
      }
      if (s.touchdown && over) body.forEach((b, i) => { if (i < 11 && (i === lead || dist(b, carrier) < 9)) b.up = ease((t - s.whistle) / .5) * (i === lead ? 1 : .85); });
      if (s.good && over) for (let i = 0; i < 11; i++) body[i].up = ease((t - s.whistle) / .5);
    }

    // Ball.
    const holder = kicking ? null : holderAt(t);
    let p;
    if (!live) p = { x: L - .1, y: .22, z: 0 };
    else if (kicking) p = s.ball(t);
    else if (holder === 'snap') { const u = t / .32; p = { x: lerp(L - .1, body[QB].x + .35, u), y: lerp(.3, 1.25, u), z: 0 }; }
    else if (holder === 'air') p = s.ballFlight(t);
    else if (holder === 'loose') p = s.looseBall(t);
    else {
      const b = body[holder], h = b.heading, tuck = holder === QB ? .12 : .3;
      p = { x: b.x + Math.cos(h) * .28 - Math.sin(h) * tuck, y: lerp(1.28, .3, b.fall), z: b.z + Math.sin(h) * .28 + Math.cos(h) * tuck, held: h };
    }

    body.forEach((b, i) => {
      const dx = b.x - before[i].x, dz = b.z - before[i].z, v = f ? Math.min(Math.hypot(dx, dz) / DT, 11) : 0;
      let want = i < 11 ? 0 : Math.PI;
      const dropping = i === QB && s.lead !== QB, line = i < 5;
      if (live && !line && !dropping && b.block < .5) {
        if (s.caught && i === (s.thief ?? lead) && Math.abs(t - s.caught + .15) < .3) want = s.face;
        else if (b.wrap > .2) want = Math.atan2(body[s.tackle].z - b.z, body[s.tackle].x - b.x);
        else if (v > 2.4) want = Math.atan2(dz, dx);
        else if (!(over && b.fall)) want = Math.atan2(p.z - b.z, p.x - b.x);
        else want = b.heading;
        // Defensive backs backpedal while the play is still in front of them.
        if (i > 17 && t < 1 && dx > 0) want = Math.PI;
      } else if (!live && v > 1.2 && i < 11) want = Math.atan2(dz, dx);
      const turn = Math.atan2(Math.sin(want - b.heading), Math.cos(want - b.heading));
      if (b.fall < .2) b.heading += clamp(turn, -11 * DT, 11 * DT);
      const forward = dx * Math.cos(b.heading) + dz * Math.sin(b.heading);
      b.shown = lerp(b.shown || 0, v, .35);
      b.back = lerp(b.back || 0, forward < -.35 * Math.hypot(dx, dz) && v > .4 ? 1 : 0, .2);
      // Strides lengthen with speed, so feet stay planted. PHASE counts whole strides.
      b.phase += Math.hypot(dx, dz) / lerp(clamp(1.6 + .28 * b.shown, 1.6, 4.1), 1.3 + .1 * b.shown, b.back);
      const o = (f * 22 + i) * STRIDE;
      players[o + X] = b.x; players[o + Z] = b.z * mirror; players[o + HEADING] = b.heading * mirror;
      players[o + PHASE] = b.phase; players[o + SPEED] = b.shown; players[o + CROUCH] = b.crouch;
      players[o + BLOCK] = live && !over ? b.block : b.block * .5; players[o + FALL] = b.fall; players[o + ARMS_UP] = b.up;
      players[o + THROW] = i === QB && s.thrown ? clamp((t - s.thrown + .62) / 1.15, 0, 1) : 0;
      players[o + CATCH] = b.grab || 0; players[o + BACKWARD] = b.back; players[o + WRAP] = b.wrap || 0;
    });
    let dx = 1, dy = 0, dz = 0;
    if (p.held !== undefined) { dx = Math.cos(p.held); dz = Math.sin(p.held); }
    else if (p.upright) { dx = 0; dy = 1; }
    else if (p.tumble) { dx = Math.cos(t * 11); dy = Math.sin(t * 11); }
    else if (last && live) { const d = Math.hypot(p.x - last.x, p.y - last.y, p.z - last.z); if (d > .02) { dx = (p.x - last.x) / d; dy = (p.y - last.y) / d; dz = (p.z - last.z) / d; } }
    ball.set([p.x, p.y, p.z * mirror, dx, dy, dz * mirror], f * 6);
    last = p;
    history.push(p);
  }

  // Camera subject: the ball, smoothed forwards and backwards so it never lags.
  const focus = new Float32Array(frames * 2), reach = Math.round(.55 / DT);
  for (let f = 0; f < frames; f++) {
    let x = 0, z = 0, n = 0;
    for (let k = -reach; k <= reach; k++) {
      const g = clamp(f + k, 0, frames - 1), w = reach + 1 - Math.abs(k);
      x += Math.min(ball[g * 6], kicking ? L - 4 : 106) * w; z += ball[g * 6 + 2] * w; n += w;
    }
    focus[f * 2] = x / n; focus[f * 2 + 1] = z / n;
  }

  return {
    frames, players, ball, focus, scrimmage: L, firstDown: Math.min(100, L + play.toGo),
    snap: SNAP, whistle: SNAP + s.whistle, duration: (frames - 1) * DT,
    touchdown: s.touchdown, tackled: s.tackle ?? null, tacklers, lead: lead ?? null,
    passer: s.thrown ? { thrown: SNAP + s.thrown, caught: SNAP + s.caught, meet: [s.meet.x, s.high, s.meet.z * mirror] } : null,
    kick: !!kicking, incomplete: !!s.incomplete, sack: s.tackle === QB, fallBack: !!hit?.back, handoff: s.action === RUN && !kicking ? SNAP + .75 : null, loose: s.looseBall ? SNAP + s.possession.at(-1)[0] : null, turnover: play.turnover || null, thief: s.thief ?? null, holderAt: t => kicking ? null : holderAt(t - SNAP),
  };
}

const ORDINAL = ['', '1st', '2nd', '3rd', '4th'];
export const yards = n => `${n} ${Math.abs(n) === 1 ? 'yard' : 'yards'}`;

export function situation(play) {
  const goal = play.toGo >= play.yardsToGoal;
  const own = 100 - play.yardsToGoal;
  const where = play.yardsToGoal === 50 ? 'midfield' : own < 50 ? `own ${own}` : `opponent ${play.yardsToGoal}`;
  return { down: `${ORDINAL[play.down]} and ${goal ? 'goal' : play.toGo}`, where };
}

// Score and clock as a scoreboard would say them.
export const standing = ({ lead }) => lead ? `${lead > 0 ? 'Up' : 'Down'} ${Math.abs(lead)}` : 'Tied';
export function clock({ left, half }) {
  const late = left <= 900, seconds = late ? left : left - 900;
  return `Q${half * 2 + 1 + late} ${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}
export const RESULT = {
  touchdown: 'Touchdown', 'field goal': 'Field goal', 'missed field goal': 'Missed field goal', punt: 'Punt',
  'turnover on downs': 'Turnover on downs', interception: 'Interception', fumble: 'Fumble', safety: 'Safety',
  'returned for a touchdown': 'Turnover returned for a score', 'punt returned for a touchdown': 'Punt returned for a score', 'time ran out': 'Time ran out', 'play limit': 'Still driving',
};

export function describe(play, isLast, result) {
  const gain = Math.min(play.yards, play.yardsToGoal), call = CALLS[play.action];
  if (play.action === FIELD_GOAL) return `${play.yardsToGoal + 18}-yard field goal is ${result === 'field goal' ? 'good' : 'no good'}`;
  if (play.action === PUNT) return play.opponentStart === 80 ? 'Punt, touchback' : 'Punt';
  if (play.turnover) return play.turnover === 'interception' ? `${call} intercepted` : play.action === RUN ? 'Run, fumble lost' : 'Sacked, fumble lost';
  let text = play.action === RUN ? (gain < 0 ? `Run, loss of ${-gain}` : gain ? `Run for ${yards(gain)}` : 'Run, no gain')
    : gain < 0 ? `Sacked, loss of ${-gain}` : gain ? `${call} for ${yards(gain)}` : `${call} incomplete`;
  if (isLast && result !== 'play limit') text += `, ${RESULT[result].toLowerCase()}`;
  else if (gain >= play.toGo) text += ', first down';
  return text;
}
