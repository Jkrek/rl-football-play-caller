// The trained networks, run in the browser. export_network.py packs them into network.json.
const MAX_TO_GO = 30;
const { abs, exp, floor, log1p, max, min, tanh } = Math;
const STEP = 5, KICKOFF = 75, FREE_KICK = 65;
const RAN = 0, MISSED = 1, CAUGHT = 2, LOST = 3, SCORED = 4, KICKED = 5, PUNTED = 6, CHANGED = 7;
const sigmoid = v => 1 / (1 + exp(-v));

const floats = text => new Float32Array(Uint8Array.from(atob(text), c => c.charCodeAt(0)).buffer);
const silu = v => v / (1 + exp(-v));
const softmax = v => { const top = max(...v), e = v.map(x => exp(x - top)), sum = e.reduce((a, b) => a + b); return e.map(x => x / sum); };

// The eleven numbers every network reads, worked out from the down, distance and field position.
export function features({ down, toGo, yardsToGoal: goal }) {
  const go = min(toGo, MAX_TO_GO);
  return [+(down === 1), +(down === 2), +(down === 3), +(down === 4), go / 10, log1p(go) / 3, +(go <= 2), goal / 100, log1p(goal) / 4.6, +(go >= goal), max(20 - goal, 0) / 20];
}

// Twelve more for the score and the clock. `left` is seconds left in the half, `half` is 0 or 1.
export function pressure({ lead, left, half }) {
  const score = min(27, max(-27, lead)), game = left + 1800 * (1 - half), late = exp(-game / 240), soon = exp(-left / 90), near = tanh(score / 4);
  return [score / 14, near, +(abs(score) <= 3), +(score < 0 && score >= -8), half, left / 1800, soon, late, late * near, late * score / 14, exp(-game / 900) * tanh(score / 7), soon * near];
}
const situation = spot => [...features(spot), ...pressure(spot)];

export class Brain {
  constructor(data) {
    this.data = data;
    for (const name of ['agent', 'coaches', 'chance', 'outcomes'])
      this[name] = data[name].map(({ shape: [rows, columns], weight, bias }) => ({ rows, columns, weight: floats(weight), bias: floats(bias) }));
  }

  // Returns the output and the activity of every hidden unit on the way.
  run(name, input) {
    const layers = this[name], hidden = [];
    let v = input;
    layers.forEach(({ rows, columns, weight, bias }, n) => {
      const next = new Array(rows);
      for (let r = 0; r < rows; r++) {
        let sum = bias[r];
        for (let c = 0; c < columns; c++) sum += weight[r * columns + c] * v[c];
        next[r] = n < layers.length - 1 ? silu(sum) : sum;
      }
      if (n < layers.length - 1) hidden.push(next);
      v = next;
    });
    return { out: v, hidden };
  }

  // The chance of winning with each call, how often the network makes it, and how often coaches do.
  decide(spot) {
    const x = situation(spot), { out, hidden } = this.run('agent', x), q = out.map(sigmoid), coaches = softmax(this.run('coaches', x).out);
    // What one more point is worth right now: a lot late in a close game, little in a rout.
    const best = lead => max(...this.run('agent', situation({ ...spot, lead })).out.map(sigmoid)), at = min(27, max(-27, spot.lead));
    const point = max(this.data.point, (best(at + 4) - best(at - 4)) / 8);
    return { features: x, q, hidden, coaches, ...this.respond(q, coaches, point) };
  }

  // Calls near coaches' that make the most of `q`. A call used more than coaches use it wears out.
  respond(q, coaches, point) {
    const { penalty, wear } = this.data, share = p => { const all = p[0] + p[1] + p[2] + 1e-9; return [p[0] / all, p[1] / all, p[2] / all]; };
    const usual = share(coaches), pull = q.map((v, a) => Math.log(coaches[a] + 1e-9) + v / point / penalty);
    let mix = coaches;
    for (let turn = 0; turn < 16; turn++) {
      const now = share(mix), over = now.map((v, a) => v - usual[a]), crowd = over.map((v, a) => wear[a] * now[a] * min(1, max(0, v / .02)));
      const mean = now.reduce((t, v, a) => t + v * crowd[a], 0);
      const next = softmax(pull.map((v, a) => a < 3 ? v - (wear[a] * max(0, over[a]) + crowd[a] - mean) / penalty : v));
      mix = mix.map((v, a) => .65 * v + .35 * next[a]);
    }
    const now = share(mix), worn = now.reduce((t, v, a) => t + mix[a] * wear[a] * max(0, v - usual[a]), 0) * point;
    return { mix, chance: min(1, max(0, mix.reduce((t, v, a) => t + v * q[a], 0) - worn)) };
  }

  // The chance of winning once the other side has the ball, or once the half is over.
  after(spot, start, lead, left) {
    if (left <= 0 && spot.half) return lead > 0 ? 1 : lead < 0 ? 0 : .5;
    const at = left <= 0 ? { left: 1800, half: 1 } : { left, half: spot.half };
    const theirs = sigmoid(this.run('chance', situation({ down: 1, toGo: min(10, start), yardsToGoal: start, lead: -lead, ...at })).out[0]);
    if (left > 0) return theirs;
    // Halftime. Which side gets the ball next is not part of the setup, so take the average.
    return (theirs + this.decide({ down: 1, toGo: 10, yardsToGoal: KICKOFF, lead, ...at }).chance) / 2;
  }

  seconds({ lead, left, half }, kind, random) {
    const pace = (left <= 120) + (left <= 300) + (left <= 600);
    return draw(this.data.clock[half][pace][lead < 0 ? 0 : lead ? 2 : 1][kind], random) * STEP;
  }

  // Play one down. Returns the play, how it ended the drive (or null), the next situation, and
  // the chance of winning afterwards.
  play(spot, call, random = Math.random) {
    const { kick, punts, puntReturned, turnovers, lowestGain } = this.data, goal = spot.yardsToGoal;
    const play = { ...spot, action: call, yards: 0 };
    const over = (result, kind, start, points = 0) => { const left = max(0, spot.left - this.seconds(spot, kind, random)); return { play, result, next: null, left, chance: this.after(spot, start, spot.lead + points, left) }; };
    // They score, so my side gets the ball back.
    const conceded = result => { const left = max(0, spot.left - this.seconds(spot, SCORED, random)), lead = spot.lead - 7; return { play, result, next: null, left, chance: left ? this.decide({ down: 1, toGo: 10, yardsToGoal: KICKOFF, lead, left, half: spot.half }).chance : this.after(spot, KICKOFF, lead, 0) }; };
    if (call === 3) { play.good = random() < kick[goal]; return play.good ? over('field goal', KICKED, KICKOFF, 3) : over('missed field goal', KICKED, min(80, 93 - goal)); }
    if (call === 4) {
      if (random() < puntReturned[goal]) { play.opponentStart = 0; return conceded('punt returned for a touchdown'); }
      play.opponentStart = punts[goal][floor(random() * 21)]; return over('punt', PUNTED, max(1, play.opponentStart));
    }
    const heads = this.run('outcomes', features(spot)).out, size = heads.length / 3, g = draw(softmax(heads.slice(call * size, (call + 1) * size)), random);
    if (g === size - 1) {
      const [shift, scored, fumble] = turnovers[call][floor(random() * turnovers[call].length)];
      play.opponentStart = min(99, max(1, shift + 100 - goal)); play.turnover = fumble ? 'fumble' : 'interception';
      return scored ? conceded('returned for a touchdown') : over(play.turnover, CHANGED, play.opponentStart);
    }
    const yards = g + lowestGain, after = goal - yards;
    play.yards = min(yards, goal);
    if (after <= 0) return over('touchdown', SCORED, KICKOFF, 7);
    if (after >= 100) return over('safety', CHANGED, FREE_KICK, -2);
    if (yards < spot.toGo && spot.down === 4) return over('turnover on downs', CHANGED, 100 - after);
    const left = spot.left - this.seconds(spot, call === 0 ? RAN : yards < 0 ? LOST : yards === 0 ? MISSED : CAUGHT, random);
    if (left <= 0) return { play, result: 'time ran out', next: null, left: 0, chance: this.after(spot, KICKOFF, spot.lead, 0) };
    const next = { ...spot, left, yardsToGoal: after, ...(yards >= spot.toGo ? { down: 1, toGo: min(10, after) } : { down: spot.down + 1, toGo: min(MAX_TO_GO, after, spot.toGo - yards) }) };
    return { play, result: null, next, left, chance: this.decide(next).chance };
  }
}

export const draw = (p, random = Math.random) => { let left = random(), a = 0; while (a < p.length - 1 && (left -= p[a]) > 0) a++; return a; };

// On fourth down the five calls come down to three choices.
export const choices = p => [p[0] + p[1] + p[2], p[3], p[4]];
export const favorite = p => p.indexOf(max(...p));
