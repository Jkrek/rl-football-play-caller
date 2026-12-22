// The trained networks, run in the browser. export_network.py packs them into network.json.
const MAX_TO_GO = 30;
const { exp, log1p, max, min } = Math;

const floats = text => new Float32Array(Uint8Array.from(atob(text), c => c.charCodeAt(0)).buffer);
const silu = v => v / (1 + exp(-v));
const softmax = v => { const top = max(...v), e = v.map(x => exp(x - top)), sum = e.reduce((a, b) => a + b); return e.map(x => x / sum); };

// The eleven numbers every network reads, worked out from the down, distance and field position.
export function features({ down, toGo, yardsToGoal: goal }) {
  const go = min(toGo, MAX_TO_GO);
  return [+(down === 1), +(down === 2), +(down === 3), +(down === 4), go / 10, log1p(go) / 3, +(go <= 2), goal / 100, log1p(goal) / 4.6, +(go >= goal), max(20 - goal, 0) / 20];
}

export class Brain {
  constructor(data) {
    this.data = data;
    for (const name of ['agent', 'coaches', 'outcomes'])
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

  // What each call is worth, how often the network makes it, and how often coaches do.
  decide(spot) {
    const x = features(spot), { out: q, hidden } = this.run('agent', x), coaches = softmax(this.run('coaches', x).out);
    return { features: x, q, hidden, coaches, mix: softmax(q.map((v, a) => Math.log(coaches[a] + 1e-9) + v / this.data.penalty)) };
  }

  // Play one down. Returns the play, how it ended the drive (or null), and the next situation.
  play(spot, call, random = Math.random) {
    const { kick, punts, puntReturned, turnovers, lowestGain } = this.data, goal = spot.yardsToGoal;
    const play = { ...spot, action: call, yards: 0 }, over = result => ({ play, result, next: null });
    if (call === 3) { play.good = random() < kick[goal]; return over(play.good ? 'field goal' : 'missed field goal'); }
    if (call === 4) {
      if (random() < puntReturned[goal]) { play.opponentStart = 0; return over('punt returned for a touchdown'); }
      play.opponentStart = punts[goal][Math.floor(random() * 21)]; return over('punt');
    }
    const heads = this.run('outcomes', features(spot)).out, size = heads.length / 3, p = softmax(heads.slice(call * size, (call + 1) * size));
    let left = random(), g = 0;
    while (g < size - 1 && (left -= p[g]) > 0) g++;
    if (g === size - 1) {
      const [shift, scored, fumble] = turnovers[call][Math.floor(random() * turnovers[call].length)];
      play.opponentStart = min(99, max(1, shift + 100 - goal)); play.turnover = fumble ? 'fumble' : 'interception';
      return over(scored ? 'returned for a touchdown' : play.turnover);
    }
    const yards = g + lowestGain, after = goal - yards;
    play.yards = min(yards, goal);
    if (after <= 0) return over('touchdown');
    if (after >= 100) return over('safety');
    if (yards >= spot.toGo) return { play, result: null, next: { down: 1, toGo: min(10, after), yardsToGoal: after } };
    if (spot.down === 4) return over('turnover on downs');
    return { play, result: null, next: { down: spot.down + 1, toGo: min(MAX_TO_GO, after, spot.toGo - yards), yardsToGoal: after } };
  }
}

export const draw = (p, random = Math.random) => { let left = random(), a = 0; while (a < p.length - 1 && (left -= p[a]) > 0) a++; return a; };

// On fourth down the five calls come down to three choices.
export const choices = p => [p[0] + p[1] + p[2], p[3], p[4]];
export const favorite = p => p.indexOf(max(...p));
