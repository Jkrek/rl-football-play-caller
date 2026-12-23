// One backward step of a football game: the chance each side wins, for every down, distance,
// field position and score, from the same tables a little later. game.py drives it.
#include <math.h>
#include <string.h>

enum { DOWNS = 4, GO = 31, GOAL = 100, S = DOWNS * GO * GOAL, CALLS = 5, GAINS = 120, LOW = -20, TURNOVER = 120, BINS = 13 };
enum { LEAD = 27, D = 2 * LEAD + 1 };                       // score differences kept, from -27 to 27
enum { RAN, MISSED, CAUGHT, LOST, SCORED, KICKED, PUNTED, CHANGED, RESULTS };  // how long the clock runs

typedef struct {
    const float *p;          // [S][3][121] result of each call
    const float *fg;         // [100] chance of a made kick
    const float *punt;       // [100][100] where the other team starts
    const float *punt_td;    // [100]
    const float *lost;       // [3][100][100] where they start after a turnover
    const float *lost_td;    // [3][100]
    const float *clock;      // [3][RESULTS][BINS] share of plays using k * 5 seconds, by who leads
    float extra, two;        // conversion rates
    int kickoff, free_kick;  // where the other team starts
} World;

static inline int at(int down, int go, int goal) { return ((down - 1) * GO + go) * GOAL + goal; }
static inline int first(int goal) { return at(1, goal < 10 ? goal : 10, goal); }
static inline int lead(int d) { return d < -LEAD ? 0 : d > LEAD ? D - 1 : d + LEAD; }

// `mine[k]` and `theirs[k]` are win-chance tables [D][S] for the side with the ball, k steps later.
// `coaches` and `policy` are call shares [D][S][5]. With `learn`, policy is improved in place.
void step(const World *w, const float *const *mine, const float *const *theirs, const float *coaches, float *policy,
          int learn, float penalty, const float *wear, float *out, float *q_out) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < D; i++) {
        const int d = i - LEAD;
        const float *clock = w->clock + (d < 0 ? 0 : d == 0 ? 1 : 2) * RESULTS * BINS;
        static __thread float keep[4][S];
        float ahead[4][GOAL + 8], give[RESULTS][GOAL];
        memset(keep, 0, sizeof keep);
        for (int r = 0; r < 4; r++)
            for (int k = 1; k < BINS; k++) {
                const float share = clock[r * BINS + k];
                if (share == 0) continue;
                const float *v = mine[k] + (long)i * S;
                for (int s = 0; s < S; s++) keep[r][s] += share * v[s];
            }
        for (int r = 0; r < 4; r++) for (int g = 1; g < GOAL; g++) ahead[r][GOAL - g] = keep[r][first(g)];
        // My chance once the other side has the ball, by score and spot.
        #define THEIRS(r, score, goal) ({ float sum = 0; for (int k = 1; k < BINS; k++) sum += clock[(r) * BINS + k] * (1 - theirs[k][(long)lead(-(score)) * S + first(goal)]); sum; })
        #define MINE(r, score, goal) ({ float sum = 0; for (int k = 1; k < BINS; k++) sum += clock[(r) * BINS + k] * mine[k][(long)lead(score) * S + first(goal)]; sum; })
        for (int g = 1; g < GOAL; g++) { give[CHANGED][g] = THEIRS(CHANGED, d, g); give[PUNTED][g] = THEIRS(PUNTED, d, g); give[KICKED][g] = THEIRS(KICKED, d, g); }
        const float six = THEIRS(SCORED, d + 6, w->kickoff), seven = THEIRS(SCORED, d + 7, w->kickoff), eight = THEIRS(SCORED, d + 8, w->kickoff);
        const float one = w->extra * seven + (1 - w->extra) * six, two = w->two * eight + (1 - w->two) * six, score = one > two ? one : two;
        const float bad6 = MINE(SCORED, d - 6, w->kickoff), bad7 = MINE(SCORED, d - 7, w->kickoff), bad8 = MINE(SCORED, d - 8, w->kickoff);
        const float bad1 = w->extra * bad7 + (1 - w->extra) * bad6, bad2 = w->two * bad8 + (1 - w->two) * bad6, conceded = bad1 < bad2 ? bad1 : bad2;
        const float safety = THEIRS(CHANGED, d - 2, w->free_kick), three = THEIRS(KICKED, d + 3, w->kickoff);
        float change[3][GOAL], kick[GOAL], punt[GOAL];
        for (int g = 1; g < GOAL; g++) {
            for (int c = 0; c < 3; c++) {
                float sum = w->lost_td[c * GOAL + g] * conceded;
                for (int y = 1; y < GOAL; y++) sum += w->lost[(c * GOAL + g) * GOAL + y] * give[CHANGED][y];
                change[c][g] = sum;
            }
            int miss = 100 - (g + 7); if (miss > 80) miss = 80; if (miss < 1) miss = 1;
            kick[g] = w->fg[g] * three + (1 - w->fg[g]) * give[KICKED][miss];
            float sum = w->punt_td[g] * conceded;
            for (int y = 1; y < GOAL; y++) sum += w->punt[g * GOAL + y] * give[PUNTED][y];
            punt[g] = sum;
        }
        const float *up = mine[1] + (long)lead(d + 4) * S, *down_ = mine[1] + (long)lead(d - 4) * S;
        const float apart = lead(d + 4) - lead(d - 4);

        for (int down = 1; down <= DOWNS; down++) for (int go = 1; go < GO; go++) for (int goal = go; goal < GOAL; goal++) {
            const int s = at(down, go, goal);
            float q[CALLS] = {0, 0, 0, kick[goal], punt[goal]};
            for (int c = 0; c < 3; c++) {
                const float *p = w->p + ((long)s * 3 + c) * (GAINS + 1) - LOW;   // indexed by gain
                float sum = p[TURNOVER + LOW] * change[c][goal], over = 0, back = 0;
                for (int g = goal; g < GAINS + LOW; g++) over += p[g];
                sum += over * score;
                int g = LOW;
                for (; goal - g >= 100; g++) back += p[g];
                sum += back * safety;
                for (; g < go; g++) {
                    const int r = c == 0 ? RAN : g < 0 ? LOST : g == 0 ? MISSED : CAUGHT, ng = goal - g;
                    if (down == 4) { sum += p[g] * give[CHANGED][100 - ng]; continue; }
                    int left = go - g; if (left > GO - 1) left = GO - 1; if (left > ng) left = ng;
                    sum += p[g] * keep[r][at(down + 1, left, ng)];
                }
                const float *f = ahead[c == 0 ? RAN : CAUGHT] + GOAL - goal;
                float line = 0;
                #pragma omp simd reduction(+:line)
                for (int k = go; k < goal; k++) line += p[k] * f[k];
                q[c] = sum + line;
            }
            const long j = (long)i * S + s;
            float slope = (up[s] - down_[s]) / apart;      // what a point is worth right now
            if (slope < .002f) slope = .002f;
            const float *base = coaches + j * CALLS;
            float *mix = policy + j * CALLS;
            const float normal = base[0] + base[1] + base[2] + 1e-9f;
            float usual[3]; for (int c = 0; c < 3; c++) usual[c] = base[c] / normal;
            for (int turn = 0; turn < learn; turn++) {
                const float snap = mix[0] + mix[1] + mix[2] + 1e-9f;
                float z[CALLS], cost[3], mean = 0, top = -1e9f, sum = 0;
                for (int c = 0; c < 3; c++) {
                    const float share = mix[c] / snap, over = share - usual[c];
                    const float ramp = over <= 0 ? 0 : over >= .02f ? 1 : over / .02f, more = wear[c] * share * ramp;
                    cost[c] = (over > 0 ? wear[c] * over : 0) + more; mean += share * more;
                }
                for (int c = 0; c < CALLS; c++) {
                    z[c] = logf(base[c] + 1e-9f) + (q[c] / slope - (c < 3 ? cost[c] - mean : 0)) / penalty;
                    if (z[c] > top) top = z[c];
                }
                for (int c = 0; c < CALLS; c++) sum += z[c] = expf(z[c] - top);
                for (int c = 0; c < CALLS; c++) mix[c] = .75f * mix[c] + .25f * z[c] / sum;
            }
            const float snap = mix[0] + mix[1] + mix[2] + 1e-9f;
            float value = 0;
            for (int c = 0; c < CALLS; c++) {
                const float over = c < 3 ? mix[c] / snap - usual[c] : 0;
                const float worth = q[c] - (over > 0 ? wear[c] * over * slope : 0);
                value += mix[c] * worth;
                if (q_out) q_out[j * CALLS + c] = q[c];
            }
            out[j] = value < 0 ? 0 : value > 1 ? 1 : value;
        }
    }
}

// -- playing games one snap at a time, for training -------------------------------
typedef struct { int half, left, lead, down, go, goal, mine, receives; } Spot;   // `left` in 5-second steps, `lead` for the side with the ball

static inline float roll(unsigned long long *r) { *r ^= *r << 13; *r ^= *r >> 7; *r ^= *r << 17; return (float)((*r >> 11) * (1.0 / 9007199254740992.0)); }
static inline int pick(const float *p, int n, float u) { for (int i = 0; i < n; i++) { u -= p[i]; if (u < 0) return i; } return n - 1; }

static void hand(Spot *g, int goal) { g->mine = !g->mine; g->lead = -g->lead; g->goal = goal < 1 ? 1 : goal > 99 ? 99 : goal; g->go = g->goal < 10 ? g->goal : 10; g->down = 1; }
static int touchdown(const World *w, const unsigned char *two, int half, int left, int lead_, unsigned long long *r) {
    int six = lead_ + 6, i = six < -LEAD ? 0 : six > LEAD ? D - 1 : six + LEAD;
    return two[(half * 361 + left) * D + i] ? 6 + 2 * (roll(r) < w->two) : 6 + (roll(r) < w->extra);
}

// Play one call in each of n games. `done` is 1 when the game ends, and `won` is my result.
void snap(const World *w, const float *clock, const unsigned char *two, int n, Spot *games, const int *call, unsigned char *done, float *won, unsigned long long *seed) {
    for (int i = 0; i < n; i++) {
        Spot *g = games + i;
        unsigned long long *r = seed + i;
        const int c = call[i], goal = g->goal, half = g->half, left = g->left, secs = left * 5;
        int kind = RAN;
        const float *pace = clock + ((half * 4 + (secs <= 120) + (secs <= 300) + (secs <= 600)) * 3 + (g->lead > 0) - (g->lead < 0) + 1) * RESULTS * BINS;
        if (c == 3) {
            kind = KICKED;
            if (roll(r) < w->fg[goal]) { g->lead += 3; hand(g, w->kickoff); } else { int y = 93 - goal; hand(g, y > 80 ? 80 : y); }
        } else if (c == 4) {
            kind = PUNTED;
            if (roll(r) < w->punt_td[goal]) { kind = SCORED; hand(g, 1); g->lead += touchdown(w, two, half, left, g->lead, r); hand(g, w->kickoff); }
            else hand(g, pick(w->punt + goal * GOAL, GOAL, roll(r) * (1 - w->punt_td[goal])));
        } else {
            const int s = at(g->down, g->go, goal), x = pick(w->p + ((long)s * 3 + c) * (GAINS + 1), GAINS + 1, roll(r)), gain = x + LOW, ng = goal - gain;
            if (x == TURNOVER) {
                kind = CHANGED;
                const float td = w->lost_td[c * GOAL + goal];
                if (roll(r) < td) { kind = SCORED; hand(g, 1); g->lead += touchdown(w, two, half, left, g->lead, r); hand(g, w->kickoff); }
                else hand(g, pick(w->lost + (c * GOAL + goal) * GOAL, GOAL, roll(r) * (1 - td)));
            } else if (ng <= 0) { kind = SCORED; g->lead += touchdown(w, two, half, left, g->lead, r); hand(g, w->kickoff); }
            else if (ng >= 100) { kind = CHANGED; g->lead -= 2; hand(g, w->free_kick); }
            else if (gain >= g->go) { kind = c == 0 ? RAN : CAUGHT; g->down = 1; g->goal = ng; g->go = ng < 10 ? ng : 10; }
            else if (g->down == 4) { kind = CHANGED; hand(g, 100 - ng); }
            else { kind = c == 0 ? RAN : gain < 0 ? LOST : gain == 0 ? MISSED : CAUGHT; g->down++; g->goal = ng; g->go -= gain; if (g->go > GO - 1) g->go = GO - 1; if (g->go > ng) g->go = ng; }
        }
        g->left -= pick(pace + kind * BINS, BINS, roll(r));
        done[i] = 0; won[i] = 0;
        if (g->left <= 0) {
            if (half) { const int lead_ = g->mine ? g->lead : -g->lead; done[i] = 1; won[i] = lead_ > 0 ? 1 : lead_ < 0 ? 0 : .5f; }
            else { g->half = 1; g->left = 360; if (g->mine != g->receives) g->lead = -g->lead; g->mine = g->receives; g->down = 1; g->go = 10; g->goal = w->kickoff; }
        }
    }
}

