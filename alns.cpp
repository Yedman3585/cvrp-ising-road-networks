// ALNS for CVRP with a shared-street penalty, working on customers (no route pool).
//
//   minimise  sum of route lengths (km) + lam * sum_e w_e * C(vehicles using street segment e, 2)
//   s.t.      every customer served once, capacity Q, at most K routes, optional max stops per route.
//
// Input file (text, written by run_classics.py):
//   n K Q nseg lam maxstops
//   w_0 ... w_{nseg-1}                      (km)
//   q_1 ... q_n                             (demands)
//   D[(n+1)x(n+1)]                          (km)
//   for a in 0..n, for b in 0..n, a != b:   m  seg_1 ... seg_m   (street segments of the shortest path a -> b)
//
//   g++ -O2 -o alns alns.cpp ; ./alns data.txt seconds seed
// Output: first line "obj len pen iters", then one line per route (customer ids in visiting order).
#include <bits/stdc++.h>
using namespace std;
typedef vector<int> vi;

struct Inst {
    int n, K, Q, nseg, maxstops;
    double lam;
    vector<double> w;
    vi q;
    vector<vector<double>> D;
    vector<vector<vi>> leg;
};
static Inst I;
static mt19937_64 rng;
static double urand() { return uniform_real_distribution<double>(0.0, 1.0)(rng); }
static int irand(int lo, int hi) { return (int)(lo + (rng() % (unsigned long long)(hi - lo + 1))); }

struct Sol {
    vector<vi> R;
    vi dem;
    vector<vi> cnt;
    vi ld;
    double len = 0, pen = 0;
    void init() {
        R.assign(I.K, {});
        dem.assign(I.K, 0);
        cnt.assign(I.K, vi(I.nseg, 0));
        ld.assign(I.nseg, 0);
        len = pen = 0;
    }
    void leg(int r, int a, int b, int s) {
        for (int e : I.leg[a][b]) {
            if (s > 0) {
                if (cnt[r][e]++ == 0) { pen += I.lam * I.w[e] * ld[e]; ld[e]++; }
            } else {
                if (--cnt[r][e] == 0) { ld[e]--; pen -= I.lam * I.w[e] * ld[e]; }
            }
        }
    }
    int prevOf(int r, int pos) const { return pos == 0 ? 0 : R[r][pos - 1]; }
    int nextOf(int r, int pos) const { return pos == (int)R[r].size() ? 0 : R[r][pos]; }
    bool fits(int r, int c) const {
        if (dem[r] + I.q[c - 1] > I.Q) return false;
        if (I.maxstops > 0 && (int)R[r].size() >= I.maxstops) return false;
        return true;
    }
    double trialInsert(int r, int pos, int c) {
        int a = prevOf(r, pos), b = nextOf(r, pos);
        double p0 = pen;
        leg(r, a, b, -1); leg(r, a, c, +1); leg(r, c, b, +1);
        double dp = pen - p0;
        leg(r, c, b, -1); leg(r, a, c, -1); leg(r, a, b, +1);
        return I.D[a][c] + I.D[c][b] - I.D[a][b] + dp;
    }
    void insert(int r, int pos, int c) {
        int a = prevOf(r, pos), b = nextOf(r, pos);
        leg(r, a, b, -1); leg(r, a, c, +1); leg(r, c, b, +1);
        len += I.D[a][c] + I.D[c][b] - I.D[a][b];
        R[r].insert(R[r].begin() + pos, c);
        dem[r] += I.q[c - 1];
    }
    double trialRemove(int r, int pos) {
        int c = R[r][pos], a = prevOf(r, pos), b = nextOf(r, pos + 1);
        double p0 = pen;
        leg(r, a, c, -1); leg(r, c, b, -1); leg(r, a, b, +1);
        double dp = pen - p0;
        leg(r, a, b, -1); leg(r, c, b, +1); leg(r, a, c, +1);
        return I.D[a][b] - I.D[a][c] - I.D[c][b] + dp;   // change in objective (negative = saving)
    }
    int removeAt(int r, int pos) {
        int c = R[r][pos], a = prevOf(r, pos), b = nextOf(r, pos + 1);
        leg(r, a, c, -1); leg(r, c, b, -1); leg(r, a, b, +1);
        len += I.D[a][b] - I.D[a][c] - I.D[c][b];
        R[r].erase(R[r].begin() + pos);
        dem[r] -= I.q[c - 1];
        return c;
    }
    double obj() const { return len + pen; }
};

static void locate(const Sol& s, vector<pair<int,int>>& where) {
    where.assign(I.n + 1, {-1, -1});
    for (int r = 0; r < I.K; r++)
        for (int p = 0; p < (int)s.R[r].size(); p++) where[s.R[r][p]] = {r, p};
}

// insert customers (in given order) at their cheapest position; noise relative to the mean leg length
static bool recreate(Sol& s, vi todo, double noise, bool byRegret) {
    while (!todo.empty()) {
        int pick = -1; double bestVal = 1e18; int bestR = -1, bestP = -1;
        int limit = byRegret ? (int)todo.size() : 1;
        double bestRegret = -1;
        for (int t = 0; t < limit; t++) {
            int c = todo[t];
            double b1 = 1e18, b2 = 1e18; int br = -1, bp = -1;
            bool emptyDone = false;
            for (int r = 0; r < I.K; r++) {
                if (s.R[r].empty()) { if (emptyDone) continue; emptyDone = true; }
                if (!s.fits(r, c)) continue;
                for (int p = 0; p <= (int)s.R[r].size(); p++) {
                    double v = s.trialInsert(r, p, c);
                    if (noise > 0) v += noise * (2 * urand() - 1);
                    if (v < b1) { b2 = b1; b1 = v; br = r; bp = p; }
                    else if (v < b2) b2 = v;
                }
            }
            if (br < 0) return false;
            double key = byRegret ? (b2 >= 1e17 ? 1e9 : b2 - b1) : -b1;
            if (byRegret) { if (key > bestRegret) { bestRegret = key; pick = t; bestR = br; bestP = bp; } }
            else { pick = t; bestVal = b1; bestR = br; bestP = bp; }
        }
        (void)bestVal;
        s.insert(bestR, bestP, todo[pick]);
        todo.erase(todo.begin() + pick);
    }
    return true;
}

static vi ruin(Sol& s, int q, int kind) {
    vi out;
    vector<pair<int,int>> where;
    locate(s, where);
    vi all;
    for (int c = 1; c <= I.n; c++) all.push_back(c);
    vi pick;
    if (kind == 0) {                                   // random
        shuffle(all.begin(), all.end(), rng);
        pick.assign(all.begin(), all.begin() + q);
    } else if (kind == 1) {                            // related: nearest to a random seed
        int seed = irand(1, I.n);
        vector<pair<double,int>> d;
        for (int c = 1; c <= I.n; c++) d.push_back({I.D[seed][c] * (0.8 + 0.4 * urand()), c});
        sort(d.begin(), d.end());
        for (int i = 0; i < q; i++) pick.push_back(d[i].second);
    } else if (kind == 2) {                            // worst: largest saving when removed
        vector<pair<double,int>> d;
        for (int c = 1; c <= I.n; c++) d.push_back({s.trialRemove(where[c].first, where[c].second) * (0.8 + 0.4 * urand()), c});
        sort(d.begin(), d.end());                      // most negative first
        for (int i = 0; i < q; i++) pick.push_back(d[i].second);
    } else {                                           // whole routes, nearest to a random one
        int c0 = irand(1, I.n);
        int r0 = where[c0].first;
        vector<pair<double,int>> d;
        for (int r = 0; r < I.K; r++) if (!s.R[r].empty() && r != r0) {
            double m = 1e18;
            for (int a : s.R[r0]) for (int b : s.R[r]) m = min(m, I.D[a][b]);
            d.push_back({m, r});
        }
        sort(d.begin(), d.end());
        for (int c : s.R[r0]) pick.push_back(c);
        for (auto& e : d) { if ((int)pick.size() >= q) break; for (int c : s.R[e.second]) pick.push_back(c); }
    }
    // remove in decreasing position order per route so indices stay valid
    locate(s, where);
    vector<pair<int,int>> pos;
    for (int c : pick) pos.push_back(where[c]);
    sort(pos.begin(), pos.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first < b.first : a.second > b.second; });
    for (auto& pr : pos) out.push_back(s.removeAt(pr.first, pr.second));
    return out;
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: alns data.txt seconds seed\n"); return 1; }
    FILE* f = fopen(argv[1], "r");
    if (!f) { fprintf(stderr, "cannot open data\n"); return 1; }
    double seconds = atof(argv[2]);
    rng.seed(strtoull(argv[3], 0, 10));
    if (fscanf(f, "%d %d %d %d %lf %d", &I.n, &I.K, &I.Q, &I.nseg, &I.lam, &I.maxstops) != 6) return 1;
    I.w.resize(I.nseg);
    for (auto& x : I.w) if (fscanf(f, "%lf", &x) != 1) return 1;
    I.q.resize(I.n);
    for (auto& x : I.q) if (fscanf(f, "%d", &x) != 1) return 1;
    I.D.assign(I.n + 1, vector<double>(I.n + 1, 0));
    for (int a = 0; a <= I.n; a++) for (int b = 0; b <= I.n; b++) if (fscanf(f, "%lf", &I.D[a][b]) != 1) return 1;
    I.leg.assign(I.n + 1, vector<vi>(I.n + 1));
    for (int a = 0; a <= I.n; a++) for (int b = 0; b <= I.n; b++) if (a != b) {
        int m; if (fscanf(f, "%d", &m) != 1) return 1;
        I.leg[a][b].resize(m);
        for (auto& e : I.leg[a][b]) if (fscanf(f, "%d", &e) != 1) return 1;
    }
    fclose(f);

    auto t0 = chrono::steady_clock::now();
    auto elapsed = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };

    Sol cur; cur.init();
    vi order;
    for (int c = 1; c <= I.n; c++) order.push_back(c);
    shuffle(order.begin(), order.end(), rng);
    if (!recreate(cur, order, 0.0, true)) { fprintf(stderr, "no feasible start\n"); return 2; }
    Sol best = cur;
    double bestObj = cur.obj(), curObj = cur.obj();
    double T0 = 0.03 * curObj / log(2.0), T1 = T0 * 1e-3;
    double meanLeg = 0; for (int a = 0; a <= I.n; a++) for (int b = 0; b <= I.n; b++) meanLeg += I.D[a][b];
    meanLeg /= (double)(I.n + 1) * (I.n + 1);
    long long it = 0;
    int qlo = max(2, I.n / 14), qhi = max(qlo + 1, I.n / 4);
    while (true) {
        if ((it & 15) == 0 && elapsed() >= seconds) break;
        it++;
        double T = T0 * pow(T1 / T0, min(1.0, elapsed() / seconds));
        Sol next = cur;
        int kind = (int)(urand() * 4);
        int q = irand(qlo, qhi);
        vi removed = ruin(next, q, kind);
        shuffle(removed.begin(), removed.end(), rng);
        bool regret = urand() < 0.3;
        if (!regret && urand() < 0.4) sort(removed.begin(), removed.end(), [](int a, int b) { return I.q[a - 1] > I.q[b - 1]; });
        double noise = urand() < 0.5 ? 0.0 : 0.02 * meanLeg;
        if (!recreate(next, removed, noise, regret)) continue;
        double v = next.obj();
        if (v < curObj || urand() < exp((curObj - v) / T)) {
            cur = next; curObj = v;
            if (v < bestObj - 1e-9) { best = cur; bestObj = v; }
        }
    }
    int used = 0; for (auto& r : best.R) if (!r.empty()) used++;
    printf("%.6f %.6f %.6f %lld %d\n", best.obj(), best.len, best.pen, it, used);
    for (auto& r : best.R) if (!r.empty()) { for (size_t i = 0; i < r.size(); i++) printf("%d%c", r[i], i + 1 < r.size() ? ' ' : '\n'); }
    return 0;
}
