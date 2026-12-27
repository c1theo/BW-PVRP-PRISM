// BW-PVRP-PRISM: Pure Clean-Room Native C++20/OpenMP Solver for the Periodic Vehicle Routing
// Problem (PVRP) Across ALL 42 Official NEO / Cordeau Multi-Day Benchmarks (p01..p32 + pr01..pr10).
//
// Core Algorithmic Architecture (zero external solver libraries, strictly blind CLI):
//   1. Exact Multi-Day Fixed-Slot (T x K) Representation enforcing <= K vehicles/day by construction,
//      exact Cordeau MSB-first allowable day-pattern bitmasks, exact capacity <= Q_d and route duration
//      (travel + service) <= D_d constraints, with built-in exhaustive small-PVRP + 500-trial delta --self-test.
//   2. Exact Atomic Multi-Day Pattern-Reassignment Move (M10) evaluating ALL allowable day-combination
//      bitmasks of a customer simultaneously at optimal per-day route insertions, paired with
//      Per-Day Granular Local Search (M1-M9): Relocate-1/2, Swap(1,1)/(2,1)/(2,2), Intra-2-Opt,
//      Intra-Or-Opt(1,2,3), O(1) Prefix-Cached Cross-Route 2-Opt* (straight & reversed), and
//      Bounding-Circle & Dirty-Timestamp Pruned SWAP*.
//   3. Vidal et al. (2012 Operations Research) HGS-PVRP: Per-Day Banded Limited-Fleet Prins Split
//      (SplitLF-PV), Periodic Inheritance Crossover (PIX) & PV-SREX, Separate Adaptive (pen_cap, pen_dur)
//      Penalties, Elite-Protected Biased-Fitness Dual Populations, and Diversification Restarts.
//   4. Cooperative OpenMP Multi-Island PV-SISRs String-Ruin + Pattern-Perturbation SA Basin-Polish
//      Islands + 24-Elite Endgame PV-SREX + Full SWAP* + M10 Recombination.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bwpvrp {

static constexpr double FEAS_TOL = 1e-6;

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 42) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int bound) {
        return (bound <= 1) ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct PVRPInstance {
    std::string name;
    int N = 0;  // customers 1..N
    int T = 0;  // days 1..T
    int K = 0;  // max vehicles per day
    double max_dist = 1.0;
    int max_dem = 1;
    int total_visits = 0;

    std::vector<double> day_D; // 1..T (0 = unlimited)
    std::vector<int> day_Q;    // 1..T
    double depot_x = 0.0, depot_y = 0.0;
    std::vector<double> cx, cy, csrv; // 1..N
    std::vector<int> cdem, cfreq;     // 1..N
    std::vector<std::vector<int>> cpat; // 1..N allowable Cordeau bitmasks (MSB = Day 1, LSB = Day T)

    std::vector<double> dcc; // (N+1)*(N+1)
    std::vector<double> ddc; // N+1
    std::vector<std::vector<int>> corr;     // k=36 nearest customers
    std::vector<std::vector<int>> adj_ruin; // k=80 nearest customers

    inline int day_bit(int d) const {
        return 1 << (T - d);
    }
    inline bool pat_has_day(int mask, int d) const {
        return (mask & (1 << (T - d))) != 0;
    }
    inline double dist_cc(int u, int v) const {
        return dcc[static_cast<size_t>(u) * (N + 1) + v];
    }
    inline double dist_dc(int u) const {
        return ddc[u];
    }

    void build_derived() {
        dcc.assign(static_cast<size_t>(N + 1) * (N + 1), 0.0);
        ddc.assign(N + 1, 0.0);
        max_dist = 1.0;
        max_dem = 1;
        total_visits = 0;
        for (int u = 1; u <= N; ++u) {
            if (cdem[u] > max_dem) max_dem = cdem[u];
            total_visits += cfreq[u];
            double dd = std::hypot(depot_x - cx[u], depot_y - cy[u]);
            ddc[u] = dd;
            if (dd > max_dist) max_dist = dd;
            for (int v = u + 1; v <= N; ++v) {
                double d = std::hypot(cx[u] - cx[v], cy[u] - cy[v]);
                dcc[static_cast<size_t>(u) * (N + 1) + v] = d;
                dcc[static_cast<size_t>(v) * (N + 1) + u] = d;
                if (d > max_dist) max_dist = d;
            }
        }

        int k_corr = std::min(std::max(0, N - 1), std::max(36, 18 * T));
        int k_ruin = std::min(std::max(0, N - 1), std::max(72, 16 * T));
        corr.assign(N + 1, {});
        adj_ruin.assign(N + 1, {});
        std::vector<std::pair<double, int>> tmp;
        tmp.reserve(N);
        for (int u = 1; u <= N; ++u) {
            tmp.clear();
            for (int v = 1; v <= N; ++v) if (u != v) tmp.push_back({dist_cc(u, v), v});
            std::sort(tmp.begin(), tmp.end());
            corr[u].reserve(k_corr);
            for (int i = 0; i < k_corr; ++i) corr[u].push_back(tmp[i].second);
            adj_ruin[u].reserve(k_ruin);
            for (int i = 0; i < k_ruin; ++i) adj_ruin[u].push_back(tmp[i].second);
        }
    }

    bool load_cordeau(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) return false;
        std::vector<std::string> lines;
        std::string line;
        while (std::getline(fin, line)) {
            size_t st = line.find_first_not_of(" \t\r\n");
            if (st != std::string::npos) lines.push_back(line.substr(st));
        }
        if (lines.size() < 4) return false;
        int typ = 0;
        {
            std::istringstream iss(lines[0]);
            if (!(iss >> typ >> K >> N >> T) || typ != 1) return false;
        }
        if (static_cast<int>(lines.size()) < 2 + T + N) return false;

        day_D.assign(T + 1, 0.0);
        day_Q.assign(T + 1, 0);
        for (int d = 1; d <= T; ++d) {
            std::istringstream iss(lines[d]);
            double qd = 0.0;
            if (!(iss >> day_D[d] >> qd)) return false;
            day_Q[d] = static_cast<int>(std::llround(qd));
        }
        {
            std::istringstream iss(lines[1 + T]);
            int dep_id = 0;
            if (!(iss >> dep_id >> depot_x >> depot_y)) return false;
        }

        cx.assign(N + 1, 0.0);
        cy.assign(N + 1, 0.0);
        csrv.assign(N + 1, 0.0);
        cdem.assign(N + 1, 0);
        cfreq.assign(N + 1, 0);
        cpat.assign(N + 1, {});

        int li = 2 + T;
        int parsed = 0;
        while (li < static_cast<int>(lines.size()) && parsed < N) {
            std::istringstream iss(lines[li++]);
            int id = 0, freq = 0, ncomb = 0;
            double x = 0, y = 0, srv = 0, q = 0;
            if (!(iss >> id >> x >> y >> srv >> q >> freq >> ncomb) || id < 1 || id > N) return false;
            cx[id] = x; cy[id] = y; csrv[id] = srv;
            cdem[id] = static_cast<int>(std::llround(q));
            cfreq[id] = freq;
            std::vector<int> combs;
            int cv = 0;
            while (static_cast<int>(combs.size()) < ncomb && (iss >> cv)) combs.push_back(cv);
            while (static_cast<int>(combs.size()) < ncomb && li < static_cast<int>(lines.size())) {
                std::istringstream iss2(lines[li++]);
                while (static_cast<int>(combs.size()) < ncomb && (iss2 >> cv)) combs.push_back(cv);
            }
            // Deduplicate preserving order
            std::vector<int> uniq;
            for (int m : combs) {
                if (std::find(uniq.begin(), uniq.end(), m) == uniq.end()) uniq.push_back(m);
            }
            if (uniq.empty() && freq == 0) uniq.push_back(0);
            cpat[id] = std::move(uniq);
            ++parsed;
        }
        if (parsed != N) return false;

        size_t sl = path.find_last_of("/\\");
        name = (sl == std::string::npos) ? path : path.substr(sl + 1);
        build_derived();
        return true;
    }

    bool verify_solution(const std::vector<std::pair<int, std::vector<int>>>& routes, double& out_cost, int& out_nr) const {
        std::vector<int> dcnt(T + 1, 0);
        std::vector<int> cmask(N + 1, 0);
        std::vector<uint8_t> dvis(static_cast<size_t>(T + 1) * (N + 1), 0);
        double tot = 0.0;
        int nr = 0;

        for (const auto& kv : routes) {
            int d = kv.first;
            const auto& rt = kv.second;
            if (rt.empty()) continue;
            if (d < 1 || d > T) return false;
            if (++dcnt[d] > K) return false;
            ++nr;
            int load = 0;
            double rd = 0.0, rs = 0.0;
            int prev = 0;
            int db = day_bit(d);
            for (int u : rt) {
                if (u < 1 || u > N) return false;
                size_t k = static_cast<size_t>(d) * (N + 1) + u;
                if (dvis[k]) return false;
                dvis[k] = 1;
                cmask[u] |= db;
                load += cdem[u];
                rs += csrv[u];
                rd += (prev == 0) ? dist_dc(u) : dist_cc(prev, u);
                prev = u;
            }
            rd += dist_dc(prev);
            if (load > day_Q[d]) return false;
            if (day_D[d] > 0.0 && rd + rs > day_D[d] + FEAS_TOL) return false;
            tot += rd;
        }
        for (int u = 1; u <= N; ++u) {
            const auto& pats = cpat[u];
            if (std::find(pats.begin(), pats.end(), cmask[u]) == pats.end()) return false;
        }
        out_cost = tot;
        out_nr = nr;
        return true;
    }
};

struct RouteEval {
    double dist = 0.0;
    double srv = 0.0;
    int load = 0;
};

inline RouteEval eval_route(const PVRPInstance& inst, const std::vector<int>& rt) {
    RouteEval e;
    if (rt.empty()) return e;
    int sz = static_cast<int>(rt.size());
    e.dist = inst.dist_dc(rt[0]) + inst.dist_dc(rt[sz - 1]);
    e.load = inst.cdem[rt[0]];
    e.srv = inst.csrv[rt[0]];
    for (int i = 1; i < sz; ++i) {
        e.dist += inst.dist_cc(rt[i - 1], rt[i]);
        e.load += inst.cdem[rt[i]];
        e.srv += inst.csrv[rt[i]];
    }
    return e;
}

inline double pen_route(const PVRPInstance& inst, int day, double dist, double srv, int load, double pc, double pd) {
    double c = dist;
    if (load > inst.day_Q[day]) c += pc * static_cast<double>(load - inst.day_Q[day]);
    if (inst.day_D[day] > 0.0 && dist + srv > inst.day_D[day]) c += pd * (dist + srv - inst.day_D[day]);
    return c;
}

// Component 1: Multi-Day Fixed-Slot Local Search (Per-Day M1-M9 + Exact Atomic Multi-Day Pattern Move M10!)
struct LocalSearchPV {
    const PVRPInstance& inst;
    int S = 0; // T * K fixed slots
    std::vector<int> slot_day;
    std::vector<std::vector<int>> routes;
    std::vector<double> r_dist, r_srv, r_cx, r_cy, r_rad;
    std::vector<int> r_load;
    std::vector<std::vector<double>> p_dist, p_srv;
    std::vector<std::vector<int>> p_load;
    // Per-day customer location tables: (T+1) x (N+1)
    std::vector<int> cust_r, cust_pos;
    std::vector<int> cust_mask; // active bitmask per customer 1..N
    std::vector<int> r_when, r_intra_when, day_dirty;
    std::vector<int> when_tested; // (T+1) x (N+1)
    std::vector<int> order_buf, day_custs_buf;
    std::vector<double> rem_d_buf, ins_d_buf;
    std::vector<int> ins_s_buf, ins_g_buf;
    int cur_time = 0;
    std::vector<int> day_last_swap_star;

    struct Top3 {
        double dd[3] = {1e30, 1e30, 1e30};
        int pos[3] = {-1, -1, -1};
        inline void reset() { dd[0]=dd[1]=dd[2]=1e30; pos[0]=pos[1]=pos[2]=-1; }
        inline void push(double v, int p) {
            if (v < dd[0]) { dd[2]=dd[1]; pos[2]=pos[1]; dd[1]=dd[0]; pos[1]=pos[0]; dd[0]=v; pos[0]=p; }
            else if (v < dd[1]) { dd[2]=dd[1]; pos[2]=pos[1]; dd[1]=v; pos[1]=p; }
            else if (v < dd[2]) { dd[2]=v; pos[2]=p; }
        }
    };
    std::vector<Top3> u_in_r2_buf, v_in_r1_buf;
    std::vector<double> rem_u_buf, rem_v_buf;

    explicit LocalSearchPV(const PVRPInstance& ins) : inst(ins), S(ins.T * ins.K) {
        slot_day.resize(S);
        for (int s = 0; s < S; ++s) slot_day[s] = 1 + (s / ins.K);
        routes.resize(S);
        r_dist.assign(S, 0.0);
        r_srv.assign(S, 0.0);
        r_load.assign(S, 0);
        r_cx.assign(S, 0.0);
        r_cy.assign(S, 0.0);
        r_rad.assign(S, 0.0);
        p_dist.resize(S);
        p_srv.resize(S);
        p_load.resize(S);
        size_t tn = static_cast<size_t>(ins.T + 1) * (ins.N + 1);
        cust_r.assign(tn, -1);
        cust_pos.assign(tn, -1);
        when_tested.assign(tn, -1);
        cust_mask.assign(ins.N + 1, 0);
        r_when.assign(S, 0);
        r_intra_when.assign(S, -1);
        day_dirty.assign(ins.T + 1, 1);
        day_last_swap_star.assign(ins.T + 1, -1);
        order_buf.resize(ins.N);
        std::iota(order_buf.begin(), order_buf.end(), 1);
        day_custs_buf.reserve(ins.N);
        rem_d_buf.assign(ins.T + 1, 0.0);
        ins_d_buf.assign(ins.T + 1, 1e30);
        ins_s_buf.assign(ins.T + 1, -1);
        ins_g_buf.assign(ins.T + 1, 0);
    }

    inline size_t dn_idx(int d, int u) const {
        return static_cast<size_t>(d) * (inst.N + 1) + u;
    }

    void update_slot(int s) {
        const auto& rt = routes[s];
        int sz = static_cast<int>(rt.size());
        int day = slot_day[s];
        if (sz == 0) {
            r_dist[s] = 0.0; r_srv[s] = 0.0; r_load[s] = 0;
            p_dist[s].clear(); p_srv[s].clear(); p_load[s].clear();
        } else {
            p_dist[s].resize(sz);
            p_srv[s].resize(sz);
            p_load[s].resize(sz);
            double d = inst.dist_dc(rt[0]);
            double sv = inst.csrv[rt[0]];
            int ld = inst.cdem[rt[0]];
            p_dist[s][0] = d; p_srv[s][0] = sv; p_load[s][0] = ld;
            cust_r[dn_idx(day, rt[0])] = s;
            cust_pos[dn_idx(day, rt[0])] = 0;
            for (int i = 1; i < sz; ++i) {
                int u = rt[i];
                d += inst.dist_cc(rt[i - 1], u);
                sv += inst.csrv[u];
                ld += inst.cdem[u];
                p_dist[s][i] = d; p_srv[s][i] = sv; p_load[s][i] = ld;
                cust_r[dn_idx(day, u)] = s;
                cust_pos[dn_idx(day, u)] = i;
            }
            d += inst.dist_dc(rt[sz - 1]);
            r_dist[s] = d; r_srv[s] = sv; r_load[s] = ld;
        }
        r_when[s] = ++cur_time;
        day_dirty[day] = 1;
    }

    void compute_day_circles(int day) {
        int base = (day - 1) * inst.K;
        for (int k = 0; k < inst.K; ++k) {
            int s = base + k;
            const auto& rt = routes[s];
            int sz = static_cast<int>(rt.size());
            if (sz == 0) { r_cx[s] = 0.0; r_cy[s] = 0.0; r_rad[s] = 0.0; continue; }
            double sx = 0.0, sy = 0.0;
            for (int u : rt) { sx += inst.cx[u]; sy += inst.cy[u]; }
            double mcx = sx / sz, mcy = sy / sz;
            r_cx[s] = mcx; r_cy[s] = mcy;
            double mrad = 0.0;
            for (int u : rt) {
                double dx = inst.cx[u] - mcx, dy = inst.cy[u] - mcy;
                double r2 = dx * dx + dy * dy;
                if (r2 > mrad) mrad = r2;
            }
            r_rad[s] = std::sqrt(mrad);
        }
    }

    void load_routes(const std::vector<std::pair<int, std::vector<int>>>& init_r) {
        for (int s = 0; s < S; ++s) routes[s].clear();
        std::fill(cust_r.begin(), cust_r.end(), -1);
        std::fill(cust_pos.begin(), cust_pos.end(), -1);
        std::fill(when_tested.begin(), when_tested.end(), -1);
        std::fill(cust_mask.begin(), cust_mask.end(), 0);
        std::fill(r_intra_when.begin(), r_intra_when.end(), -1);
        std::fill(day_dirty.begin(), day_dirty.end(), 1);
        std::fill(day_last_swap_star.begin(), day_last_swap_star.end(), -1);
        std::vector<int> d_used(inst.T + 1, 0);

        for (const auto& kv : init_r) {
            if (kv.second.empty()) continue;
            int d = std::max(1, std::min(inst.T, kv.first));
            if (d_used[d] < inst.K) {
                int s = (d - 1) * inst.K + d_used[d]++;
                routes[s] = kv.second;
            } else {
                // Overflow on day d: append to shortest route of day d
                int base = (d - 1) * inst.K;
                int bs = base;
                for (int k = 1; k < inst.K; ++k) if (routes[base + k].size() < routes[bs].size()) bs = base + k;
                for (int u : kv.second) routes[bs].push_back(u);
            }
        }
        cur_time = 0;
        for (int s = 0; s < S; ++s) {
            update_slot(s);
            int d = slot_day[s];
            int db = inst.day_bit(d);
            for (int u : routes[s]) cust_mask[u] |= db;
        }
    }

    std::vector<std::pair<int, std::vector<int>>> export_routes() const {
        std::vector<std::pair<int, std::vector<int>>> out;
        for (int s = 0; s < S; ++s) if (!routes[s].empty()) out.push_back({slot_day[s], routes[s]});
        return out;
    }

    inline double slot_pen(int s, double pc, double pd) const {
        return routes[s].empty() ? 0.0 : pen_route(inst, slot_day[s], r_dist[s], r_srv[s], r_load[s], pc, pd);
    }

    inline bool is_all_feasible() const {
        for (int s = 0; s < S; ++s) {
            if (routes[s].empty()) continue;
            int d = slot_day[s];
            if (r_load[s] > inst.day_Q[d]) return false;
            if (inst.day_D[d] > 0.0 && r_dist[s] + r_srv[s] > inst.day_D[d] + FEAS_TOL) return false;
        }
        return true;
    }

    inline double total_dist() const {
        double t = 0.0;
        for (int s = 0; s < S; ++s) t += r_dist[s];
        return t;
    }

    void activate_infeasible() {
        for (int s = 0; s < S; ++s) {
            if (routes[s].empty()) continue;
            int d = slot_day[s];
            if (r_load[s] > inst.day_Q[d] || (inst.day_D[d] > 0.0 && r_dist[s] + r_srv[s] > inst.day_D[d] + FEAS_TOL)) {
                r_when[s] = ++cur_time;
                day_dirty[d] = 1;
            }
        }
    }

    inline double edge_d(int a, int b) const {
        if (a == 0 && b == 0) return 0.0;
        if (a == 0) return inst.dist_dc(b);
        if (b == 0) return inst.dist_dc(a);
        return inst.dist_cc(a, b);
    }

    bool intra_polish_slot(int s, int64_t& moves_cnt) {
        auto& rt = routes[s];
        int sz = static_cast<int>(rt.size());
        if (sz < 2) return false;
        bool any = false, imp = true;
        int guard = 0;
        while (imp && ++guard <= 16) {
            imp = false;
            for (int i = 0; i < sz - 1 && !imp; ++i) {
                int a = (i == 0) ? 0 : rt[i - 1], b = rt[i];
                for (int j = i + 1; j < sz; ++j) {
                    int c = rt[j], e = (j + 1 == sz) ? 0 : rt[j + 1];
                    if (edge_d(a, c) + edge_d(b, e) - edge_d(a, b) - edge_d(c, e) < -1e-7) {
                        std::reverse(rt.begin() + i, rt.begin() + j + 1);
                        update_slot(s);
                        ++moves_cnt; imp = true; any = true; break;
                    }
                }
            }
            if (imp) continue;
            int max_l = std::min(3, sz - 1);
            for (int len = 1; len <= max_l && !imp; ++len) {
                for (int i = 0; i + len <= sz && !imp; ++i) {
                    int pi = (i == 0) ? 0 : rt[i - 1];
                    int fi = rt[i], li = rt[i + len - 1];
                    int ni = (i + len == sz) ? 0 : rt[i + len];
                    double rem_dd = edge_d(pi, ni) - edge_d(pi, fi) - edge_d(li, ni);
                    for (int g = 0; g <= sz; ++g) {
                        if (g >= i && g <= i + len) continue;
                        int pa = (g == 0) ? 0 : rt[g - 1], pb = (g == sz) ? 0 : rt[g];
                        double ins_f = edge_d(pa, fi) + edge_d(li, pb) - edge_d(pa, pb);
                        double ins_r = (len > 1) ? (edge_d(pa, li) + edge_d(fi, pb) - edge_d(pa, pb)) : 1e30;
                        if (rem_dd + std::min(ins_f, ins_r) < -1e-7) {
                            std::vector<int> seg(rt.begin() + i, rt.begin() + i + len);
                            if (ins_r < ins_f) std::reverse(seg.begin(), seg.end());
                            rt.erase(rt.begin() + i, rt.begin() + i + len);
                            int pos = (g > i) ? (g - len) : g;
                            rt.insert(rt.begin() + pos, seg.begin(), seg.end());
                            update_slot(s);
                            ++moves_cnt; imp = true; any = true; break;
                        }
                    }
                }
            }
        }
        return any;
    }

    // M9: Bounding-Circle Pruned SWAP* on two routes of the same day!
    bool try_swap_star_pair(int s1, int s2, double pc, double pd, bool strict_feas, int64_t& moves_cnt) {
        const auto& r1 = routes[s1];
        const auto& r2 = routes[s2];
        int n1 = static_cast<int>(r1.size()), n2 = static_cast<int>(r2.size());
        if (n1 == 0 || n2 == 0) return false;
        int day = slot_day[s1];
        double old_p = slot_pen(s1, pc, pd) + slot_pen(s2, pc, pd);

        u_in_r2_buf.resize(n1);
        v_in_r1_buf.resize(n2);
        rem_u_buf.resize(n1);
        rem_v_buf.resize(n2);
        for (int i = 0; i < n1; ++i) u_in_r2_buf[i].reset();
        for (int j = 0; j < n2; ++j) v_in_r1_buf[j].reset();
        auto& u_in_r2 = u_in_r2_buf;
        auto& v_in_r1 = v_in_r1_buf;
        auto& rem_u = rem_u_buf;
        auto& rem_v = rem_v_buf;

        for (int i = 0; i < n1; ++i) {
            int u = r1[i], pu = (i == 0) ? 0 : r1[i - 1], nu = (i + 1 == n1) ? 0 : r1[i + 1];
            rem_u[i] = (n1 == 1) ? -r_dist[s1] : (edge_d(pu, nu) - edge_d(pu, u) - edge_d(u, nu));
            for (int g = 0; g <= n2; ++g) {
                int pa = (g == 0) ? 0 : r2[g - 1], pb = (g == n2) ? 0 : r2[g];
                u_in_r2[i].push(edge_d(pa, u) + edge_d(u, pb) - edge_d(pa, pb), g);
            }
        }
        for (int j = 0; j < n2; ++j) {
            int v = r2[j], pv = (j == 0) ? 0 : r2[j - 1], nv = (j + 1 == n2) ? 0 : r2[j + 1];
            rem_v[j] = (n2 == 1) ? -r_dist[s2] : (edge_d(pv, nv) - edge_d(pv, v) - edge_d(v, nv));
            for (int g = 0; g <= n1; ++g) {
                int pa = (g == 0) ? 0 : r1[g - 1], pb = (g == n1) ? 0 : r1[g];
                v_in_r1[j].push(edge_d(pa, v) + edge_d(v, pb) - edge_d(pa, pb), g);
            }
        }

        double best_p = old_p - 1e-6;
        int bi = -1, bj = -1, bg1 = -1, bg2 = -1;
        for (int i = 0; i < n1; ++i) {
            int u = r1[i], pu = (i == 0) ? 0 : r1[i - 1], nu = (i + 1 == n1) ? 0 : r1[i + 1];
            for (int j = 0; j < n2; ++j) {
                int v = r2[j], pv = (j == 0) ? 0 : r2[j - 1], nv = (j + 1 == n2) ? 0 : r2[j + 1];
                int nl1 = r_load[s1] - inst.cdem[u] + inst.cdem[v];
                int nl2 = r_load[s2] - inst.cdem[v] + inst.cdem[u];
                if (strict_feas && (nl1 > inst.day_Q[day] || nl2 > inst.day_Q[day])) continue;

                double best_d1 = r_dist[s1] - edge_d(pu, u) - edge_d(u, nu) + edge_d(pu, v) + edge_d(v, nu);
                int g1 = i;
                for (int t = 0; t < 3; ++t) {
                    int g = v_in_r1[j].pos[t];
                    if (g < 0 || g == i || g == i + 1) continue;
                    double c1 = r_dist[s1] + rem_u[i] + v_in_r1[j].dd[t];
                    if (c1 < best_d1) { best_d1 = c1; g1 = g; }
                    break;
                }
                double best_d2 = r_dist[s2] - edge_d(pv, v) - edge_d(v, nv) + edge_d(pv, u) + edge_d(u, nv);
                int g2 = j;
                for (int t = 0; t < 3; ++t) {
                    int g = u_in_r2[i].pos[t];
                    if (g < 0 || g == j || g == j + 1) continue;
                    double c2 = r_dist[s2] + rem_v[j] + u_in_r2[i].dd[t];
                    if (c2 < best_d2) { best_d2 = c2; g2 = g; }
                    break;
                }
                double ns1 = r_srv[s1] - inst.csrv[u] + inst.csrv[v];
                double ns2 = r_srv[s2] - inst.csrv[v] + inst.csrv[u];
                if (strict_feas && inst.day_D[day] > 0.0 && (best_d1 + ns1 > inst.day_D[day] + FEAS_TOL || best_d2 + ns2 > inst.day_D[day] + FEAS_TOL)) continue;
                double np = pen_route(inst, day, best_d1, ns1, nl1, pc, pd) + pen_route(inst, day, best_d2, ns2, nl2, pc, pd);
                if (np < best_p) { best_p = np; bi = i; bj = j; bg1 = g1; bg2 = g2; }
            }
        }
        if (bi < 0) return false;
        int u = routes[s1][bi], v = routes[s2][bj];
        routes[s1].erase(routes[s1].begin() + bi);
        routes[s1].insert(routes[s1].begin() + ((bg1 > bi) ? (bg1 - 1) : bg1), v);
        routes[s2].erase(routes[s2].begin() + bj);
        routes[s2].insert(routes[s2].begin() + ((bg2 > bj) ? (bg2 - 1) : bg2), u);
        update_slot(s1);
        update_slot(s2);
        ++moves_cnt;
        return true;
    }

    // M10: EXACT ATOMIC MULTI-DAY PATTERN-REASSIGNMENT MOVE (granular O(corr) fast-path + exact fallback!)
    bool try_pattern_reassignment(double pc, double pd, bool strict_feas, bool granular, XorShift64& rng, int64_t& moves_cnt, bool only_infeas = false) {
        int N = inst.N, T = inst.T, K = inst.K;
        for (int i = N - 1; i > 0; --i) std::swap(order_buf[i], order_buf[rng.next_int(i + 1)]);
        bool any = false;

        auto& rem_d = rem_d_buf;
        auto& ins_d = ins_d_buf;
        auto& ins_s = ins_s_buf;
        auto& ins_g = ins_g_buf;
        int cur_st = 0;

        for (int u : order_buf) {
            const auto& pats = inst.cpat[u];
            if (pats.size() <= 1) continue;
            int old_mask = cust_mask[u];
            if (only_infeas) {
                bool on_inf = false;
                for (int d = 1; d <= T; ++d) {
                    if (inst.pat_has_day(old_mask, d)) {
                        int s = cust_r[dn_idx(d, u)];
                        if (s >= 0 && (r_load[s] > inst.day_Q[d] || (inst.day_D[d] > 0.0 && r_dist[s] + r_srv[s] > inst.day_D[d] + FEAS_TOL))) {
                            on_inf = true; break;
                        }
                    }
                }
                if (!on_inf) continue;
            }
            int qu = inst.cdem[u];
            double su_srv = inst.csrv[u];
            int all_pat_union = 0;
            for (int pm : pats) all_pat_union |= pm;

            // Precompute exact removal delta (on active days) and optimal insertion delta (on inactive candidate days)
            for (int d = 1; d <= T; ++d) {
                if (!inst.pat_has_day(all_pat_union, d)) continue;
                if (inst.pat_has_day(old_mask, d)) {
                    int s = cust_r[dn_idx(d, u)];
                    int pos = cust_pos[dn_idx(d, u)];
                    int sz = static_cast<int>(routes[s].size());
                    double old_p = slot_pen(s, pc, pd);
                    if (sz == 1) {
                        rem_d[d] = -old_p;
                    } else {
                        int pa = (pos == 0) ? 0 : routes[s][pos - 1];
                        int pb = (pos + 1 == sz) ? 0 : routes[s][pos + 1];
                        double nd = r_dist[s] + edge_d(pa, pb) - edge_d(pa, u) - edge_d(u, pb);
                        double np = pen_route(inst, d, nd, r_srv[s] - su_srv, r_load[s] - qu, pc, pd);
                        rem_d[d] = np - old_p;
                    }
                } else {
                    ins_d[d] = 1e30;
                    ins_s[d] = -1;
                    ins_g[d] = 0;
                    int base = (d - 1) * K;
                    bool found_cand = false;

                    if (granular) {
                        // Fast granular path: test insertion right before/after u's 16 nearest ACTIVE neighbors on day d!
                        int lim = static_cast<int>(inst.corr[u].size());
                        int act_cnt = 0;
                        for (int ni = 0; ni < lim && act_cnt < 16; ++ni) {
                            int v = inst.corr[u][ni];
                            int s = cust_r[dn_idx(d, v)];
                            if (s < 0) continue;
                            ++act_cnt;
                            int nl = r_load[s] + qu;
                            if (strict_feas && nl > inst.day_Q[d]) continue;
                            int pv = cust_pos[dn_idx(d, v)];
                            const auto& rt = routes[s];
                            int sz = static_cast<int>(rt.size());
                            int prev_v = (pv == 0) ? 0 : rt[pv - 1];
                            int next_v = (pv + 1 == sz) ? 0 : rt[pv + 1];
                            double dd_b = edge_d(prev_v, u) + edge_d(u, v) - edge_d(prev_v, v);
                            double dd_a = edge_d(v, u) + edge_d(u, next_v) - edge_d(v, next_v);
                            bool use_b = (dd_b < dd_a);
                            double nd = r_dist[s] + (use_b ? dd_b : dd_a);
                            double ns = r_srv[s] + su_srv;
                            if (strict_feas && inst.day_D[d] > 0.0 && nd + ns > inst.day_D[d] + FEAS_TOL) continue;
                            double dp = pen_route(inst, d, nd, ns, nl, pc, pd) - slot_pen(s, pc, pd);
                            found_cand = true;
                            if (dp < ins_d[d]) { ins_d[d] = dp; ins_s[d] = s; ins_g[d] = use_b ? pv : (pv + 1); }
                        }
                        // Also check 1 empty slot AND the lightest-loaded non-empty route on day d (prevents tight-Q/D misses)!
                        int light_s = -1, light_ld = 1000000000;
                        bool checked_emp = false;
                        for (int k = 0; k < K; ++k) {
                            int s = base + k;
                            if (routes[s].empty()) {
                                if (!checked_emp) {
                                    checked_emp = true;
                                    double nd = 2.0 * inst.dist_dc(u);
                                    if (!strict_feas || (qu <= inst.day_Q[d] && (inst.day_D[d] <= 0.0 || nd + su_srv <= inst.day_D[d] + FEAS_TOL))) {
                                        double dp = pen_route(inst, d, nd, su_srv, qu, pc, pd);
                                        found_cand = true;
                                        if (dp < ins_d[d]) { ins_d[d] = dp; ins_s[d] = s; ins_g[d] = 0; }
                                    }
                                }
                            } else if (r_load[s] < light_ld) {
                                light_ld = r_load[s];
                                light_s = s;
                            }
                        }
                        if (light_s >= 0) {
                            int nl = r_load[light_s] + qu;
                            if (!strict_feas || nl <= inst.day_Q[d]) {
                                const auto& rt = routes[light_s];
                                int sz = static_cast<int>(rt.size());
                                double old_p = slot_pen(light_s, pc, pd);
                                double bdd = 1e30; int bg = 0;
                                for (int g = 0; g <= sz; ++g) {
                                    int pa = (g == 0) ? 0 : rt[g - 1], pb = (g == sz) ? 0 : rt[g];
                                    double dd = edge_d(pa, u) + edge_d(u, pb) - edge_d(pa, pb);
                                    if (dd < bdd) { bdd = dd; bg = g; }
                                }
                                double nd = r_dist[light_s] + bdd, ns = r_srv[light_s] + su_srv;
                                if (!strict_feas || inst.day_D[d] <= 0.0 || nd + ns <= inst.day_D[d] + FEAS_TOL) {
                                    double dp = pen_route(inst, d, nd, ns, nl, pc, pd) - old_p;
                                    found_cand = true;
                                    if (dp < ins_d[d]) { ins_d[d] = dp; ins_s[d] = light_s; ins_g[d] = bg; }
                                }
                            }
                        }
                    }

                    if (!granular || !found_cand) {
                        bool tried_empty = false;
                        ++cur_st;
                        (void)cur_st;
                        for (int k = 0; k < K; ++k) {
                            int s = base + k;
                            const auto& rt = routes[s];
                            int sz = static_cast<int>(rt.size());
                            if (sz == 0) {
                                if (tried_empty) continue;
                                tried_empty = true;
                                double nd = 2.0 * inst.dist_dc(u);
                                if (strict_feas && (qu > inst.day_Q[d] || (inst.day_D[d] > 0.0 && nd + su_srv > inst.day_D[d] + FEAS_TOL))) continue;
                                double dp = pen_route(inst, d, nd, su_srv, qu, pc, pd);
                                if (dp < ins_d[d]) { ins_d[d] = dp; ins_s[d] = s; ins_g[d] = 0; }
                                continue;
                            }
                            int nl = r_load[s] + qu;
                            if (strict_feas && nl > inst.day_Q[d]) continue;
                            double old_p = slot_pen(s, pc, pd);
                            double best_dd = 1e30;
                            int bg = 0;
                            for (int g = 0; g <= sz; ++g) {
                                int pa = (g == 0) ? 0 : rt[g - 1];
                                int pb = (g == sz) ? 0 : rt[g];
                                double dd = edge_d(pa, u) + edge_d(u, pb) - edge_d(pa, pb);
                                if (dd < best_dd) { best_dd = dd; bg = g; }
                            }
                            double nd = r_dist[s] + best_dd;
                            double ns = r_srv[s] + su_srv;
                            if (strict_feas && inst.day_D[d] > 0.0 && nd + ns > inst.day_D[d] + FEAS_TOL) continue;
                            double dp = pen_route(inst, d, nd, ns, nl, pc, pd) - old_p;
                            if (dp < ins_d[d]) { ins_d[d] = dp; ins_s[d] = s; ins_g[d] = bg; }
                        }
                    }
                }
            }

            // Evaluate ALL allowable patterns in O(|pats| * T)!
            int best_mask = old_mask;
            double best_delta = -1e-6;
            for (int cand_m : pats) {
                if (cand_m == old_mask) continue;
                double tot_delta = 0.0;
                bool ok = true;
                for (int d = 1; d <= T; ++d) {
                    bool had = inst.pat_has_day(old_mask, d);
                    bool want = inst.pat_has_day(cand_m, d);
                    if (had && !want) {
                        tot_delta += rem_d[d];
                    } else if (!had && want) {
                        if (ins_s[d] < 0) { ok = false; break; }
                        tot_delta += ins_d[d];
                    }
                }
                if (ok && tot_delta < best_delta) {
                    best_delta = tot_delta;
                    best_mask = cand_m;
                }
            }

            if (best_mask != old_mask) {
                for (int d = 1; d <= T; ++d) {
                    bool had = inst.pat_has_day(old_mask, d);
                    bool want = inst.pat_has_day(best_mask, d);
                    if (had && !want) {
                        int s = cust_r[dn_idx(d, u)];
                        int pos = cust_pos[dn_idx(d, u)];
                        routes[s].erase(routes[s].begin() + pos);
                        cust_r[dn_idx(d, u)] = -1;
                        cust_pos[dn_idx(d, u)] = -1;
                        update_slot(s);
                    } else if (!had && want) {
                        int s = ins_s[d];
                        int g = ins_g[d];
                        routes[s].insert(routes[s].begin() + g, u);
                        update_slot(s);
                    }
                }
                cust_mask[u] = best_mask;
                ++moves_cnt;
                any = true;
            }
        }
        return any;
    }

    // M12: CROSS-DAY SWAP* (swaps patterns mu <-> mv between correlated neighbors u, v with OPTIMAL insertion position in each route!)
    bool try_cross_day_swap_star(double pc, double pd, bool strict_feas, XorShift64& rng, int64_t& moves_cnt) {
        int N = inst.N, T = inst.T;
        for (int i = N - 1; i > 0; --i) std::swap(order_buf[i], order_buf[rng.next_int(i + 1)]);
        bool any = false;
        int best_pos_d[16];
        for (int u : order_buf) {
            if (inst.cpat[u].size() <= 1) continue;
            int mu = cust_mask[u];
            int lim = std::min(static_cast<int>(inst.corr[u].size()), 12);
            for (int ni = 0; ni < lim; ++ni) {
                int v = inst.corr[u][ni];
                if (v <= u || inst.cpat[v].size() <= 1) continue;
                int mv = cust_mask[v];
                if (mu == mv) continue;
                bool u_ok = false, v_ok = false;
                for (int p : inst.cpat[u]) if (p == mv) { u_ok = true; break; }
                if (!u_ok) continue;
                for (int p : inst.cpat[v]) if (p == mu) { v_ok = true; break; }
                if (!v_ok) continue;

                int diff = mu ^ mv;
                double tot_delta = 0.0;
                bool feas = true;
                for (int d = 1; d <= T; ++d) {
                    if (!inst.pat_has_day(diff, d)) continue;
                    bool u_has = inst.pat_has_day(mu, d);
                    int out_c = u_has ? u : v;
                    int in_c  = u_has ? v : u;
                    int s = cust_r[dn_idx(d, out_c)];
                    int pos = cust_pos[dn_idx(d, out_c)];
                    if (s < 0 || pos < 0) { feas = false; break; }
                    const auto& rt = routes[s];
                    int sz = static_cast<int>(rt.size());
                    int nl = r_load[s] - inst.cdem[out_c] + inst.cdem[in_c];
                    if (strict_feas && nl > inst.day_Q[d]) { feas = false; break; }
                    double ns = r_srv[s] - inst.csrv[out_c] + inst.csrv[in_c];

                    // Evaluate in-place replacement AND optimal re-insertion anywhere in routes[s] after removing out_c!
                    int pa = (pos == 0) ? 0 : rt[pos - 1];
                    int pb = (pos + 1 == sz) ? 0 : rt[pos + 1];
                    double rem_dd = (sz == 1) ? -r_dist[s] : (edge_d(pa, pb) - edge_d(pa, out_c) - edge_d(out_c, pb));
                    double best_nd = r_dist[s] - edge_d(pa, out_c) - edge_d(out_c, pb) + edge_d(pa, in_c) + edge_d(in_c, pb);
                    int bg = pos; // index after erasing pos
                    if (sz > 1) {
                        for (int g = 0; g <= sz - 1; ++g) {
                            if (g == pos) continue;
                            int qa = (g == 0) ? 0 : rt[(g - 1 < pos) ? (g - 1) : g];
                            int qb = (g == sz - 1) ? 0 : rt[(g < pos) ? g : (g + 1)];
                            double nd = r_dist[s] + rem_dd + edge_d(qa, in_c) + edge_d(in_c, qb) - edge_d(qa, qb);
                            if (nd < best_nd) { best_nd = nd; bg = g; }
                        }
                    }
                    if (strict_feas && inst.day_D[d] > 0.0 && best_nd + ns > inst.day_D[d] + FEAS_TOL) {
                        feas = false; break;
                    }
                    best_pos_d[d] = bg;
                    tot_delta += pen_route(inst, d, best_nd, ns, nl, pc, pd) - slot_pen(s, pc, pd);
                }
                if (feas && tot_delta < -1e-6) {
                    for (int d = 1; d <= T; ++d) {
                        if (!inst.pat_has_day(diff, d)) continue;
                        bool u_has = inst.pat_has_day(mu, d);
                        int out_c = u_has ? u : v;
                        int in_c  = u_has ? v : u;
                        int s = cust_r[dn_idx(d, out_c)];
                        int pos = cust_pos[dn_idx(d, out_c)];
                        routes[s].erase(routes[s].begin() + pos);
                        routes[s].insert(routes[s].begin() + best_pos_d[d], in_c);
                        cust_r[dn_idx(d, out_c)] = -1;
                        cust_pos[dn_idx(d, out_c)] = -1;
                        update_slot(s);
                    }
                    cust_mask[u] = mv;
                    cust_mask[v] = mu;
                    ++moves_cnt;
                    any = true;
                    break;
                }
            }
        }
        return any;
    }

    // M13: CROSS-DAY 2-RELOCATE (moves a contiguous pair (u, x) with shared pattern atomically to a common alternative pattern!)
    bool try_cross_day_pair_relocate(double pc, double pd, bool strict_feas, XorShift64& rng, int64_t& moves_cnt) {
        int T = inst.T, K = inst.K;
        bool any = false;
        std::vector<int> s_ord(S);
        std::iota(s_ord.begin(), s_ord.end(), 0);
        for (int i = S - 1; i > 0; --i) std::swap(s_ord[i], s_ord[rng.next_int(i + 1)]);

        for (int s0 : s_ord) {
            if (routes[s0].size() < 2) continue;
            int d0 = slot_day[s0];
            for (int pos = 0; pos + 1 < static_cast<int>(routes[s0].size()); ++pos) {
                int u = routes[s0][pos], x = routes[s0][pos + 1];
                int mu = cust_mask[u];
                if (mu != cust_mask[x] || inst.cpat[u].size() <= 1 || inst.cpat[x].size() <= 1) continue;
                int freq = __builtin_popcount(static_cast<unsigned>(mu));
                if (freq == 1) {
                    int qux = inst.cdem[u] + inst.cdem[x];
                    double sux = inst.csrv[u] + inst.csrv[x];
                    double dux = inst.dist_cc(u, x);
                    int sz0 = static_cast<int>(routes[s0].size());
                    int pa0 = (pos == 0) ? 0 : routes[s0][pos - 1];
                    int pb0 = (pos + 2 == sz0) ? 0 : routes[s0][pos + 2];
                    double old_p0 = slot_pen(s0, pc, pd);
                    double rem_p0 = (sz0 == 2) ? 0.0 : pen_route(inst, d0,
                        r_dist[s0] + edge_d(pa0, pb0) - edge_d(pa0, u) - dux - edge_d(x, pb0),
                        r_srv[s0] - sux, r_load[s0] - qux, pc, pd);
                    double rem_delta = rem_p0 - old_p0;

                    int best_d = -1, best_s = -1, best_g = 0;
                    bool best_rev = false;
                    double best_tot = -1e-6;

                    for (int pm : inst.cpat[u]) {
                        if (pm == mu) continue;
                        if (std::find(inst.cpat[x].begin(), inst.cpat[x].end(), pm) == inst.cpat[x].end()) continue;
                        int dt = -1;
                        for (int d = 1; d <= T; ++d) if (inst.pat_has_day(pm, d)) { dt = d; break; }
                        if (dt < 1 || dt == d0) continue;

                        int base = (dt - 1) * K;
                        bool tried_e = false;
                        for (int k = 0; k < K; ++k) {
                            int s = base + k;
                            const auto& rt = routes[s];
                            int sz = static_cast<int>(rt.size());
                            if (sz == 0) {
                                if (tried_e) continue;
                                tried_e = true;
                                double nd = inst.dist_dc(u) + dux + inst.dist_dc(x);
                                if (strict_feas && (qux > inst.day_Q[dt] || (inst.day_D[dt] > 0.0 && nd + sux > inst.day_D[dt] + FEAS_TOL))) continue;
                                double tot = rem_delta + pen_route(inst, dt, nd, sux, qux, pc, pd);
                                if (tot < best_tot) { best_tot = tot; best_d = dt; best_s = s; best_g = 0; best_rev = false; }
                                continue;
                            }
                            int nl = r_load[s] + qux;
                            if (strict_feas && nl > inst.day_Q[dt]) continue;
                            double old_ps = slot_pen(s, pc, pd);
                            for (int g = 0; g <= sz; ++g) {
                                int pa = (g == 0) ? 0 : rt[g - 1], pb = (g == sz) ? 0 : rt[g];
                                double df = edge_d(pa, u) + dux + edge_d(x, pb) - edge_d(pa, pb);
                                double dr = edge_d(pa, x) + dux + edge_d(u, pb) - edge_d(pa, pb);
                                bool rev = (dr < df);
                                double nd = r_dist[s] + (rev ? dr : df);
                                double ns = r_srv[s] + sux;
                                if (strict_feas && inst.day_D[dt] > 0.0 && nd + ns > inst.day_D[dt] + FEAS_TOL) continue;
                                double tot = rem_delta + pen_route(inst, dt, nd, ns, nl, pc, pd) - old_ps;
                                if (tot < best_tot) { best_tot = tot; best_d = dt; best_s = s; best_g = g; best_rev = rev; }
                            }
                        }
                    }
                    if (best_s >= 0) {
                        int new_m = inst.day_bit(best_d);
                        routes[s0].erase(routes[s0].begin() + pos, routes[s0].begin() + pos + 2);
                        cust_r[dn_idx(d0, u)] = -1; cust_pos[dn_idx(d0, u)] = -1;
                        cust_r[dn_idx(d0, x)] = -1; cust_pos[dn_idx(d0, x)] = -1;
                        int seg[2] = {best_rev ? x : u, best_rev ? u : x};
                        routes[best_s].insert(routes[best_s].begin() + best_g, seg, seg + 2);
                        cust_mask[u] = new_m; cust_mask[x] = new_m;
                        update_slot(s0);
                        update_slot(best_s);
                        ++moves_cnt;
                        any = true;
                        break;
                    }
                } else {
                    // Multi-frequency (freq >= 2) contiguous pair (u, x): check if u, x are adjacent on ALL active days of mu!
                    bool all_adj = true;
                    int d_slot[16], d_p1[16];
                    for (int d = 1; d <= T; ++d) {
                        if (!inst.pat_has_day(mu, d)) continue;
                        int su = cust_r[dn_idx(d, u)], sx = cust_r[dn_idx(d, x)];
                        if (su < 0 || su != sx) { all_adj = false; break; }
                        int pu = cust_pos[dn_idx(d, u)], px = cust_pos[dn_idx(d, x)];
                        if (std::abs(pu - px) != 1) { all_adj = false; break; }
                        d_slot[d] = su; d_p1[d] = std::min(pu, px);
                    }
                    if (!all_adj) continue;
                    int qux = inst.cdem[u] + inst.cdem[x];
                    double sux = inst.csrv[u] + inst.csrv[x];
                    double dux = inst.dist_cc(u, x);

                    double rem_dd[16] = {};
                    double ins_dd[16]; int ins_sl[16], ins_gp[16]; bool ins_rv[16];
                    for (int d = 1; d <= T; ++d) {
                        ins_dd[d] = 1e30; ins_sl[d] = -1; ins_gp[d] = 0; ins_rv[d] = false;
                        if (inst.pat_has_day(mu, d)) {
                            int s = d_slot[d], p1 = d_p1[d];
                            int sz = static_cast<int>(routes[s].size());
                            double op = slot_pen(s, pc, pd);
                            if (sz == 2) rem_dd[d] = -op;
                            else {
                                int a = routes[s][p1], b = routes[s][p1 + 1];
                                int pa = (p1 == 0) ? 0 : routes[s][p1 - 1];
                                int pb = (p1 + 2 == sz) ? 0 : routes[s][p1 + 2];
                                double nd = r_dist[s] + edge_d(pa, pb) - edge_d(pa, a) - dux - edge_d(b, pb);
                                rem_dd[d] = pen_route(inst, d, nd, r_srv[s] - sux, r_load[s] - qux, pc, pd) - op;
                            }
                        } else {
                            int base = (d - 1) * K;
                            bool te = false;
                            for (int k = 0; k < K; ++k) {
                                int s = base + k;
                                const auto& rt = routes[s];
                                int sz = static_cast<int>(rt.size());
                                if (sz == 0) {
                                    if (te) continue;
                                    te = true;
                                    double nd = inst.dist_dc(u) + dux + inst.dist_dc(x);
                                    if (strict_feas && (qux > inst.day_Q[d] || (inst.day_D[d] > 0.0 && nd + sux > inst.day_D[d] + FEAS_TOL))) continue;
                                    double dp = pen_route(inst, d, nd, sux, qux, pc, pd);
                                    if (dp < ins_dd[d]) { ins_dd[d] = dp; ins_sl[d] = s; ins_gp[d] = 0; ins_rv[d] = false; }
                                    continue;
                                }
                                int nl = r_load[s] + qux;
                                if (strict_feas && nl > inst.day_Q[d]) continue;
                                double op = slot_pen(s, pc, pd);
                                for (int g = 0; g <= sz; ++g) {
                                    int pa = (g == 0) ? 0 : rt[g - 1], pb = (g == sz) ? 0 : rt[g];
                                    double df = edge_d(pa, u) + dux + edge_d(x, pb) - edge_d(pa, pb);
                                    double dr = edge_d(pa, x) + dux + edge_d(u, pb) - edge_d(pa, pb);
                                    bool rev = (dr < df);
                                    double nd = r_dist[s] + (rev ? dr : df), ns = r_srv[s] + sux;
                                    if (strict_feas && inst.day_D[d] > 0.0 && nd + ns > inst.day_D[d] + FEAS_TOL) continue;
                                    double dp = pen_route(inst, d, nd, ns, nl, pc, pd) - op;
                                    if (dp < ins_dd[d]) { ins_dd[d] = dp; ins_sl[d] = s; ins_gp[d] = g; ins_rv[d] = rev; }
                                }
                            }
                        }
                    }
                    int best_pm = -1; double best_del = -1e-6;
                    for (int pm : inst.cpat[u]) {
                        if (pm == mu) continue;
                        if (std::find(inst.cpat[x].begin(), inst.cpat[x].end(), pm) == inst.cpat[x].end()) continue;
                        double tot = 0.0; bool pok = true;
                        for (int d = 1; d <= T; ++d) {
                            bool had = inst.pat_has_day(mu, d), want = inst.pat_has_day(pm, d);
                            if (had && !want) tot += rem_dd[d];
                            else if (!had && want) { if (ins_sl[d] < 0) { pok = false; break; } tot += ins_dd[d]; }
                        }
                        if (pok && tot < best_del) { best_del = tot; best_pm = pm; }
                    }
                    if (best_pm >= 0) {
                        for (int d = 1; d <= T; ++d) {
                            bool had = inst.pat_has_day(mu, d), want = inst.pat_has_day(best_pm, d);
                            if (had && !want) {
                                int s = d_slot[d], p1 = d_p1[d];
                                routes[s].erase(routes[s].begin() + p1, routes[s].begin() + p1 + 2);
                                cust_r[dn_idx(d, u)] = -1; cust_pos[dn_idx(d, u)] = -1;
                                cust_r[dn_idx(d, x)] = -1; cust_pos[dn_idx(d, x)] = -1;
                                update_slot(s);
                            } else if (!had && want) {
                                int seg[2] = {ins_rv[d] ? x : u, ins_rv[d] ? u : x};
                                routes[ins_sl[d]].insert(routes[ins_sl[d]].begin() + ins_gp[d], seg, seg + 2);
                                update_slot(ins_sl[d]);
                            }
                        }
                        cust_mask[u] = best_pm; cust_mask[x] = best_pm;
                        ++moves_cnt;
                        any = true;
                        break;
                    }
                }
            }
        }
        return any;
    }

    inline int can_shift_day(int u, int d_from, int d_to) const {
        int om = cust_mask[u];
        if (inst.pat_has_day(om, d_to)) return -1;
        int nm = (om ^ inst.day_bit(d_from)) | inst.day_bit(d_to);
        for (int p : inst.cpat[u]) if (p == nm) return nm;
        return -1;
    }

    // M9b: UNIFIED CROSS-DAY Top3 SWAP* (exact Vidal SWAP* between route s1 on d1 and route s2 on d2 != d1!)
    bool try_cross_day_swap_star_pair(int s1, int s2, double pc, double pd, bool strict_feas, int64_t& moves_cnt) {
        const auto& r1 = routes[s1];
        const auto& r2 = routes[s2];
        int n1 = static_cast<int>(r1.size()), n2 = static_cast<int>(r2.size());
        if (n1 == 0 || n2 == 0) return false;
        int d1 = slot_day[s1], d2 = slot_day[s2];
        if (d1 == d2) return false;

        // Identify movable customers on s1 (d1->d2) and s2 (d2->d1)
        std::vector<int> nm1(n1, -1), nm2(n2, -1);
        int cnt1 = 0, cnt2 = 0;
        for (int i = 0; i < n1; ++i) { nm1[i] = can_shift_day(r1[i], d1, d2); if (nm1[i] >= 0) ++cnt1; }
        for (int j = 0; j < n2; ++j) { nm2[j] = can_shift_day(r2[j], d2, d1); if (nm2[j] >= 0) ++cnt2; }
        if (cnt1 == 0 || cnt2 == 0) return false;

        double old_p = slot_pen(s1, pc, pd) + slot_pen(s2, pc, pd);
        u_in_r2_buf.resize(n1);
        v_in_r1_buf.resize(n2);
        rem_u_buf.resize(n1);
        rem_v_buf.resize(n2);
        for (int i = 0; i < n1; ++i) {
            u_in_r2_buf[i].reset();
            if (nm1[i] < 0) continue;
            int u = r1[i], pu = (i == 0) ? 0 : r1[i - 1], nu = (i + 1 == n1) ? 0 : r1[i + 1];
            rem_u_buf[i] = (n1 == 1) ? -r_dist[s1] : (edge_d(pu, nu) - edge_d(pu, u) - edge_d(u, nu));
            for (int g = 0; g <= n2; ++g) {
                int pa = (g == 0) ? 0 : r2[g - 1], pb = (g == n2) ? 0 : r2[g];
                u_in_r2_buf[i].push(edge_d(pa, u) + edge_d(u, pb) - edge_d(pa, pb), g);
            }
        }
        for (int j = 0; j < n2; ++j) {
            v_in_r1_buf[j].reset();
            if (nm2[j] < 0) continue;
            int v = r2[j], pv = (j == 0) ? 0 : r2[j - 1], nv = (j + 1 == n2) ? 0 : r2[j + 1];
            rem_v_buf[j] = (n2 == 1) ? -r_dist[s2] : (edge_d(pv, nv) - edge_d(pv, v) - edge_d(v, nv));
            for (int g = 0; g <= n1; ++g) {
                int pa = (g == 0) ? 0 : r1[g - 1], pb = (g == n1) ? 0 : r1[g];
                v_in_r1_buf[j].push(edge_d(pa, v) + edge_d(v, pb) - edge_d(pa, pb), g);
            }
        }

        double best_p = old_p - 1e-6;
        int bi = -1, bj = -1, bg1 = -1, bg2 = -1;
        for (int i = 0; i < n1; ++i) {
            if (nm1[i] < 0) continue;
            int u = r1[i], pu = (i == 0) ? 0 : r1[i - 1], nu = (i + 1 == n1) ? 0 : r1[i + 1];
            for (int j = 0; j < n2; ++j) {
                if (nm2[j] < 0) continue;
                int v = r2[j], pv = (j == 0) ? 0 : r2[j - 1], nv = (j + 1 == n2) ? 0 : r2[j + 1];
                int nl1 = r_load[s1] - inst.cdem[u] + inst.cdem[v];
                int nl2 = r_load[s2] - inst.cdem[v] + inst.cdem[u];
                if (strict_feas && (nl1 > inst.day_Q[d1] || nl2 > inst.day_Q[d2])) continue;

                double best_d1 = r_dist[s1] - edge_d(pu, u) - edge_d(u, nu) + edge_d(pu, v) + edge_d(v, nu);
                int g1 = i;
                for (int t = 0; t < 3; ++t) {
                    int g = v_in_r1_buf[j].pos[t];
                    if (g < 0 || g == i || g == i + 1) continue;
                    double c1 = r_dist[s1] + rem_u_buf[i] + v_in_r1_buf[j].dd[t];
                    if (c1 < best_d1) { best_d1 = c1; g1 = g; }
                    break;
                }
                double best_d2 = r_dist[s2] - edge_d(pv, v) - edge_d(v, nv) + edge_d(pv, u) + edge_d(u, nv);
                int g2 = j;
                for (int t = 0; t < 3; ++t) {
                    int g = u_in_r2_buf[i].pos[t];
                    if (g < 0 || g == j || g == j + 1) continue;
                    double c2 = r_dist[s2] + rem_v_buf[j] + u_in_r2_buf[i].dd[t];
                    if (c2 < best_d2) { best_d2 = c2; g2 = g; }
                    break;
                }
                double ns1 = r_srv[s1] - inst.csrv[u] + inst.csrv[v];
                double ns2 = r_srv[s2] - inst.csrv[v] + inst.csrv[u];
                if (strict_feas && ((inst.day_D[d1] > 0.0 && best_d1 + ns1 > inst.day_D[d1] + FEAS_TOL) ||
                                    (inst.day_D[d2] > 0.0 && best_d2 + ns2 > inst.day_D[d2] + FEAS_TOL))) continue;
                double np = pen_route(inst, d1, best_d1, ns1, nl1, pc, pd) + pen_route(inst, d2, best_d2, ns2, nl2, pc, pd);
                if (np < best_p) { best_p = np; bi = i; bj = j; bg1 = g1; bg2 = g2; }
            }
        }
        if (bi < 0) return false;
        int u = routes[s1][bi], v = routes[s2][bj];
        routes[s1].erase(routes[s1].begin() + bi);
        routes[s1].insert(routes[s1].begin() + ((bg1 > bi) ? (bg1 - 1) : bg1), v);
        routes[s2].erase(routes[s2].begin() + bj);
        routes[s2].insert(routes[s2].begin() + ((bg2 > bj) ? (bg2 - 1) : bg2), u);
        cust_r[dn_idx(d1, u)] = -1; cust_pos[dn_idx(d1, u)] = -1;
        cust_r[dn_idx(d2, v)] = -1; cust_pos[dn_idx(d2, v)] = -1;
        cust_mask[u] = nm1[bi];
        cust_mask[v] = nm2[bj];
        update_slot(s1);
        update_slot(s2);
        ++moves_cnt;
        return true;
    }

    // M14: CROSS-DAY 2-OPT* (BOTH Straight AND Reversed tail-exchange across DIFFERENT days!)
    bool try_cross_day_two_opt_star(double pc, double pd, bool strict_feas, int64_t& moves_cnt) {
        int T = inst.T;
        if (T < 2) return false;
        for (int d = 1; d <= T; ++d) compute_day_circles(d);
        double pad = 0.18 * inst.max_dist;
        bool any = false;

        for (int s1 = 0; s1 < S; ++s1) {
            if (routes[s1].empty()) continue;
            int d1 = slot_day[s1];
            for (int s2 = s1 + 1; s2 < S; ++s2) {
                if (routes[s1].empty()) break;
                int d2 = slot_day[s2];
                if (d2 == d1 || routes[s2].empty()) continue;
                double dx = r_cx[s1] - r_cx[s2], dy = r_cy[s1] - r_cy[s2];
                double thr = r_rad[s1] + r_rad[s2] + pad;
                if (dx * dx + dy * dy > thr * thr) continue;

                const auto& r1 = routes[s1];
                const auto& r2 = routes[s2];
                int n1 = static_cast<int>(r1.size()), n2 = static_cast<int>(r2.size());

                // Suffix movability (for Straight Option A & Reversed tail) + Prefix movability (for Reversed Option B)
                int min_cut1 = n1;
                while (min_cut1 > 0 && can_shift_day(r1[min_cut1 - 1], d1, d2) >= 0) --min_cut1;
                int min_cut2 = n2;
                while (min_cut2 > 0 && can_shift_day(r2[min_cut2 - 1], d2, d1) >= 0) --min_cut2;
                int max_pref2 = -1;
                while (max_pref2 + 1 < n2 && can_shift_day(r2[max_pref2 + 1], d2, d1) >= 0) ++max_pref2;

                double old_both = slot_pen(s1, pc, pd) + slot_pen(s2, pc, pd);
                double best_p = old_both - 1e-6;
                int bi = -2, bj = -2;
                bool best_rev = false;

                // Option A (Straight): [r1[0..i] + r2[j+1..n2-1]] on d1, [r2[0..j] + r1[i+1..n1-1]] on d2
                if (min_cut1 < n1 || min_cut2 < n2) {
                    for (int i = std::max(-1, min_cut1 - 1); i < n1; ++i) {
                        double p_d1 = (i < 0) ? 0.0 : p_dist[s1][i];
                        double p_s1 = (i < 0) ? 0.0 : p_srv[s1][i];
                        int p_l1 = (i < 0) ? 0 : p_load[s1][i];
                        int u = (i < 0) ? 0 : r1[i];
                        int nu = (i + 1 < n1) ? r1[i + 1] : 0;
                        double s_d1 = (i < 0) ? (r_dist[s1] - inst.dist_dc(r1[0])) : (r_dist[s1] - p_d1 - edge_d(u, nu));
                        double s_s1 = r_srv[s1] - p_s1;
                        int s_l1 = r_load[s1] - p_l1;

                        for (int j = std::max(-1, min_cut2 - 1); j < n2; ++j) {
                            if (i == n1 - 1 && j == n2 - 1) continue;
                            if (i == -1 && j == -1) continue;
                            double p_d2 = (j < 0) ? 0.0 : p_dist[s2][j];
                            double p_s2 = (j < 0) ? 0.0 : p_srv[s2][j];
                            int p_l2 = (j < 0) ? 0 : p_load[s2][j];
                            int v = (j < 0) ? 0 : r2[j];
                            int nv = (j + 1 < n2) ? r2[j + 1] : 0;
                            double s_d2 = (j < 0) ? (r_dist[s2] - inst.dist_dc(r2[0])) : (r_dist[s2] - p_d2 - edge_d(v, nv));
                            double s_s2 = r_srv[s2] - p_s2;
                            int s_l2 = r_load[s2] - p_l2;

                            int nl1 = p_l1 + s_l2, nl2 = p_l2 + s_l1;
                            if (strict_feas && (nl1 > inst.day_Q[d1] || nl2 > inst.day_Q[d2])) continue;
                            double nd1 = (nl1 == 0) ? 0.0 : (p_d1 + edge_d(u, nv) + s_d2);
                            double nd2 = (nl2 == 0) ? 0.0 : (p_d2 + edge_d(v, nu) + s_d1);
                            double ns1 = p_s1 + s_s2, ns2 = p_s2 + s_s1;
                            if (strict_feas && ((nl1 > 0 && inst.day_D[d1] > 0.0 && nd1 + ns1 > inst.day_D[d1] + FEAS_TOL) ||
                                                (nl2 > 0 && inst.day_D[d2] > 0.0 && nd2 + ns2 > inst.day_D[d2] + FEAS_TOL))) continue;
                            double np = ((nl1 > 0) ? pen_route(inst, d1, nd1, ns1, nl1, pc, pd) : 0.0)
                                      + ((nl2 > 0) ? pen_route(inst, d2, nd2, ns2, nl2, pc, pd) : 0.0);
                            if (np < best_p) { best_p = np; bi = i; bj = j; best_rev = false; }
                        }
                    }
                }

                // Option B (Reversed): [r1[0..i] + rev(r2[0..j])] on d1, [rev(r1[i+1..n1-1]) + r2[j+1..n2-1]] on d2
                if (min_cut1 < n1 && max_pref2 >= 0) {
                    for (int i = std::max(0, min_cut1 - 1); i < n1; ++i) {
                        double p_d1 = p_dist[s1][i], p_s1 = p_srv[s1][i];
                        int p_l1 = p_load[s1][i];
                        int u = r1[i], nu = (i + 1 < n1) ? r1[i + 1] : 0;
                        double s_d1 = r_dist[s1] - p_d1 - edge_d(u, nu);
                        double s_s1 = r_srv[s1] - p_s1;
                        int s_l1 = r_load[s1] - p_l1;

                        for (int j = 0; j <= max_pref2; ++j) {
                            double p_d2 = p_dist[s2][j], p_s2 = p_srv[s2][j];
                            int p_l2 = p_load[s2][j];
                            int v = r2[j], nv = (j + 1 < n2) ? r2[j + 1] : 0;
                            double s_d2 = r_dist[s2] - p_d2 - edge_d(v, nv);
                            double s_s2 = r_srv[s2] - p_s2;
                            int s_l2 = r_load[s2] - p_l2;

                            int nl1 = p_l1 + p_l2, nl2 = s_l1 + s_l2;
                            if (strict_feas && (nl1 > inst.day_Q[d1] || nl2 > inst.day_Q[d2])) continue;
                            double nd1 = p_d1 + inst.dist_cc(u, v) + p_d2;
                            double nd2 = 0.0;
                            if (nu == 0 && nv == 0) nd2 = 0.0;
                            else if (nu == 0) nd2 = inst.dist_dc(nv) + s_d2;
                            else if (nv == 0) nd2 = inst.dist_dc(r1.back()) + (s_d1 - inst.dist_dc(r1.back())) + inst.dist_dc(nu);
                            else nd2 = inst.dist_dc(r1.back()) + (s_d1 - inst.dist_dc(r1.back())) + inst.dist_cc(nu, nv) + s_d2;
                            double ns1 = p_s1 + p_s2, ns2 = s_s1 + s_s2;
                            if (strict_feas && ((inst.day_D[d1] > 0.0 && nd1 + ns1 > inst.day_D[d1] + FEAS_TOL) ||
                                                (nl2 > 0 && inst.day_D[d2] > 0.0 && nd2 + ns2 > inst.day_D[d2] + FEAS_TOL))) continue;
                            double np = pen_route(inst, d1, nd1, ns1, nl1, pc, pd)
                                      + ((nl2 > 0) ? pen_route(inst, d2, nd2, ns2, nl2, pc, pd) : 0.0);
                            if (np < best_p) { best_p = np; bi = i; bj = j; best_rev = true; }
                        }
                    }
                }

                if (bi >= -1 && best_p < old_both - 1e-6) {
                    std::vector<int> a_new, b_new;
                    if (!best_rev) {
                        for (int k = 0; k <= bi; ++k) a_new.push_back(r1[k]);
                        for (int k = bj + 1; k < n2; ++k) {
                            int c = r2[k];
                            a_new.push_back(c);
                            cust_r[dn_idx(d2, c)] = -1; cust_pos[dn_idx(d2, c)] = -1;
                            cust_mask[c] = (cust_mask[c] ^ inst.day_bit(d2)) | inst.day_bit(d1);
                        }
                        for (int k = 0; k <= bj; ++k) b_new.push_back(r2[k]);
                        for (int k = bi + 1; k < n1; ++k) {
                            int c = r1[k];
                            b_new.push_back(c);
                            cust_r[dn_idx(d1, c)] = -1; cust_pos[dn_idx(d1, c)] = -1;
                            cust_mask[c] = (cust_mask[c] ^ inst.day_bit(d1)) | inst.day_bit(d2);
                        }
                    } else {
                        for (int k = 0; k <= bi; ++k) a_new.push_back(r1[k]);
                        for (int k = bj; k >= 0; --k) {
                            int c = r2[k];
                            a_new.push_back(c);
                            cust_r[dn_idx(d2, c)] = -1; cust_pos[dn_idx(d2, c)] = -1;
                            cust_mask[c] = (cust_mask[c] ^ inst.day_bit(d2)) | inst.day_bit(d1);
                        }
                        for (int k = n1 - 1; k > bi; --k) {
                            int c = r1[k];
                            b_new.push_back(c);
                            cust_r[dn_idx(d1, c)] = -1; cust_pos[dn_idx(d1, c)] = -1;
                            cust_mask[c] = (cust_mask[c] ^ inst.day_bit(d1)) | inst.day_bit(d2);
                        }
                        for (int k = bj + 1; k < n2; ++k) b_new.push_back(r2[k]);
                    }
                    routes[s1].swap(a_new);
                    routes[s2].swap(b_new);
                    update_slot(s1);
                    update_slot(s2);
                    compute_day_circles(d1);
                    compute_day_circles(d2);
                    ++moves_cnt;
                    any = true;
                }
            }
        }
        return any;
    }

    // Run Cross-Day Top3 SWAP* across all overlapping route pairs on different days!
    bool run_cross_day_swap_star_all(double pc, double pd, bool strict_feas, int64_t& moves_cnt) {
        if (inst.T < 2) return false;
        for (int d = 1; d <= inst.T; ++d) compute_day_circles(d);
        double pad = 0.16 * inst.max_dist;
        bool any = false;
        for (int s1 = 0; s1 < S; ++s1) {
            if (routes[s1].empty()) continue;
            int d1 = slot_day[s1];
            for (int s2 = s1 + 1; s2 < S; ++s2) {
                if (routes[s1].empty()) break;
                int d2 = slot_day[s2];
                if (d2 == d1 || routes[s2].empty()) continue;
                double dx = r_cx[s1] - r_cx[s2], dy = r_cy[s1] - r_cy[s2];
                double thr = r_rad[s1] + r_rad[s2] + pad;
                if (dx * dx + dy * dy > thr * thr) continue;
                if (try_cross_day_swap_star_pair(s1, s2, pc, pd, strict_feas, moves_cnt)) {
                    any = true;
                    compute_day_circles(d1);
                    compute_day_circles(d2);
                }
            }
        }
        return any;
    }

    // M11: ATOMIC MULTI-DAY ROUTE-EVICTION & CLUSTER-DISSOLUTION OPERATOR!
    // Crosses multi-customer vehicle-count barriers (e.g. closing an extra route on Day d by atomically
    // shifting its customers to optimal alternative day-patterns excluding d, or moving them on day d!).
    bool try_route_eviction(double pc, double pd, bool strict_feas, XorShift64& rng, int64_t& moves_cnt) {
        int T = inst.T, K = inst.K;
        // Collect non-empty routes sorted by load (try lightest routes first - highest chance of elimination!)
        std::vector<std::pair<int, int>> cands;
        cands.reserve(S);
        for (int s = 0; s < S; ++s) {
            if (!routes[s].empty() && static_cast<int>(routes[s].size()) <= 18) {
                cands.push_back({r_load[s], s});
            }
        }
        if (cands.empty()) return false;
        std::sort(cands.begin(), cands.end());
        int n_try = std::min(static_cast<int>(cands.size()), 6);

        double base_pen = 0.0;
        for (int s = 0; s < S; ++s) base_pen += slot_pen(s, pc, pd);

        for (int ci = 0; ci < n_try; ++ci) {
            int s0 = cands[ci].second;
            if (routes[s0].empty()) continue;
            int d0 = slot_day[s0];
            std::vector<int> victims = routes[s0];
            // Check if at least half the victims have an alternative pattern excluding d0 (or can fit elsewhere)
            int alt_cnt = 0;
            for (int u : victims) {
                for (int pm : inst.cpat[u]) if (!inst.pat_has_day(pm, d0)) { ++alt_cnt; break; }
            }
            if (alt_cnt == 0) continue;

            // Snapshot state before speculative eviction!
            auto sav_routes = routes;
            auto sav_mask = cust_mask;

            // Remove all victims from ALL their active days (for those with alt pattern) or from s0 only
            std::vector<uint8_t> evict_all_days(victims.size(), 0);
            for (size_t i = 0; i < victims.size(); ++i) {
                int u = victims[i];
                for (int pm : inst.cpat[u]) if (!inst.pat_has_day(pm, d0)) { evict_all_days[i] = 1; break; }
            }

            // Erase victims from s0 first
            routes[s0].clear();
            for (int u : victims) { cust_r[dn_idx(d0, u)] = -1; cust_pos[dn_idx(d0, u)] = -1; }
            update_slot(s0);

            bool ok = true;
            // Reinsert victims in random or decreasing-demand order
            std::vector<int> v_ord(victims.size());
            std::iota(v_ord.begin(), v_ord.end(), 0);
            if (rng.uniform01() < 0.5) {
                std::sort(v_ord.begin(), v_ord.end(), [&](int a, int b) { return inst.cdem[victims[a]] > inst.cdem[victims[b]]; });
            } else {
                for (int i = static_cast<int>(v_ord.size()) - 1; i > 0; --i) std::swap(v_ord[i], v_ord[rng.next_int(i + 1)]);
            }

            for (int vi : v_ord) {
                int u = victims[vi];
                int qu = inst.cdem[u];
                double su = inst.csrv[u];
                int old_m = cust_mask[u];
                if (!evict_all_days[vi]) {
                    // Must stay on day d0, insert into ANOTHER route on day d0 (not s0!)
                    int bs = -1, bg = 0; double best_dp = 1e30;
                    int base = (d0 - 1) * K;
                    for (int k = 0; k < K; ++k) {
                        int s = base + k;
                        if (s == s0 || routes[s].empty()) continue;
                        int nl = r_load[s] + qu;
                        if (strict_feas && nl > inst.day_Q[d0]) continue;
                        double old_p = slot_pen(s, pc, pd);
                        const auto& rt = routes[s];
                        int sz = static_cast<int>(rt.size());
                        for (int g = 0; g <= sz; ++g) {
                            int pa = (g == 0) ? 0 : rt[g - 1], pb = (g == sz) ? 0 : rt[g];
                            double dd = edge_d(pa, u) + edge_d(u, pb) - edge_d(pa, pb);
                            double nd = r_dist[s] + dd, ns = r_srv[s] + su;
                            if (strict_feas && inst.day_D[d0] > 0.0 && nd + ns > inst.day_D[d0] + FEAS_TOL) continue;
                            double dp = pen_route(inst, d0, nd, ns, nl, pc, pd) - old_p;
                            if (dp < best_dp) { best_dp = dp; bs = s; bg = g; }
                        }
                    }
                    if (bs < 0) { ok = false; break; }
                    routes[bs].insert(routes[bs].begin() + bg, u);
                    update_slot(bs);
                } else {
                    // Pick best allowable pattern EXCLUDING d0 (removing u from old_m days not in cand, inserting into new days!)
                    double rem_d[16] = {};
                    double ins_d[16]; int ins_s[16], ins_g[16];
                    for (int d = 1; d <= T; ++d) {
                        ins_d[d] = 1e30; ins_s[d] = -1; ins_g[d] = 0;
                        if (d == d0) continue;
                        if (inst.pat_has_day(old_m, d)) {
                            int s = cust_r[dn_idx(d, u)];
                            int pos = cust_pos[dn_idx(d, u)];
                            int sz = static_cast<int>(routes[s].size());
                            double old_p = slot_pen(s, pc, pd);
                            if (sz == 1) rem_d[d] = -old_p;
                            else {
                                int pa = (pos == 0) ? 0 : routes[s][pos - 1];
                                int pb = (pos + 1 == sz) ? 0 : routes[s][pos + 1];
                                double nd = r_dist[s] + edge_d(pa, pb) - edge_d(pa, u) - edge_d(u, pb);
                                rem_d[d] = pen_route(inst, d, nd, r_srv[s] - su, r_load[s] - qu, pc, pd) - old_p;
                            }
                        } else {
                            int base = (d - 1) * K;
                            bool tried_e = false;
                            for (int k = 0; k < K; ++k) {
                                int s = base + k;
                                const auto& rt = routes[s];
                                int sz = static_cast<int>(rt.size());
                                if (sz == 0) {
                                    if (tried_e) continue;
                                    tried_e = true;
                                    double nd = 2.0 * inst.dist_dc(u);
                                    if (strict_feas && (qu > inst.day_Q[d] || (inst.day_D[d] > 0.0 && nd + su > inst.day_D[d] + FEAS_TOL))) continue;
                                    double dp = pen_route(inst, d, nd, su, qu, pc, pd);
                                    if (dp < ins_d[d]) { ins_d[d] = dp; ins_s[d] = s; ins_g[d] = 0; }
                                    continue;
                                }
                                int nl = r_load[s] + qu;
                                if (strict_feas && nl > inst.day_Q[d]) continue;
                                double old_p = slot_pen(s, pc, pd);
                                double bdd = 1e30; int bg = 0;
                                for (int g = 0; g <= sz; ++g) {
                                    int pa = (g == 0) ? 0 : rt[g - 1], pb = (g == sz) ? 0 : rt[g];
                                    double dd = edge_d(pa, u) + edge_d(u, pb) - edge_d(pa, pb);
                                    if (dd < bdd) { bdd = dd; bg = g; }
                                }
                                double nd = r_dist[s] + bdd, ns = r_srv[s] + su;
                                if (strict_feas && inst.day_D[d] > 0.0 && nd + ns > inst.day_D[d] + FEAS_TOL) continue;
                                double dp = pen_route(inst, d, nd, ns, nl, pc, pd) - old_p;
                                if (dp < ins_d[d]) { ins_d[d] = dp; ins_s[d] = s; ins_g[d] = bg; }
                            }
                        }
                    }
                    int best_m = -1; double best_del = 1e30;
                    for (int pm : inst.cpat[u]) {
                        if (inst.pat_has_day(pm, d0)) continue;
                        double tot = 0.0; bool pok = true;
                        for (int d = 1; d <= T; ++d) {
                            if (d == d0) continue;
                            bool had = inst.pat_has_day(old_m, d);
                            bool want = inst.pat_has_day(pm, d);
                            if (had && !want) tot += rem_d[d];
                            else if (!had && want) { if (ins_s[d] < 0) { pok = false; break; } tot += ins_d[d]; }
                        }
                        if (pok && tot < best_del) { best_del = tot; best_m = pm; }
                    }
                    if (best_m < 0) { ok = false; break; }
                    for (int d = 1; d <= T; ++d) {
                        if (d == d0) continue;
                        bool had = inst.pat_has_day(old_m, d);
                        bool want = inst.pat_has_day(best_m, d);
                        if (had && !want) {
                            int s = cust_r[dn_idx(d, u)], pos = cust_pos[dn_idx(d, u)];
                            routes[s].erase(routes[s].begin() + pos);
                            cust_r[dn_idx(d, u)] = -1; cust_pos[dn_idx(d, u)] = -1;
                            update_slot(s);
                        } else if (!had && want) {
                            routes[ins_s[d]].insert(routes[ins_s[d]].begin() + ins_g[d], u);
                            update_slot(ins_s[d]);
                        }
                    }
                    cust_mask[u] = best_m;
                }
            }

            double new_pen = 0.0;
            if (ok) {
                for (int s = 0; s < S; ++s) new_pen += slot_pen(s, pc, pd);
                // If within +2.5% of base_pen, run fast intra-polish on modified slots before judging!
                if (new_pen < base_pen * 1.025 && new_pen >= base_pen - 1e-6) {
                    int64_t tmp_mv = 0;
                    for (int s = 0; s < S; ++s) {
                        if (routes[s].size() >= 2 && routes[s] != sav_routes[s]) {
                            intra_polish_slot(s, tmp_mv);
                        }
                    }
                    new_pen = 0.0;
                    for (int s = 0; s < S; ++s) new_pen += slot_pen(s, pc, pd);
                }
            }
            if (ok && new_pen < base_pen - 1e-6) {
                ++moves_cnt;
                return true;
            }
            // Rollback cleanly!
            routes.swap(sav_routes);
            cust_mask.swap(sav_mask);
            std::fill(cust_r.begin(), cust_r.end(), -1);
            std::fill(cust_pos.begin(), cust_pos.end(), -1);
            for (int s = 0; s < S; ++s) update_slot(s);
        }
        return false;
    }

    void run_day_ls(int day, double pc, double pd, bool strict_feas, XorShift64& rng, int64_t& moves_cnt, bool fast_repair = false, bool allow_m6 = false) {
        (void)allow_m6;
        int K = inst.K;
        int base = (day - 1) * K;
        day_custs_buf.clear();
        for (int k = 0; k < K; ++k) for (int u : routes[base + k]) day_custs_buf.push_back(u);
        auto& day_custs = day_custs_buf;
        int nd = static_cast<int>(day_custs.size());
        if (nd == 0) return;

        bool inner_imp = true;
        int guard = 0;
        int max_g = fast_repair ? 5 : ((inst.total_visits > 250) ? 6 : 9);
        int max_nb = fast_repair ? 12 : ((inst.total_visits > 250) ? 14 : 18);
        while (inner_imp && ++guard <= max_g) {
            inner_imp = false;
            for (int i = nd - 1; i > 0; --i) std::swap(day_custs[i], day_custs[rng.next_int(i + 1)]);

            for (int u : day_custs) {
                int ru = cust_r[dn_idx(day, u)];
                if (ru < 0) continue;
                int pu = cust_pos[dn_idx(day, u)];
                int su = static_cast<int>(routes[ru].size());
                int last_t = when_tested[dn_idx(day, u)];
                when_tested[dn_idx(day, u)] = ++cur_time;

                int prev_u = (pu == 0) ? 0 : routes[ru][pu - 1];
                int next_u = (pu + 1 == su) ? 0 : routes[ru][pu + 1];
                double rem_u_dd = (su == 1) ? -r_dist[ru] : (edge_d(prev_u, next_u) - edge_d(prev_u, u) - edge_d(u, next_u));
                double pen_ru = slot_pen(ru, pc, pd);
                double pen_rem_u = (su == 1) ? 0.0 : pen_route(inst, day, r_dist[ru] + rem_u_dd, r_srv[ru] - inst.csrv[u], r_load[ru] - inst.cdem[u], pc, pd);

                bool has2 = (pu + 1 < su);
                int x = has2 ? routes[ru][pu + 1] : 0;
                int next_x = (pu + 2 < su) ? routes[ru][pu + 2] : 0;
                double rem_2_dd = 0.0, pen_rem_2 = 0.0;
                if (has2) {
                    rem_2_dd = (su == 2) ? -r_dist[ru] : (edge_d(prev_u, next_x) - edge_d(prev_u, u) - inst.dist_cc(u, x) - edge_d(x, next_x));
                    pen_rem_2 = (su == 2) ? 0.0 : pen_route(inst, day, r_dist[ru] + rem_2_dd, r_srv[ru] - inst.csrv[u] - inst.csrv[x], r_load[ru] - inst.cdem[u] - inst.cdem[x], pc, pd);
                }

                bool moved = false;
                int nb_lim = static_cast<int>(inst.corr[u].size());
                int act_nb = 0;
                for (int ni = 0; ni < nb_lim && act_nb < max_nb; ++ni) {
                    int v = inst.corr[u][ni];
                    int rv = cust_r[dn_idx(day, v)];
                    if (rv < 0) continue;
                    int ai = act_nb++;
                    if (r_when[ru] <= last_t && r_when[rv] <= last_t) continue;

                    int pv = cust_pos[dn_idx(day, v)];
                    int sv = static_cast<int>(routes[rv].size());
                    int prev_v = (pv == 0) ? 0 : routes[rv][pv - 1];
                    int next_v = (pv + 1 == sv) ? 0 : routes[rv][pv + 1];

                    if (ru == rv) {
                        if (pv != pu && pv != pu - 1) {
                            double dd = rem_u_dd + edge_d(v, u) + edge_d(u, next_v) - edge_d(v, next_v);
                            if (dd < -1e-7) {
                                routes[ru].erase(routes[ru].begin() + pu);
                                int ins = (pv < pu) ? (pv + 1) : pv;
                                routes[ru].insert(routes[ru].begin() + ins, u);
                                update_slot(ru);
                                ++moves_cnt; inner_imp = true; moved = true; break;
                            }
                        }
                        if (pu + 1 < pv) {
                            double dd = edge_d(u, v) + edge_d(next_u, next_v) - edge_d(u, next_u) - edge_d(v, next_v);
                            if (dd < -1e-7) {
                                std::reverse(routes[ru].begin() + pu + 1, routes[ru].begin() + pv + 1);
                                update_slot(ru);
                                ++moves_cnt; inner_imp = true; moved = true; break;
                            }
                        }
                        continue;
                    }

                    double pen_rv = slot_pen(rv, pc, pd);
                    double old_both = pen_ru + pen_rv;

                    // M1: Relocate u before/after v
                    {
                        double dd_a = edge_d(v, u) + edge_d(u, next_v) - edge_d(v, next_v);
                        double dd_b = edge_d(prev_v, u) + edge_d(u, v) - edge_d(prev_v, v);
                        bool use_b = (dd_b < dd_a);
                        double nd_v = r_dist[rv] + (use_b ? dd_b : dd_a);
                        double ns_v = r_srv[rv] + inst.csrv[u];
                        int nl_v = r_load[rv] + inst.cdem[u];
                        bool ok = !strict_feas || (nl_v <= inst.day_Q[day] && (inst.day_D[day] <= 0.0 || nd_v + ns_v <= inst.day_D[day] + FEAS_TOL));
                        if (ok && pen_rem_u + pen_route(inst, day, nd_v, ns_v, nl_v, pc, pd) < old_both - 1e-6) {
                            routes[ru].erase(routes[ru].begin() + pu);
                            routes[rv].insert(routes[rv].begin() + (use_b ? pv : pv + 1), u);
                            update_slot(ru); update_slot(rv);
                            ++moves_cnt; inner_imp = true; moved = true; break;
                        }
                    }

                    // M2: 2-Relocate (u, x)
                    if (has2) {
                        double dux = inst.dist_cc(u, x);
                        double dd_f = edge_d(v, u) + dux + edge_d(x, next_v) - edge_d(v, next_v);
                        double dd_r = edge_d(v, x) + dux + edge_d(u, next_v) - edge_d(v, next_v);
                        bool rev = (dd_r < dd_f);
                        double nd_v = r_dist[rv] + (rev ? dd_r : dd_f);
                        double ns_v = r_srv[rv] + inst.csrv[u] + inst.csrv[x];
                        int nl_v = r_load[rv] + inst.cdem[u] + inst.cdem[x];
                        bool ok = !strict_feas || (nl_v <= inst.day_Q[day] && (inst.day_D[day] <= 0.0 || nd_v + ns_v <= inst.day_D[day] + FEAS_TOL));
                        if (ok && pen_rem_2 + pen_route(inst, day, nd_v, ns_v, nl_v, pc, pd) < old_both - 1e-6) {
                            routes[ru].erase(routes[ru].begin() + pu, routes[ru].begin() + pu + 2);
                            int seg[2] = {rev ? x : u, rev ? u : x};
                            routes[rv].insert(routes[rv].begin() + pv + 1, seg, seg + 2);
                            update_slot(ru); update_slot(rv);
                            ++moves_cnt; inner_imp = true; moved = true; break;
                        }
                    }

                    // M4: Swap(1,1)
                    {
                        double nd1 = r_dist[ru] - edge_d(prev_u, u) - edge_d(u, next_u) + edge_d(prev_u, v) + edge_d(v, next_u);
                        double nd2 = r_dist[rv] - edge_d(prev_v, v) - edge_d(v, next_v) + edge_d(prev_v, u) + edge_d(u, next_v);
                        double ns1 = r_srv[ru] - inst.csrv[u] + inst.csrv[v];
                        double ns2 = r_srv[rv] - inst.csrv[v] + inst.csrv[u];
                        int nl1 = r_load[ru] - inst.cdem[u] + inst.cdem[v];
                        int nl2 = r_load[rv] - inst.cdem[v] + inst.cdem[u];
                        bool ok = !strict_feas || (nl1 <= inst.day_Q[day] && nl2 <= inst.day_Q[day]
                            && (inst.day_D[day] <= 0.0 || (nd1 + ns1 <= inst.day_D[day] + FEAS_TOL && nd2 + ns2 <= inst.day_D[day] + FEAS_TOL)));
                        if (ok && pen_route(inst, day, nd1, ns1, nl1, pc, pd) + pen_route(inst, day, nd2, ns2, nl2, pc, pd) < old_both - 1e-6) {
                            routes[ru][pu] = v; routes[rv][pv] = u;
                            update_slot(ru); update_slot(rv);
                            ++moves_cnt; inner_imp = true; moved = true; break;
                        }
                    }

                    // M5/M6: Swap(2,1) & Swap(2,2)
                    if (has2 && !fast_repair && ai < 8) {
                        double dux = inst.dist_cc(u, x);
                        double nd1 = r_dist[ru] - edge_d(prev_u, u) - dux - edge_d(x, next_x) + edge_d(prev_u, v) + edge_d(v, next_x);
                        double nd2f = r_dist[rv] - edge_d(prev_v, v) - edge_d(v, next_v) + edge_d(prev_v, u) + dux + edge_d(x, next_v);
                        double nd2r = r_dist[rv] - edge_d(prev_v, v) - edge_d(v, next_v) + edge_d(prev_v, x) + dux + edge_d(u, next_v);
                        bool rev = (nd2r < nd2f);
                        double nd2 = rev ? nd2r : nd2f;
                        double ns1 = r_srv[ru] - inst.csrv[u] - inst.csrv[x] + inst.csrv[v];
                        double ns2 = r_srv[rv] - inst.csrv[v] + inst.csrv[u] + inst.csrv[x];
                        int nl1 = r_load[ru] - inst.cdem[u] - inst.cdem[x] + inst.cdem[v];
                        int nl2 = r_load[rv] - inst.cdem[v] + inst.cdem[u] + inst.cdem[x];
                        bool ok = !strict_feas || (nl1 <= inst.day_Q[day] && nl2 <= inst.day_Q[day]
                            && (inst.day_D[day] <= 0.0 || (nd1 + ns1 <= inst.day_D[day] + FEAS_TOL && nd2 + ns2 <= inst.day_D[day] + FEAS_TOL)));
                        if (ok && pen_route(inst, day, nd1, ns1, nl1, pc, pd) + pen_route(inst, day, nd2, ns2, nl2, pc, pd) < old_both - 1e-6) {
                            routes[ru].erase(routes[ru].begin() + pu + 1);
                            routes[ru][pu] = v;
                            routes[rv][pv] = rev ? x : u;
                            routes[rv].insert(routes[rv].begin() + pv + 1, rev ? u : x);
                            update_slot(ru); update_slot(rv);
                            ++moves_cnt; inner_imp = true; moved = true; break;
                        }
                        if (!fast_repair && pv + 1 < sv) {
                            int y = routes[rv][pv + 1], next_y = (pv + 2 < sv) ? routes[rv][pv + 2] : 0;
                            double dvy = inst.dist_cc(v, y);
                            double a1f = r_dist[ru] - edge_d(prev_u, u) - dux - edge_d(x, next_x) + edge_d(prev_u, v) + dvy + edge_d(y, next_x);
                            double a1r = r_dist[ru] - edge_d(prev_u, u) - dux - edge_d(x, next_x) + edge_d(prev_u, y) + dvy + edge_d(v, next_x);
                            double a2f = r_dist[rv] - edge_d(prev_v, v) - dvy - edge_d(y, next_y) + edge_d(prev_v, u) + dux + edge_d(x, next_y);
                            double a2r = r_dist[rv] - edge_d(prev_v, v) - dvy - edge_d(y, next_y) + edge_d(prev_v, x) + dux + edge_d(u, next_y);
                            bool r1_rev = (a1r < a1f), r2_rev = (a2r < a2f);
                            double d1_22 = r1_rev ? a1r : a1f, d2_22 = r2_rev ? a2r : a2f;
                            double s1_22 = r_srv[ru] - inst.csrv[u] - inst.csrv[x] + inst.csrv[v] + inst.csrv[y];
                            double s2_22 = r_srv[rv] - inst.csrv[v] - inst.csrv[y] + inst.csrv[u] + inst.csrv[x];
                            int l1_22 = r_load[ru] - inst.cdem[u] - inst.cdem[x] + inst.cdem[v] + inst.cdem[y];
                            int l2_22 = r_load[rv] - inst.cdem[v] - inst.cdem[y] + inst.cdem[u] + inst.cdem[x];
                            bool ok22 = !strict_feas || (l1_22 <= inst.day_Q[day] && l2_22 <= inst.day_Q[day]
                                && (inst.day_D[day] <= 0.0 || (d1_22 + s1_22 <= inst.day_D[day] + FEAS_TOL && d2_22 + s2_22 <= inst.day_D[day] + FEAS_TOL)));
                            if (ok22 && pen_route(inst, day, d1_22, s1_22, l1_22, pc, pd) + pen_route(inst, day, d2_22, s2_22, l2_22, pc, pd) < old_both - 1e-6) {
                                routes[ru][pu] = r1_rev ? y : v; routes[ru][pu + 1] = r1_rev ? v : y;
                                routes[rv][pv] = r2_rev ? x : u; routes[rv][pv + 1] = r2_rev ? u : x;
                                update_slot(ru); update_slot(rv);
                                ++moves_cnt; inner_imp = true; moved = true; break;
                            }
                        }
                    }

                    // M8: O(1) Prefix-Cached Cross-Route 2-Opt* (Straight & Reversed!)
                    if (ai < 12) {
                        double p_du = p_dist[ru][pu], p_su = p_srv[ru][pu]; int p_lu = p_load[ru][pu];
                        double s_du = r_dist[ru] - p_du - edge_d(u, next_u), s_su = r_srv[ru] - p_su; int s_lu = r_load[ru] - p_lu;
                        double p_dv = p_dist[rv][pv], p_sv = p_srv[rv][pv]; int p_lv = p_load[rv][pv];
                        double s_dv = r_dist[rv] - p_dv - edge_d(v, next_v), s_sv = r_srv[rv] - p_sv; int s_lv = r_load[rv] - p_lv;

                        double nd1_a = p_du + edge_d(u, next_v) + s_dv;
                        double nd2_a = p_dv + edge_d(v, next_u) + s_du;
                        int nl1_a = p_lu + s_lv, nl2_a = p_lv + s_lu;
                        double ns1_a = p_su + s_sv, ns2_a = p_sv + s_su;
                        bool ok_a = !strict_feas || (nl1_a <= inst.day_Q[day] && nl2_a <= inst.day_Q[day]
                            && (inst.day_D[day] <= 0.0 || (nd1_a + ns1_a <= inst.day_D[day] + FEAS_TOL && nd2_a + ns2_a <= inst.day_D[day] + FEAS_TOL)));
                        double pa = ok_a ? (pen_route(inst, day, nd1_a, ns1_a, nl1_a, pc, pd) + pen_route(inst, day, nd2_a, ns2_a, nl2_a, pc, pd)) : 1e30;

                        double nd1_b = p_du + inst.dist_cc(u, v) + p_dv;
                        double nd2_b = 0.0;
                        if (next_u == 0 && next_v == 0) nd2_b = 0.0;
                        else if (next_u == 0) nd2_b = inst.dist_dc(next_v) + s_dv;
                        else if (next_v == 0) nd2_b = inst.dist_dc(routes[ru].back()) + (s_du - inst.dist_dc(routes[ru].back())) + inst.dist_dc(next_u);
                        else nd2_b = inst.dist_dc(routes[ru].back()) + (s_du - inst.dist_dc(routes[ru].back())) + inst.dist_cc(next_u, next_v) + s_dv;
                        int nl1_b = p_lu + p_lv, nl2_b = s_lu + s_lv;
                        double ns1_b = p_su + p_sv, ns2_b = s_su + s_sv;
                        bool ok_b = !strict_feas || (nl1_b <= inst.day_Q[day] && nl2_b <= inst.day_Q[day]
                            && (inst.day_D[day] <= 0.0 || (nd1_b + ns1_b <= inst.day_D[day] + FEAS_TOL && (nl2_b == 0 || nd2_b + ns2_b <= inst.day_D[day] + FEAS_TOL))));
                        double pb = ok_b ? (pen_route(inst, day, nd1_b, ns1_b, nl1_b, pc, pd) + ((nl2_b > 0) ? pen_route(inst, day, nd2_b, ns2_b, nl2_b, pc, pd) : 0.0)) : 1e30;

                        if (std::min(pa, pb) < old_both - 1e-6) {
                            std::vector<int> a_new, b_new;
                            if (pa <= pb) {
                                for (int k = 0; k <= pu; ++k) a_new.push_back(routes[ru][k]);
                                for (int k = pv + 1; k < sv; ++k) a_new.push_back(routes[rv][k]);
                                for (int k = 0; k <= pv; ++k) b_new.push_back(routes[rv][k]);
                                for (int k = pu + 1; k < su; ++k) b_new.push_back(routes[ru][k]);
                            } else {
                                for (int k = 0; k <= pu; ++k) a_new.push_back(routes[ru][k]);
                                for (int k = pv; k >= 0; --k) a_new.push_back(routes[rv][k]);
                                for (int k = su - 1; k > pu; --k) b_new.push_back(routes[ru][k]);
                                for (int k = pv + 1; k < sv; ++k) b_new.push_back(routes[rv][k]);
                            }
                            routes[ru].swap(a_new); routes[rv].swap(b_new);
                            update_slot(ru); update_slot(rv);
                            ++moves_cnt; inner_imp = true; moved = true; break;
                        }
                    }
                }

                // Also try opening an empty slot on the same day if ru is overloaded or shorter!
                if (!moved && su > 1) {
                    int fs = -1;
                    for (int k = 0; k < K; ++k) if (routes[base + k].empty()) { fs = base + k; break; }
                    if (fs >= 0) {
                        double nd_s = 2.0 * inst.dist_dc(u);
                        bool ok = !strict_feas || (inst.cdem[u] <= inst.day_Q[day] && (inst.day_D[day] <= 0.0 || nd_s + inst.csrv[u] <= inst.day_D[day] + FEAS_TOL));
                        if (ok && pen_rem_u + pen_route(inst, day, nd_s, inst.csrv[u], inst.cdem[u], pc, pd) < pen_ru - 1e-6) {
                            routes[ru].erase(routes[ru].begin() + pu);
                            routes[fs].push_back(u);
                            update_slot(ru); update_slot(fs);
                            ++moves_cnt; inner_imp = true;
                        }
                    }
                }
            }
        }

        // Intra-route 2-opt + Or-opt(1,2,3) ONLY on modified slots of day!
        for (int k = 0; k < K; ++k) {
            int s = base + k;
            if (routes[s].size() >= 2 && r_when[s] > r_intra_when[s]) {
                intra_polish_slot(s, moves_cnt);
                r_intra_when[s] = cur_time;
            }
        }
    }

    void run_day_swap_star(int day, double pc, double pd, bool strict_feas, int64_t& moves_cnt) {
        int K = inst.K;
        if (K < 2) return;
        int base = (day - 1) * K;
        compute_day_circles(day);
        double pad = 0.14 * inst.max_dist;
        int sw_start = cur_time;
        for (int k1 = 0; k1 < K; ++k1) {
            int s1 = base + k1;
            if (routes[s1].empty()) continue;
            for (int k2 = k1 + 1; k2 < K; ++k2) {
                int s2 = base + k2;
                if (routes[s2].empty()) continue;
                if (r_when[s1] <= day_last_swap_star[day] && r_when[s2] <= day_last_swap_star[day]) continue;
                double dx = r_cx[s1] - r_cx[s2], dy = r_cy[s1] - r_cy[s2];
                double thr = r_rad[s1] + r_rad[s2] + pad;
                if (dx * dx + dy * dy > thr * thr) continue;
                try_swap_star_pair(s1, s2, pc, pd, strict_feas, moves_cnt);
            }
        }
        day_last_swap_star[day] = sw_start;
    }

    void run(
        double pc,
        double pd,
        bool strict_feas,
        bool allow_pattern_move,
        bool use_swap_star,
        XorShift64& rng,
        int64_t& moves_cnt,
        bool exact_m10 = false,
        bool only_infeas_m10 = false
    ) {
        bool outer_imp = true;
        int outer_guard = 0;
        int max_outer = exact_m10 ? 5 : (only_infeas_m10 ? 2 : 3);
        double p_cross = (inst.total_visits <= 260) ? 0.50 : 0.15;
        bool do_cross = exact_m10 || (use_swap_star && !only_infeas_m10 && p_cross > 0.0 && rng.uniform01() < p_cross);
        while (outer_imp && ++outer_guard <= max_outer) {
            outer_imp = false;
            for (int d = 1; d <= inst.T; ++d) {
                if (!day_dirty[d]) continue;
                day_dirty[d] = 0;
                int64_t before = moves_cnt;
                run_day_ls(d, pc, pd, strict_feas, rng, moves_cnt, only_infeas_m10, exact_m10);
                if (moves_cnt > before) outer_imp = true;
            }
            if (allow_pattern_move) {
                if (try_pattern_reassignment(pc, pd, strict_feas, !exact_m10, rng, moves_cnt, only_infeas_m10)) outer_imp = true;
                if (do_cross) {
                    if (try_cross_day_swap_star(pc, pd, strict_feas, rng, moves_cnt)) outer_imp = true;
                    if ((exact_m10 || outer_guard == 1) && try_cross_day_pair_relocate(pc, pd, strict_feas, rng, moves_cnt)) outer_imp = true;
                    if ((exact_m10 || (outer_guard == 1 && rng.uniform01() < 0.50)) && try_cross_day_two_opt_star(pc, pd, strict_feas, moves_cnt)) outer_imp = true;
                    if ((exact_m10 || (outer_guard == 1 && rng.uniform01() < 0.40)) && try_route_eviction(pc, pd, strict_feas, rng, moves_cnt)) outer_imp = true;
                }
            }
        }
        if (use_swap_star) {
            bool sw_imp = false;
            for (int d = 1; d <= inst.T; ++d) {
                int64_t before = moves_cnt;
                run_day_swap_star(d, pc, pd, strict_feas, moves_cnt);
                if (moves_cnt > before) {
                    sw_imp = true;
                    run_day_ls(d, pc, pd, strict_feas, rng, moves_cnt, false, exact_m10);
                }
            }
            if (allow_pattern_move && (exact_m10 || do_cross)) {
                if (run_cross_day_swap_star_all(pc, pd, strict_feas, moves_cnt)) {
                    sw_imp = true;
                    for (int d = 1; d <= inst.T; ++d) if (day_dirty[d]) {
                        day_dirty[d] = 0;
                        run_day_ls(d, pc, pd, strict_feas, rng, moves_cnt, false, exact_m10);
                    }
                }
            }
            if (sw_imp && allow_pattern_move) {
                if (try_pattern_reassignment(pc, pd, strict_feas, !exact_m10, rng, moves_cnt, only_infeas_m10)) {
                    for (int d = 1; d <= inst.T; ++d) if (day_dirty[d]) {
                        day_dirty[d] = 0;
                        run_day_ls(d, pc, pd, strict_feas, rng, moves_cnt, false, exact_m10);
                    }
                }
            }
        }
    }
};

// Component 2: Per-Day Exact Banded Limited-Fleet Prins Split (SplitLF-PV) & Clarke-Wright!
std::vector<std::vector<int>> split_day_lf(
    const PVRPInstance& inst,
    int day,
    const std::vector<int>& tour,
    double pc,
    double pd
) {
    int n = static_cast<int>(tour.size());
    if (n == 0) return {};
    int K = inst.K;
    int Q = inst.day_Q[day];
    double D = inst.day_D[day];

    std::vector<std::vector<double>> dp(K + 1, std::vector<double>(n + 1, 1e30));
    std::vector<std::vector<int>> prev(K + 1, std::vector<int>(n + 1, 0));
    dp[0][0] = 0.0;

    int max_ld = Q + std::max(inst.max_dem, Q / 2);
    double max_dur = (D > 0.0) ? (D * 1.45) : 1e30;

    for (int k = 1; k <= K; ++k) {
        for (int i = 0; i < n; ++i) {
            if (dp[k - 1][i] >= 1e29) continue;
            int load = 0;
            double inner = 0.0, srv = 0.0;
            for (int j = i; j < n; ++j) {
                int u = tour[j];
                load += inst.cdem[u];
                srv += inst.csrv[u];
                if (j == i) inner = inst.dist_dc(u);
                else inner += inst.dist_cc(tour[j - 1], u);
                if (j > i && load > max_ld && k < K) break;
                double r_dist = inner + inst.dist_dc(u);
                if (j > i && D > 0.0 && r_dist + srv > max_dur && k < K) break;
                double cand = dp[k - 1][i] + pen_route(inst, day, r_dist, srv, load, pc, pd);
                if (cand < dp[k][j + 1] - 1e-9) {
                    dp[k][j + 1] = cand;
                    prev[k][j + 1] = i;
                }
            }
        }
    }

    int best_k = 1;
    double best_v = 1e30;
    for (int k = 1; k <= K; ++k) if (dp[k][n] < best_v) { best_v = dp[k][n]; best_k = k; }
    if (best_v >= 1e29) {
        std::vector<std::vector<int>> fb(K);
        for (int i = 0; i < n; ++i) fb[i % K].push_back(tour[i]);
        return fb;
    }

    std::vector<std::vector<int>> out;
    int cur = n, ck = best_k;
    while (cur > 0 && ck > 0) {
        int st = prev[ck][cur];
        std::vector<int> r;
        for (int i = st; i < cur; ++i) r.push_back(tour[i]);
        out.push_back(std::move(r));
        cur = st; --ck;
    }
    std::reverse(out.begin(), out.end());
    return out;
}

// Balanced-Load / Randomized Pattern Selection + Per-Day Clarke-Wright Savings!
std::vector<std::pair<int, std::vector<int>>> construct_pvrp_cw(
    const PVRPInstance& inst,
    XorShift64* rng = nullptr,
    bool randomize_patterns = false
) {
    std::vector<std::vector<int>> day_custs(inst.T + 1);
    std::vector<int> day_load_est(inst.T + 1, 0);

    // Assign each customer an allowable pattern (balancing daily demand if deterministic!)
    std::vector<int> ord(inst.N);
    std::iota(ord.begin(), ord.end(), 1);
    if (rng && randomize_patterns) {
        for (int i = inst.N - 1; i > 0; --i) std::swap(ord[i], ord[rng->next_int(i + 1)]);
    } else {
        // Assign fixed-pattern customers first, then higher-demand customers to balance daily load
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            if (inst.cpat[a].size() != inst.cpat[b].size()) return inst.cpat[a].size() < inst.cpat[b].size();
            return inst.cdem[a] > inst.cdem[b];
        });
    }

    bool use_spatial_sector = (randomize_patterns && rng && rng->uniform01() < 0.55);
    double ang_off = (rng ? rng->uniform01() * 6.283185307179586 : 0.0);
    std::vector<int> day_perm(inst.T);
    std::iota(day_perm.begin(), day_perm.end(), 1);
    if (use_spatial_sector && rng) {
        for (int i = inst.T - 1; i > 0; --i) std::swap(day_perm[i], day_perm[rng->next_int(i + 1)]);
    }

    for (int u : ord) {
        const auto& pats = inst.cpat[u];
        int chosen = pats[0];
        if (pats.size() > 1) {
            if (use_spatial_sector) {
                // Spatial-Sector Pattern Alignment: map customer angle around depot to a preferred day sector!
                double ang = std::atan2(inst.cy[u] - inst.depot_y, inst.cx[u] - inst.depot_x) + ang_off;
                while (ang < 0.0) ang += 6.283185307179586;
                while (ang >= 6.283185307179586) ang -= 6.283185307179586;
                int pref_idx = std::min(inst.T - 1, static_cast<int>(std::floor(ang / 6.283185307179586 * inst.T)));
                int pref_d = day_perm[pref_idx];
                double best_sc = 1e30;
                for (int m : pats) {
                    double peak = 0.0;
                    for (int d = 1; d <= inst.T; ++d) {
                        if (inst.pat_has_day(m, d)) {
                            double cap_tot = std::max(1.0, static_cast<double>(inst.K * inst.day_Q[d]));
                            peak = std::max(peak, static_cast<double>(day_load_est[d] + inst.cdem[u]) / cap_tot);
                        }
                    }
                    double bonus = inst.pat_has_day(m, pref_d) ? -0.35 : 0.0;
                    double sc = peak + bonus + 0.04 * rng->uniform01();
                    if (sc < best_sc) { best_sc = sc; chosen = m; }
                }
            } else if (randomize_patterns && rng && rng->uniform01() < 0.60) {
                chosen = pats[rng->next_int(static_cast<int>(pats.size()))];
            } else {
                // Pick pattern minimizing max daily load utilization across its active days
                double best_sc = 1e30;
                for (int m : pats) {
                    double peak = 0.0;
                    for (int d = 1; d <= inst.T; ++d) {
                        if (inst.pat_has_day(m, d)) {
                            double cap_tot = std::max(1.0, static_cast<double>(inst.K * inst.day_Q[d]));
                            peak = std::max(peak, static_cast<double>(day_load_est[d] + inst.cdem[u]) / cap_tot);
                        }
                    }
                    if (rng) peak += 0.05 * rng->uniform01();
                    if (peak < best_sc) { best_sc = peak; chosen = m; }
                }
            }
        }
        for (int d = 1; d <= inst.T; ++d) {
            if (inst.pat_has_day(chosen, d)) {
                day_custs[d].push_back(u);
                day_load_est[d] += inst.cdem[u];
            }
        }
    }

    std::vector<std::pair<int, std::vector<int>>> all_routes;
    for (int d = 1; d <= inst.T; ++d) {
        const auto& cs = day_custs[d];
        if (cs.empty()) continue;
        int m = static_cast<int>(cs.size());
        std::vector<std::vector<int>> rts(m);
        std::vector<int> r_ld(m), c_r(inst.N + 1, -1);
        std::vector<double> r_dist(m), r_srv(m);
        for (int i = 0; i < m; ++i) {
            int u = cs[i];
            rts[i] = {u};
            r_ld[i] = inst.cdem[u];
            r_dist[i] = 2.0 * inst.dist_dc(u);
            r_srv[i] = inst.csrv[u];
            c_r[u] = i;
        }
        struct Sav { double s; int u, v; };
        std::vector<Sav> savs;
        savs.reserve(static_cast<size_t>(m) * m / 2);
        for (int i = 0; i < m; ++i) {
            for (int j = i + 1; j < m; ++j) {
                int u = cs[i], v = cs[j];
                double sv = inst.dist_dc(u) + inst.dist_dc(v) - inst.dist_cc(u, v);
                if (rng) sv *= (0.90 + 0.20 * rng->uniform01());
                savs.push_back({sv, u, v});
            }
        }
        std::sort(savs.begin(), savs.end(), [](const Sav& a, const Sav& b) { return a.s > b.s; });

        int Q = inst.day_Q[d];
        double D = inst.day_D[d];
        for (const auto& sv : savs) {
            int ra = c_r[sv.u], rb = c_r[sv.v];
            if (ra < 0 || rb < 0 || ra == rb) continue;
            auto& a = rts[ra];
            auto& b = rts[rb];
            bool u_f = (a.front() == sv.u), u_b = (a.back() == sv.u);
            bool v_f = (b.front() == sv.v), v_b = (b.back() == sv.v);
            if (!(u_f || u_b) || !(v_f || v_b)) continue;
            if (r_ld[ra] + r_ld[rb] > Q) continue;
            double nd = r_dist[ra] + r_dist[rb] - inst.dist_dc(sv.u) - inst.dist_dc(sv.v) + inst.dist_cc(sv.u, sv.v);
            double ns = r_srv[ra] + r_srv[rb];
            if (D > 0.0 && nd + ns > D + FEAS_TOL) continue;
            if (u_f && !u_b) std::reverse(a.begin(), a.end());
            if (v_b && !v_f) std::reverse(b.begin(), b.end());
            for (int w : b) { a.push_back(w); c_r[w] = ra; }
            b.clear();
            r_ld[ra] += r_ld[rb];
            r_dist[ra] = nd;
            r_srv[ra] = ns;
        }
        for (auto& rt : rts) if (!rt.empty()) all_routes.push_back({d, std::move(rt)});
    }
    return all_routes;
}

// Component 3: HGS-PVRP Individual, BPD, PIX & PV-SREX Crossovers, SubPop!
struct IndividualPV {
    std::vector<std::pair<int, std::vector<int>>> routes;
    std::vector<std::vector<int>> day_tours; // 1..T
    std::vector<int> cust_mask;              // 1..N
    std::vector<int> day_succ;               // (T+1)*(N+1)
    double dist = 0.0;
    double cap_ex = 0.0;
    double dur_ex = 0.0;
    double pen_cost = 0.0;
    double biased_fitness = 0.0;

    void finalize(const PVRPInstance& inst, double pc, double pd) {
        day_tours.assign(inst.T + 1, {});
        cust_mask.assign(inst.N + 1, 0);
        day_succ.assign(static_cast<size_t>(inst.T + 1) * (inst.N + 1), 0);
        dist = 0.0; cap_ex = 0.0; dur_ex = 0.0;

        std::vector<std::vector<std::pair<double, int>>> by_d(inst.T + 1);
        for (int ri = 0; ri < static_cast<int>(routes.size()); ++ri) {
            int d = routes[ri].first;
            const auto& rt = routes[ri].second;
            if (rt.empty()) continue;
            auto ev = eval_route(inst, rt);
            dist += ev.dist;
            if (ev.load > inst.day_Q[d]) cap_ex += static_cast<double>(ev.load - inst.day_Q[d]);
            if (inst.day_D[d] > 0.0 && ev.dist + ev.srv > inst.day_D[d]) dur_ex += (ev.dist + ev.srv - inst.day_D[d]);
            double sx = 0.0, sy = 0.0;
            for (int u : rt) { sx += inst.cx[u]; sy += inst.cy[u]; }
            double ang = std::atan2(sy / rt.size() - inst.depot_y, sx / rt.size() - inst.depot_x);
            by_d[d].push_back({ang, ri});
        }
        std::vector<std::pair<int, std::vector<int>>> clean;
        for (int d = 1; d <= inst.T; ++d) {
            std::sort(by_d[d].begin(), by_d[d].end());
            int db = inst.day_bit(d);
            for (const auto& kv : by_d[d]) {
                const auto& rt = routes[kv.second].second;
                for (size_t i = 0; i < rt.size(); ++i) {
                    int u = rt[i];
                    day_tours[d].push_back(u);
                    cust_mask[u] |= db;
                    day_succ[static_cast<size_t>(d) * (inst.N + 1) + u] = (i + 1 < rt.size()) ? rt[i + 1] : 0;
                }
                clean.push_back({d, rt});
            }
        }
        routes.swap(clean);
        pen_cost = dist + pc * cap_ex + pd * dur_ex;
    }

    inline bool is_feasible() const { return cap_ex <= FEAS_TOL && dur_ex <= FEAS_TOL; }
};

double bpd_pv(const IndividualPV& a, const IndividualPV& b, int N, int T) {
    int diff = 0, tot = N;
    for (int u = 1; u <= N; ++u) if (a.cust_mask[u] != b.cust_mask[u]) ++diff;
    for (int d = 1; d <= T; ++d) {
        size_t base = static_cast<size_t>(d) * (N + 1);
        for (int u = 1; u <= N; ++u) {
            int sa = a.day_succ[base + u], sb = b.day_succ[base + u];
            if (sa != 0 || sb != 0) {
                ++tot;
                if (sa != sb) ++diff;
            }
        }
    }
    return static_cast<double>(diff) / std::max(1, tot);
}

// Spatial-Sector & Day-Aligned Pattern Inheritance Helper (preserves coherent multi-day spatial clusters!)
std::vector<int> inherit_patterns_coherent(
    const PVRPInstance& inst,
    const IndividualPV& p1,
    const IndividualPV& p2,
    const std::vector<int>& mode_d,
    XorShift64& rng
) {
    int N = inst.N, T = inst.T;
    std::vector<int> c_mask(N + 1, 0);
    double r_pick = rng.uniform01();
    if (r_pick < 0.55) {
        // Spatial-Cluster Sector Split: contiguous spatial ball inherits p1, complement inherits p2!
        int seed_u = 1 + rng.next_int(N);
        int k_take = std::max(1, static_cast<int>(std::floor((0.25 + 0.50 * rng.uniform01()) * N)));
        std::vector<std::pair<double, int>> ds;
        ds.reserve(N);
        for (int u = 1; u <= N; ++u) {
            ds.push_back({(u == seed_u) ? 0.0 : inst.dist_cc(seed_u, u), u});
        }
        std::nth_element(ds.begin(), ds.begin() + std::min(k_take, N - 1), ds.end());
        std::vector<uint8_t> in_s(N + 1, 0);
        for (int i = 0; i < k_take && i < N; ++i) in_s[ds[i].second] = 1;
        for (int u = 1; u <= N; ++u) c_mask[u] = in_s[u] ? p1.cust_mask[u] : p2.cust_mask[u];
    } else if (r_pick < 0.90) {
        // Vidal (2012) Day-Aligned PIX Pattern Inheritance: match parent pattern to inherited day slices!
        int mask_d1 = 0, mask_d2 = 0;
        for (int d = 1; d <= T; ++d) {
            if (mode_d[d] == 0) mask_d1 |= inst.day_bit(d);
            else if (mode_d[d] == 1) mask_d2 |= inst.day_bit(d);
        }
        for (int u = 1; u <= N; ++u) {
            int m1 = p1.cust_mask[u], m2 = p2.cust_mask[u];
            if (m1 == m2) { c_mask[u] = m1; continue; }
            int s1 = __builtin_popcount(static_cast<unsigned>(m1 & mask_d1)) - __builtin_popcount(static_cast<unsigned>(m1 & mask_d2));
            int s2 = __builtin_popcount(static_cast<unsigned>(m2 & mask_d2)) - __builtin_popcount(static_cast<unsigned>(m2 & mask_d1));
            if (s1 > s2) c_mask[u] = m1;
            else if (s2 > s1) c_mask[u] = m2;
            else c_mask[u] = (rng.uniform01() < 0.5) ? m1 : m2;
        }
    } else {
        // Pure p1 pattern with 15% single-customer mutation from p2 (diversification!)
        for (int u = 1; u <= N; ++u) c_mask[u] = (rng.uniform01() < 0.85) ? p1.cust_mask[u] : p2.cust_mask[u];
    }
    return c_mask;
}

// EXACT Vidal et al. (2012 Operations Research) Periodic Inheritance Crossover (PIX)!
// Step 1: Partition days into D1 (from p1), D2 (from p2), Dmix (substring of p1 + remainder of p2).
// Step 2: Inherit giant-tour day slices directly -> build observed day-mask per customer.
// Step 3: Project each customer to its minimum-Hamming-distance allowable pattern in cpat[u],
//         preserving spatial multi-day route structure without scrambling symmetric days!
std::vector<std::pair<int, std::vector<int>>> crossover_pix(
    const PVRPInstance& inst,
    const IndividualPV& p1,
    const IndividualPV& p2,
    double pc,
    double pd,
    XorShift64& rng
) {
    int T = inst.T, N = inst.N;
    std::vector<int> mode_d(T + 1, 2);
    int n1 = 0, n2 = 0;
    for (int d = 1; d <= T; ++d) {
        int m = rng.next_int(3); // 0=D1(p1), 1=D2(p2), 2=Dmix
        mode_d[d] = m;
        if (m == 0) ++n1;
        else if (m == 1) ++n2;
    }
    if (n1 == 0 && n2 == 0) mode_d[1 + rng.next_int(T)] = 0;

    std::vector<std::vector<int>> child_t(T + 1);
    std::vector<int> obs_mask(N + 1, 0);
    std::vector<uint8_t> in_d(static_cast<size_t>(T + 1) * (N + 1), 0);

    // Phase A: Inherit D1 verbatim from p1, and random substrings of p1 on Dmix!
    for (int d = 1; d <= T; ++d) {
        const auto& t1 = p1.day_tours[d];
        if (t1.empty()) continue;
        int db = inst.day_bit(d);
        if (mode_d[d] == 0) {
            for (int u : t1) {
                child_t[d].push_back(u);
                in_d[static_cast<size_t>(d) * (N + 1) + u] = 1;
                obs_mask[u] |= db;
            }
        } else if (mode_d[d] == 2) {
            int sz = static_cast<int>(t1.size());
            int a = rng.next_int(sz), b = rng.next_int(sz);
            if (a > b) std::swap(a, b);
            for (int i = a; i <= b; ++i) {
                int u = t1[i];
                child_t[d].push_back(u);
                in_d[static_cast<size_t>(d) * (N + 1) + u] = 1;
                obs_mask[u] |= db;
            }
        }
    }

    // Phase B: Inherit D2 & remainder of Dmix from p2 ONLY when compatible with an allowable pattern in cpat[u]!
    for (int d = 1; d <= T; ++d) {
        if (mode_d[d] == 0) continue;
        const auto& t2 = p2.day_tours[d];
        int db = inst.day_bit(d);
        for (int u : t2) {
            size_t k = static_cast<size_t>(d) * (N + 1) + u;
            if (in_d[k]) continue;
            int cand_m = obs_mask[u] | db;
            bool compat = false;
            for (int pm : inst.cpat[u]) {
                if ((pm & cand_m) == cand_m) { compat = true; break; }
            }
            if (compat) {
                child_t[d].push_back(u);
                in_d[k] = 1;
                obs_mask[u] = cand_m;
            }
        }
    }

    // Phase C: True Spatial Vidal (2012) PIX Pattern Completion!
    // For customers needing extra/adjusted visits, score allowable min-Hamming patterns by ACTUAL
    // nearest spatial neighbor distance into child_t[d] (+ mild overload guard & 12% mutation)!
    std::vector<int> day_ld_est(T + 1, 0);
    for (int d = 1; d <= T; ++d) for (int u : child_t[d]) day_ld_est[d] += inst.cdem[u];

    std::vector<int> c_mask(N + 1, 0);
    for (int u = 1; u <= N; ++u) {
        int om = obs_mask[u];
        int m1 = p1.cust_mask[u], m2 = p2.cust_mask[u];
        int best_h = 999999;
        for (int pm : inst.cpat[u]) {
            int h = __builtin_popcount(static_cast<unsigned>(om ^ pm));
            if (h < best_h) best_h = h;
        }
        if (best_h == 0) { c_mask[u] = om; continue; }
        if (rng.uniform01() < 0.12) {
            int best_p = inst.cpat[u][0], ties = 0;
            for (int pm : inst.cpat[u]) {
                if (__builtin_popcount(static_cast<unsigned>(om ^ pm)) == best_h) {
                    if (rng.next_int(++ties) == 0) best_p = pm;
                }
            }
            c_mask[u] = best_p;
        } else {
            double near_d[16];
            for (int d = 1; d <= T; ++d) {
                if (inst.pat_has_day(om, d)) { near_d[d] = 0.0; continue; }
                double mn = inst.dist_dc(u);
                for (int w : child_t[d]) {
                    double dw = inst.dist_cc(u, w);
                    if (dw < mn) mn = dw;
                }
                double cap = std::max(1.0, static_cast<double>(inst.K * inst.day_Q[d]));
                double util = static_cast<double>(day_ld_est[d] + inst.cdem[u]) / cap;
                if (util > 1.0) mn += (util - 1.0) * inst.max_dist * 0.6;
                near_d[d] = mn;
            }
            int best_p = inst.cpat[u][0];
            double best_sc = 1e30;
            for (int pm : inst.cpat[u]) {
                if (__builtin_popcount(static_cast<unsigned>(om ^ pm)) != best_h) continue;
                double sc = 0.0;
                for (int d = 1; d <= T; ++d) {
                    if (inst.pat_has_day(pm, d) && !inst.pat_has_day(om, d)) sc += near_d[d];
                }
                if (pm == m1 || pm == m2) sc *= 0.92;
                sc *= (0.98 + 0.04 * rng.uniform01());
                if (sc < best_sc) { best_sc = sc; best_p = pm; }
            }
            c_mask[u] = best_p;
        }
        for (int d = 1; d <= T; ++d) {
            if (inst.pat_has_day(c_mask[u], d) && !inst.pat_has_day(om, d)) day_ld_est[d] += inst.cdem[u];
        }
    }

    // Phase D: Prune dropped days & cheapest-insert missing days into each day's giant tour!
    for (int d = 1; d <= T; ++d) {
        std::vector<int> filt;
        filt.reserve(child_t[d].size() + 8);
        std::vector<uint8_t> placed(N + 1, 0);
        for (int u : child_t[d]) {
            if (inst.pat_has_day(c_mask[u], d) && !placed[u]) {
                filt.push_back(u);
                placed[u] = 1;
            }
        }
        child_t[d].swap(filt);
        for (int u = 1; u <= N; ++u) {
            if (inst.pat_has_day(c_mask[u], d) && !placed[u]) {
                int sz = static_cast<int>(child_t[d].size());
                int bg = sz; double best_dd = 1e30;
                for (int g = 0; g <= sz; ++g) {
                    int pa = (g == 0) ? 0 : child_t[d][g - 1];
                    int pb = (g == sz) ? 0 : child_t[d][g];
                    double dd = ((pa == 0) ? inst.dist_dc(u) : inst.dist_cc(pa, u))
                              + ((pb == 0) ? inst.dist_dc(u) : inst.dist_cc(u, pb))
                              - ((pa == 0 && pb == 0) ? 0.0 : ((pa == 0) ? inst.dist_dc(pb) : ((pb == 0) ? inst.dist_dc(pa) : inst.dist_cc(pa, pb))));
                    if (dd < best_dd) { best_dd = dd; bg = g; }
                }
                child_t[d].insert(child_t[d].begin() + bg, u);
                placed[u] = 1;
            }
        }
    }

    std::vector<std::pair<int, std::vector<int>>> out;
    for (int d = 1; d <= T; ++d) {
        auto rts = split_day_lf(inst, d, child_t[d], pc, pd);
        for (auto& r : rts) if (!r.empty()) out.push_back({d, std::move(r)});
    }
    return out;
}

// Multi-Day PV-SREX Crossover (preserves entire day-routes from p1 & p2 while keeping patterns valid!)
std::vector<std::pair<int, std::vector<int>>> crossover_pv_srex(
    const PVRPInstance& inst,
    const IndividualPV& p1,
    const IndividualPV& p2,
    double pc,
    double pd,
    XorShift64& rng
) {
    int T = inst.T, N = inst.N;
    std::vector<int> mode_d(T + 1, 2);
    for (int d = 1; d <= T; ++d) mode_d[d] = rng.next_int(3);
    std::vector<int> c_mask = inherit_patterns_coherent(inst, p1, p2, mode_d, rng);

    std::vector<std::pair<int, std::vector<int>>> child;
    for (int d = 1; d <= T; ++d) {
        std::vector<const std::vector<int>*> r1, r2;
        for (const auto& kv : p1.routes) if (kv.first == d && !kv.second.empty()) r1.push_back(&kv.second);
        for (const auto& kv : p2.routes) if (kv.first == d && !kv.second.empty()) r2.push_back(&kv.second);

        std::vector<uint8_t> cov(N + 1, 0);
        std::vector<std::vector<int>> day_r;
        int n1 = static_cast<int>(r1.size());
        if (n1 > 0) {
            int kt = 1 + rng.next_int(n1);
            int st = rng.next_int(n1);
            for (int i = 0; i < kt && static_cast<int>(day_r.size()) < inst.K; ++i) {
                std::vector<int> filt;
                for (int u : *r1[(st + i) % n1]) if (inst.pat_has_day(c_mask[u], d) && !cov[u]) { filt.push_back(u); cov[u] = 1; }
                if (!filt.empty()) day_r.push_back(std::move(filt));
            }
        }
        for (const auto* pr : r2) {
            if (static_cast<int>(day_r.size()) >= inst.K) break;
            std::vector<int> filt;
            for (int u : *pr) if (inst.pat_has_day(c_mask[u], d) && !cov[u]) { filt.push_back(u); cov[u] = 1; }
            if (!filt.empty()) day_r.push_back(std::move(filt));
        }
        // Re-insert any uncovered active customers of day d into best route on day d
        for (int u = 1; u <= N; ++u) {
            if (!inst.pat_has_day(c_mask[u], d) || cov[u]) continue;
            int br = -1, bg = 0;
            double best_dp = 1e30;
            for (int ri = 0; ri < static_cast<int>(day_r.size()); ++ri) {
                const auto& rt = day_r[ri];
                auto ev = eval_route(inst, rt);
                double old_p = pen_route(inst, d, ev.dist, ev.srv, ev.load, pc, pd);
                int sz = static_cast<int>(rt.size());
                for (int g = 0; g <= sz; ++g) {
                    int pa = (g == 0) ? 0 : rt[g - 1], pb = (g == sz) ? 0 : rt[g];
                    double dd = ((pa == 0) ? inst.dist_dc(u) : inst.dist_cc(pa, u))
                              + ((pb == 0) ? inst.dist_dc(u) : inst.dist_cc(u, pb))
                              - ((pa == 0 && pb == 0) ? 0.0 : ((pa == 0) ? inst.dist_dc(pb) : ((pb == 0) ? inst.dist_dc(pa) : inst.dist_cc(pa, pb))));
                    double np = pen_route(inst, d, ev.dist + dd, ev.srv + inst.csrv[u], ev.load + inst.cdem[u], pc, pd);
                    if (np - old_p < best_dp) { best_dp = np - old_p; br = ri; bg = g; }
                }
            }
            if (static_cast<int>(day_r.size()) < inst.K) {
                double sp_c = pen_route(inst, d, 2.0 * inst.dist_dc(u), inst.csrv[u], inst.cdem[u], pc, pd);
                if (sp_c < best_dp) { br = -2; }
            }
            if (br == -2 || br < 0) day_r.push_back({u});
            else day_r[br].insert(day_r[br].begin() + bg, u);
        }
        for (auto& rt : day_r) if (!rt.empty()) child.push_back({d, std::move(rt)});
    }
    return child;
}

struct SubPopPV {
    std::vector<IndividualPV> inds;
    std::vector<std::vector<double>> bpd;

    void recompute_bf(int n_elite = 4, int n_close = 3) {
        int P = static_cast<int>(inds.size());
        if (P == 0) return;
        std::vector<int> c_ord(P);
        std::iota(c_ord.begin(), c_ord.end(), 0);
        std::sort(c_ord.begin(), c_ord.end(), [&](int a, int b) { return inds[a].pen_cost < inds[b].pen_cost; });
        std::vector<int> r_cost(P, 0);
        for (int r = 0; r < P; ++r) r_cost[c_ord[r]] = r;

        std::vector<double> div_v(P, 1.0), row(P);
        int nc = std::min(n_close, std::max(1, P - 1));
        for (int i = 0; i < P; ++i) {
            int m = 0;
            for (int j = 0; j < P; ++j) if (j != i) row[m++] = bpd[i][j];
            if (m > nc) std::nth_element(row.begin(), row.begin() + nc, row.begin() + m);
            double s = 0.0;
            for (int k = 0; k < std::min(m, nc); ++k) s += row[k];
            div_v[i] = (m > 0) ? (s / std::min(m, nc)) : 1.0;
        }
        std::vector<int> d_ord(P);
        std::iota(d_ord.begin(), d_ord.end(), 0);
        std::sort(d_ord.begin(), d_ord.end(), [&](int a, int b) { return div_v[a] > div_v[b]; });
        std::vector<int> r_div(P, 0);
        for (int r = 0; r < P; ++r) r_div[d_ord[r]] = r;

        double w_div = (P > 1) ? (1.0 - static_cast<double>(std::min(n_elite, P)) / static_cast<double>(P)) : 0.0;
        for (int i = 0; i < P; ++i) inds[i].biased_fitness = static_cast<double>(r_cost[i]) + w_div * static_cast<double>(r_div[i]);
    }

    void erase_idx(int idx) {
        inds.erase(inds.begin() + idx);
        bpd.erase(bpd.begin() + idx);
        for (auto& r : bpd) r.erase(r.begin() + idx);
    }

    // Properly retain the TOP k BEST individuals by pen_cost during diversification!
    void keep_top_k(int k) {
        int P = static_cast<int>(inds.size());
        if (P <= k) return;
        std::vector<int> ord(P);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return inds[a].pen_cost < inds[b].pen_cost; });
        std::vector<uint8_t> keep(P, 0);
        for (int i = 0; i < k; ++i) keep[ord[i]] = 1;
        for (int i = P - 1; i >= 0; --i) {
            if (!keep[i]) erase_idx(i);
        }
        recompute_bf();
    }

    void add(IndividualPV ind, int N, int T, int mu_min = 25, int mu_gen = 40) {
        int P = static_cast<int>(inds.size());
        std::vector<double> d_new(P + 1, 0.0);
        for (int i = 0; i < P; ++i) {
            double dij = bpd_pv(inds[i], ind, N, T);
            if (std::abs(inds[i].dist - ind.dist) < 1e-3 && std::abs(inds[i].cap_ex - ind.cap_ex) < 1e-3 &&
                std::abs(inds[i].dur_ex - ind.dur_ex) < 1e-3 && dij < 0.015) return;
            d_new[i] = dij;
        }
        for (int i = 0; i < P; ++i) bpd[i].push_back(d_new[i]);
        bpd.push_back(std::move(d_new));
        inds.push_back(std::move(ind));

        if (static_cast<int>(inds.size()) >= mu_min + mu_gen) {
            while (static_cast<int>(inds.size()) > mu_min) {
                recompute_bf();
                int cur_p = static_cast<int>(inds.size());
                std::vector<int> ord(cur_p);
                std::iota(ord.begin(), ord.end(), 0);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return inds[a].pen_cost < inds[b].pen_cost; });
                std::vector<uint8_t> is_el(cur_p, 0);
                for (int e = 0; e < std::min(6, cur_p); ++e) is_el[ord[e]] = 1;
                int worst = -1;
                for (int i = 0; i < cur_p; ++i) {
                    if (is_el[i]) continue;
                    if (worst < 0 || inds[i].biased_fitness > inds[worst].biased_fitness) worst = i;
                }
                if (worst < 0) worst = cur_p - 1;
                erase_idx(worst);
            }
        }
        recompute_bf();
    }
};

const IndividualPV& tournament_pv(const SubPopPV& pf, const SubPopPV& pi, XorShift64& rng) {
    int nf = static_cast<int>(pf.inds.size());
    int tot = nf + static_cast<int>(pi.inds.size());
    auto pick = [&](int idx) -> const IndividualPV& { return (idx < nf) ? pf.inds[idx] : pi.inds[idx - nf]; };
    const auto& a = pick(rng.next_int(tot));
    const auto& b = pick(rng.next_int(tot));
    return (a.biased_fitness <= b.biased_fitness) ? a : b;
}

// Component 4: PV-SISRs Multi-Day String-Ruin + Pattern-Aware Blink-Greedy Recreate SA!
struct SISRsPV {
    const PVRPInstance& inst;
    int S = 0;
    std::vector<int> slot_day;
    std::vector<std::vector<int>> routes, cand;
    std::vector<double> r_dist, r_srv, cand_d, cand_sv;
    std::vector<int> r_load, cand_ld;
    std::vector<int> cust_mask, cand_mask;
    double tot_dist = 0.0;

    explicit SISRsPV(const PVRPInstance& ins) : inst(ins), S(ins.T * ins.K) {
        slot_day.resize(S);
        for (int s = 0; s < S; ++s) slot_day[s] = 1 + (s / ins.K);
        routes.resize(S); cand.resize(S);
        r_dist.assign(S, 0.0); r_srv.assign(S, 0.0); r_load.assign(S, 0);
        cand_d.assign(S, 0.0); cand_sv.assign(S, 0.0); cand_ld.assign(S, 0);
        cust_mask.assign(ins.N + 1, 0);
        cand_mask.assign(ins.N + 1, 0);
    }

    void init_from(const std::vector<std::pair<int, std::vector<int>>>& init_r) {
        for (int s = 0; s < S; ++s) { routes[s].clear(); r_dist[s] = 0.0; r_srv[s] = 0.0; r_load[s] = 0; }
        std::fill(cust_mask.begin(), cust_mask.end(), 0);
        std::vector<int> d_used(inst.T + 1, 0);
        tot_dist = 0.0;
        for (const auto& kv : init_r) {
            if (kv.second.empty()) continue;
            int d = kv.first;
            if (d_used[d] >= inst.K) continue;
            int s = (d - 1) * inst.K + d_used[d]++;
            routes[s] = kv.second;
            auto ev = eval_route(inst, routes[s]);
            r_dist[s] = ev.dist; r_srv[s] = ev.srv; r_load[s] = ev.load;
            tot_dist += ev.dist;
            int db = inst.day_bit(d);
            for (int u : routes[s]) cust_mask[u] |= db;
        }
    }

    std::vector<std::pair<int, std::vector<int>>> export_routes() const {
        std::vector<std::pair<int, std::vector<int>>> out;
        for (int s = 0; s < S; ++s) if (!routes[s].empty()) out.push_back({slot_day[s], routes[s]});
        return out;
    }

    bool sa_step(double T, double c_bar, XorShift64& rng, int64_t& moves_cnt) {
        cand = routes; cand_d = r_dist; cand_sv = r_srv; cand_ld = r_load; cand_mask = cust_mask;
        double cand_tot = tot_dist;

        // With 55% prob: ruin a spatial cluster of customers across ALL their active days & re-choose optimal pattern!
        // With 45% prob: ruin contiguous strings on a single random day d!
        bool pattern_ruin = (rng.uniform01() < 0.55);
        if (pattern_ruin) {
            int c_seed = 1 + rng.next_int(inst.N);
            int k_rem = std::min(inst.N, std::max(2, static_cast<int>(std::floor(rng.uniform01() * c_bar)) + 2));
            std::vector<int> absent;
            absent.reserve(k_rem);
            absent.push_back(c_seed);
            for (int nb : inst.adj_ruin[c_seed]) {
                if (static_cast<int>(absent.size()) >= k_rem) break;
                if (rng.uniform01() < 0.65) absent.push_back(nb);
            }
            std::vector<uint8_t> is_ab(inst.N + 1, 0);
            for (int u : absent) is_ab[u] = 1;
            for (int s = 0; s < S; ++s) {
                if (cand[s].empty()) continue;
                bool chg = false;
                std::vector<int> kept;
                kept.reserve(cand[s].size());
                for (int u : cand[s]) {
                    if (is_ab[u]) chg = true;
                    else kept.push_back(u);
                }
                if (chg) {
                    cand[s].swap(kept);
                    cand_tot -= cand_d[s];
                    auto ev = eval_route(inst, cand[s]);
                    cand_d[s] = ev.dist; cand_sv[s] = ev.srv; cand_ld[s] = ev.load;
                    cand_tot += ev.dist;
                }
            }
            // Shuffle/sort absent customers and reinsert each with BEST allowable pattern + best per-day feasible insertion!
            if (rng.uniform01() < 0.5) {
                for (int i = static_cast<int>(absent.size()) - 1; i > 0; --i) std::swap(absent[i], absent[rng.next_int(i + 1)]);
            } else {
                std::sort(absent.begin(), absent.end(), [&](int a, int b) { return inst.cdem[a] * inst.cfreq[a] > inst.cdem[b] * inst.cfreq[b]; });
            }

            std::vector<double> d_best_dd(inst.T + 1);
            std::vector<int> d_best_s(inst.T + 1), d_best_g(inst.T + 1);
            for (int u : absent) {
                int qu = inst.cdem[u]; double su = inst.csrv[u];
                for (int d = 1; d <= inst.T; ++d) {
                    d_best_dd[d] = 1e30; d_best_s[d] = -1; d_best_g[d] = 0;
                    int base = (d - 1) * inst.K;
                    bool tried_emp = false;
                    for (int k = 0; k < inst.K; ++k) {
                        int s = base + k;
                        if (cand_ld[s] + qu > inst.day_Q[d]) continue;
                        const auto& rt = cand[s];
                        int sz = static_cast<int>(rt.size());
                        if (sz == 0) {
                            if (tried_emp) continue;
                            tried_emp = true;
                            double dd = 2.0 * inst.dist_dc(u);
                            if (inst.day_D[d] > 0.0 && dd + su > inst.day_D[d] + FEAS_TOL) continue;
                            if (dd < d_best_dd[d] && rng.uniform01() >= 0.01) { d_best_dd[d] = dd; d_best_s[d] = s; d_best_g[d] = 0; }
                            continue;
                        }
                        for (int g = 0; g <= sz; ++g) {
                            int pa = (g == 0) ? 0 : rt[g - 1], pb = (g == sz) ? 0 : rt[g];
                            double dd = ((pa == 0) ? inst.dist_dc(u) : inst.dist_cc(pa, u))
                                      + ((pb == 0) ? inst.dist_dc(u) : inst.dist_cc(u, pb))
                                      - ((pa == 0) ? inst.dist_dc(pb) : ((pb == 0) ? inst.dist_dc(pa) : inst.dist_cc(pa, pb)));
                            if (inst.day_D[d] > 0.0 && cand_d[s] + dd + cand_sv[s] + su > inst.day_D[d] + FEAS_TOL) continue;
                            if (dd < d_best_dd[d] && rng.uniform01() >= 0.01) { d_best_dd[d] = dd; d_best_s[d] = s; d_best_g[d] = g; }
                        }
                    }
                }
                int best_m = -1;
                double best_sum = 1e30;
                for (int m : inst.cpat[u]) {
                    double sm = 0.0; bool ok = true;
                    for (int d = 1; d <= inst.T; ++d) {
                        if (inst.pat_has_day(m, d)) {
                            if (d_best_s[d] < 0) { ok = false; break; }
                            sm += d_best_dd[d];
                        }
                    }
                    if (ok && sm < best_sum) { best_sum = sm; best_m = m; }
                }
                if (best_m < 0) { ++moves_cnt; return false; }
                cand_mask[u] = best_m;
                for (int d = 1; d <= inst.T; ++d) {
                    if (inst.pat_has_day(best_m, d)) {
                        int s = d_best_s[d], g = d_best_g[d];
                        cand[s].insert(cand[s].begin() + g, u);
                        cand_d[s] += d_best_dd[d];
                        cand_sv[s] += su;
                        cand_ld[s] += qu;
                        cand_tot += d_best_dd[d];
                    }
                }
            }
        } else {
            // Single-day SISRs string ruin on a random active day d!
            int d = 1 + rng.next_int(inst.T);
            int base = (d - 1) * inst.K;
            std::vector<int> active;
            int sum_l = 0;
            for (int k = 0; k < inst.K; ++k) {
                int s = base + k;
                if (!cand[s].empty()) { active.push_back(s); sum_l += static_cast<int>(cand[s].size()); }
            }
            if (active.empty()) return false;
            int na = static_cast<int>(active.size());
            double l_max = std::min(9.0, static_cast<double>(sum_l) / na);
            int k_s = std::min(na, std::max(1, 1 + rng.next_int(std::max(1, std::min(na, 4)))));
            for (int i = na - 1; i > 0; --i) std::swap(active[i], active[rng.next_int(i + 1)]);
            std::vector<int> absent;
            for (int i = 0; i < k_s; ++i) {
                int s = active[i];
                auto& rt = cand[s];
                int sz = static_cast<int>(rt.size());
                int l_t = std::min(sz, std::max(1, 1 + rng.next_int(std::max(1, static_cast<int>(l_max)))));
                int st = rng.next_int(sz - l_t + 1);
                for (int j = st; j < st + l_t; ++j) absent.push_back(rt[j]);
                rt.erase(rt.begin() + st, rt.begin() + st + l_t);
                cand_tot -= cand_d[s];
                auto ev = eval_route(inst, rt);
                cand_d[s] = ev.dist; cand_sv[s] = ev.srv; cand_ld[s] = ev.load;
                cand_tot += ev.dist;
            }
            for (int i = static_cast<int>(absent.size()) - 1; i > 0; --i) std::swap(absent[i], absent[rng.next_int(i + 1)]);
            for (int u : absent) {
                int qu = inst.cdem[u]; double su = inst.csrv[u];
                int bs = -1, bg = 0; double best_dd = 1e30;
                bool tried_emp = false;
                for (int k = 0; k < inst.K; ++k) {
                    int s = base + k;
                    if (cand_ld[s] + qu > inst.day_Q[d]) continue;
                    const auto& rt = cand[s];
                    int sz = static_cast<int>(rt.size());
                    if (sz == 0) {
                        if (tried_emp) continue;
                        tried_emp = true;
                        double dd = 2.0 * inst.dist_dc(u);
                        if (inst.day_D[d] > 0.0 && dd + su > inst.day_D[d] + FEAS_TOL) continue;
                        if (dd < best_dd && rng.uniform01() >= 0.01) { best_dd = dd; bs = s; bg = 0; }
                        continue;
                    }
                    for (int g = 0; g <= sz; ++g) {
                        int pa = (g == 0) ? 0 : rt[g - 1], pb = (g == sz) ? 0 : rt[g];
                        double dd = ((pa == 0) ? inst.dist_dc(u) : inst.dist_cc(pa, u))
                                  + ((pb == 0) ? inst.dist_dc(u) : inst.dist_cc(u, pb))
                                  - ((pa == 0) ? inst.dist_dc(pb) : ((pb == 0) ? inst.dist_dc(pa) : inst.dist_cc(pa, pb)));
                        if (inst.day_D[d] > 0.0 && cand_d[s] + dd + cand_sv[s] + su > inst.day_D[d] + FEAS_TOL) continue;
                        if (dd < best_dd && rng.uniform01() >= 0.01) { best_dd = dd; bs = s; bg = g; }
                    }
                }
                if (bs < 0) { ++moves_cnt; return false; }
                cand[bs].insert(cand[bs].begin() + bg, u);
                cand_d[bs] += best_dd; cand_sv[bs] += su; cand_ld[bs] += qu; cand_tot += best_dd;
            }
        }

        ++moves_cnt;
        bool accept = (cand_tot <= tot_dist);
        if (!accept && T > 1e-6) {
            double diff = (tot_dist - cand_tot) / T;
            if (diff > -18.0 && rng.uniform01() < std::exp(diff)) accept = true;
        }
        if (accept) {
            routes.swap(cand); r_dist.swap(cand_d); r_srv.swap(cand_sv); r_load.swap(cand_ld);
            cust_mask.swap(cand_mask); tot_dist = cand_tot;
            return true;
        }
        return false;
    }
};

// Built-in Exhaustive Small-PVRP (N=5, T=3, K=2, multi-pattern) + 500-Trial Delta Self-Test!
bool run_self_test() {
    PVRPInstance inst;
    inst.name = "selftest_pvrp5";
    inst.N = 5;
    inst.T = 3;
    inst.K = 2;
    inst.day_D = {0.0, 180.0, 180.0, 180.0};
    inst.day_Q = {0, 10, 10, 10};
    inst.depot_x = 50.0; inst.depot_y = 50.0;
    inst.cx = {0.0, 20.0, 30.0, 75.0, 80.0, 50.0};
    inst.cy = {0.0, 70.0, 25.0, 75.0, 25.0, 85.0};
    inst.csrv = {0.0, 5.0, 5.0, 5.0, 5.0, 5.0};
    inst.cdem = {0, 4, 4, 4, 4, 4};
    inst.cfreq = {0, 1, 1, 2, 2, 1};
    // T=3: bit 4 = Day 1, bit 2 = Day 2, bit 1 = Day 3
    inst.cpat = {
        {},
        {4, 2, 1},       // freq 1
        {4, 2, 1},       // freq 1
        {6, 5, 3},       // freq 2: {1,2}, {1,3}, {2,3}
        {6, 5, 3},       // freq 2
        {4, 2, 1},       // freq 1
    };
    inst.build_derived();

    // Precompute exact single-day CVRP optimum for every subset mask of 1..5 (up to K=2 routes)
    int full = (1 << inst.N) - 1;
    std::vector<double> one_r(1 << inst.N, 1e18);
    one_r[0] = 0.0;
    for (int mask = 1; mask <= full; ++mask) {
        int ld = 0; double srv = 0.0;
        std::vector<int> vs;
        for (int i = 0; i < inst.N; ++i) if (mask & (1 << i)) { vs.push_back(i + 1); ld += inst.cdem[i + 1]; srv += inst.csrv[i + 1]; }
        if (ld > inst.day_Q[1]) continue;
        std::sort(vs.begin(), vs.end());
        do {
            double rd = inst.dist_dc(vs[0]) + inst.dist_dc(vs.back());
            for (size_t i = 1; i < vs.size(); ++i) rd += inst.dist_cc(vs[i - 1], vs[i]);
            if (rd + srv <= inst.day_D[1] + FEAS_TOL && rd < one_r[mask]) one_r[mask] = rd;
        } while (std::next_permutation(vs.begin(), vs.end()));
    }
    std::vector<double> day_opt(1 << inst.N, 1e18);
    for (int mask = 0; mask <= full; ++mask) {
        day_opt[mask] = one_r[mask];
        for (int sub = mask; sub > 0; sub = (sub - 1) & mask) {
            day_opt[mask] = std::min(day_opt[mask], one_r[sub] + one_r[mask ^ sub]);
        }
    }
    // Exhaustively enumerate all 3^5 = 243 pattern combinations!
    double exact_opt = 1e18;
    for (int p1 : inst.cpat[1])
      for (int p2 : inst.cpat[2])
        for (int p3 : inst.cpat[3])
          for (int p4 : inst.cpat[4])
            for (int p5 : inst.cpat[5]) {
                int ps[6] = {0, p1, p2, p3, p4, p5};
                double tot = 0.0;
                for (int d = 1; d <= inst.T; ++d) {
                    int m = 0;
                    for (int u = 1; u <= inst.N; ++u) if (inst.pat_has_day(ps[u], d)) m |= (1 << (u - 1));
                    tot += day_opt[m];
                }
                if (tot < exact_opt) exact_opt = tot;
            }

    // 500 random LocalSearchPV trials verifying exact incremental r_dist & pattern optimality!
    XorShift64 rng(12345);
    LocalSearchPV ls(inst);
    int64_t mv = 0;
    double max_drift = 0.0, best_pr = 1e18;
    for (int t = 0; t < 500; ++t) {
        auto rts = construct_pvrp_cw(inst, &rng, true);
        ls.load_routes(rts);
        ls.run(40.0, 40.0, false, true, true, rng, mv);
        for (int s = 0; s < ls.S; ++s) {
            auto ev = eval_route(inst, ls.routes[s]);
            max_drift = std::max(max_drift, std::abs(ls.r_dist[s] - ev.dist));
        }
        double vc = 0.0; int vnr = 0;
        if (inst.verify_solution(ls.export_routes(), vc, vnr)) best_pr = std::min(best_pr, vc);
    }

    bool pass = (max_drift < 1e-11) && (std::abs(best_pr - exact_opt) < 1e-6);
    std::cout << std::fixed << std::setprecision(4)
              << (pass ? "SELF-TEST PASS: " : "SELF-TEST FAIL: ")
              << "N=5 T=3 K=2 exact=" << exact_opt << " prism=" << best_pr
              << " moves=" << mv << " max_delta_drift=" << std::scientific << max_drift << "\n";
    return pass;
}

void write_pvrp_sol(const std::string& path, const std::vector<std::pair<int, std::vector<int>>>& routes, double cost) {
    std::ofstream fout(path);
    int idx = 0;
    for (const auto& kv : routes) {
        if (kv.second.empty()) continue;
        ++idx;
        fout << "Day " << kv.first << " Route #" << idx << ":";
        for (int u : kv.second) fout << " " << u;
        fout << "\n";
    }
    fout << std::fixed << std::setprecision(6) << "Cost " << cost << "\n";
}

} // namespace bwpvrp

int main(int argc, char** argv) {
    using namespace bwpvrp;

    std::string file_path, mode = "prism", out_sol;
    double time_limit = 2.0;
    int threads = 1;
    uint64_t seed = 42;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--file" && i + 1 < argc) file_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--out-sol" && i + 1 < argc) out_sol = argv[++i];
        else if (a == "--self-test") self_test = true;
    }

    if (self_test) return run_self_test() ? 0 : 1;

    #ifdef _OPENMP
    omp_set_num_threads(std::max(1, threads));
    #endif

    PVRPInstance inst;
    if (!inst.load_cordeau(file_path)) {
        std::cerr << "Failed to load PVRP file: " << file_path << "\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(time_limit));

    std::vector<std::pair<int, std::vector<int>>> best_routes;
    double best_cost = 1e30;
    int best_nr = 0;
    int64_t total_moves = 0, total_iters = 0;

    auto try_commit = [&](const std::vector<std::pair<int, std::vector<int>>>& rts) {
        double vc = 0.0; int vnr = 0;
        if (inst.verify_solution(rts, vc, vnr)) {
            #pragma omp critical(pvrp_best)
            {
                if (vc < best_cost - 1e-6) {
                    best_cost = vc;
                    best_nr = vnr;
                    best_routes = rts;
                }
            }
        }
    };

    double init_pc = std::max(1.0, 0.8 * inst.max_dist / std::max(1, inst.max_dem));
    double init_pd = std::max(2.0, init_pc);

    // Deterministic balanced-pattern Clarke-Wright initial seed (with identical fair repair if tight K/D!)
    auto cw_init = construct_pvrp_cw(inst);
    try_commit(cw_init);
    if (best_routes.empty()) {
        XorShift64 r0(seed);
        LocalSearchPV ws0(inst);
        int64_t mv0 = 0;
        bool is_fixed_mode = (mode == "fixed_pat_cw" || mode == "fixed_pat_ls");
        for (int tr = 0; tr < 30 && best_routes.empty(); ++tr) {
            auto rts = (tr == 0) ? cw_init : construct_pvrp_cw(inst, &r0, tr >= 5);
            ws0.load_routes(rts);
            ws0.run(init_pc * 20.0, init_pd * 20.0, false, (!is_fixed_mode) || tr >= 12, false, r0, mv0);
            if (!ws0.is_all_feasible()) {
                ws0.activate_infeasible();
                ws0.run(init_pc * 200.0, init_pd * 200.0, false, (!is_fixed_mode) || tr >= 12, false, r0, mv0);
            }
            try_commit(ws0.export_routes());
        }
    }

    if (mode == "fixed_pat_cw") {
        // Ablation 0: Balanced-pattern Clarke-Wright constructive baseline
    } else if (mode == "fixed_pat_ls") {
        // Ablation 1: Fixed-Pattern Multi-Start Per-Day LS (NO M10 Pattern Move, NO HGS, NO SWAP*!)
        int n_threads = std::max(1, threads);
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
            LocalSearchPV ws(inst);
            int64_t my_mv = 0, my_it = 0;
            while (std::chrono::steady_clock::now() < deadline) {
                auto rts = (my_it == 0 && tid == 0 && !best_routes.empty()) ? best_routes : construct_pvrp_cw(inst, &rng, false);
                ws.load_routes(rts);
                ws.run(init_pc * 20.0, init_pd * 20.0, false, false, false, rng, my_mv);
                if (!ws.is_all_feasible()) {
                    ws.activate_infeasible();
                    ws.run(init_pc * 200.0, init_pd * 200.0, false, false, false, rng, my_mv);
                }
                try_commit(ws.export_routes());
                ++my_it;
            }
            #pragma omp atomic
            total_moves += my_mv;
            #pragma omp atomic
            total_iters += my_it;
        }
    } else {
        // Both "hgs_noswap_nosisrs" (Ablation 2) AND "prism" (FULL BW-PVRP-PRISM)!
        bool is_prism = (mode != "hgs_noswap_nosisrs");
        int n_threads = std::max(1, threads);

        std::vector<std::pair<double, std::vector<std::pair<int, std::vector<int>>>>> elite_pool;
        auto push_elite = [&](const std::vector<std::pair<int, std::vector<int>>>& rts, double c) {
            #pragma omp critical(pvrp_elites)
            {
                bool dup = false;
                for (const auto& kv : elite_pool) if (std::abs(kv.first - c) < 1e-3) { dup = true; break; }
                if (!dup) {
                    elite_pool.push_back({c, rts});
                    std::sort(elite_pool.begin(), elite_pool.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                    if (elite_pool.size() > 48) elite_pool.resize(48);
                }
            }
        };
        if (!best_routes.empty()) push_elite(best_routes, best_cost);

        #pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            XorShift64 rng(seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
            LocalSearchPV ws(inst);
            int64_t my_mv = 0, my_it = 0;

            bool has_dur = (inst.day_D[1] > 0.0);
            int n_sisrs = (has_dur || inst.total_visits >= 300) ? 1 : std::max(1, n_threads / 4);
            bool is_sisrs_isl = is_prism && (n_threads > 1) && (tid >= n_threads - n_sisrs);
            if (is_sisrs_isl) {
                SISRsPV sws(inst);
                std::vector<std::pair<int, std::vector<int>>> init_r;
                #pragma omp critical(pvrp_best)
                { init_r = best_routes; }
                if (init_r.empty()) init_r = construct_pvrp_cw(inst, &rng, true);
                ws.load_routes(init_r);
                ws.run(init_pc * 20.0, init_pd * 20.0, false, true, true, rng, my_mv);
                if (!ws.is_all_feasible()) {
                    ws.activate_infeasible();
                    ws.run(init_pc * 200.0, init_pd * 200.0, false, true, true, rng, my_mv);
                }
                auto ex0 = ws.export_routes();
                try_commit(ex0);
                sws.init_from(ex0);

                double loc_best_c = sws.tot_dist;
                auto loc_best_r = sws.export_routes();
                double avg_e = std::max(1.0, loc_best_c / std::max(1, inst.total_visits));
                const double t0_m[4] = {0.50, 1.00, 1.50, 2.20};
                double cb_s[4] = {
                    std::max(7.0, inst.N / 16.0),
                    std::max(10.0, inst.N / 12.0),
                    std::max(14.0, inst.N / 9.0),
                    std::max(18.0, inst.N / 7.0)
                };
                double T0 = std::max(1.0, t0_m[tid % 4] * avg_e);
                double T1 = std::max(0.01, 0.015 * avg_e);
                double c_bar = cb_s[tid % 4];
                double T = T0;
                int step = 0, no_imp = 0, last_pol = -100;

                while (true) {
                    if ((step & 63) == 0) {
                        auto now = std::chrono::steady_clock::now();
                        if (now >= deadline) break;
                        double frac = std::min(1.0, std::chrono::duration<double>(now - t0).count() / std::max(0.05, time_limit));
                        T = T0 * std::pow(T1 / T0, frac);
                        if (no_imp >= 2200) {
                            std::vector<std::pair<int, std::vector<int>>> gb;
                            double gc = 1e30;
                            #pragma omp critical(pvrp_best)
                            { gb = best_routes; gc = best_cost; }
                            if (!gb.empty() && gc < loc_best_c - 1e-6) {
                                loc_best_c = gc; loc_best_r = gb;
                                sws.init_from(gb);
                            } else if (!loc_best_r.empty()) {
                                sws.init_from(loc_best_r);
                            }
                            no_imp = 0;
                        }
                    }
                    ++step; ++my_it; ++no_imp;
                    if (sws.sa_step(T, c_bar, rng, my_mv)) {
                        bool is_new = (sws.tot_dist < loc_best_c - 1e-6);
                        bool is_near = (!is_new && (step - last_pol >= 80) && sws.tot_dist < loc_best_c * 1.007);
                        if (is_new || is_near) {
                            last_pol = step;
                            ws.load_routes(sws.export_routes());
                            ws.run(init_pc * 40.0, init_pd * 40.0, true, true, true, rng, my_mv);
                            auto pol = ws.export_routes();
                            double vc = 0.0; int vnr = 0;
                            if (inst.verify_solution(pol, vc, vnr) && vc < loc_best_c - 1e-6) {
                                loc_best_c = vc; loc_best_r = pol;
                                sws.init_from(pol);
                                no_imp = 0;
                                try_commit(pol);
                                push_elite(pol, vc);
                            }
                        }
                    }
                }
            } else {
                SubPopPV pf, pi;
                double pc = init_pc * (0.65 + 0.18 * (tid % 5));
                double pd = init_pd * (0.65 + 0.18 * (tid % 5));
                double pc_floor = (tid % 2 == 0) ? 0.2 : (0.20 * init_pc);
                double pd_floor = (tid % 2 == 0) ? 0.2 : (0.25 * init_pd);
                double isl_best = 1e30;
                int no_imp_gen = 0;

                auto educate = [&](std::vector<std::pair<int, std::vector<int>>> rts, bool& cf, bool& df) {
                    ws.load_routes(rts);
                    double p_sw = (inst.total_visits <= 260) ? 0.55 : 0.25;
                    bool do_sw = is_prism && (rng.uniform01() < p_sw);
                    ws.run(pc, pd, false, true, do_sw, rng, my_mv);
                    IndividualPV ind;
                    ind.routes = ws.export_routes();
                    ind.finalize(inst, pc, pd);
                    cf = (ind.cap_ex <= FEAS_TOL);
                    df = (ind.dur_ex <= FEAS_TOL);
                    if (cf && df) {
                        if (ind.dist < isl_best - 1e-6) {
                            if (is_prism) {
                                ws.run(pc, pd, true, true, true, rng, my_mv, true);
                                ind.routes = ws.export_routes();
                                ind.finalize(inst, pc, pd);
                            }
                            isl_best = ind.dist; no_imp_gen = 0;
                        }
                        try_commit(ind.routes);
                        if (is_prism) push_elite(ind.routes, ind.dist);
                        pf.add(std::move(ind), inst.N, inst.T);
                    } else {
                        pi.add(ind, inst.N, inst.T);
                        if (static_cast<int>(pf.inds.size()) < 16 || rng.uniform01() < 0.50) {
                            ws.activate_infeasible();
                            ws.run(pc * 10.0, pd * 10.0, false, true, false, rng, my_mv, false, true);
                            if (!ws.is_all_feasible() && (static_cast<int>(pf.inds.size()) < 16 || inst.total_visits < 350 || rng.uniform01() < 0.45)) {
                                ws.activate_infeasible();
                                ws.run(pc * 100.0, pd * 100.0, false, true, false, rng, my_mv, false, true);
                            }
                            IndividualPV rep;
                            rep.routes = ws.export_routes();
                            rep.finalize(inst, pc, pd);
                            if (rep.is_feasible()) {
                                if (rep.dist < isl_best - 1e-6) { isl_best = rep.dist; no_imp_gen = 0; }
                                try_commit(rep.routes);
                                if (is_prism) push_elite(rep.routes, rep.dist);
                                pf.add(std::move(rep), inst.N, inst.T);
                            }
                        }
                    }
                };

                auto seed_pop = [&](int n_seed) {
                    for (int k = 0; k < n_seed && std::chrono::steady_clock::now() < deadline; ++k) {
                        bool cf = false, df = false;
                        std::vector<std::pair<int, std::vector<int>>> seed_r;
                        if (k == 0) {
                            #pragma omp critical(pvrp_best)
                            { seed_r = best_routes; }
                        }
                        if (seed_r.empty()) seed_r = construct_pvrp_cw(inst, &rng, true);
                        educate(std::move(seed_r), cf, df);
                        ++my_it;
                    }
                };
                seed_pop((n_threads == 1) ? 10 : 16);

                SISRsPV sws_1t(inst);
                double sync_c = 1e30;
                if (is_prism) {
                    std::vector<std::pair<int, std::vector<int>>> init_b;
                    #pragma omp critical(pvrp_best)
                    { init_b = best_routes; sync_c = best_cost; }
                    if (!init_b.empty()) sws_1t.init_from(init_b);
                }

                int cfw = 0, dfw = 0, wt = 0;
                int sisrs_every = (inst.total_visits > 260) ? 16 : 8;
                int sisrs_burst = (inst.total_visits > 260) ? 35 : 70;
                while (std::chrono::steady_clock::now() < deadline) {
                    if (is_prism && n_threads == 1 && !best_routes.empty() && (my_it % sisrs_every == 0)) {
                        if (best_cost < sync_c - 1e-6) { sws_1t.init_from(best_routes); sync_c = best_cost; }
                        double frac = std::min(1.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / std::max(0.05, time_limit));
                        double avg_e1 = std::max(1.0, best_cost / std::max(1, inst.total_visits));
                        double T = (0.90 * avg_e1) * std::pow(0.015 / 0.90, frac);
                        bool beat = false;
                        for (int sb = 0; sb < sisrs_burst; ++sb) {
                            if ((sb & 15) == 0 && std::chrono::steady_clock::now() >= deadline) break;
                            if (sws_1t.sa_step(T, 9.0, rng, my_mv) && sws_1t.tot_dist < best_cost - 1e-6) {
                                try_commit(sws_1t.export_routes());
                                sync_c = best_cost;
                                beat = true;
                            }
                        }
                        if (beat && std::chrono::steady_clock::now() < deadline) {
                            bool cf = false, df = false;
                            educate(best_routes, cf, df);
                            sync_c = best_cost;
                        }
                    }

                    if ((pf.inds.size() + pi.inds.size()) < 2) {
                        if (n_threads > 1) break;
                        continue;
                    }
                    const auto& p1 = tournament_pv(pf, pi, rng);
                    const auto& p2 = tournament_pv(pf, pi, rng);
                    bool cf = false, df = false;
                    double op = rng.uniform01();
                    if (!is_prism || op < 0.62) {
                        auto cr = crossover_pix(inst, p1, p2, pc, pd, rng);
                        educate(std::move(cr), cf, df);
                    } else if (op < 0.88) {
                        auto cr = crossover_pv_srex(inst, p1, p2, pc, pd, rng);
                        educate(std::move(cr), cf, df);
                    } else {
                        const auto& base = (!pf.inds.empty()) ? pf.inds[rng.next_int(static_cast<int>(pf.inds.size()))] : p1;
                        sws_1t.init_from(base.routes);
                        for (int rs = 0; rs < 5; ++rs) sws_1t.sa_step(1e9, 10.0, rng, my_mv);
                        educate(sws_1t.export_routes(), cf, df);
                    }
                    ++my_it; ++wt; ++no_imp_gen;
                    if (cf) ++cfw;
                    if (df) ++dfw;
                    if (wt >= 40) {
                        double fc = static_cast<double>(cfw) / wt;
                        double fd = static_cast<double>(dfw) / wt;
                        if (fc < 0.16) pc = std::min(pc * 1.25, 50000.0);
                        else if (fc > 0.30) pc = std::max(pc * 0.85, pc_floor);
                        if (fd < 0.16) pd = std::min(pd * 1.25, 50000.0);
                        else if (fd > 0.30) pd = std::max(pd * 0.85, pd_floor);
                        for (auto& ind : pi.inds) ind.pen_cost = ind.dist + pc * ind.cap_ex + pd * ind.dur_ex;
                        pi.recompute_bf();
                        cfw = 0; dfw = 0; wt = 0;
                    }
                    if (no_imp_gen >= 600) {
                        pf.keep_top_k(8);
                        pi.keep_top_k(8);
                        seed_pop(12);
                        no_imp_gen = 0;
                    }
                    if (is_prism && n_threads > 1 && tid >= std::max(1, n_threads / 4) && (my_it % 15 == 0)) {
                        std::vector<std::pair<int, std::vector<int>>> mig_r;
                        #pragma omp critical(pvrp_elites)
                        {
                            if (!elite_pool.empty()) {
                                mig_r = elite_pool[rng.next_int(static_cast<int>(elite_pool.size()))].second;
                            }
                        }
                        if (!mig_r.empty()) {
                            IndividualPV mig;
                            mig.routes = std::move(mig_r);
                            mig.finalize(inst, pc, pd);
                            pf.add(std::move(mig), inst.N, inst.T);
                        }
                    }
                }
            }
            #pragma omp atomic
            total_moves += my_mv;
            #pragma omp atomic
            total_iters += my_it;
        }

        // Endgame OpenMP-Parallel 48-Elite PV-SREX + PIX + Full SWAP*/M9b/M10-M14 Recombination!
        if (is_prism && n_threads > 1 && elite_pool.size() >= 2) {
            std::vector<IndividualPV> ep;
            for (const auto& kv : elite_pool) {
                IndividualPV ind;
                ind.routes = kv.second;
                ind.finalize(inst, init_pc * 20.0, init_pd * 20.0);
                if (ind.is_feasible()) ep.push_back(std::move(ind));
            }
            int np = static_cast<int>(ep.size());
            if (np >= 2) {
                int n_recomb = std::min(144, std::max(48, np * 4));
                #pragma omp parallel num_threads(n_threads)
                {
                    int tid = 0;
                    #ifdef _OPENMP
                    tid = omp_get_thread_num();
                    #endif
                    XorShift64 erng(seed ^ 0x517cc1b727220a95ULL ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(tid + 1)));
                    LocalSearchPV ews(inst);
                    int64_t emv = 0;
                    #pragma omp for schedule(dynamic, 1)
                    for (int ri = 0; ri < n_recomb; ++ri) {
                        int i1 = (ri % 3 == 0) ? 0 : erng.next_int(np);
                        int i2 = erng.next_int(np);
                        if (i2 == i1) i2 = (i1 + 1) % np;
                        auto cr = (ri % 3 == 0)
                            ? crossover_pix(inst, ep[i1], ep[i2], init_pc * 20.0, init_pd * 20.0, erng)
                            : crossover_pv_srex(inst, ep[i1], ep[i2], init_pc * 20.0, init_pd * 20.0, erng);
                        ews.load_routes(cr);
                        ews.run(init_pc * 40.0, init_pd * 40.0, false, true, true, erng, emv, true);
                        if (!ews.is_all_feasible()) {
                            ews.activate_infeasible();
                            ews.run(init_pc * 250.0, init_pd * 250.0, false, true, true, erng, emv, false, true);
                        }
                        if (ews.is_all_feasible()) {
                            ews.run(init_pc * 40.0, init_pd * 40.0, true, true, true, erng, emv, true);
                        }
                        try_commit(ews.export_routes());
                    }
                    #pragma omp atomic
                    total_moves += emv;
                }
            }
        }
    }

    double v_cost = 0.0; int v_nr = 0;
    if (!inst.verify_solution(best_routes, v_cost, v_nr) || std::abs(v_cost - best_cost) > 1e-4) {
        std::cerr << "INTERNAL ERROR: invalid PVRP solution on " << inst.name << "\n";
        return 2;
    }

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!out_sol.empty()) write_pvrp_sol(out_sol, best_routes, v_cost);

    std::cout << std::fixed << std::setprecision(6)
              << "{\"name\":\"" << inst.name << "\""
              << ",\"mode\":\"" << mode << "\""
              << ",\"n_customers\":" << inst.N
              << ",\"n_days\":" << inst.T
              << ",\"max_veh_per_day\":" << inst.K
              << ",\"cost\":" << v_cost
              << ",\"n_routes\":" << v_nr
              << ",\"moves\":" << total_moves
              << ",\"iters\":" << total_iters
              << ",\"elapsed\":" << elapsed_s
              << "}\n";
    return 0;
}
