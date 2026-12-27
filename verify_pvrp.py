#!/usr/bin/env python3
"""
Independent Zero-Trust Verifier for Official Cordeau / NEO Periodic Vehicle Routing
Problem (PVRP: p01..p32 + pr01..pr10 = ALL 42 canonical multi-day benchmarks).

Exact Cordeau (1997) / Vidal et al. (2012 Operations Research) PVRP Specification:
  - Planning horizon of T days (indexed 1..T), single depot (node 0) at (dx, dy).
  - Each day d in 1..T has max vehicles K (from header m), max route duration D_d
    (0 = unlimited), and max vehicle capacity Q_d.
  - Each customer u in 1..N has coordinates (x, y), service duration s_u, demand q_u,
    visit frequency f_u, and a list of allowable day-combination integers comb in [1..2^T-1].
    In Cordeau format, MSB (1 << (T - 1)) corresponds to Day 1 and LSB (1 << 0) to Day T:
    day d in 1..T is active in bitmask `comb` iff (comb & (1 << (T - d))) != 0.
  - Constraints checked with zero tolerance drift:
      1. Every route is anchored to a valid day d in 1..T.
      2. Routes per day d <= K.
      3. No customer visited more than once on the same day.
      4. Every customer u in 1..N has an observed visited-day bitmask strictly present in
         its allowable pattern set allowed_patterns[u] (exact frequency & day combination).
      5. Route load sum(q_u) <= Q_d.
      6. Route duration (Euclidean travel distance + sum(s_u)) <= D_d + 1e-6 whenever D_d > 0.
  - Objective minimized: Total double-precision Euclidean travel distance across all days
    (excluding service times, verified directly against all 42 official NEO .res solutions).
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class PVRPInstance:
    name: str
    n_customers: int
    n_days: int
    max_veh_per_day: int
    day_D: List[float]                # 1-indexed (len = n_days + 1)
    day_Q: List[int]                  # 1-indexed (len = n_days + 1)
    depot_x: float
    depot_y: float
    cust_x: List[float]               # 1-indexed (len = n_customers + 1)
    cust_y: List[float]               # 1-indexed
    cust_srv: List[float]             # 1-indexed
    cust_dem: List[int]               # 1-indexed
    cust_freq: List[int]              # 1-indexed
    cust_patterns: List[List[int]]    # 1-indexed, list of Cordeau bitmasks (MSB=Day 1, LSB=Day T)

    def dist_dc(self, u: int) -> float:
        return math.hypot(self.depot_x - self.cust_x[u], self.depot_y - self.cust_y[u])

    def dist_cc(self, u: int, v: int) -> float:
        return math.hypot(self.cust_x[u] - self.cust_x[v], self.cust_y[u] - self.cust_y[v])

    def day_bit(self, d: int) -> int:
        """Return Cordeau bit value for day d in 1..T (MSB = Day 1, LSB = Day T)."""
        return 1 << (self.n_days - d)


def parse_pvrp(path: Path) -> PVRPInstance:
    lines = [ln.strip() for ln in path.read_text(encoding="latin1", errors="replace").splitlines() if ln.strip()]
    hdr = lines[0].split()
    typ = int(hdr[0])
    if typ != 1:
        raise ValueError(f"Expected PVRP type=1 in {path}, got {typ}")
    k_per_day = int(hdr[1])
    n_cust = int(hdr[2])
    n_days = int(hdr[3])

    day_D = [0.0] * (n_days + 1)
    day_Q = [0] * (n_days + 1)
    for d in range(1, n_days + 1):
        p = lines[d].split()
        day_D[d] = float(p[0])
        day_Q[d] = int(round(float(p[1])))

    # Depot line (node 0)
    dep_toks = lines[1 + n_days].split()
    depot_x = float(dep_toks[1])
    depot_y = float(dep_toks[2])

    cust_x = [0.0] * (n_cust + 1)
    cust_y = [0.0] * (n_cust + 1)
    cust_srv = [0.0] * (n_cust + 1)
    cust_dem = [0] * (n_cust + 1)
    cust_freq = [0] * (n_cust + 1)
    cust_patterns: List[List[int]] = [[] for _ in range(n_cust + 1)]

    # Some Cordeau PVRP files may have blank/trailing lines or customers with freq=0 (skip/handle!)
    idx = 2 + n_days
    parsed = 0
    while idx < len(lines) and parsed < n_cust:
        p = lines[idx].split()
        idx += 1
        if len(p) < 7:
            continue
        cid = int(p[0])
        if cid < 1 or cid > n_cust:
            raise ValueError(f"Unexpected customer id {cid} in {path}")
        cust_x[cid] = float(p[1])
        cust_y[cid] = float(p[2])
        cust_srv[cid] = float(p[3])
        cust_dem[cid] = int(round(float(p[4])))
        freq = int(p[5])
        n_comb = int(p[6])
        combs = [int(t) for t in p[7:7 + n_comb]]
        while len(combs) < n_comb and idx < len(lines):
            extra = [int(t) for t in lines[idx].split()]
            combs.extend(extra)
            idx += 1
        combs = combs[:n_comb]
        # Deduplicate preserving order
        seen = set()
        uniq = []
        for c in combs:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        if not uniq and freq == 0:
            uniq = [0]
        cust_freq[cid] = freq
        cust_patterns[cid] = uniq
        parsed += 1

    if parsed != n_cust:
        raise ValueError(f"{path}: expected {n_cust} customers, parsed {parsed}")

    return PVRPInstance(
        name=path.stem.lower(),
        n_customers=n_cust,
        n_days=n_days,
        max_veh_per_day=k_per_day,
        day_D=day_D,
        day_Q=day_Q,
        depot_x=depot_x,
        depot_y=depot_y,
        cust_x=cust_x,
        cust_y=cust_y,
        cust_srv=cust_srv,
        cust_dem=cust_dem,
        cust_freq=cust_freq,
        cust_patterns=cust_patterns,
    )


def parse_pvrp_sol(path: Path) -> Tuple[List[Tuple[int, List[int]]], Optional[float]]:
    """
    Parse canonical .pvrp.sol format:
      Day d Route #k: c1 c2 ...
      Cost <float>
    """
    routes: List[Tuple[int, List[int]]] = []
    claimed_cost: Optional[float] = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        m_r = re.match(r"^Day\s+(\d+)\s+Route\s*#?\d+\s*:\s*(.*)$", ln, flags=re.I)
        if m_r:
            day = int(m_r.group(1))
            custs = [int(tok) for tok in m_r.group(2).split() if tok.strip()]
            routes.append((day, custs))
            continue
        m_c = re.match(r"^(?:Cost|Distance)\s+([0-9.eE+-]+)", ln, flags=re.I)
        if m_c:
            claimed_cost = float(m_c.group(1))
    return routes, claimed_cost


def verify_pvrp_solution(
    inst: PVRPInstance,
    routes: List[Tuple[int, List[int]]],
    claimed_cost: Optional[float] = None,
    tol: float = 1e-6,
) -> Dict:
    errors: List[str] = []
    day_counts = [0] * (inst.n_days + 1)
    day_visited: List[Set[int]] = [set() for _ in range(inst.n_days + 1)]
    cust_mask = [0] * (inst.n_customers + 1)

    total_dist = 0.0
    total_visits = 0
    n_routes = 0
    max_load_ratio = 0.0
    max_dur_excess = 0.0

    for ri, (day, custs) in enumerate(routes):
        if not custs:
            continue
        n_routes += 1
        if day < 1 or day > inst.n_days:
            errors.append(f"Route {ri + 1}: invalid day {day} (valid 1..{inst.n_days})")
            continue
        day_counts[day] += 1
        if day_counts[day] > inst.max_veh_per_day:
            errors.append(f"Day {day}: route count {day_counts[day]} > K={inst.max_veh_per_day}")

        load = 0
        r_dist = 0.0
        r_srv = 0.0
        prev_c = 0
        dbit = inst.day_bit(day)
        for u in custs:
            if u < 1 or u > inst.n_customers:
                errors.append(f"Route {ri + 1} (day {day}): invalid customer id {u}")
                continue
            if u in day_visited[day]:
                errors.append(f"Day {day}: duplicate visit to customer {u}")
            day_visited[day].add(u)
            cust_mask[u] |= dbit
            total_visits += 1
            load += inst.cust_dem[u]
            r_srv += inst.cust_srv[u]
            if prev_c == 0:
                r_dist += inst.dist_dc(u)
            else:
                r_dist += inst.dist_cc(prev_c, u)
            prev_c = u
        if prev_c != 0:
            r_dist += inst.dist_dc(prev_c)

        q_lim = inst.day_Q[day]
        if load > q_lim:
            errors.append(f"Route {ri + 1} (day {day}): capacity overload {load} > Q={q_lim}")
        if q_lim > 0:
            max_load_ratio = max(max_load_ratio, load / float(q_lim))

        d_lim = inst.day_D[day]
        r_dur = r_dist + r_srv
        if d_lim > 0.0 and r_dur > d_lim + tol:
            ex = r_dur - d_lim
            max_dur_excess = max(max_dur_excess, ex)
            errors.append(f"Route {ri + 1} (day {day}): duration {r_dur:.6f} > D={d_lim:.6f}")

        total_dist += r_dist

    # Check exact allowable day-pattern membership for EVERY customer 1..N
    bad_pat = 0
    for u in range(1, inst.n_customers + 1):
        if cust_mask[u] not in inst.cust_patterns[u]:
            bad_pat += 1
            if bad_pat <= 5:
                errors.append(
                    f"Customer {u}: visited mask {cust_mask[u]} (bin {cust_mask[u]:0{inst.n_days}b}) "
                    f"not in allowed {inst.cust_patterns[u]}"
                )
    if bad_pat > 5:
        errors.append(f"... and {bad_pat - 5} more customer pattern violations")

    if claimed_cost is not None and abs(claimed_cost - total_dist) > 1e-4:
        errors.append(f"Claimed cost {claimed_cost:.6f} != verified cost {total_dist:.6f}")

    return {
        "valid": len(errors) == 0,
        "verified_cost": total_dist,
        "verified_routes": n_routes,
        "verified_visits": total_visits,
        "day_counts": day_counts[1:],
        "max_load_ratio": max_load_ratio,
        "max_dur_excess": max_dur_excess,
        "errors": errors,
    }


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: verify_pvrp.py <instance> <solution.pvrp.sol>")
        sys.exit(2)
    inst = parse_pvrp(Path(sys.argv[1]))
    routes, cc = parse_pvrp_sol(Path(sys.argv[2]))
    res = verify_pvrp_solution(inst, routes, claimed_cost=cc)
    if res["valid"]:
        print(
            f"VALID {inst.name}: cost={res['verified_cost']:.6f} routes={res['verified_routes']} "
            f"visits={res['verified_visits']} days={res['day_counts']}"
        )
        sys.exit(0)
    print(f"INVALID {inst.name}: {res['errors'][:5]}")
    sys.exit(1)


if __name__ == "__main__":
    main()
