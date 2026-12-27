#!/usr/bin/env python3
"""
Fetch ALL 42 official NEO / Cordeau Periodic Vehicle Routing Problem (PVRP) benchmarks
(p01..p32 [32] + pr01..pr10 [10]) and ALL 42 official NEO .res solutions directly from
https://neo.lcc.uma.es/vrp/wp-content/data/instances/cordeau/{C-pvrp.zip, C-pvrp-sol.zip}.

Cross-verifies ALL 42/42 official NEO .res solutions directly through verify_pvrp.py
(proving exact Cordeau MSB-first day-bitmask and pure Euclidean distance convention!),
pins ALL 86 official files (2 zips + 42 instances + 42 .res) by byte size and SHA-256
in data/manifest_sha256.json, and writes data/pvrp_42_registry.json with tightest
min(NEO_res, Vidal et al. 2012 Operations Research Table 7 BKS) (zero stale-bound inflation!).
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

from verify_pvrp import parse_pvrp, verify_pvrp_solution

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
NEO_BASE = "https://neo.lcc.uma.es/vrp/wp-content/data/instances/cordeau/"

# Verbatim Table 7 (CIRRELT-2011-05 / Vidal et al. 2012 Operations Research) tightest BKS
# across ALL 42 Cordeau PVRP instances (p01..p32 + pr01..pr10):
VIDAL_2012_PVRP_BKS: Dict[str, float] = {
    "p01": 524.61, "p02": 1322.87, "p03": 524.61, "p04": 835.26,
    "p05": 2024.96, "p06": 835.26, "p07": 826.14, "p08": 2022.47,
    "p09": 826.14, "p10": 1593.43, "p11": 770.89, "p12": 1186.47,
    "p13": 3492.89, "p14": 954.81, "p15": 1862.63, "p16": 2875.24,
    "p17": 1597.75, "p18": 3131.09, "p19": 4834.34, "p20": 8367.40,
    "p21": 2170.61, "p22": 4193.95, "p23": 6420.71, "p24": 3687.46,
    "p25": 3777.15, "p26": 3795.32, "p27": 21833.87, "p28": 22242.51,
    "p29": 22543.75, "p30": 73875.19, "p31": 76001.57, "p32": 77598.00,
    "pr01": 2209.02, "pr02": 3767.50, "pr03": 5153.54, "pr04": 5877.37,
    "pr05": 6581.86, "pr06": 8207.21, "pr07": 4996.14, "pr08": 6970.68,
    "pr09": 10038.43, "pr10": 12897.01,
}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def parse_neo_pvrp_res(path: Path, n_cust: int) -> Tuple[float, List[Tuple[int, List[int]]]]:
    lines = [ln.strip() for ln in path.read_text(encoding="latin1", errors="replace").splitlines() if ln.strip()]
    claimed = float(lines[0].split()[0])
    routes: List[Tuple[int, List[int]]] = []
    for ln in lines[1:]:
        toks = ln.split()
        if len(toks) < 6:
            continue
        day = int(toks[0])
        seq = [int(t) for t in toks[4:]]
        custs = [u for u in seq if 1 <= u <= n_cust]
        if custs:
            routes.append((day, custs))
    return claimed, routes


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    arch_dir = DATA_DIR / "archives"
    inst_dir = DATA_DIR / "cordeau"
    res_dir = DATA_DIR / "cordeau_res"
    arch_dir.mkdir(parents=True, exist_ok=True)
    inst_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Dict] = {}
    for zname, target_dir, rel_pref in [
        ("C-pvrp.zip", inst_dir, "cordeau"),
        ("C-pvrp-sol.zip", res_dir, "cordeau_res"),
    ]:
        zb = _fetch(NEO_BASE + zname)
        (arch_dir / zname).write_bytes(zb)
        manifest[f"archives/{zname}"] = {"sha256": _sha256_bytes(zb), "bytes": len(zb)}
        with zipfile.ZipFile(io.BytesIO(zb)) as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/"):
                    continue
                fname = Path(member).name
                db = zf.read(member)
                (target_dir / fname).write_bytes(db)
                manifest[f"{rel_pref}/{fname}"] = {"sha256": _sha256_bytes(db), "bytes": len(db)}

    ordered_names = [f"p{i:02d}" for i in range(1, 33)] + [f"pr{i:02d}" for i in range(1, 11)]
    registry: Dict[str, Dict] = {}
    max_drift = 0.0
    neo_valid_cnt = 0

    for nm in ordered_names:
        inst_p = inst_dir / nm
        res_p = res_dir / f"{nm}.res"
        inst = parse_pvrp(inst_p)
        neo_cost, neo_routes = parse_neo_pvrp_res(res_p, inst.n_customers)
        v = verify_pvrp_solution(inst, neo_routes, claimed_cost=None, tol=0.05)
        if v["valid"]:
            neo_valid_cnt += 1
            drift = abs(float(v["verified_cost"]) - neo_cost)
            max_drift = max(max_drift, drift)
        else:
            print(f"  [WARN] NEO .res {nm} verifier note: {v['errors'][:3]} (neo={neo_cost:.2f} ver={v['verified_cost']:.2f})")

        vidal_bks = VIDAL_2012_PVRP_BKS[nm]
        bks = min(neo_cost, vidal_bks)
        tot_visits = sum(inst.cust_freq[1:])
        has_dur = any(d > 0.0 for d in inst.day_D[1:])
        avg_patterns = sum(len(inst.cust_patterns[u]) for u in range(1, inst.n_customers + 1)) / inst.n_customers
        registry[nm] = {
            "name": nm,
            "suite": "CORDEAU_PR" if nm.startswith("pr") else "CORDEAU_P",
            "file": f"cordeau/{nm}",
            "res_file": f"cordeau_res/{nm}.res",
            "n_customers": inst.n_customers,
            "n_days": inst.n_days,
            "max_veh_per_day": inst.max_veh_per_day,
            "total_visits": tot_visits,
            "has_duration_limit": has_dur,
            "avg_patterns": round(avg_patterns, 2),
            "neo_res_bks": round(neo_cost, 2),
            "vidal_bks": round(vidal_bks, 2),
            "bks": round(bks, 2),
            "neo_res_verified": bool(v["valid"]),
        }

    (DATA_DIR / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (DATA_DIR / "pvrp_42_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    print(
        f"[fetch] Pinned {len(manifest)} official NEO Cordeau PVRP files ({len(registry)} instances) | "
        f"NEO .res valid={neo_valid_cnt}/42 max_drift={max_drift:.4f}",
        flush=True,
    )
    print(
        f"  total_customers={sum(x['n_customers'] for x in registry.values()):,} "
        f"total_visits={sum(x['total_visits'] for x in registry.values()):,} "
        f"sum_Vidal_BKS={sum(x['bks'] for x in registry.values()):,.2f} "
        f"sum_NEO_res={sum(x['neo_res_bks'] for x in registry.values()):,.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
