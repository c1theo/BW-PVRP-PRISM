#!/usr/bin/env python3
"""
Parallel benchmark runner + immediate independent zero-trust .pvrp.sol verification for
BW-PVRP-PRISM across ALL 42 official NEO / Cordeau PVRP benchmarks (p01..p32 + pr01..pr10).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from verify_pvrp import parse_pvrp, parse_pvrp_sol, verify_pvrp_solution

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _exe() -> Path:
    return ROOT / ("bw_pvrp_prism.exe" if platform.system().lower().startswith("win") else "bw_pvrp_prism")


def run_one(meta: Dict, mode: str, time_limit: float, threads: int, seed: int, sol_dir: Path) -> Dict:
    exe = _exe()
    inst_path = DATA_DIR / meta["file"]
    sol_path = sol_dir / mode / f"{meta['name']}.pvrp.sol"
    sol_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(exe),
        "--file", str(inst_path),
        "--mode", mode,
        "--time", f"{time_limit:.3f}",
        "--threads", str(threads),
        "--seed", str(seed),
        "--out-sol", str(sol_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Solver failed on {meta['name']}/{mode}: {proc.stderr}\n{proc.stdout}")

    json_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    out = json.loads(json_lines[-1])

    inst = parse_pvrp(inst_path)
    routes, claimed_cost = parse_pvrp_sol(sol_path)
    ver = verify_pvrp_solution(inst, routes, claimed_cost=float(out["cost"]))
    if not ver["valid"] or claimed_cost is None or abs(float(claimed_cost) - float(out["cost"])) > 1e-4:
        raise AssertionError(f"VERIFICATION FAILED on {meta['name']}/{mode}: {ver['errors'][:5]}")

    bks = float(meta["bks"])
    neo_bks = float(meta["neo_res_bks"])
    cost = float(ver["verified_cost"])
    gap_pct = 100.0 * (cost - bks) / bks
    neo_gap_pct = 100.0 * (cost - neo_bks) / neo_bks

    return {
        "name": meta["name"],
        "suite": meta["suite"],
        "n_customers": int(meta["n_customers"]),
        "n_days": int(meta["n_days"]),
        "max_veh_per_day": int(meta["max_veh_per_day"]),
        "total_visits": int(meta["total_visits"]),
        "has_duration_limit": bool(meta["has_duration_limit"]),
        "bks": bks,
        "neo_res_bks": neo_bks,
        "mode": mode,
        "time_limit": time_limit,
        "threads": threads,
        "seed": seed,
        "cost": round(cost, 4),
        "n_routes": int(ver["verified_routes"]),
        "gap_pct": round(gap_pct, 5),
        "neo_gap_pct": round(neo_gap_pct, 5),
        "exact_bks": (cost <= bks + 0.005),
        "moves": int(out["moves"]),
        "iters": int(out["iters"]),
        "elapsed": float(out["elapsed"]),
        "verified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="", help="Optional comma-separated subset of instance names")
    ap.add_argument("--modes", default="fixed_pat_cw,fixed_pat_ls,hgs_noswap_nosisrs,prism")
    ap.add_argument("--time", type=float, default=2.0)
    ap.add_argument("--scale-med-time", type=float, default=0.0, help="If >0, override time when 120 <= total_visits < 250")
    ap.add_argument("--scale-large-time", type=float, default=0.0, help="If >0, override time when total_visits >= 250")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sol-dir", default="sols_ablation")
    ap.add_argument("--out", default="results/ablation_42.json")
    args = ap.parse_args()

    reg = json.loads((DATA_DIR / "pvrp_42_registry.json").read_text(encoding="utf-8"))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if args.instances.strip():
        want = [x.strip() for x in args.instances.split(",") if x.strip()]
        insts = [reg[w] for w in want]
    else:
        insts = list(reg.values())

    def t_for(meta: Dict) -> float:
        v = int(meta["total_visits"])
        if args.scale_large_time > 0.0 and v >= 250:
            return args.scale_large_time
        if args.scale_med_time > 0.0 and v >= 120:
            return args.scale_med_time
        return args.time

    jobs = [(m, mode, t_for(m)) for m in insts for mode in modes]
    print(f"[pvrp] n_inst={len(insts)} modes={modes} time={args.time}s large={args.scale_large_time}s threads={args.threads} workers={args.workers} total_jobs={len(jobs)}", flush=True)

    sol_dir = RESULTS_DIR / args.sol_dir
    rows: List[Dict] = []
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, meta, mode, tl, args.threads, args.seed, sol_dir) for meta, mode, tl in jobs]
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 14 == 0 or done == len(jobs):
                print(f"  [pvrp] {done}/{len(jobs)} verified ({time.time() - t0:.1f}s)", flush=True)

    order_map = {k: i for i, k in enumerate(reg.keys())}
    rows.sort(key=lambda r: (order_map[r["name"]], r["mode"]))
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[pvrp] Saved {len(rows)} rows to {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
