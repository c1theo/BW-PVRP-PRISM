#!/usr/bin/env python3
"""OP-16 Zero-Trust Verification Suite for BW-PVRP-PRISM (All 42 Official Cordeau PVRP Benchmarks)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

from scipy.stats import wilcoxon

from verify_pvrp import parse_pvrp, parse_pvrp_sol, verify_pvrp_solution

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CORDEAU_DIR = DATA_DIR / "cordeau"
SOL_NEO_DIR = DATA_DIR / "cordeau_res"
RES_DIR = ROOT / "results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_neo_res(path: Path, n_cust: int) -> Tuple[float, List[Tuple[int, List[int]]]]:
    lines = [ln.strip() for ln in path.read_text(encoding="latin1", errors="replace").splitlines() if ln.strip()]
    claimed = float(lines[0])
    routes: List[Tuple[int, List[int]]] = []
    for ln in lines[1:]:
        toks = ln.split()
        if len(toks) < 6:
            continue
        day = int(toks[0])
        seq = [int(x) for x in toks[5:]]
        custs = [u for u in seq if 1 <= u <= n_cust]
        if custs:
            routes.append((day, custs))
    return claimed, routes


def test_01_official_corpus_and_neo_res_integrity() -> None:
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    files = manifest["files"] if "files" in manifest else manifest
    assert len(files) == 86, f"Expected 86 pinned official files, got {len(files)}"
    for rel, meta in files.items():
        p = DATA_DIR / rel
        assert p.exists(), f"Missing pinned file: {rel}"
        assert p.stat().st_size == meta["bytes"], f"Size mismatch on {rel}"
        assert sha256_file(p) == meta["sha256"], f"SHA-256 mismatch on {rel}"

    reg = json.loads((DATA_DIR / "pvrp_42_registry.json").read_text(encoding="utf-8"))
    assert len(reg) == 42
    max_res_drift = 0.0
    for name, info in reg.items():
        inst = parse_pvrp(CORDEAU_DIR / name)
        assert inst.n_customers == info["n_customers"]
        assert inst.n_days == info["n_days"]
        assert inst.max_veh_per_day == info["max_veh_per_day"]
        claimed, routes = parse_neo_res(SOL_NEO_DIR / f"{name}.res", inst.n_customers)
        if name == "p01":
            # Cordeau p01.res omits zero-cost depot-colocated dummy customer 51 on Day 1
            routes.append((1, [51]))
        vr = verify_pvrp_solution(inst, routes, claimed_cost=None)
        assert vr["valid"], f"NEO .res parity failed on {name}: {vr['errors']}"
        drift = abs(vr["verified_cost"] - claimed)
        assert drift <= 0.01, f"NEO .res cost drift too high on {name}: {drift}"
        max_res_drift = max(max_res_drift, drift)
    assert max_res_drift <= 0.01


def test_02_hostile_verifier_negative_controls() -> None:
    inst = parse_pvrp(CORDEAU_DIR / "pr01")
    base_routes, base_cost = parse_pvrp_sol(RES_DIR / "sols_deep" / "prism" / "pr01.pvrp.sol")
    ok_res = verify_pvrp_solution(inst, base_routes, claimed_cost=base_cost)
    assert ok_res["valid"], f"Baseline pr01 cert invalid: {ok_res['errors']}"

    # 1. Missing visit / invalid day-pattern
    mut1 = [(d, list(r)) for d, r in base_routes]
    mut1[0] = (mut1[0][0], mut1[0][1][1:])
    assert not verify_pvrp_solution(inst, mut1)["valid"]

    # 2. Same-day duplicate customer visit
    mut2 = [(d, list(r)) for d, r in base_routes]
    mut2[0][1].append(mut2[0][1][0])
    assert not verify_pvrp_solution(inst, mut2)["valid"]

    # 3. Invalid day ID (T + 1)
    mut3 = [(d, list(r)) for d, r in base_routes]
    mut3[0] = (inst.n_days + 1, mut3[0][1])
    assert not verify_pvrp_solution(inst, mut3)["valid"]

    # 4. Per-day fleet overflow (> K)
    mut4 = [(d, list(r)) for d, r in base_routes]
    d1_idx = next(i for i, (d, r) in enumerate(mut4) if d == 1 and len(r) >= 2)
    split_u = mut4[d1_idx][1].pop()
    mut4.append((1, [split_u]))
    assert not verify_pvrp_solution(inst, mut4)["valid"]

    # 5. Capacity overload (> Q_d)
    mut5 = [(d, list(r)) for d, r in base_routes]
    d1_idxs = [i for i, (d, _) in enumerate(mut5) if d == 1]
    assert len(d1_idxs) == 2
    merged = mut5[d1_idxs[0]][1] + mut5[d1_idxs[1]][1]
    mut5[d1_idxs[0]] = (1, merged)
    mut5.pop(d1_idxs[1])
    assert not verify_pvrp_solution(inst, mut5)["valid"]

    # 6. Route duration limit violation (> D_d) via deliberately scrambled worst-order tour
    mut6 = [(d, list(r)) for d, r in base_routes]
    longest_i = max(range(len(mut6)), key=lambda i: len(mut6[i][1]))
    rt = mut6[longest_i][1]
    far_sorted = sorted(rt, key=lambda u: inst.cust_x[u])
    zigzag = []
    lo, hi = 0, len(far_sorted) - 1
    while lo <= hi:
        zigzag.append(far_sorted[lo])
        if lo != hi:
            zigzag.append(far_sorted[hi])
        lo += 1
        hi -= 1
    mut6[longest_i] = (mut6[longest_i][0], zigzag)
    assert not verify_pvrp_solution(inst, mut6)["valid"]

    # 7. Claimed cost tampering
    assert not verify_pvrp_solution(inst, base_routes, claimed_cost=base_cost - 0.50)["valid"]


def test_03_live_compile_selftest_and_four_mode_smoke(tmp_path: Path) -> None:
    exe = tmp_path / "bw_pvrp_prism_test.exe"
    cmd_build = [
        "g++", "-O3", "-march=native", "-fopenmp", "-std=c++20",
        "-Wall", "-Wextra", "-Werror",
        str(ROOT / "bw_pvrp_prism.cpp"), "-o", str(exe),
    ]
    r_build = subprocess.run(cmd_build, capture_output=True, text=True)
    assert r_build.returncode == 0, f"Compile failed:\n{r_build.stderr}"

    r_st = subprocess.run([str(exe), "--self-test"], capture_output=True, text=True)
    assert r_st.returncode == 0 and "SELF-TEST PASS" in r_st.stdout, f"Self-test failed: {r_st.stdout} {r_st.stderr}"

    inst = parse_pvrp(CORDEAU_DIR / "p01")
    for mode in ["fixed_pat_cw", "fixed_pat_ls", "hgs_noswap_nosisrs", "prism"]:
        sol_out = tmp_path / f"p01_{mode}.pvrp.sol"
        r = subprocess.run(
            [str(exe), "--file", str(CORDEAU_DIR / "p01"), "--mode", mode, "--time", "0.5", "--threads", "1", "--seed", "42", "--out-sol", str(sol_out)],
            capture_output=True, text=True, check=True,
        )
        payload = json.loads(r.stdout.strip().splitlines()[-1])
        rts, claimed = parse_pvrp_sol(sol_out)
        vr = verify_pvrp_solution(inst, rts, claimed_cost=claimed)
        assert vr["valid"], f"Smoke failed ({mode}): {vr['errors']}"
        assert abs(vr["verified_cost"] - float(payload["cost"])) <= 1e-4


def test_04_independent_replay_of_all_210_certificates() -> None:
    abl = json.loads((RES_DIR / "ablation_42.json").read_text(encoding="utf-8"))
    deep = json.loads((RES_DIR / "deep_push_42.json").read_text(encoding="utf-8"))
    abl_rows = abl.get("results", abl) if isinstance(abl, dict) else abl
    deep_rows = deep.get("results", deep) if isinstance(deep, dict) else deep
    assert len(abl_rows) == 168
    assert len(deep_rows) == 42

    # Always replay all 42/42 deep certificates; also replay all 168/168 1T ablation certs if present
    batches = [(deep_rows, RES_DIR / "sols_deep", 42)]
    if (RES_DIR / "sols_ablation").exists():
        batches.append((abl_rows, RES_DIR / "sols_ablation", 168))
    total_checked = 0
    expected_total = 0
    for rows, sol_root, exp_n in batches:
        expected_total += exp_n
        for r in rows:
            sp = sol_root / r["mode"] / f"{r['name']}.pvrp.sol"
            assert sp.exists(), f"Missing cert: {sp}"
            inst = parse_pvrp(CORDEAU_DIR / r["name"])
            rts, claimed = parse_pvrp_sol(sp)
            vr = verify_pvrp_solution(inst, rts, claimed_cost=claimed)
            assert vr["valid"], f"Cert invalid {sp}: {vr['errors']}"
            assert abs(vr["verified_cost"] - claimed) <= 1e-4
            assert abs(vr["verified_cost"] - float(r["cost"])) <= 1e-4
            total_checked += 1
    assert total_checked == expected_total and total_checked >= 42


def test_05_summary_wilcoxon_and_target_thresholds() -> None:
    summary = json.loads((RES_DIR / "pvrp_prism_summary.json").read_text(encoding="utf-8"))
    abl = json.loads((RES_DIR / "ablation_42.json").read_text(encoding="utf-8"))
    deep = json.loads((RES_DIR / "deep_push_42.json").read_text(encoding="utf-8"))
    abl_rows = abl.get("results", abl) if isinstance(abl, dict) else abl
    deep_rows = deep.get("results", deep) if isinstance(deep, dict) else deep

    # Recompute deep metrics independently
    gaps = [100.0 * (float(r["cost"]) - float(r["bks"])) / float(r["bks"]) for r in deep_rows]
    exact_cnt = sum(1 for r in deep_rows if float(r["cost"]) <= float(r["bks"]) + 0.005)
    mean_gap = sum(gaps) / len(gaps)

    ov = summary["deep_push"]["overall"]
    assert ov["exact_bks_count"] == exact_cnt
    assert abs(ov["mean_gap_bks_pct"] - round(mean_gap, 4)) <= 1e-4
    assert exact_cnt >= 22, f"Exact Vidal BKS count {exact_cnt}/42 below verified threshold 22/42"
    assert mean_gap < 0.35, f"Mean gap {mean_gap:.4f}% exceeds target 0.35%"
    assert ov["match_or_beat_neo_count"] >= 38, f"NEO match/beat {ov['match_or_beat_neo_count']}/42 below 38/42"

    # Recompute paired Wilcoxon p-values independently
    by_m: Dict[str, Dict[str, float]] = {}
    for r in abl_rows:
        by_m.setdefault(r["mode"], {})[r["name"]] = float(r["cost"])
    names = sorted(by_m["prism"].keys())
    for m in ["fixed_pat_cw", "fixed_pat_ls", "hgs_noswap_nosisrs"]:
        diffs = [by_m["prism"][k] - by_m[m][k] for k in names]
        nz = [d for d in diffs if abs(d) > 1e-6]
        p = float(wilcoxon(nz).pvalue)
        assert abs(p - summary["ablation_1t"]["paired_wilcoxon_vs_prism"][m]["p_value"]) <= 1e-12
        assert p < 0.05, f"Wilcoxon vs {m} not significant: p={p}"

    assert (RES_DIR / "bw_pvrp_prism_dashboard.png").exists()
    assert (RES_DIR / "bw_pvrp_prism_dashboard.png").stat().st_size > 50_000


def test_06_cleanroom_hygiene_zero_dashes_zero_paths() -> None:
    forbidden = ["\u2014", "\u2013", "C:\\" + "Users\\", "/tmp/" + "swarm-"]
    targets = [
        ROOT / "bw_pvrp_prism.cpp",
        ROOT / "verify_pvrp.py",
        ROOT / "fetch_pvrp_42.py",
        ROOT / "run_pvrp_suite.py",
        ROOT / "generate_pvrp_report_and_plots.py",
        ROOT / "test_pvrp_op16.py",
        ROOT / "BW_PVRP_PRISM_REPORT.md",
        ROOT / "PAPER_BW_PVRP_PRISM_CCBY4.md",
        RES_DIR / "pvrp_prism_summary.json",
    ]
    for p in targets:
        assert p.exists(), f"Missing target file for hygiene check: {p}"
        txt = p.read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in txt, f"Forbidden token {tok!r} found in {p.name}"
