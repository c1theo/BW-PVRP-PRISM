# BW-PVRP-PRISM

**Pure Clean-Room Native C++20/OpenMP Solver for the Periodic Vehicle Routing Problem (PVRP) Across ALL 42 Official Cordeau / NEO Benchmarks**

*Preprint #129 (CC-BY-4.0 Paper / MIT Code) | BespokeWorks AI Ltd (`https://bespokeworks.ai`)*

![BW-PVRP-PRISM 4-Panel Dashboard](results/bw_pvrp_prism_dashboard.png)

## Highlights
- **100% Pure Clean-Room C++20/OpenMP (`bw_pvrp_prism.cpp`):** Zero external routing or LP/MIP libraries, zero warnings under `g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror`, strictly blind CLI, built-in exhaustive `N=5, T=3, K=2` (`243` pattern combos) + `500`-trial delta `--self-test` (`exact = prism = 414.2085, max_delta_drift = 0.0000e+00`).
- **ALL 42 / 42 Official Cordeau / NEO PVRP Benchmarks (`p01..p32` + duration-constrained `pr01..pr10`):** `5,009` customers, `9,345` multi-day visits across `T = 2..10` days, `86/86` official NEO archive files SHA-256 pinned in `data/manifest_sha256.json`.
- **Controlled Equal-Time 1T (2.0s) 4-Arm Ablation (`168` Verified Certs):** Unanimous **3-for-3 paired two-sided Wilcoxon sweep (`N = 42`)**: `BW-PVRP-PRISM (+2.5942%)` beats `fixed_pat_cw (+26.9643%, 42W-0T-0L, p=4.55e-13)`, `fixed_pat_ls (+17.2509%, 41W-1T-0L, p=9.09e-13)`, and `hgs_noswap_nosisrs (+3.6983%, 27W-10T-5L, p=2.00e-06)`.
- **Deep 24T Single-Seed (`seed = 42`, `10s/24s/55s`) Results (`42/42` Archived Verified `.pvrp.sol` Certs):**
  - **Overall Mean Gap vs Vidal et al. (2012 *Operations Research*, Table 7) BKS:** **`+0.3483%`** (`+0.0003%` median, `sum_cost = 428,044.42` vs `sum_bks = 425,248.11`).
  - **Exact Published Vidal (2012) BKS:** **`22 / 42 (52.38%)`** (`30/42 <= 0.35%`, `37/42 <= 1.00%`, `0` impossible BKS beats; `CORDEAU_P 20/32 +0.1573%`, `CORDEAU_PR 2/10 +0.9595%`).
  - **vs Official NEO `.res`:** **`39 / 42 (92.86%)` match or strictly beat official NEO `.res`** (`26/42` strict improvements, `-0.6211%` mean below NEO; **`10/10 (100.0%)` on `CORDEAU_PR`**).
- **Preprint PDF:** [`PREPRINT.pdf`](PREPRINT.pdf) (2-page A4 CC-BY-4.0 preprint generated programmatically directly from `results/pvrp_prism_summary.json` and `results/deep_push_42.json`).

## Reproducibility & Independent Verification
```bash
# 1. Fetch & SHA-256 verify all 86 official Cordeau / NEO PVRP files
python fetch_pvrp_42.py

# 2. Build pure C++20/OpenMP solver (0 warnings) & run exhaustive self-test
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_pvrp_prism.cpp -o bw_pvrp_prism
./bw_pvrp_prism --self-test

# 3. Run full zero-trust OP-16 verification suite (replays all 42/42 archived deep certs + 7/7 hostile controls)
python -m pytest -v test_pvrp_op16.py
```

## License
- Source code and verification scripts: MIT License (`LICENSE`).
- Preprint (`PREPRINT.pdf`, `PAPER_BW_PVRP_PRISM_CCBY4.md`) and figures: CC-BY-4.0.
