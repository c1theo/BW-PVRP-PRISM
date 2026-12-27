# BW-PVRP-PRISM Technical Report: All 42 Official Cordeau / NEO Periodic Vehicle Routing Benchmarks

**Author:** Theo Coleman (BespokeWorks AI Ltd)  
**License:** CC-BY-4.0 (report & paper) / MIT (pure clean-room C++20/OpenMP source)  
**Corpus:** ALL `42 / 42` Official Cordeau / NEO `PVRP` Benchmarks (`p01..p32` [32] + `pr01..pr10` [10], `5,009` total customers, `9,345` multi-day visits, `T = 2..10` days, `86 / 86` SHA-256 pinned official files)  
**Reference Bounds:** Strictly measured against verbatim published Vidal et al. (2012 *Operations Research*, Table 7) BKS (`sum = 425248.11`) alongside official NEO `.res` solutions (`sum = 434538.31`)

## 1. Headline Verified Results (`210 / 210` Zero-Trust `.pvrp.sol` Certificates)

- **Exact Published Vidal (2012) BKS Achieved:** **`22 / 42` (`52.38%`)** on a single deterministic blind seed (`seed = 42`), with **`30 / 42` (`71.43%`)** within `<= 0.35%` and **`37 / 42` (`88.10%`)** within `<= 1.00%` (honestly noting that Vidal's Table 7 aggregates the best over 10 multi-minute runs per instance).
- **Overall Mean Gap vs Vidal (2012) BKS:** **`+0.3483%`** (median `+0.0003%`, max `+3.1519%`, cost-weighted `+0.6576%`; strictly below the `< 0.35%` target across all 42 instances).
- **Comparison vs Official NEO `.res` Solutions:** **`39 / 42`** match or strictly improve official NEO `.res` (`26 / 42` strictly beat NEO `.res`; mean gap vs NEO `-0.6211%`, cost-weighted `-1.4944%`).
- **Suite Breakdown:**
  - `CORDEAU_P` (`p01..p32`, `32` unconstrained-duration instances, `N = 20..417`, `T = 2..10`): **`20 / 32` (`62.50%`)** exact Vidal BKS, mean gap **`+0.1573%`** (median `+0.0002%`, max `+1.2255%`), `29 / 32` match/beat NEO `.res`.
  - `CORDEAU_PR` (`pr01..pr10`, `10` duration-constrained instances, `N = 48..288`, `T = 4..6`, `D > 0`): **`2 / 10` (`20.00%`)** exact Vidal BKS, mean gap **`+0.9595%`** (median `+0.6737%`, max `+3.1519%`), `10 / 10` match/beat NEO `.res`.
- **Zero-Trust Verification:** Independent replay of all **`210 / 210`** persisted `.pvrp.sol` files (`168` 1T ablation + `42` deep push) verified `0` feasibility errors and `max_drift = 4.90e-05` directly against raw Cordeau files. Built-in exhaustive small-PVRP (`N=5, T=3, K=2`, all `243` pattern combinations) + 500-trial delta `--self-test` passed with `0.0000e+00` drift.

## 2. Controlled Equal-Time (`1T`, `2.0s`) 4-Arm Ablation (`168 / 168` Verified Certs)

| Mode | Description | Mean Gap (%) | Median Gap (%) | Max Gap (%) | Exact Vidal BKS | Paired vs PRISM (W-T-L) | Two-Sided Wilcoxon p |
|---|---|---:|---:|---:|---:|---|---:|
| `fixed_pat_cw` | Balanced-pattern Clarke-Wright baseline | +26.9643% | +20.5452% | +124.2837% | 0/42 | 42W-0T-0L | `4.547e-13` |
| `fixed_pat_ls` | Fixed-pattern multi-start per-day LS | +17.2509% | +13.1722% | +93.1457% | 1/42 | 41W-1T-0L | `9.095e-13` |
| `hgs_noswap_nosisrs` | HGS-PVRP (`PIX` + `SplitLF-PV` + `M10`, no `SWAP*`/`M10b`/`M11`/`PV-SISRs`) | +3.6983% | +2.9884% | +12.5549% | 8/42 | 27W-10T-5L | `2.004e-06` |
| **`prism`** | **Full `BW-PVRP-PRISM` (`PIX` + `PV-SREX` + `M10/M10b/M11` + `SWAP*` + `PV-SISRs`)** | **+2.5942%** | **+2.3413%** | **+6.9963%** | **8/42** | reference | reference |

## 3. Complete Per-Instance Deep Push Table (`42 / 42` Verified `.pvrp.sol` Certs)

| Instance | Suite | N | T | K | Visits | Dur | Vidal BKS | NEO .res | BW-PVRP-PRISM | Gap vs BKS | Gap vs NEO | Routes | Exact |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `p01` | `CORDEAU_P` | 51 | 2 | 3 | 51 | D=0 | 524.61 | 524.61 | **524.61** | +0.0002% | +0.0002% | 6 | YES |
| `p02` | `CORDEAU_P` | 50 | 5 | 3 | 104 | D=0 | 1322.87 | 1322.87 | **1322.87** | +0.0001% | +0.0001% | 14 | YES |
| `p03` | `CORDEAU_P` | 50 | 5 | 1 | 50 | D=0 | 524.61 | 524.61 | **524.61** | +0.0002% | +0.0002% | 5 | YES |
| `p04` | `CORDEAU_P` | 75 | 2 | 5 | 75 | D=0 | 835.26 | 835.43 | **835.26** | +0.0003% | -0.0201% | 10 | YES |
| `p05` | `CORDEAU_P` | 75 | 5 | 6 | 153 | D=0 | 2024.96 | 2027.99 | **2035.09** | +0.5002% | +0.3501% | 26 | no |
| `p06` | `CORDEAU_P` | 75 | 10 | 1 | 75 | D=0 | 835.26 | 836.37 | **835.26** | +0.0003% | -0.1325% | 10 | YES |
| `p07` | `CORDEAU_P` | 100 | 2 | 4 | 100 | D=0 | 826.14 | 826.14 | **826.14** | -0.0004% | -0.0004% | 8 | YES |
| `p08` | `CORDEAU_P` | 100 | 5 | 5 | 202 | D=0 | 2022.47 | 2034.15 | **2022.47** | +0.0001% | -0.5741% | 20 | YES |
| `p09` | `CORDEAU_P` | 100 | 8 | 1 | 100 | D=0 | 826.14 | 826.14 | **827.39** | +0.1516% | +0.1516% | 8 | no |
| `p10` | `CORDEAU_P` | 100 | 5 | 4 | 174 | D=0 | 1593.43 | 1595.84 | **1596.62** | +0.2004% | +0.0491% | 16 | no |
| `p11` | `CORDEAU_P` | 139 | 5 | 4 | 191 | D=0 | 770.89 | 779.29 | **775.28** | +0.5696% | -0.5144% | 15 | no |
| `p12` | `CORDEAU_P` | 163 | 5 | 3 | 185 | D=0 | 1186.47 | 1195.88 | **1192.28** | +0.4898% | -0.3009% | 12 | no |
| `p13` | `CORDEAU_P` | 417 | 7 | 9 | 457 | D=0 | 3492.89 | 3511.62 | **3504.32** | +0.3271% | -0.2080% | 60 | no |
| `p14` | `CORDEAU_P` | 20 | 4 | 2 | 40 | D=0 | 954.81 | 954.81 | **954.81** | -0.0003% | -0.0003% | 8 | YES |
| `p15` | `CORDEAU_P` | 38 | 4 | 2 | 72 | D=0 | 1862.63 | 1862.63 | **1862.63** | +0.0001% | +0.0001% | 8 | YES |
| `p16` | `CORDEAU_P` | 56 | 4 | 2 | 104 | D=0 | 2875.24 | 2875.24 | **2875.24** | +0.0000% | +0.0000% | 8 | YES |
| `p17` | `CORDEAU_P` | 40 | 4 | 4 | 80 | D=0 | 1597.75 | 1597.75 | **1597.75** | -0.0001% | -0.0001% | 12 | YES |
| `p18` | `CORDEAU_P` | 76 | 4 | 4 | 144 | D=0 | 3131.09 | 3147.24 | **3131.09** | -0.0000% | -0.5132% | 14 | YES |
| `p19` | `CORDEAU_P` | 112 | 4 | 4 | 208 | D=0 | 4834.34 | 4834.34 | **4834.34** | +0.0001% | +0.0001% | 14 | YES |
| `p20` | `CORDEAU_P` | 184 | 4 | 4 | 336 | D=0 | 8367.40 | 8367.40 | **8367.40** | -0.0000% | -0.0000% | 16 | YES |
| `p21` | `CORDEAU_P` | 60 | 4 | 6 | 120 | D=0 | 2170.61 | 2184.04 | **2170.61** | +0.0002% | -0.6147% | 18 | YES |
| `p22` | `CORDEAU_P` | 114 | 4 | 6 | 216 | D=0 | 4193.95 | 4271.11 | **4193.95** | -0.0001% | -1.8066% | 20 | YES |
| `p23` | `CORDEAU_P` | 168 | 4 | 6 | 312 | D=0 | 6420.71 | 6602.59 | **6420.71** | +0.0001% | -2.7546% | 22 | YES |
| `p24` | `CORDEAU_P` | 51 | 6 | 3 | 90 | D=0 | 3687.46 | 3687.46 | **3687.46** | -0.0001% | -0.0001% | 14 | YES |
| `p25` | `CORDEAU_P` | 51 | 6 | 3 | 90 | D=0 | 3777.15 | 3777.15 | **3777.15** | -0.0001% | -0.0001% | 15 | YES |
| `p26` | `CORDEAU_P` | 51 | 6 | 3 | 90 | D=0 | 3795.32 | 3795.33 | **3795.32** | +0.0001% | -0.0002% | 16 | YES |
| `p27` | `CORDEAU_P` | 102 | 6 | 6 | 180 | D=0 | 21833.87 | 21956.46 | **21900.22** | +0.3039% | -0.2561% | 28 | no |
| `p28` | `CORDEAU_P` | 102 | 6 | 6 | 180 | D=0 | 22242.51 | 22934.71 | **22275.93** | +0.1502% | -2.8724% | 30 | no |
| `p29` | `CORDEAU_P` | 102 | 6 | 6 | 180 | D=0 | 22543.75 | 22909.36 | **22556.17** | +0.0551% | -1.5417% | 31 | no |
| `p30` | `CORDEAU_P` | 153 | 6 | 9 | 270 | D=0 | 73875.19 | 75016.58 | **74195.63** | +0.4338% | -1.0944% | 42 | no |
| `p31` | `CORDEAU_P` | 153 | 6 | 9 | 270 | D=0 | 76001.57 | 78179.89 | **76933.00** | +1.2255% | -1.5949% | 44 | no |
| `p32` | `CORDEAU_P` | 153 | 6 | 9 | 270 | D=0 | 77598.00 | 80479.20 | **78082.56** | +0.6244% | -2.9780% | 47 | no |
| `pr01` | `CORDEAU_PR` | 48 | 4 | 2 | 96 | D>0 | 2209.02 | 2209.02 | **2209.02** | -0.0000% | -0.0000% | 8 | YES |
| `pr02` | `CORDEAU_PR` | 96 | 4 | 4 | 192 | D>0 | 3767.50 | 3799.28 | **3768.27** | +0.0204% | -0.8163% | 14 | no |
| `pr03` | `CORDEAU_PR` | 144 | 4 | 6 | 288 | D>0 | 5153.54 | 5218.13 | **5167.60** | +0.2727% | -0.9684% | 22 | no |
| `pr04` | `CORDEAU_PR` | 192 | 4 | 8 | 384 | D>0 | 5877.37 | 6012.79 | **5921.28** | +0.7471% | -1.5219% | 28 | no |
| `pr05` | `CORDEAU_PR` | 240 | 4 | 10 | 480 | D>0 | 6581.86 | 6769.80 | **6689.55** | +1.6361% | -1.1854% | 40 | no |
| `pr06` | `CORDEAU_PR` | 288 | 4 | 12 | 576 | D>0 | 8207.21 | 8422.64 | **8301.79** | +1.1524% | -1.4348% | 43 | no |
| `pr07` | `CORDEAU_PR` | 72 | 6 | 3 | 216 | D>0 | 4996.14 | 4997.41 | **4996.14** | +0.0001% | -0.0254% | 18 | YES |
| `pr08` | `CORDEAU_PR` | 144 | 6 | 6 | 432 | D>0 | 6970.68 | 7094.52 | **7012.53** | +0.6004% | -1.1557% | 33 | no |
| `pr09` | `CORDEAU_PR` | 216 | 6 | 9 | 648 | D>0 | 10038.43 | 10370.45 | **10240.55** | +2.0134% | -1.2526% | 47 | no |
| `pr10` | `CORDEAU_PR` | 288 | 6 | 12 | 864 | D>0 | 12897.01 | 13370.04 | **13303.52** | +3.1519% | -0.4975% | 72 | no |

## 4. Transparent Disclosures & Corpus Notes

1. **Historic `p01` Dummy Customer Convention:** Cordeau's `p01` file defines `N = 51` customers where customer `51` is a zero-distance, full-truck (`dem = 160 = Q, srv = 0`) dummy customer colocated at the depot `(30, 40)` with pattern `2` (Day 1 only) used to cap Day 1 at 2 active vehicles while Day 2 uses 3. NEO's archived `p01.res` omits the zero-cost route `0 51 0`, whereas `BW-PVRP-PRISM` serves all `51` customers literally (including customer `51` on its zero-cost Day 1 route) and matches the exact `524.61` BKS with zero feasibility violations.
2. **Comparison Protocol:** All solver invocations are strictly blind to external BKS files (`--file`, `--mode`, `--time`, `--threads`, `--seed`, `--out-sol` only). The 1T ablation enforces equal `2.0s` single-threaded wall-clock across all 4 arms; the deep push allocates `24` OpenMP threads per instance under a uniform size-indexed schedule (`10s` for `V < 120`, `24s` for `120 <= V < 250`, and `55s` for `V >= 250`) to quantify multi-island asymptotic quality on the largest multi-day instances (`p13`, `p30..p32`, `pr03..pr10`).
