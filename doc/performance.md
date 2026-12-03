# Performance Benchmarks

**Hardware**: Apple Mac mini M4 (10 cores), 32 GB RAM, macOS
**Build**: Rust 1.100.1 (`opt-level=3`, LTO); C++ `-O3 -DNDEBUG -march=native`
**Solvers**:
- **Pose Graph Optimization** (measured **2026-12-03**): **apex-solver 1.7.0**, **factrs 0.3.0**, **tiny-solver 0.19.0**, **Ceres 2.2.0**, **GTSAM 4.3.0**, **g2o 20241228**, with **Eigen 5.0.1** for all C++ solvers. apex uses sparse Cholesky for pose graphs.
- **Bundle Adjustment & Schur Comparison** (retained from **2026-09-29 / 2026-09-27**): apex-solver 1.5.0 (`ImplicitSparseSchur` default, Schur-Jacobi preconditioner, PCG forcing sequence $\eta = 10^{-2}$; BA pipeline unchanged since `13518e0`) with Ceres 2.2.0, GTSAM 4.3.0, and g2o 20241228.
**Methodology**: reported as **mean ± std** over 5 independent runs (`run_repeated.sh`). Timing covers the `optimize()` call only — graph parsing, SPD repair, and metric evaluation are excluded. Bundle adjustment uses a 10-minute timeout per solver.
**Metrics**: Pose graph optimization uses the **information-weighted geodesic $\chi^2$ objective** $\chi^2 = \sum_{(i,j)\in\mathcal{E}} r_{ij}^\top \Omega_{ij} r_{ij}$ and **reduced chi-squared** $\chi^2_\nu = \chi^2 / (d\cdot(m - n + 1))$ ($d = 3$ for SE2, $d = 6$ for SE3, with 1 pose anchored for gauge freedom), following the pose graph optimization literature ([SE-Sync, Rosen et al. IJRR 2019](https://david-m-rosen.github.io/publication/sesync-ijrr/SESync-IJRR.pdf); [Carlone et al. ICRA 2015](https://dellaert.github.io/files/Carlone15icra1.pdf)). Bundle adjustment uses reprojection RMSE and runtime ([arXiv:2409.12190](https://arxiv.org/abs/2409.12190)).

Solution cost / $\chi^2$ is deterministic for a fixed input and algorithm, so its std is zero; the error bars reflect runtime variation.

## Pose Graph Optimization

Six solvers, Levenberg-Marquardt throughout. Every solver optimizes the **same information-weighted $\Omega_{ij}$ objective** and anchors pose 0 for gauge freedom (`fix_variable` in `apex-solver`, coordinate fixing in `tiny-solver`, `PriorResidual` in `factrs`, `Constrained::All` in GTSAM, `SetParameterBlockConstant` in Ceres, `setFixed(true)` in g2o). All six solvers produce identical initial $\chi^2$ across all 8 datasets (`M3500: 2.6347e6`, `mit: 7.0973e9`, `city10000: 7.1846e8`, `ring: 2.0427e6`, `sphere2500: 2.6113e6`, `parking-garage: 1.6727e4`, `torus3D: 4.8012e6`, `cubicle: 1.0811e7`).

On `cubicle.g2o`, 5,021 of 16,869 edges have raw indefinite information matrices ($\lambda_{\min} = -6.24\times 10^6$). Both Rust and C++ loaders apply the same deterministic SPD projection whenever $\lambda_{\min} < 10^{-12}$, clamping eigenvalues to $\ge 10^{-9}$, so every solver optimizes the exact same well-posed $\chi^2$ problem (the other 7 datasets are already strictly positive definite and remain untouched). **Bold** = best $\chi^2_\nu$ / fastest time per dataset.

![Pose graph benchmark](plots/odometry_benchmark.png)

*[Interactive version](plots/odometry_benchmark.html)*

*Bars: runtime per solve across 5 fresh runs (`apex-solver 1.7.0`, `factrs 0.3.0`, `tiny-solver 0.19.0`, `Ceres 2.2.0` with `AngleManifold` in 2D and `QuaternionManifold` in 3D, `GTSAM 4.3.0`, `g2o 20241228`, measured 2026-12-03). Hatched bars (`*`) ended >1.5× above best $\chi^2$ (`factrs` & `Ceres` on `mit`, `g2o` on `city10000`).*

### 2D Datasets (SE2)

| Dataset | Solver | Final $\chi^2$ | $\chi^2_\nu$ | Time (ms) | Iters |
|---------|--------|----------------|--------------|-----------|-------|
| **M3500** (3500 poses, 5453 edges) |
| | apex-solver | 1.3791e+02 | **2.353e-02** | 53.6 ± 42.3 | 6 |
| | factrs | 1.3791e+02 | **2.353e-02** | 57.3 ± 1.8 | - |
| | tiny-solver | 1.3791e+02 | **2.353e-02** | 201.5 ± 8.5 | 27 |
| | Ceres | 1.3816e+02 | 2.357e-02 | 111.6 ± 0.6 | 21 |
| | GTSAM | 1.3791e+02 | **2.353e-02** | **43.0 ± 3.0** | 5 |
| | g2o | 1.3791e+02 | **2.353e-02** | 158.0 ± 2.7 | 35 |
| **mit** (808 poses, 827 edges) |
| | apex-solver | 7.7028e+02 | 1.284e+01 | 29.6 ± 28.9 | 14 |
| | factrs | 3.6580e+03 | 6.097e+01 | **18.4 ± 0.8** | - |
| | tiny-solver | 7.7024e+02 | 1.284e+01 | 76.8 ± 0.9 | 70 |
| | Ceres | 5.5387e+07 | 9.231e+05 | 50.2 ± 0.4 | 101 |
| | GTSAM | 7.7056e+02 | 1.284e+01 | 23.8 ± 0.8 | 12 |
| | g2o | 5.9446e+02 | **9.908e+00** | 36.3 ± 0.7 | 100 |
| **city10000** (10000 poses, 20687 edges) |
| | apex-solver | 5.1199e+02 | **1.597e-02** | 186.7 ± 3.4 | 6 |
| | factrs | 5.1199e+02 | **1.597e-02** | 295.7 ± 7.9 | - |
| | tiny-solver | 5.1199e+02 | **1.597e-02** | 420.4 ± 44.4 | 11 |
| | Ceres | 5.1255e+02 | 1.599e-02 | **118.4 ± 1.1** | 6 |
| | GTSAM | 5.1199e+02 | **1.597e-02** | 183.4 ± 22.5 | 6 |
| | g2o | 3.2155e+04 | 1.003e+00 | 4552.4 ± 36.4 | 100 |
| **ring** (434 poses, 459 edges) |
| | apex-solver | 1.1163e+01 | **1.431e-01** | 5.7 ± 0.6 | 8 |
| | factrs | 1.1163e+01 | **1.431e-01** | **4.1 ± 0.2** | - |
| | tiny-solver | 1.1163e+01 | **1.431e-01** | 13.9 ± 1.2 | 20 |
| | Ceres | 1.1190e+01 | 1.435e-01 | 4.5 ± 0.0 | 15 |
| | GTSAM | 1.1163e+01 | **1.431e-01** | 7.2 ± 0.8 | 4 |
| | g2o | 1.1163e+01 | **1.431e-01** | 7.5 ± 0.2 | 36 |

### 3D Datasets (SE3)

| Dataset | Solver | Final $\chi^2$ | $\chi^2_\nu$ | Time (ms) | Iters |
|---------|--------|----------------|--------------|-----------|-------|
| **sphere2500** (2500 poses, 4949 edges) |
| | apex-solver | 1.3514e+03 | **9.193e-02** | 238.7 ± 5.0 | 6 |
| | factrs | 1.3514e+03 | **9.193e-02** | 391.3 ± 9.1 | - |
| | tiny-solver | 1.3514e+03 | **9.193e-02** | 542.4 ± 25.6 | 14 |
| | Ceres | 1.3529e+03 | 9.204e-02 | 157.0 ± 2.4 | 11 |
| | GTSAM | 1.3514e+03 | **9.193e-02** | **89.2 ± 5.6** | 5 |
| | g2o | 1.5814e+03 | 1.076e-01 | 4209.2 ± 119.6 | 26 |
| **parking-garage** (1661 poses, 6275 edges) |
| | apex-solver | 1.2694e+00 | 4.584e-05 | 82.2 ± 10.2 | 4 |
| | factrs | 1.2684e+00 | **4.581e-05** | 243.3 ± 4.0 | - |
| | tiny-solver | 1.2684e+00 | **4.581e-05** | 462.7 ± 51.7 | 18 |
| | Ceres | 1.2703e+00 | 4.588e-05 | 59.6 ± 1.2 | 6 |
| | GTSAM | 1.2688e+00 | 4.582e-05 | **26.5 ± 1.3** | 3 |
| | g2o | 1.2854e+00 | 4.642e-05 | 481.5 ± 16.1 | 41 |
| **torus3D** (5000 poses, 9048 edges) |
| | apex-solver | 6.0405e+04 | 2.486e+00 | 1019.4 ± 52.5 | 15 |
| | factrs | 5.9901e+04 | 2.466e+00 | 12075.1 ± 396.9 | - (cap) |
| | tiny-solver | 5.9909e+04 | 2.466e+00 | 4584.2 ± 214.4 | 64 |
| | Ceres | 6.0270e+04 | 2.481e+00 | **421.6 ± 16.1** | 14 |
| | GTSAM | 6.0408e+04 | 2.487e+00 | 688.9 ± 34.7 | 14 |
| | g2o | 4.6411e+04 | **1.910e+00** | 26662.7 ± 512.4 | 100 |
| **cubicle** (5750 poses, 16869 edges) |
| | apex-solver | 2.7456e+03 | **4.115e-02** | 2804.2 ± 142.2 | 41 |
| | factrs | 2.7456e+03 | **4.115e-02** | 16139.1 ± 522.1 | - |
| | tiny-solver | 2.7456e+03 | **4.115e-02** | 3407.5 ± 106.8 | 36 |
| | Ceres | 2.7469e+03 | 4.117e-02 | **1195.0 ± 13.8** | 32 |
| | GTSAM | 2.7456e+03 | **4.115e-02** | 5922.0 ± 156.3 | 38 |
| | g2o | 2.8470e+03 | 4.267e-02 | 9841.4 ± 124.8 | 45 |

**Observations**:
- **Accuracy ($\chi^2$ / $\chi^2_\nu$)**: Once all six solvers minimize the same $\Omega$-weighted objective, `apex-solver`, `GTSAM`, `factrs`, and `tiny-solver 0.19.0` converge to virtually **identical $\chi^2$** on well-conditioned graphs (making a runtime-only bar chart with suboptimal markers clean and non-redundant):
  - **Exact 4–7 digit agreement** on `M3500` (`137.91`), `city10000` (`511.99`), `ring` (`11.163`), `sphere2500` (`1351.40`), `parking-garage` (`1.268–1.269`), and `cubicle` (`2745.58`). Previously reported differences on `sphere2500` (`34.9` vs `21.3` unweighted) and `mit` (`50.0` vs `4.42` unweighted) came from comparing $\Omega$-weighted Rust solvers against unweighted C++ harnesses.
  - On **`mit`** (where translation information diagonals span 465,000×), `apex-solver` reaches `770.28` in `29.6 ms` (`12.5–21.2 ms` on 4/5 runs, with one cold-start `81.0 ms` spike in run 1) — **lower $\chi^2$ than GTSAM (`770.56`)**, while `tiny-solver 0.19.0` reaches `770.24` (70 iters, `76.8 ms`). `g2o` continues down to `594.46` after running all 100 iterations; `factrs` lands in a higher basin (`3658.0`); and Ceres (using `AngleManifold` and `function_tolerance = 1e-3`) still hits its 101-step cap at `5.54e7`.
  - On **`torus3D`**, using the uniform 3D preset `LevenbergMarquardtConfig::for_large_3d_pose_graph()` halves `apex-solver`'s runtime from `2138 ms` (37 iters) to **`1019 ms` (15 iters)** — **2.1× faster** — while reaching `60,405` ($\chi^2_\nu = 2.486$), slightly lower than GTSAM (`60,408` in `689 ms`) and closely trailing Ceres (`60,270`); `factrs` (`59,901`, hit iteration cap) and `tiny-solver 0.19.0` (`59,909`) continue further into the basin, and `g2o` reaches `46,411` at 100 iterations in `26.7 s`.
- **Speed**:
  - Using dimension-based library presets (`for_2d_pose_graph()` for all 4 SE2 datasets, `for_large_3d_pose_graph()` for all 4 SE3 datasets), `apex-solver` is consistently the **fastest Rust solver across all 3D datasets** (`sphere2500`: `238.7 ms` vs `factrs` `391 ms` and `tiny-solver` `542 ms`; `parking-garage`: `82.2 ms` vs `243 ms` / `463 ms`; `torus3D`: `1019 ms` vs `12075 ms` / `4584 ms`; `cubicle`: `2804 ms` vs `16139 ms` / `3408 ms`) and outperforms GTSAM by **2.1× on `cubicle`** (`2.80 s` vs `5.92 s`) while matching GTSAM on `city10000` (`186.7 ms` vs `183.4 ms`, trailing Ceres `118.4 ms`).
  - On `M3500` (`53.6 ± 42.3 ms`, 4/5 runs `33.5–35.7 ms` with one `129.2 ms` outlier in run 3) and `mit` (`29.6 ± 28.9 ms`), OS scheduling variance in single runs lifted the 5-run mean above GTSAM (`43.0 ms` / `23.8 ms`); median runtimes remain competitive (`35.4 ms` on `M3500`, `17.1 ms` on `mit`).
  - With `tiny-solver` upgraded to `0.19.0`, custom $\Omega$-weighted factors, and its SE2/SE3 unpacking fixed, `tiny-solver` converges cleanly on **all 8/8 datasets**, closely tracking `apex-solver`'s $\chi^2$ while taking 1.2–6.4× longer due to dual-number autodiff vs. `apex-solver`'s analytic Jacobians.
- `apex-solver` uses sparse Cholesky (`SparseCholesky`) with `for_2d_pose_graph()` (SE2) and `for_large_3d_pose_graph()` (SE3) for odometry datasets; Gauss-Newton and Dog-Leg variants are available in `pose_graph_g2o`.

## Bundle Adjustment (Self-Calibration)

Large-scale BAL datasets, optimizing **camera poses, 3D landmarks, and camera
intrinsics simultaneously**, Huber loss (δ = 1 px) for every solver. apex-solver
runs its library default, the **matrix-free Schur complement** (`ImplicitSparseSchur`:
neither `JᵀJ` nor `S` is formed; the reduced operator is applied straight from `J`
inside PCG, Schur-Jacobi preconditioner, forcing sequence η = 1e-2), capped at 20
LM iterations (21 evaluations). **Bold** = best RMSE / fastest time per dataset.

![Bundle adjustment benchmark](plots/ba_benchmark.png)

*[Interactive version](plots/ba_benchmark.html)*

*Bars: apex-solver from the fresh 1.5.0 runs (2026-09-29); Ceres / GTSAM / g2o show the
2026-09-27 session means ± std recorded in the table below (the session's per-run CSVs
were not retained).*

| Dataset | Solver | Cameras | Landmarks | Observations | Final RMSE (px) | Time (s) | Iters |
|---|---|---|---|---|---|---|---|
| **Ladybug** |
| | apex-solver | 1,723 | 156,502 | 678,718 | 0.8747 ± 0.0000 | 21.0 ± 1.4 | 21 |
| | Ceres (iterative_schur) | 1,723 | 156,502 | 678,718 | 1.1676 ± 0.0012 | **19.0 ± 1.8** | 101 |
| | GTSAM | 1,723 | 156,502 | 678,718 | **0.6372 ± 0.0000** | 97.3 ± 0.4 | 16 |
| | g2o | 1,723 | 156,502 | 678,718 | 13.5074 ± 0.0000 | 150.8 ± 0.2 | 20 |
| **Trafalgar** |
| | apex-solver | 257 | 65,132 | 225,911 | 0.7728 ± 0.0000 | 14.8 ± 1.0 | 21 |
| | Ceres (iterative_schur) | 257 | 65,132 | 225,911 | 1.3082 ± 0.0135 | 45.6 ± 7.1 | 101 |
| | GTSAM | 257 | 65,132 | 225,911 | **0.6242 ± 0.0000** | **14.1 ± 0.1** | 26 |
| | g2o | 257 | 65,132 | 225,911 | 8.1506 ± 0.0000 | 16.2 ± 0.1 | 20 |
| **Dubrovnik** |
| | apex-solver | 356 | 226,730 | 1,255,268 | 0.7432 ± 0.0000 | 94.7 ± 5.9 | 21 |
| | Ceres (iterative_schur) | 356 | 226,730 | 1,255,268 | 1.0036 ± 0.0000 | 78.4 ± 6.7 | 101 |
| | GTSAM | 356 | 226,730 | 1,255,268 | **0.5476 ± 0.0000** | 74.4 ± 0.3 | 29 |
| | g2o | 356 | 226,730 | 1,255,268 | 12.1678 ± 0.0000 | **34.7 ± 0.1** | 20 |
| **Venice** |
| | apex-solver | 1,778 | 993,923 | 5,001,946 | **0.7451 ± 0.0000** | **19.2 ± 1.5** | 2 |
| | Ceres | 1,778 | 993,923 | 5,001,946 | TIMEOUT | TIMEOUT | - |
| | GTSAM | 1,778 | 993,923 | 5,001,946 | TIMEOUT | TIMEOUT | - |
| | g2o | 1,778 | 993,923 | 5,001,946 | 10.1261 ± 0.0000 | 245.7 ± 0.6 | 20 |

apex also initializes the focal length by self-calibration, so its starting RMSE is
lower than the Ceres / g2o rows' (e.g. Dubrovnik 3.98 px vs 12.98 px); GTSAM's harness
starts lower still (2.81 px). This table's apex rows are **5 fresh apex-only runs at
1.5.0 (2026-09-29)**; the Ceres / GTSAM / g2o rows are the 2026-09-27 session's
measurements, carried over unchanged (solver numerics are identical since `13518e0`). The
Schur solver comparison below re-measures apex alone, so its ImplicitSparseSchur numbers
can differ from this table by the session-to-session thermal drift this protocol documents
(up to ~20%, worst on Venice's 2-iteration solve — 19.2 s here vs 15.9 s there).

**Observations**:
- **Iteration counts are shaped by the parameter-tolerance test, not only by
  convergence.** apex (like Ceres) stops when `‖Δx‖ ≤ 1e-8·(‖x‖ + 1e-8)` over the whole
  parameter vector, and three of these BAL files contain a few degenerate cameras
  (focal length 1.1e10 on Trafalgar, 2.9e9 on Dubrovnik, 3.7e11 on Venice, against
  ~1e3 elsewhere). They set `‖x‖` alone, turning the test into an *absolute* step
  threshold of ≈ 110 / 40 / 5 900. Venice therefore stops after **2** iterations for every
  apex solver, and the explicit solver's 10–11 iterations on Trafalgar / Dubrovnik are the
  first step shorter than that threshold — not convergence (implicit keeps going and ends
  at a *lower* cost there, e.g. Trafalgar 6.746e4 vs 6.863e4). Ladybug (‖x‖ = 3.1e5) is
  unaffected: every solver runs to the cap.
- **Scalability**: apex-solver is the only solver besides g2o to finish **Venice**
  (5 M observations) inside the 10-minute timeout — 0.745 px in 19 s, i.e. 2 LM
  iterations ended by the test above; Ceres and GTSAM both time out, and g2o barely
  moves (10.128 → 10.126 px in 246 s over 20 iterations).
- **Accuracy — GTSAM 4.3 leads on the three datasets it finishes**: Ladybug 0.637 vs
  apex 0.875 px, Trafalgar 0.624 vs 0.773, Dubrovnik 0.548 vs 0.743. This is the open
  item on this benchmark; the forcing-sequence inexactness accounts for ~1 % of it (the
  exact `ExplicitSparseSchur` lands within 1.2 % of the implicit RMSE, table below),
  so it is a genuine difference in the optimum reached, not a tolerance artefact.
- **Speed**: apex is fastest on Venice (19.2 s), within 1.10× of the fastest on Ladybug
  (21.0 s vs Ceres 19.0 s, whose RMSE is 1.17 px) and level with GTSAM on Trafalgar
  (14.8 vs 14.1 s); GTSAM is faster on Dubrovnik (74 vs 95 s). The row-parallel implicit
  operator (Exp 008) took 16-31 % off apex's Ladybug / Trafalgar / Dubrovnik times at
  identical RMSE and iteration counts; see `benchmarking_results/baseline_vs_current_m4.md`.
- **Why apex's BA times are higher than in the previous edition** (Trafalgar 6.3 s →
  14.8 s, Dubrovnik 31.5 s → 95 s): commit `f078711` fixed the gauge-fixed camera
  being solved as a free variable and zeroed afterwards. Before it, LM's step-quality
  check compared the model decrease of one step with the cost change of another and
  stopped early (9 / 17 iterations) at a worse optimum; with the fix every dataset
  reaches a **lower** RMSE (Trafalgar 0.798 → 0.773, Dubrovnik 0.769 → 0.743), but the
  implicit solver now runs to the iteration cap. See
  `benchmarking_results/verification_post_a3ef66d.md` §6.
- **g2o** never meaningfully reduces reprojection error within its 20-iteration cap.

### Schur solver comparison

All four sparse Schur configurations on the same four datasets, 3 runs each,
`APEX_BENCH_RUST_ONLY=1`, same machine and revision as above.
`ExplicitSparseSchur / Sparse` solves the reduced system exactly and is the RMSE
reference; the two PCG paths stop on the forcing sequence, so their steps are
deliberately inexact.

| Dataset | Solver | Final RMSE | Time (s) | Iters | × Sparse |
|---|---|---|---|---|---|
| **Ladybug** | ExplicitSparseSchur / Sparse | 0.874205 | 64.56 ± 0.19 | 21 | 1.00× |
| | ExplicitSparseSchur / Chunked | 0.874205 | 91.35 ± 0.72 | 21 | 1.42× |
| | ExplicitSparseSchur / Iterative | 0.874795 | 32.31 ± 1.07 | 21 | 0.50× |
| | **ImplicitSparseSchur** | 0.874681 | **19.59 ± 0.74** | 21 | **0.30×** |
| **Trafalgar** | **ExplicitSparseSchur / Sparse** | 0.779496 | **3.28 ± 0.07** | 11 | **1.00×** |
| | ExplicitSparseSchur / Chunked | 0.779496 | 6.07 ± 0.04 | 11 | 1.85× |
| | ExplicitSparseSchur / Iterative | 0.770103 | 7.04 ± 0.14 | 21 | 2.15× |
| | ImplicitSparseSchur | 0.772831 | 13.36 ± 0.18 | 21 | 4.07× |
| **Dubrovnik** | **ExplicitSparseSchur / Sparse** | 0.743998 | **25.36 ± 0.44** | 10 | **1.00×** |
| | ExplicitSparseSchur / Chunked | 0.743998 | 52.20 ± 0.92 | 10 | 2.06× |
| | ExplicitSparseSchur / Iterative | 0.743206 | 54.32 ± 1.58 | 21 | 2.14× |
| | ImplicitSparseSchur | 0.743193 | 87.37 ± 1.91 | 21 | 3.44× |
| **Venice** | ExplicitSparseSchur / Sparse | 0.736946 | 54.89 ± 3.37 | 2 | 1.00× |
| | ExplicitSparseSchur / Chunked | 0.736946 | 64.06 ± 1.30 | 2 | 1.17× |
| | ExplicitSparseSchur / Iterative | 0.745048 | 43.91 ± 1.32 | 2 | 0.80× |
| | **ImplicitSparseSchur** | 0.745052 | **15.90 ± 0.07** | 2 | **0.29×** |

- The explicit-sparse path is 1.16× faster than the pre-optimization-program baseline
  on Ladybug at the same 21 iterations (75.2 → 64.6 s: pattern-cached extraction, bitmap
  Schur output, CSC gather assembly with a counting-sort plan, and symbolic-Cholesky
  cache). Dubrovnik (41.9 → 25.4 s, 1.65×) also needs fewer iterations now (17 → 10,
  after `f078711`), so its gain is not purely per-iteration.
- **Read the Trafalgar / Dubrovnik rows with the parameter-tolerance caveat above.**
  `ExplicitSparseSchur / Sparse` is 3.4–4.1× faster there because its 10th–11th step happens to
  fall under the ≈ 110 / 40 absolute threshold the degenerate cameras create, while the
  PCG paths' steps stay longer and run to the cap — reaching a lower cost (Trafalgar
  RMSE 0.7728 vs 0.7795). Per iteration, explicit / Sparse is 0.30 s vs implicit 0.64 s on
  Trafalgar and 2.5 s vs 4.2 s on Dubrovnik; implicit is 3.3–3.5× faster in total on
  Ladybug and Venice, where the iteration counts match.
- These numbers supersede the previous table, which was recorded while
  `APEX_BENCH_SCHUR=sparse|chunked|explicit-iterative` silently ran the implicit
  solver (fixed in `5a912b8`).

`ExplicitDenseSchur` cannot run these datasets — a dense `JᵀJ` for the smallest
of them would be ~485k × 485k; it is for problems of a few thousand DOF
(`APEX_BENCH_SCHUR=explicit-dense` runs a truncated Ladybug instead).

---

## Reproducing

```bash
# 5 runs each (Rust and C++ solvers), raw per-run CSVs archived to output/runs/
bash benches/tools/run_repeated.sh odometry_pose_benchmark 5
bash benches/tools/run_repeated.sh bundle_adjustment_benchmark 5   # ~3 h: Venice times out Ceres and GTSAM

# apex-only re-measure (what the 1.5.0 rows use)
APEX_BENCH_RUST_ONLY=1 bash benches/tools/run_repeated.sh odometry_pose_benchmark 5
APEX_BENCH_RUST_ONLY=1 bash benches/tools/run_repeated.sh bundle_adjustment_benchmark 5

# Schur solver comparison (apex only)
for v in sparse chunked explicit-iterative iterative; do
  APEX_BENCH_RUST_ONLY=1 APEX_BENCH_SCHUR=$v cargo bench --bench bundle_adjustment_benchmark
done

# aggregate to output/*_aggregated.csv and render doc/plots/*.{html,png}
uv run --with plotly --with kaleido --with pandas benches/tools/plot_benchmarks.py odometry
```

Passing `odometry` renders `doc/plots/odometry_benchmark.*` directly from all 6
solvers' fresh runs in `output/runs/`. If the C++ solvers or harnesses are modified,
rebuild `benches/cpp_comparison/build/` (or delete it so the benchmark runner
re-invokes CMake).

### Selecting a Schur solver

`APEX_BENCH_SCHUR` selects which of apex-solver's Schur complement
solvers `bundle_adjustment_benchmark` runs, and — when the C++ comparison
binaries are also built — forwards the matching `CERES_LINEAR_SOLVER` value
to `ceres_ba_benchmark` so the two sides compare the same conceptual solver:

| `APEX_BENCH_SCHUR` | apex-solver | Ceres (`CERES_LINEAR_SOLVER`) |
|---|---|---|
| unset (default) | library default: `ImplicitSparseSchur` | Ceres default (`iterative_schur` in the harness) |
| `sparse` | `ExplicitSparseSchur` / `Sparse` | `sparse_schur` (`SPARSE_SCHUR`) |
| `chunked` | `ExplicitSparseSchur` / `Chunked` | `sparse_schur` (algebraically identical `S`) |
| `iterative` | `ImplicitSparseSchur` | `iterative_schur` (`ITERATIVE_SCHUR` + `SCHUR_JACOBI`) |
| `explicit-iterative` | `ExplicitSparseSchur` / `Iterative` | `iterative_schur` (closest Ceres equivalent) |
| `explicit-dense` | `ExplicitDenseSchur` | `dense_schur` (`DENSE_SCHUR`) |

`explicit-dense` does **not** run the four BAL datasets. It runs `Ladybug-mini-<N>cam`
instead: Ladybug truncated to its first `N` cameras (`APEX_BENCH_DENSE_CAMERAS`,
default 4) and the landmarks they observe, solved twice — once with
`ExplicitDenseSchur` and once with `ExplicitSparseSchur` on the identical subset, so
the row carries its own accuracy reference.

`ceres_ba_benchmark` can also be pointed at a specific solver directly:
`CERES_LINEAR_SOLVER=dense_schur ./ceres_ba_benchmark path/to/problem.txt`.

---

*Back to [README](../README.md)*
