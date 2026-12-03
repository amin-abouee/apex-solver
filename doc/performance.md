# Performance Benchmarks

**Hardware**: Apple Mac mini M4 (10 cores), 32 GB RAM, macOS
**Build**: Rust 1.100.1 (`opt-level=3`, LTO); C++ `-O3 -DNDEBUG -march=native`
**Solvers**:
- **Pose Graph Optimization** (measured **2026-12-03**, $n = 5$ runs): **apex-solver 1.7.0**, **factrs 0.3.0**, **tiny-solver 0.19.0**, **Ceres 2.2.0**, **GTSAM 4.3.0**, **g2o 20241228**, with **Eigen 5.0.1** for all C++ solvers. apex uses sparse Cholesky for pose graphs.
- **Bundle Adjustment** (measured **2026-12-03**, $n = 3$ runs): **apex-solver 1.7.0** (both `ImplicitSparseSchur` matrix-free PCG and `ExplicitSparseSchur` direct sparse Cholesky), **Ceres 2.2.0** (`ITERATIVE_SCHUR`), **GTSAM 4.3.0**, and **g2o 20241228**.
**Methodology**: reported as **mean ± std** over 5 independent runs (odometry) or 3 independent runs (BA) (`run_repeated.sh`). Timing covers the `optimize()` call only — graph/BAL parsing, SPD repair, and metric evaluation are excluded. Bundle adjustment uses a 10-minute timeout per solver.
**Metrics**: Pose graph optimization uses the **information-weighted geodesic $\chi^2$ objective** $\chi^2 = \sum_{(i,j)\in\mathcal{E}} r_{ij}^\top \Omega_{ij} r_{ij}$ and **reduced chi-squared** $\chi^2_\nu = \chi^2 / (d\cdot(m - n + 1))$ ($d = 3$ for SE2, $d = 6$ for SE3, with 1 pose anchored for gauge freedom), following the pose graph optimization literature ([SE-Sync, Rosen et al. IJRR 2019](https://david-m-rosen.github.io/publication/sesync-ijrr/SESync-IJRR.pdf); [Carlone et al. ICRA 2015](https://dellaert.github.io/files/Carlone15icra1.pdf)). Bundle adjustment reports both the **Huber-robustified reprojection RMSE** ($\delta = 1$ px, the actual optimized objective) and raw **L2 reprojection RMSE** (in px) over valid in-front-of-camera observations ([arXiv:2409.12190](https://arxiv.org/abs/2409.12190)).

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

Large-scale BAL datasets optimizing **camera poses, 3D landmarks, and camera
intrinsics ($f, k_1, k_2$) simultaneously** under Huber loss ($\delta = 1$ px)
with camera 0 anchored for gauge freedom (`g2o` fixes camera intrinsics and uses
numerical Jacobians). Both `apex-solver` Schur modes are benchmarked directly:
- **Implicit** (`ImplicitSparseSchur`): matrix-free Schur complement inside PCG
  (Schur-Jacobi preconditioner, forcing sequence $\eta = 10^{-2}$).
- **Explicit** (`ExplicitSparseSchur / Sparse`): assembles the reduced camera
  Schur complement `S` explicitly and factors it with sparse Cholesky.

All self-calibrating solvers share a uniform **20-iteration cap** and
`1e-6` relative/cost tolerance (`parameter_tolerance = 0.0` in apex-solver and
Ceres so degenerate BAL focal lengths `~1e9–1e11` do not trigger false early
termination). External evaluation produces **identical initial Huber-RMSE and
L2-RMSE across all 5 solvers on every dataset** (`Ladybug: 2.6241 / 13.5175`,
`Trafalgar: 3.9593 / 14.7530`, `Dubrovnik: 3.9781 / 12.9750`,
`Venice: 3.2337 / 10.1283` px). **Bold** = best Huber-RMSE / fastest time per dataset.

![Bundle adjustment benchmark](plots/ba_benchmark.png)

*[Interactive version](plots/ba_benchmark.html)*

*Bars: 3 fresh runs per solver measured **2026-12-03** (mean ± std). `Venice` GTSAM timed out after 10 minutes.*

| Dataset | Solver | Cameras | Landmarks | Observations | Final Huber-RMSE (px) | Final L2-RMSE (px) | Time (s) | Iters |
|---|---|---|---|---|---|---|---|---|
| **Ladybug** |
| | apex-solver (Implicit) | 1,723 | 156,502 | 678,718 | 0.8830 ± 0.0000 | 6.5584 | 29.5 ± 0.9 | 21 |
| | apex-solver (Explicit) | 1,723 | 156,502 | 678,718 | 0.9142 ± 0.0000 | 28.6773 | 56.3 ± 1.5 | 21 |
| | Ceres (`iterative_schur`) | 1,723 | 156,502 | 678,718 | **0.8752 ± 0.0002** | **1.1721** | **6.6 ± 0.4** | 21 |
| | GTSAM | 1,723 | 156,502 | 678,718 | 0.9013 ± 0.0000 | 1.2013 | 97.1 ± 0.6 | 16 |
| | g2o | 1,723 | 156,502 | 678,718 | 2.6231 ± 0.0000 | 13.5074 | 150.9 ± 0.2 | 20 |
| **Trafalgar** |
| | apex-solver (Implicit) | 257 | 65,132 | 225,911 | 0.7732 ± 0.0000 | **1.0139** | 12.6 ± 0.0 | 21 |
| | apex-solver (Explicit) | 257 | 65,132 | 225,911 | **0.7720 ± 0.0000** | 1.0171 | **4.6 ± 0.0** | 21 |
| | Ceres (`iterative_schur`) | 257 | 65,132 | 225,911 | 0.8411 ± 0.0013 | 1.3150 | 9.1 ± 1.1 | 21 |
| | GTSAM | 257 | 65,132 | 225,911 | 0.8832 ± 0.0000 | 1.5081 | 8.7 ± 0.1 | 20 |
| | g2o | 257 | 65,132 | 225,911 | 2.5303 ± 0.0000 | 8.1506 | 19.3 ± 0.1 | 20 |
| **Dubrovnik** |
| | apex-solver (Implicit) | 356 | 226,730 | 1,255,268 | **0.7434 ± 0.0000** | **0.9267** | 84.3 ± 1.2 | 21 |
| | apex-solver (Explicit) | 356 | 226,730 | 1,255,268 | 0.7441 ± 0.0000 | 0.9285 | 39.1 ± 0.2 | 21 |
| | Ceres (`iterative_schur`) | 356 | 226,730 | 1,255,268 | 0.7755 ± 0.0000 | 1.0013 | 51.1 ± 6.3 | 21 |
| | GTSAM | 356 | 226,730 | 1,255,268 | 0.7758 ± 0.0000 | 1.0024 | 42.9 ± 0.2 | 20 |
| | g2o | 356 | 226,730 | 1,255,268 | 3.8402 ± 0.0000 | 12.1678 | **34.9 ± 0.1** | 20 |
| **Venice** |
| | apex-solver (Implicit) | 1,778 | 993,923 | 5,001,946 | **0.6840 ± 0.0000** | 0.8499 | 336.6 ± 0.4 | 21 |
| | apex-solver (Explicit) | 1,778 | 993,923 | 5,001,946 | 0.6844 ± 0.0000 | **0.8490** | 425.1 ± 24.0 | 21 |
| | Ceres (`iterative_schur`) | 1,778 | 993,923 | 5,001,946 | 0.6925 ± 0.0000 | 0.8580 | **84.1 ± 2.0** | 21 |
| | GTSAM | 1,778 | 993,923 | 5,001,946 | TIMEOUT | TIMEOUT | TIMEOUT | - |
| | g2o | 1,778 | 993,923 | 5,001,946 | 3.2330 ± 0.0000 | 10.1261 | 252.6 ± 5.6 | 20 |

**Observations**:
- **Unified Huber-RMSE objective reveals true solver accuracy:** In earlier editions, GTSAM reported $\sqrt{\text{graph.error()}/N}$ (which omitted the `2×` factor because GTSAM factors already multiply by `0.5`, shrinking its numbers by $\sqrt{2}$), while Ceres and `g2o` reported raw L2 pixel RMSE instead of Huber loss. Under identical residual evaluation on all 5 solvers:
  - **`apex-solver` reaches the lowest Huber-RMSE on 3 of 4 datasets**: **Trafalgar** (`0.7720` Explicit / `0.7732` Implicit vs Ceres `0.8411`, GTSAM `0.8832`), **Dubrovnik** (`0.7434` Implicit / `0.7441` Explicit vs Ceres `0.7755`, GTSAM `0.7758`), and **Venice** (`0.6840` Implicit / `0.6844` Explicit vs Ceres `0.6925`, GTSAM `TIMEOUT`).
  - On **Ladybug**, Ceres (`0.8752`) slightly edges `apex-solver (Implicit)` (`0.8830`), while `apex-solver` beats GTSAM in both Huber-RMSE (`0.8830` vs `0.9013`) and speed (`29.5 s` vs `97.1 s`, **3.3× faster**).
- **Implicit vs. Explicit Schur scaling regimes:**
  - **Small camera count / high observation density (`Trafalgar` 257 cams, `Dubrovnik` 356 cams):** `apex-solver (Explicit)` is **2.2–2.7× faster than `Implicit`** (`4.6 s` vs `12.6 s` on Trafalgar; `39.1 s` vs `84.3 s` on Dubrovnik) and beats both Ceres (`9.1 s` / `51.1 s`) and GTSAM (`8.7 s` / `42.9 s`) on **both speed and accuracy**. When camera DOF is small (~2.3k–3.2k), factoring the explicit Schur matrix directly avoids streaming over 226k–1.26M observations inside every PCG iteration.
  - **Large camera count (`Ladybug` 1,723 cams, `Venice` 1,778 cams):** `apex-solver (Implicit)` pulls ahead of `Explicit` (`29.5 s` vs `56.3 s` on Ladybug; `336.6 s` vs `425.1 s` on Venice), finishes **Venice** cleanly across all 20 iterations (`0.6840` px) while GTSAM hits the 10-minute timeout, and shows the main remaining speed gap against Ceres (`6.6 s` / `84.1 s` via C++ `ITERATIVE_SCHUR`).
- **Degenerate focal lengths & L2 tail:** Three BAL files contain extreme cameras (`f ~ 1e9–1e11`); disabling `parameter_tolerance` (`0.0`) prevents Venice from aborting prematurely after 2 iterations (improving Huber-RMSE from `0.7451` to `0.6840` px). On Ladybug, a small outlier tail raises `apex-solver`'s unweighted L2-RMSE (`6.56` / `28.68` px) even as its Huber-RMSE reaches `0.8830` / `0.9142` px.
- **g2o** optimizes poses and landmarks only (fixed intrinsics, finite-difference Jacobians) and makes minimal progress within 20 iterations.

### Schur solver comparison (historical 1.5.0 sweep, `parameter_tolerance = 1e-8`)

Historical comparison of all four internal Schur variants (1.5.0, `APEX_BENCH_RUST_ONLY=1`, 3 runs each; note `Explicit / Sparse` stopped early at 10–11 iters on Trafalgar/Dubrovnik and all 4 variants stopped at 2 iters on Venice due to `parameter_tolerance = 1e-8` interacting with large focal lengths, superseded by the `parameter_tolerance = 0.0` runs above):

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
# Repeated runs (Rust and C++ solvers), raw per-run CSVs archived to output/runs/
bash benches/tools/run_repeated.sh odometry_pose_benchmark 5
bash benches/tools/run_repeated.sh bundle_adjustment_benchmark 3   # ~2 h: Venice times out GTSAM

# Rust-only re-measure
APEX_BENCH_RUST_ONLY=1 bash benches/tools/run_repeated.sh odometry_pose_benchmark 5
APEX_BENCH_RUST_ONLY=1 bash benches/tools/run_repeated.sh bundle_adjustment_benchmark 3

# Schur solver comparison (apex only)
for v in sparse chunked explicit-iterative iterative; do
  APEX_BENCH_RUST_ONLY=1 APEX_BENCH_SCHUR=$v cargo bench --bench bundle_adjustment_benchmark
done

# aggregate to output/*_aggregated.csv and render doc/plots/*.{html,png}
uv run --with plotly --with kaleido --with pandas benches/tools/plot_benchmarks.py
```

Both `odometry_benchmark.*` and `ba_benchmark.*` are rendered directly from the
archived runs in `output/runs/`. If the C++ solvers or harnesses are modified,
rebuild `benches/cpp_comparison/build/` (or delete it so the benchmark runner
re-invokes CMake).

### Selecting a Schur solver

`APEX_BENCH_SCHUR` selects which of apex-solver's Schur complement
solvers `bundle_adjustment_benchmark` runs, and — when the C++ comparison
binaries are also built — forwards the matching `CERES_LINEAR_SOLVER` value
to `ceres_ba_benchmark` so the two sides compare the same conceptual solver:

| `APEX_BENCH_SCHUR` | apex-solver | Ceres (`CERES_LINEAR_SOLVER`) |
|---|---|---|
| unset (default) | both `ImplicitSparseSchur` & `ExplicitSparseSchur / Sparse` | Ceres default (`iterative_schur` in the harness) |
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
