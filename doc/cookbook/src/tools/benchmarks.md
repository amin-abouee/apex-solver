# Benchmarks and Performance

Numbers tell you where a solver's time goes, and the crate measures itself
against the same public datasets the literature uses. This chapter is what
was measured on **apex-solver 1.7.0** (measured **2026-12-03**), on what
hardware, and how to reproduce it.

## 1. The setup

<div class="apx-table">
<span class="apx-title">The measurement conditions</span>

| Item | Value |
|---|---|
| hardware | Apple Mac mini M4 (10 cores), 32 GB RAM, macOS |
| build | Rust 1.100.1 (`opt-level=3`, LTO); C++ `-O3 -DNDEBUG -march=native` |
| solver version | `apex-solver 1.7.0` |
| comparators | Ceres 2.2.0, GTSAM 4.3.0, g2o 20241228, `factrs 0.3.0`, `tiny-solver 0.19.0` (Eigen 5.0.1 for C++ solvers) |
| method | mean ± std over **5** independent runs (odometry) or **3** independent runs (BA) (`run_repeated.sh`) |
| timing scope | the `optimize()` call only — graph/BAL parsing, SPD repair, and metric evaluation excluded |
| BA timeout | 10 minutes per solver |

</div>

Pose-graph optimization minimizes the **information-weighted geodesic $\chi^2$
objective** $\chi^2 = \sum_{(i,j)\in\mathcal{E}} r_{ij}^\top \Omega_{ij} r_{ij}$
and reports reduced chi-squared $\chi^2_\nu = \chi^2 / (d\cdot(m - n + 1))$
($d = 3$ for SE2, $d = 6$ for SE3, pose 0 anchored) following the pose-graph
literature (SE-Sync, Rosen et al., *IJRR* 2019; Carlone et al., *ICRA* 2015).
Bundle adjustment reports both **Huber-robustified reprojection RMSE** ($\delta = 1$ px,
the actual optimized objective) and raw **L2 reprojection RMSE** (in px) over
valid in-front-of-camera observations.

Three methodological notes from `doc/performance.md`:

- **Unified $\Omega$-weighted objective.** Every solver optimizes the exact
  same $\Omega$-weighted problem; on `cubicle.g2o` (where 5,021 of 16,869 edges
  have raw indefinite information matrices), both Rust and C++ loaders apply the
  same deterministic SPD projection ($\lambda_{\min} < 10^{-12}$ clamped to $\ge 10^{-9}$).
- **`parameter_tolerance = 0.0` on BA.** Three BAL files contain extreme
  degenerate cameras ($f \sim 10^9\text{--}10^{11}$); setting
  `parameter_tolerance = 0.0` prevents Venice from terminating prematurely at 2 iterations.
- **Solution cost is deterministic** for a fixed input and algorithm, so its
  standard deviation is zero; the error bars reflect runtime variation only.

## 2. Pose graph optimization

Levenberg–Marquardt throughout; sparse Cholesky (`SparseCholesky`) with
`for_2d_pose_graph()` (SE2) and `for_large_3d_pose_graph()` (SE3).

| dataset | vertices | edges | apex time (ms) | final $\chi^2$ | $\chi^2_\nu$ | iters |
|---|---:|---:|---:|---:|---:|---:|
| ring | 434 | 459 | 5.7 ± 0.6 | 1.1163e+01 | 1.431e-01 | 8 |
| mit | 808 | 827 | 29.6 ± 28.9 | 7.7028e+02 | 1.284e+01 | 14 |
| M3500 | 3 500 | 5 453 | 53.6 ± 42.3 | 1.3791e+02 | 2.353e-02 | 6 |
| city10000 | 10 000 | 20 687 | 186.7 ± 3.4 | 5.1199e+02 | 1.597e-02 | 6 |
| parking-garage | 1 661 | 6 275 | 82.2 ± 10.2 | 1.2694e+00 | 4.584e-05 | 4 |
| sphere2500 | 2 500 | 4 949 | 238.7 ± 5.0 | 1.3514e+03 | 9.193e-02 | 6 |
| torus3D | 5 000 | 9 048 | 1019.4 ± 52.5 | 6.0405e+04 | 2.486e+00 | 15 |
| cubicle | 5 750 | 16 869 | 2804.2 ± 142.2 | 2.7456e+03 | 4.115e-02 | 41 |

The shape of the table is the interesting part: the time does **not** scale
with the vertex count alone. `city10000` (10 000 vertices) solves in 186.7 ms
while `torus3D` (5 000 vertices) takes 1019.4 ms — over 5× longer for half the
vertices. The difference is **fill-in**: a city graph is locally connected and
its sparse Cholesky stays sparse, while a torus's long-range loop closures fill
in the Cholesky factor. Across all 3D datasets, `apex-solver` is the fastest
Rust solver and outperforms GTSAM by 2.1× on `cubicle` (2.80 s vs 5.92 s).

## 3. Bundle adjustment

Self-calibrating BAL bundle adjustment optimizing **camera poses, 3-D
landmarks, and intrinsics ($f, k_1, k_2$)** under Huber loss ($\delta = 1$ px)
with camera 0 anchored, a **20-iteration cap**, `1e-6` relative/cost tolerance,
and `parameter_tolerance = 0.0`. Both Schur solvers are benchmarked:

| dataset | cameras | points | observations | Implicit time (s) | Implicit Huber / L2 RMSE (px) | Explicit time (s) | Explicit Huber / L2 RMSE (px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trafalgar | 257 | 65 132 | 225 911 | 12.6 ± 0.0 | 0.7732 / 1.0139 | **4.6 ± 0.0** | **0.7720** / 1.0171 |
| Dubrovnik | 356 | 226 730 | 1 255 268 | 84.3 ± 1.2 | **0.7434** / **0.9267** | **39.1 ± 0.2** | 0.7441 / 0.9285 |
| Ladybug | 1 723 | 156 502 | 678 718 | **29.5 ± 0.9** | **0.8830** / **6.5584** | 56.3 ± 1.5 | 0.9142 / 28.6773 |
| Venice | 1 778 | 993 923 | 5 001 946 | **336.6 ± 0.4** | **0.6840** / 0.8499 | 425.1 ± 24.0 | 0.6844 / **0.8490** |

`apex-solver` achieves the **lowest Huber-RMSE on 3 of 4 datasets** (Trafalgar
0.7720 px, Dubrovnik 0.7434 px, Venice 0.6840 px) and beats GTSAM on Ladybug in
both Huber-RMSE (0.8830 vs 0.9013 px) and runtime (29.5 s vs 97.1 s, 3.3× faster)
while finishing Venice cleanly where GTSAM times out at 10 minutes.

## 4. The Schur comparison

Two distinct scaling regimes separate `ExplicitSparseSchur` (assembles $S$ and
factors it with sparse Cholesky) and `ImplicitSparseSchur` (matrix-free PCG with
Schur–Jacobi preconditioner and forcing sequence $\eta = 10^{-2}$):

- **Small camera count / dense observations (`Trafalgar` 257 cams, `Dubrovnik` 356 cams):**
  `ExplicitSparseSchur` is **2.2–2.7× faster** than `ImplicitSparseSchur` (4.6 s
  vs 12.6 s on Trafalgar; 39.1 s vs 84.3 s on Dubrovnik) and beats both Ceres
  and GTSAM on speed and accuracy, because factoring a ~2.3k–3.2k reduced
  matrix avoids streaming 226k–1.26M observations inside every PCG iteration.
- **Large camera count (`Ladybug` 1 723 cams, `Venice` 1 778 cams):**
  `ImplicitSparseSchur` pulls ahead (29.5 s vs 56.3 s on Ladybug; 336.6 s vs
  425.1 s on Venice) because $O(\text{kept}^2)$ explicit fill-in grows faster
  than matrix-free PCG sweeps.

`LevenbergMarquardtConfig::for_bundle_adjustment` selects `ImplicitSparseSchur`
by default; pass `.with_linear_solver_type(LinearSolverType::ExplicitSparseSchur)`
when camera count is small or an exact reduced solve is desired.

## 5. The benchmark suite

| Bench | What it measures |
|---|---|
| `odometry_pose_benchmark` | pose graphs, against the C++ and Rust comparators |
| `odometry_benchmark` | Rust-only pose-graph timing harness |
| `bundle_adjustment_benchmark` | bundle adjustment (`APEX_BENCH_RUST_ONLY=1` skips C++, `APEX_BENCH_SCHUR` selects Schur flavour) |
| `implicit_ba_benchmark` | the matrix-free Schur path |
| `ba_benchmark` | the bundle-adjustment comparison table |
| `micro_kernels` | normal-equation formation, assembly, Cholesky, QR, PCG, the Schur variants |
| `window_kernels` | the IMU, LiDAR and window kernels of a sliding window |

```console
$ cargo bench --bench odometry_pose_benchmark
$ APEX_BENCH_RUST_ONLY=1 cargo bench --bench bundle_adjustment_benchmark
$ bash benches/tools/run_repeated.sh odometry_pose_benchmark 5
$ cargo bench --bench micro_kernels
```

## 6. Worked example

Choosing a solver for a new problem using these numbers. A consumer has a
window with 2 000 landmarks and 30 keyframes, and it must run at 20 Hz. The
pose-graph table says a 10 000-vertex graph solves in ~187 ms, so the pose
side is comfortable. The BA table says 65 000 points costs ~4.6 s (Explicit) over
20 iterations, so a full global bundle adjustment is *not* fine at 20 Hz — but
a sliding window of 2 000 points solved for a handful of iterations after
marginalization fits comfortably inside a 50 ms budget. For 30 keyframes,
`ExplicitSparseSchur` is the faster Schur choice; for thousands of keyframes,
switch to `ImplicitSparseSchur`.

## 7. The catch

<div class="apx-warning">
<span class="apx-title">Warning — a benchmark on someone else's problem is not your problem</span>

These numbers are from *these* datasets, on *this* machine, with *this*
configuration. The crossover between dense and sparse, between explicit and
implicit Schur, and between GN and LM depends on the problem's shape, its
conditioning, and the number of iterations actually needed. The crate ships
the harness because the honest procedure is to measure the problem you have —
and the number to quote is then yours, with your conditions attached.

</div>

<div class="apx-note">
<span class="apx-title">Note — the full tables live in the repository</span>

`doc/performance.md` at the repository root carries the complete tables,
including all comparator rows, iteration counts, and methodology notes.
`doc/plots/` holds the rendered figures, with an interactive HTML version for
each. This chapter is the summary; that document is the record.

</div>
