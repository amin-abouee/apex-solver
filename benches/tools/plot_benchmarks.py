#!/usr/bin/env python3
"""Aggregate repeated benchmark runs and render the performance figures.

Reads the per-run CSVs written by ``benches/tools/run_repeated.sh`` from
``output/runs/``, computes mean and standard deviation across runs, writes the
aggregated tables to ``output/``, and renders two 2x1 plotly figures into
``doc/plots/`` as both interactive HTML and static PNG.

Metrics follow the pose graph optimization literature (SE-Sync, Rosen et al.
IJRR 2019; Carlone et al. ICRA 2015): solution *cost* and *runtime*. For bundle
adjustment the analogue is reprojection RMSE and runtime.

Set ``CARRIED_ROWS=1`` to draw every non-apex solver bar from
``benches/tools/carried/*.csv`` — the 2026-09-27 session means ± std recorded
in the tables of ``doc/performance.md``. Use it when the surviving per-run CSVs
do not contain that session (the per-run C++ CSVs for it were not retained and
older rows predate the GTSAM harness fix, ``14d3c82``); the apex bars always
come from the fresh runs in ``output/runs/``. Without the variable the tool
plots only what the run CSVs contain.

Usage:
    uv run --with plotly --with kaleido --with pandas \\
        benches/tools/plot_benchmarks.py
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_ROOT / "output" / "runs"
OUT_DIR = REPO_ROOT / "output"
PLOT_DIR = REPO_ROOT / "doc" / "plots"
CARRIED_DIR = REPO_ROOT / "benches" / "tools" / "carried"

# Stable solver order and colours so both figures read the same way.
SOLVER_ORDER = [
    "apex-solver",
    "apex-solver (Implicit)",
    "apex-solver (Explicit)",
    "factrs",
    "tiny-solver",
    "Ceres",
    "GTSAM",
    "g2o",
]
SOLVER_COLOR = {
    "apex-solver": "#4C78A8",
    "apex-solver (Implicit)": "#4C78A8",
    "apex-solver (Explicit)": "#6BAED6",
    "factrs": "#72B7B2",
    "tiny-solver": "#54A24B",
    "Ceres": "#EECA3B",
    "GTSAM": "#E45756",
    "g2o": "#B279A2",
}

DATASETS_2D = ["M3500", "mit", "city10000", "ring"]
DATASETS_3D = ["sphere2500", "parking-garage", "torus3D", "cubicle"]
DATASETS_BA = ["Ladybug", "Trafalgar", "Dubrovnik", "Venice"]


def _numeric(series: pd.Series) -> pd.Series:
    """Coerce a column to float, turning '-' and error strings into NaN."""
    return pd.to_numeric(series, errors="coerce")


def load_runs(bench: str) -> pd.DataFrame:
    """Load the aggregate CSV of each run.

    Matches ``<bench>_run<N>.csv`` exactly, so the per-solver C++ CSVs archived
    alongside them (``<bench>_run<N>_<exe>_results.csv``) are not picked up.
    """
    rx = re.compile(rf"^{re.escape(bench)}_run(\d+)\.csv$")
    matches = sorted(
        ((int(m.group(1)), p) for p in RUN_DIR.iterdir() if (m := rx.match(p.name))),
    )
    if not matches:
        sys.exit(f"no run CSVs matching {bench}_run<N>.csv in {RUN_DIR}")
    frames = []
    for run_idx, path in matches:
        df = pd.read_csv(path)
        df["run"] = run_idx
        frames.append(df)
    print(f"  loaded {len(matches)} runs: {[p.name for _, p in matches]}")
    return pd.concat(frames, ignore_index=True)


def aggregate(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """Mean/std/n per (dataset, solver) over runs, ignoring failed rows."""
    for col in value_cols:
        df[col] = _numeric(df[col])
    grouped = df.groupby(["dataset", "solver"], as_index=False).agg(
        **{
            f"{col}_{stat}": (col, stat)
            for col in value_cols
            for stat in ("mean", "std")
        },
        n=("run", "count"),
    )
    # A single successful run yields NaN std; report 0 so error bars render.
    for col in value_cols:
        grouped[f"{col}_std"] = grouped[f"{col}_std"].fillna(0.0)
    return grouped


def carried_rows(name: str) -> pd.DataFrame:
    """Non-apex bars from ``benches/tools/carried/<name>.csv`` (CARRIED_ROWS=1).

    The rows hold the 2026-09-27 session means ± std recorded in the tables of
    ``doc/performance.md``; they replace whatever non-apex rows the run CSVs
    contain, which is what the figure's provenance note says.
    """
    if os.environ.get("CARRIED_ROWS") is None:
        return pd.DataFrame()
    path = CARRIED_DIR / f"{name}.csv"
    if not path.exists():
        sys.exit(f"CARRIED_ROWS set but {path} is missing")
    df = pd.read_csv(path)
    print(f"  carried rows: {len(df)} from {path.relative_to(REPO_ROOT)}")
    return df


def src_note() -> str:
    if os.environ.get("CARRIED_ROWS") is None:
        return ""
    return (" · apex-solver bars: fresh 1.5.0 runs (2026-09-29); other bars: "
            "2026-09-27 session means as recorded in doc/performance.md")


def _bar_traces(agg, datasets, ycol, ecol, showlegend, labels=None):
    """One bar trace per solver across the given datasets.

    ``labels`` optionally maps the raw solver name to a legend entry that names
    the algorithm actually configured for that figure (e.g. which linear solver
    the C++ benchmark binary was built with).
    """
    labels = labels or {}
    traces = []
    for solver in SOLVER_ORDER:
        sub = agg[(agg["solver"] == solver) & (agg["dataset"].isin(datasets))]
        if sub.empty:
            continue
        sub = sub.set_index("dataset").reindex(datasets)
        traces.append(
            go.Bar(
                name=labels.get(solver, solver),
                x=datasets,
                y=sub[ycol],
                error_y={"type": "data", "array": sub[ecol], "visible": True},
                marker_color=SOLVER_COLOR.get(solver),
                legendgroup=solver,
                showlegend=showlegend,
            )
        )
    return traces


def runs_note(agg):
    """Run-count label for the title ('n = 5 runs' when uniform, else per-solver)."""
    counts = agg.groupby("solver")["n"].agg(["min", "max"])
    if not counts.empty and (counts["min"] == counts["max"]).all() and counts["min"].nunique() == 1:
        return f"n = {int(counts['min'].iloc[0])} runs"
    parts = []
    for solver in SOLVER_ORDER:
        if solver in counts.index:
            lo, hi = int(counts.loc[solver, "min"]), int(counts.loc[solver, "max"])
            parts.append(f"{solver} ×{lo}" if lo == hi else f"{solver} ×{lo}–{hi}")
    return " · ".join(parts)


def save(fig: go.Figure, stem: str, height: int = 900) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    html, png = PLOT_DIR / f"{stem}.html", PLOT_DIR / f"{stem}.png"
    fig.write_html(html, include_plotlyjs="cdn")
    fig.write_image(png, width=1400, height=height, scale=2)
    print(f"  wrote {html.relative_to(REPO_ROOT)} and {png.relative_to(REPO_ROOT)}")


def build_odometry() -> None:
    print("odometry:")
    df = load_runs("odometry_pose_benchmark")
    for col in ("final_cost", "final_chi2", "edges", "vertices"):
        df[col] = _numeric(df[col])

    # Reduced chi-squared per scalar degree of freedom:
    #   nu = d * (m - n + 1), where d = 3 for SE2 and d = 6 for SE3, m = edges,
    #   n = vertices (with 1 pose anchored for gauge fixing).
    # Every solver in this benchmark minimizes the exact same Ω-weighted χ² objective
    # (with cubicle's indefinite edges repaired identically via eigenvalue floor 1e-9).
    dim = df["dataset"].map(lambda d: 3 if d in DATASETS_2D else 6)
    dof = dim * (df["edges"] - df["vertices"] + 1)
    df["reduced_chi2"] = df["final_chi2"].where(dof > 0) / dof.where(dof > 0)

    agg = aggregate(df, ["reduced_chi2", "final_chi2", "final_cost", "elapsed_ms"])
    carried = carried_rows("odometry")
    if not carried.empty:
        agg = pd.concat([agg[agg["solver"] == "apex-solver"], carried], ignore_index=True)
    agg.to_csv(OUT_DIR / "odometry_aggregated.csv", index=False)
    print(f"  wrote output/odometry_aggregated.csv ({len(agg)} rows)")

    datasets = [d for d in DATASETS_2D + DATASETS_3D if d in set(agg["dataset"])]
    best_chi2 = agg.groupby("dataset")["final_chi2_mean"].min()

    labels = {
        "apex-solver": "apex-solver (LM + sparse Cholesky)",
        "factrs": "factrs",
        "tiny-solver": "tiny-solver",
        "Ceres": "Ceres (LM + SPARSE_NORMAL_CHOLESKY)",
        "GTSAM": "GTSAM (LM, multifrontal)",
        "g2o": "g2o (LM + BlockSolver, LinearSolverEigen)",
    }

    fig = go.Figure()
    for solver in SOLVER_ORDER:
        sub = agg[(agg["solver"] == solver) & (agg["dataset"].isin(datasets))]
        if sub.empty:
            continue
        sub = sub.set_index("dataset").reindex(datasets)
        suboptimal = [
            bool(pd.notna(v) and v > 1.5 * best_chi2.loc[ds])
            for ds, v in zip(datasets, sub["final_chi2_mean"])
        ]
        fig.add_trace(
            go.Bar(
                name=labels.get(solver, solver),
                x=datasets,
                y=sub["elapsed_ms_mean"],
                error_y={"type": "data", "array": sub["elapsed_ms_std"], "visible": True},
                text=["*" if flag else "" for flag in suboptimal],
                textposition="outside",
                textfont={"size": 15, "color": "#222222"},
                cliponaxis=False,
                marker={
                    "color": SOLVER_COLOR.get(solver),
                    "pattern": {
                        "shape": ["/" if flag else "" for flag in suboptimal],
                        "solidity": 0.35,
                    },
                },
            )
        )

    fig.update_yaxes(title_text="runtime per solve (ms, log scale) — lower is better", type="log")
    fig.update_xaxes(
        title_text="dataset — 2D SE2: M3500, mit, city10000, ring   ·   "
        "3D SE3: sphere2500, parking-garage, torus3D, cubicle"
    )
    fig.update_layout(
        title=f"Pose Graph Optimization — runtime per solve (mean ± std; {runs_note(agg)})"
        f"<br><sup>all 6 solvers optimize the unified Ω-weighted χ² objective (shared SPD floor 1e-9 on cubicle) and match on well-conditioned graphs · "
        f"hatched bars (*) ended &gt;1.5× above best χ² (see doc/performance.md){src_note()}</sup>",
        barmode="group",
        height=580,
        width=1400,
        margin={"t": 95, "b": 70, "l": 75, "r": 40},
        legend_title_text="solver (algorithm configured in each benchmark binary)",
        template="plotly_white",
    )
    save(fig, "odometry_benchmark", height=580)


def build_ba() -> None:
    print("bundle adjustment:")
    df = load_runs("bundle_adjustment_benchmark")
    df = df[df["dataset"].isin(DATASETS_BA)].copy()
    df["solver"] = df["solver"].replace(
        {
            "Apex-Solver": "apex-solver (Implicit)",
            "Ceres (iterative_schur)": "Ceres",
            "Gtsam": "GTSAM",
        }
    )
    # Exclude failed/timed-out rows so they neither bias counts nor plot empty error bars.
    for col in ("final_huber_rmse", "final_l2_rmse", "time_seconds"):
        df[col] = _numeric(df[col])
    df = df[df["time_seconds"].notna() & df["final_huber_rmse"].notna()]

    agg = aggregate(df, ["final_huber_rmse", "final_l2_rmse", "time_seconds"])
    carried = carried_rows("ba")
    if not carried.empty:
        agg = pd.concat(
            [agg[agg["solver"].str.startswith("apex-solver")], carried],
            ignore_index=True,
        )
    agg.to_csv(OUT_DIR / "ba_aggregated.csv", index=False)
    print(f"  wrote output/ba_aggregated.csv ({len(agg)} rows)")

    datasets = [d for d in DATASETS_BA if d in set(agg["dataset"])]
    labels = {
        "apex-solver (Implicit)": "apex-solver Implicit (LM + matrix-free PCG Schur)",
        "apex-solver (Explicit)": "apex-solver Explicit (LM + sparse Cholesky Schur)",
        "Ceres": "Ceres (LM + ITERATIVE_SCHUR)",
        "GTSAM": "GTSAM (LM + multifrontal Cholesky)",
        "g2o": "g2o (LM + BlockSolver_6_3, fixed intrinsics)",
    }
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Final Huber reprojection RMSE (δ = 1 px), lower is better — unified objective across all solvers",
            "Runtime per solve, lower is better",
        ),
    )
    for tr in _bar_traces(
        agg, datasets, "final_huber_rmse_mean", "final_huber_rmse_std", True, labels
    ):
        fig.add_trace(tr, row=1, col=1)
    for tr in _bar_traces(agg, datasets, "time_seconds_mean", "time_seconds_std", False, labels):
        fig.add_trace(tr, row=2, col=1)

    # Log scale: g2o lands much higher than the self-calibrating solvers, so a linear
    # axis flattens the sub-pixel differences that actually matter.
    fig.update_yaxes(title_text="Huber RMSE (px, log scale)", type="log", row=1, col=1)
    fig.update_yaxes(title_text="runtime (s, log scale)", type="log", row=2, col=1)
    fig.update_xaxes(title_text="BAL dataset", row=2, col=1)
    fig.update_layout(
        title=f"Bundle Adjustment — Huber reprojection RMSE and runtime (mean ± std; {runs_note(agg)})"
        f"<br><sup>shared 20-iter cap &amp; 1e-6 cost tolerance · identical initial Huber/L2 RMSE on all solvers · "
        f"missing bar = solver exceeded 10-min timeout (GTSAM on Venice){src_note()}</sup>",
        barmode="group",
        height=900,
        width=1400,
        legend_title_text="solver (algorithm configured in each benchmark binary)",
        template="plotly_white",
    )
    save(fig, "ba_benchmark")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "odometry"):
        build_odometry()
    if which in ("all", "ba"):
        build_ba()
