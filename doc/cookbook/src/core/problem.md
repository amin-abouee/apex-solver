# The Problem: Variables, Blocks, Assembly

`Problem` is the graph: the variables, the residual blocks registered against
them, and the machinery that turns the graph into a linear system. This chapter
is its API — what each call guarantees, which ones can fail, and the
registration and diagnostic tools that catch mistakes before a solve.

## 1. The problem

The graph is assembled once and solved many times. Between solves the
structure does not change; only the variable values do. `Problem` holds
structure (keys, layouts, bounds, fixed indices) and variable values. At
`optimize(&mut problem)`, the optimizer clones the problem's variables, runs
iterations on that working copy, and returns the solved variables in
`SolverResult::parameters`; call `problem.update_values_from(&result.parameters)`
to write the solution back into `Problem`.

## 2. Construction and assembly mode

```rust
let mut problem = Problem::new(JacobianMode::Sparse);   // or Dense
```

`JacobianMode` selects the assembly strategy:

| Mode | When |
|---|---|
| `Sparse` (default) | large problems; symbolic structure, `faer::SparseColMat` |
| `Dense` | small-to-medium problems, roughly under 500 DoF |

`Problem::default()` is `Sparse`. The mode is not a performance knob alone:
the dense path builds the whole Jacobian as a `faer::Mat`, the sparse path
never materializes it.

## 3. Variables

```rust
let key: VarKey = problem.add_variable(ManifoldType::SE3, params);
```

`params` is the variable's **parameter vector** in the manifold's layout
(`SE3` → `[tx, ty, tz, qw, qx, qy, qz]`, 7 values for 6 DoF; `SE23` →
10 values for 9 DoF; `Rn(n)` → $n$). The key is a generational handle: a key
to a removed variable resolves to `None` rather than to another variable's
data.

Variables can be constrained:

- `fix_variable(key, idx)` — freeze one tangent component (index 0–2 is
  translation for `SE3`, 3–5 rotation), returning `CoreResult<()>` (`fixed_indices(key)` inspects the set);
- `unfix_variable(key)` — release them;
- `set_variable_bounds(key, idx, lower, upper)` — store per-component box
  bounds on `Problem` (`CoreResult<()>`). Note: current optimizers reject finite
  bounds at the start of `optimize()` with `OptimizerError::BoundsUnsupported`
  because constrained step projection is not yet active in the optimizer loop.

Fixed coordinates are **excluded from the step vector** entirely, so a step's
norm is the norm of the motion actually applied (the crate's own note on
`apply_parameter_step` records this as the fix for a step norm inflated by
frozen coordinates).

## 4. Residual blocks

```rust
let block = problem.add_residual_block(&[a, b], Box::new(MyFactor{..}), None)?;
let block = problem.add_residual_block_with_noise(&[a, b], Box::new(MyFactor{..}), None, noise)?;
```

The arguments are the variables the factor touches, the factor, an optional
robust loss, and (in the `_with_noise` forms) the measurement's noise model.

Registration returns `CoreResult<FactorKey>` and never panics. Before the
block is stored:

- the factor's `validate_variables` hook runs, so a shape mismatch (a
  landmark whose parameter count disagrees with the factor's observations)
  is a typed `CoreError::Factor` rather than a panic inside the parallel
  assembly;
- unknown variable keys are rejected — otherwise they would be *silently
  skipped* during linearization, and the block would quietly measure
  nothing.

A rejected registration adds nothing to the problem.

### What registration validates

<div class="apx-table">
<span class="apx-title">The registration checks</span>

| Check | Failure |
|---|---|
| every variable key exists in `Problem` | `CoreError::UnknownVariable` |
| the noise model's dimension equals `residual_dim()` | `CoreError::DimensionMismatch` |
| an internally-whitening factor is registered with `NoiseModel::Null` | `CoreError::DoubleWhitening` |
| `jacobian_shape()` matches `residual_dim()` and summed variable `dof()` | `CoreError::DimensionMismatch` |
| the factor validates against the variables it names | `CoreError::Factor(FactorError::VariableCount / VariableSize / VariableManifold / VariableDof)` |

</div>

The second check is the crate's answer to the double-whitening bug that has
plagued every factor-graph codebase: `Factor::whitens_internally()` says
"this factor applies its own square-root information", and pairing it with a
non-null noise model is rejected at registration rather than silently
over-weighting the block forever.

## 5. Elimination, freezing, and the evaluation policy

Three structural operations the problem supports directly:

- `mark_for_elimination(key)` — opt a variable into the Schur path (it was
  `mark_as_schur_landmark` before 1.6; the new name says what it does,
  because elimination is not restricted to landmarks);
- `set_jacobian_evaluation(policy)` — choose the linearization policy
  (`JacobianEvaluation`, chapter [The First-Estimate
  Policy](./first-estimate.md));
- `freeze_linearization_point(key)` / `set_linearization_point` /
  `clear_linearization_point` / `is_linearization_point_frozen` — the FEJ
  machinery: a variable's linearization point can be pinned, so its factors
  keep reporting the Jacobian they reported when the prior was built.

The last group is what makes a sliding window consistent, and it is the reason
`Problem` holds *both* the current value and a possible frozen linearization
point per variable.

<div class="apx apx-example">
<span class="apx-title">Example — registering a block with a noise model</span>

```rust
let key = problem.add_variable(ManifoldType::SE3, pose_params);
let noise = NoiseModel::from_sigmas(&[0.05, 0.05, 0.02])?;
let block = problem.add_residual_block_with_noise(
    &[key],
    Box::new(BearingFactor { bearing, sigma }),
    Some(Box::new(HuberLoss::new(1.345)?)),
    noise,
)?;
```

The factor returns a raw bearing residual; the noise model scales it to
standard deviations; the loss then thresholds the *whitened* residual, so the
1.345 means 1.345 standard deviations in every block of the graph.

</div>

## 6. The API in one table

<div class="apx apx-table">
<span class="apx-title">`Problem`'s surface</span>

| Group | Methods |
|---|---|
| building | `new(jacobian_mode)`, `add_variable`, `try_add_variable`, `add_residual_block`, `add_residual_block_with_noise` |
| removing | `remove_residual_block`, `remove_residual_blocks`, `try_remove_variable` |
| inspecting | `variable`, `variable_params`, `manifold_type`, `variable_keys`, `fixed_indices`, `num_variables`, `num_residual_blocks`, `total_residual_dimension` |
| setting values | `set_variable_params`, `update_values_from` |
| constraining | `fix_variable`, `unfix_variable`, `set_variable_bounds`, `remove_variable_bounds`, `apply_constraints_to_variables` |
| the policy | `jacobian_evaluation`, `set_jacobian_evaluation` |
| the FEJ points | `freeze_linearization_point`, `set_linearization_point`, `clear_linearization_point`, `is_linearization_point_frozen` |
| the elimination | `mark_for_elimination` |
| solving products | `compute_residual_sparse`, `compute_residual_and_cost_sparse`, `compute_residual_and_jacobian_sparse`, `compute_residual_and_jacobian_dense` |
| diagnostics | `check_jacobians`, `cost_by_factor_type`, `cost_by_factor_type_grouped`, `gradient_by_factor_type` |
| dumping | `log_residual_to_file`, `log_sparse_jacobian_to_file`, `log_variables_to_file` |
| uncertainty | `compute_and_set_covariances` |

</div>

Two asymmetries are worth noticing. The mutating operations that can fail —
registering a block, fixing a variable, bounding it — return `CoreResult`
and never panic; `add_variable` stays infallible for parameters known to be
valid, with `try_add_variable` checking them through the manifold's checked
constructor. The *non-mutating* accessors are all `Option`-returning rather
than panicking, because a stale key is an expected condition, not a
programming error.

## 7. Solving and inspection

```rust
let result = LevenbergMarquardt::with_config(config).optimize(&mut problem)?;
problem.update_values_from(&result.parameters);
```

The optimizer returns `SolverResult` (`status`, `iterations`, `initial_cost`,
`final_cost`, `parameters`, `convergence_info`, `covariances`, and per-iteration
`elapsed_time`).

For diagnosis (`src/core/jacobian_check.rs`), `Problem` exposes four tools that
break down the graph by `Factor::type_name()`:

- `check_jacobians(per_type, step) -> Vec<JacobianCheck>` — samples up to
  `per_type` blocks per factor type and compares analytic Jacobians and block
  gradients against central finite differences (`max_jacobian_error`,
  `median_jacobian_error`, `max_gradient_error`, `median_gradient_error`);
- `cost_by_factor_type() -> Vec<FactorTypeCost>` — sums robust cost, block
  count, and `over_3_sigma` count (`> 9.0` whitened squared residual) per
  factor type;
- `cost_by_factor_type_grouped(group) -> Vec<GroupedFactorCost>` — groups the
  cost breakdown by a caller-defined `Fn(&[VarKey]) -> Option<u32> + Sync`
  classifier;
- `gradient_by_factor_type() -> Vec<FactorTypeGradient>` — reports each factor
  type's free-coordinate gradient norm, max variable gradient, and `gross`
  block count.

The problem can also dump raw values via `log_residual_to_file`,
`log_sparse_jacobian_to_file`, `log_variables_to_file`, and the assembly
accessors `compute_residual_sparse`, `compute_residual_and_cost_sparse`,
`compute_residual_and_jacobian_sparse`, and `compute_residual_and_jacobian_dense`.

## 8. Worked example

A pose graph with 300 keyframes:

```rust
let mut problem = Problem::new(JacobianMode::Sparse);
let mut keys = Vec::new();
for _ in 0..300 {
    keys.push(problem.add_variable(ManifoldType::SE3, pose_params));
}
for pair in odometry_edges {
    problem.add_residual_block(
        &[keys[pair.0], keys[pair.1]],
        Box::new(BetweenFactor::new(...)),
        None,
    )?;
}
```

Every `add_residual_block` returns `CoreResult<FactorKey>`, so `?` propagates
any shape or variable error cleanly at registration.

## 9. The catch

<div class="apx-warning">
<span class="apx-title">Warning — a block that references an unknown key measures nothing</span>

`add_residual_block` rejects an unknown `VarKey` with `CoreError::UnknownVariable`,
and a *stale* key (a variable removed earlier in the build) is caught the same
way because generational keys never alias. A key to a removed variable returns
`None` from `problem.variable(key)` and is rejected at registration rather than
silently matching another variable.

</div>

<div class="apx-note">
<span class="apx-title">Note — the problem is not a solver</span>

`Problem` does not choose a step, does not damp anything, and does not know
what a trust region is. It assembles; the optimizer decides. That separation
is why the same problem can be solved by Gauss–Newton, Levenberg–Marquardt or
Dog Leg without a change, and why a factor author never has to know which one
will run.

</div>
