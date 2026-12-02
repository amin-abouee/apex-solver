//! Turn a set of variables into a Gaussian prior over the ones they touch.
//!
//! A sliding window cannot simply delete an old state: the measurements that
//! constrained it also constrained its neighbours, and dropping them throws that
//! information away. Marginalization eliminates the state and leaves behind the
//! Gaussian it induced on the states it was connected to, carried by a
//! [`MarginalPriorFactor`].
//!
//! ```text
//! [Λ_kk  Λ_km] [δx_k]   [g_k]        Λ_p = Λ_kk − Λ_km·Λ_mm⁻¹·Λ_mk
//! [Λ_mk  Λ_mm] [δx_m] = [g_m]   ⇒    g_p = g_k − Λ_km·Λ_mm⁻¹·g_m
//! ```
//!
//! # Why this is dense, and why it does not use the Schur module
//!
//! [`crate::linalg::schur`] is structurally a *landmark* eliminator: its
//! `ChunkLayout` rejects two eliminated variables that share a residual row, and
//! `SchurPartition::verify_block_diagonal` demands a block-diagonal `Λ_mm`. A
//! visual-inertial window eliminates `{state_0, bias_0, hosted landmarks}`, and
//! `CombinedImuFactor` puts `state_0` and `bias_0` in the *same fifteen rows*.
//! So `Λ_mm` is not block-diagonal and none of that machinery applies.
//!
//! The Markov blanket of one keyframe is `O(10²–10³)` DOF, where a dense
//! factorization is both correct and fast, so this module builds `Λ` explicitly.
//! It works in `nalgebra` rather than `faer` because it runs once per window
//! step, not in the inner loop, and because [`MarginalPriorFactor`] takes its
//! square-root information as a `DMatrix` — a `faer` round trip would buy
//! nothing and cost a conversion at each end.
//!
//! # The sign
//!
//! `NormalEquations::gradient` is `Jᵀr`, **positive**, and the system solved is
//! `H·δ = −g`. The quadratic model is `C(δ) = c + gᵀδ + ½δᵀΛδ`, minimized at
//! `δ* = −Λ⁻¹g`, and the prior's own cost `½(θ − b)ᵀΛ_p(θ − b)` is minimized at
//! `θ = b`. Therefore `b = −Λ_p⁺·g_p`. With the sign flipped the prior pushes
//! the state the wrong way by exactly `2Λ⁻¹g` and still looks plausible, which
//! is why `offset_sign_reproduces_the_conditional_minimizer` exists.

use std::collections::{HashMap, HashSet};

use nalgebra::{DMatrix, DVector, SymmetricEigen};

use apex_manifolds::{LieGroup, ManifoldType, Tangent, rn, se2, se3, se23, sgal3, sim3, so2, so3};

use crate::core::variable::ManifoldVariable;
use crate::core::{CoreError, FactorKey, VarKey};
use crate::error::ErrorLogging;
use crate::factors::FactorError;
use crate::factors::marginal::{LocalLogFn, MarginalPriorFactor, MarginalPriorFactorT};
use crate::linearizer::LinearizerError;
use crate::linearizer::{JacobianEvaluation, compute_block_into_with};

use super::problem::Problem;

/// How `Λ_p` is factored into `S` with `SᵀS = Λ_p`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SqrtInformation {
    /// Self-adjoint eigendecomposition with eigenvalue clamping.
    ///
    /// Handles the gauge null space, which a marginal is *expected* to have —
    /// a monocular visual-inertial window cannot observe global position or
    /// heading. Eigenvalues below `rank_tolerance · λ_max` (and any negative
    /// ones, which are numerical noise on a PSD matrix) become zero, producing
    /// zero **rows** in a square `S`.
    Eigen {
        /// Relative threshold below which an eigenvalue is treated as zero.
        rank_tolerance: f64,
    },
    /// Cholesky, `S = Lᵀ`. Faster, and errors on a rank-deficient `Λ_p`.
    Cholesky,
}

impl Default for SqrtInformation {
    fn default() -> Self {
        Self::Eigen {
            rank_tolerance: 1e-9,
        }
    }
}

/// Eliminates variables from a [`Problem`], leaving a Gaussian prior.
#[derive(Debug, Clone)]
pub struct Marginalizer {
    sqrt_information: SqrtInformation,
    symmetrize: bool,
}

impl Default for Marginalizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Marginalizer {
    /// A marginalizer with eigen square roots and symmetrization on.
    pub fn new() -> Self {
        Self {
            sqrt_information: SqrtInformation::default(),
            symmetrize: true,
        }
    }

    /// Choose how `Λ_p` is factored.
    pub fn with_sqrt_information(mut self, sqrt_information: SqrtInformation) -> Self {
        self.sqrt_information = sqrt_information;
        self
    }

    /// Symmetrize `Λ_p ← ½(Λ_p + Λ_pᵀ)` before factoring. On by default: the
    /// Schur complement of a symmetric matrix is symmetric only in exact
    /// arithmetic.
    pub fn with_symmetrize(mut self, symmetrize: bool) -> Self {
        self.symmetrize = symmetrize;
        self
    }

    /// Compute the marginal without mutating `problem`.
    ///
    /// # Errors
    ///
    /// See [`MarginalizationError`].
    pub fn compute(
        &self,
        problem: &Problem,
        marginalized: &[VarKey],
    ) -> MarginalizationResult<Marginal> {
        if marginalized.is_empty() {
            return Err(MarginalizationError::EmptyRequest.log());
        }
        for key in marginalized {
            if problem.variable(*key).is_none() {
                return Err(MarginalizationError::UnknownVariable { key: *key }.log());
            }
        }
        let dropped: HashSet<VarKey> = marginalized.iter().copied().collect();

        // ── The absorbed set is the Markov blanket's factors, not the graph ──
        //
        // Marginalizing over every block would bake information from factors
        // that stay in the graph into the prior, counting them twice, and would
        // make `Λ_p` dense over the whole state. Only blocks incident to a
        // dropped variable are absorbed; the previous prior is itself incident,
        // so it is re-absorbed, which is the correct recursive behaviour.
        let absorbed: Vec<FactorKey> = problem
            .residual_blocks()
            .iter()
            .filter(|(_, block)| block.variable_keys.iter().any(|k| dropped.contains(k)))
            .map(|(key, _)| key)
            .collect();

        for key in marginalized {
            let touched = problem
                .residual_blocks()
                .iter()
                .any(|(_, block)| block.variable_keys.contains(key));
            if !touched {
                return Err(MarginalizationError::Unobserved { key: *key }.log());
            }
        }

        // ── Local column layout: kept first, then eliminated ────────────────
        //
        // Ordering both halves by the problem's own column rank makes the result
        // deterministic, and putting kept first makes `Λ` literally 2x2 block so
        // no permutation is needed anywhere below.
        let rank: HashMap<VarKey, usize> = problem
            .variable_keys()
            .enumerate()
            .map(|(rank, key)| (key, rank))
            .collect();

        let mut blanket: Vec<VarKey> = Vec::new();
        let mut blanket_set: HashSet<VarKey> = HashSet::new();
        for key in &absorbed {
            let Some(block) = problem.residual_blocks().get(*key) else {
                continue;
            };
            for var in &block.variable_keys {
                if blanket_set.insert(*var) {
                    blanket.push(*var);
                }
            }
        }
        let by_rank = |a: &VarKey, b: &VarKey| {
            rank.get(a)
                .copied()
                .unwrap_or(usize::MAX)
                .cmp(&rank.get(b).copied().unwrap_or(usize::MAX))
        };
        // Fully-fixed variables (every tangent DOF fixed via `Problem::fix_variable`
        // or on the variable itself, e.g. fixed camera intrinsics carried on a
        // stereo reprojection factor) never move (`Δx ≡ 0`). Leaving them in
        // `kept` puts their unscaled Jacobian columns (such as high-order
        // fisheye distortion terms) into `Λ_p`, where they can inflate `λ_max`
        // and cause `factor_information`'s relative floor to clamp real pose,
        // velocity or bias eigenvalues to zero.
        let is_coord_fixed = |key: VarKey, coord: usize| {
            problem
                .fixed_indices(key)
                .is_some_and(|indices| indices.contains(&coord))
                || problem
                    .variable(key)
                    .is_some_and(|v| v.get_fixed_indices().contains(&coord))
        };
        let is_fully_fixed = |key: VarKey| {
            problem.variable(key).is_some_and(|variable| {
                let d = variable.dof();
                d > 0 && (0..d).all(|c| is_coord_fixed(key, c))
            })
        };
        let mut kept: Vec<VarKey> = blanket
            .iter()
            .copied()
            .filter(|k| !dropped.contains(k) && !is_fully_fixed(*k))
            .collect();
        let mut eliminated: Vec<VarKey> = blanket
            .iter()
            .copied()
            .filter(|k| dropped.contains(k))
            .collect();
        kept.sort_by(by_rank);
        eliminated.sort_by(by_rank);

        if kept.is_empty() {
            let first = marginalized.first().copied().unwrap_or_default();
            return Err(MarginalizationError::NoKeptVariables { key: first }.log());
        }

        let dof = |key: VarKey| problem.variable(key).map_or(0, ManifoldVariable::dof);
        let mut offsets: HashMap<VarKey, usize> = HashMap::new();
        let mut column = 0usize;
        let mut dims = Vec::with_capacity(kept.len());
        for key in &kept {
            offsets.insert(*key, column);
            let d = dof(*key);
            dims.push(d);
            column += d;
        }
        let kept_dof = column;
        for key in &eliminated {
            offsets.insert(*key, column);
            column += dof(*key);
        }
        let total_dof = column;

        // ── Dense sub-Jacobian over the absorbed blocks ─────────────────────
        //
        // Built through `compute_block_into`, which reuses the whole evaluation
        // path: noise whitening and the robust-loss corrector included. A
        // Huber-weighted block therefore contributes its *robust-weighted*
        // information, matching Ceres and VINS-Mono — the marginal depends on
        // the outlier state at the moment it is taken, and is frozen thereafter.
        let total_rows: usize = absorbed
            .iter()
            .filter_map(|key| problem.residual_blocks().get(*key))
            .map(|block| block.factor.residual_dim())
            .sum();

        let mut jacobian = DMatrix::<f64>::zeros(total_rows, total_dof);
        let mut residual = DVector::<f64>::zeros(total_rows);
        let mut row = 0usize;
        for key in &absorbed {
            let Some(block) = problem.residual_blocks().get(*key) else {
                continue;
            };
            let (rows, cols) = block.factor.jacobian_shape();
            let mut block_jacobian = vec![0.0f64; rows * cols];
            let mut block_residual = vec![0.0f64; block.factor.residual_dim()];
            // The problem's own evaluation mode: under first-estimate Jacobians
            // a variable an earlier marginal already linearized keeps that
            // linearization here too, so successive marginals agree on it and
            // no information leaks into the unobservable directions.
            let (layout, _) = compute_block_into_with(
                block,
                problem.variables(),
                &mut block_residual,
                Some(&mut block_jacobian),
                problem.jacobian_evaluation(),
            )?;

            for (index, value) in block_residual.iter().enumerate() {
                residual[row + index] = *value;
            }
            for (variable, (local_column, size)) in block
                .variable_keys
                .iter()
                .zip(layout.variable_local_idx_size_list.iter())
            {
                let Some(&global_column) = offsets.get(variable) else {
                    continue;
                };
                let is_kept = !dropped.contains(variable);
                for c in 0..*size {
                    if is_kept && is_coord_fixed(*variable, c) {
                        continue;
                    }
                    for r in 0..rows {
                        // `compute_block_into` writes column-major.
                        jacobian[(row + r, global_column + c)] =
                            block_jacobian[(local_column + c) * rows + r];
                    }
                }
            }
            row += rows;
        }

        let information = jacobian.transpose() * &jacobian;
        let gradient = jacobian.transpose() * &residual;

        // ── Schur complement ────────────────────────────────────────────────
        //
        // Solved, not inverted: `O(n_m²·n_k)` instead of `O(n_m³ + n_m²·n_k)`,
        // and better conditioned.
        let eliminated_dof = total_dof - kept_dof;
        let lambda_kk = information.view((0, 0), (kept_dof, kept_dof)).into_owned();
        let lambda_km = information
            .view((0, kept_dof), (kept_dof, eliminated_dof))
            .into_owned();
        let lambda_mm = information
            .view((kept_dof, kept_dof), (eliminated_dof, eliminated_dof))
            .into_owned();
        let g_k = gradient.rows(0, kept_dof).into_owned();
        let g_m = gradient.rows(kept_dof, eliminated_dof).into_owned();

        let lambda_mm_inv = pseudo_inverse(&lambda_mm, 1e-12).ok_or_else(|| {
            MarginalizationError::SingularEliminatedBlock {
                dof: eliminated_dof,
            }
            .log()
        })?;
        let mut prior_information = lambda_kk - &lambda_km * &lambda_mm_inv * lambda_km.transpose();
        let prior_gradient = g_k - &lambda_km * &lambda_mm_inv * g_m;

        if self.symmetrize {
            prior_information = 0.5 * (&prior_information + prior_information.transpose());
        }

        let (sqrt_information, offset, numeric_rank) =
            self.factor_information(&prior_information, &prior_gradient)?;

        // A kept variable that is already frozen keeps its first estimate as
        // the new prior's linearization point; recording the current value
        // instead would move the "first" estimate every marginalization and
        // undo the consistency first-estimate Jacobians exist for.
        let linearization_point: Vec<DVector<f64>> = kept
            .iter()
            .map(|key| {
                let frozen = match problem.jacobian_evaluation() {
                    JacobianEvaluation::FirstEstimate => problem
                        .variables()
                        .get(*key)
                        .and_then(|variable| variable.linearization_point())
                        .map(DVector::from_column_slice),
                    JacobianEvaluation::CurrentEstimate => None,
                };
                frozen.unwrap_or_else(|| {
                    problem
                        .variable_params(*key)
                        .map(DVector::from_column_slice)
                        .unwrap_or_else(|| DVector::zeros(0))
                })
            })
            .collect();
        let manifolds = kept
            .iter()
            .map(|key| {
                problem
                    .manifold_type(*key)
                    .ok_or_else(|| MarginalizationError::UnknownVariable { key: *key }.log())
            })
            .collect::<MarginalizationResult<Vec<_>>>()?;

        // The quadratic above is expanded at the **current** estimate — its
        // residuals were evaluated there — while a frozen block's prior is
        // anchored at its first estimate `x₀`. Measured from `x₀`, the
        // minimizer `Δ = −Λ⁺g` of the current-point expansion sits at
        // `d − Λ⁺g` with `d = x_current ⊟ x₀`, so the offset carries `d`. It is
        // zero for every block whose `x₀` is its current value.
        let mut offset = offset;
        let mut row = 0usize;
        let first_estimate = matches!(
            problem.jacobian_evaluation(),
            JacobianEvaluation::FirstEstimate
        );
        for (index, key) in kept.iter().enumerate().filter(|_| first_estimate) {
            let (Some(manifold), Some(x0), Some(&dim)) = (
                manifolds.get(index),
                linearization_point.get(index),
                dims.get(index),
            ) else {
                continue;
            };
            if let Some(current) = problem.variable_params(*key) {
                let mut shift = vec![0.0; dim];
                block_local_log(*manifold, x0.as_slice())(current, &mut shift);
                for (offset_row, value) in shift.iter().enumerate() {
                    if let Some(slot) = offset.get_mut(row + offset_row) {
                        *slot += value;
                    }
                }
            }
            row += dim;
        }

        Ok(Marginal {
            kept,
            dims,
            information: prior_information,
            gradient: prior_gradient,
            sqrt_information,
            offset,
            linearization_point,
            manifolds,
            rank: numeric_rank,
            absorbed,
        })
    }

    /// Compute the marginal, remove what it absorbed, and register the prior.
    ///
    /// Everything is computed before anything is mutated, so a failure leaves
    /// `problem` untouched.
    ///
    /// # Errors
    ///
    /// See [`MarginalizationError`].
    pub fn apply(
        &self,
        problem: &mut Problem,
        marginalized: &[VarKey],
    ) -> MarginalizationResult<AppliedMarginal> {
        let marginal = self.compute(problem, marginalized)?;
        let rank = marginal.rank;
        let dim = marginal.dim();
        let absorbed = marginal.absorbed.clone();

        let (keys, prior) = marginal.into_factor()?;
        // Pre-validate factor registration before mutating `problem` so any
        // rejection leaves the problem completely untouched.
        problem.validate_residual_block_args(
            &keys,
            &prior,
            &crate::core::noise::NoiseModel::null(),
        )?;

        // Deduplicate `marginalized` so repeated keys do not fail mid-removal.
        let mut removed_set: HashSet<VarKey> = HashSet::with_capacity(marginalized.len());
        let removed_blocks = problem.remove_residual_blocks(&absorbed);
        for key in marginalized {
            if removed_set.insert(*key) {
                problem.try_remove_variable(*key)?;
            }
        }
        let prior_key = problem.add_residual_block(&keys, Box::new(prior), None)?;

        Ok(AppliedMarginal {
            prior: prior_key,
            kept: keys,
            rank,
            dim,
            removed_blocks,
        })
    }

    /// `S` with `SᵀS = Λ_p`, the offset `b = −Λ_p⁺g_p`, and the numeric rank.
    fn factor_information(
        &self,
        information: &DMatrix<f64>,
        gradient: &DVector<f64>,
    ) -> MarginalizationResult<(DMatrix<f64>, DVector<f64>, usize)> {
        let dim = information.nrows();
        match self.sqrt_information {
            SqrtInformation::Cholesky => {
                let Some(chol) = information.clone().cholesky() else {
                    return Err(MarginalizationError::RankDeficient { rank: 0, dim }.log());
                };
                let sqrt = chol.l().transpose();
                let offset = -chol.solve(gradient);
                Ok((sqrt, offset, dim))
            }
            SqrtInformation::Eigen { rank_tolerance } => {
                let eigen = SymmetricEigen::new(information.clone());
                let max = eigen
                    .eigenvalues
                    .iter()
                    .fold(0.0f64, |acc, v| acc.max(v.abs()));
                let floor = rank_tolerance * max;

                let mut sqrt_diagonal = DVector::zeros(dim);
                let mut inverse_diagonal = DVector::zeros(dim);
                let mut rank = 0usize;
                for (index, value) in eigen.eigenvalues.iter().enumerate() {
                    if *value > floor && *value > 0.0 {
                        sqrt_diagonal[index] = value.sqrt();
                        inverse_diagonal[index] = 1.0 / value;
                        rank += 1;
                    }
                }

                // S = diag(√λ)·Vᵀ, square, with a zero row per clamped
                // direction — `MarginalPriorFactor::new` requires a square
                // `sqrt_info`, so a thin S is not an option.
                let vt = eigen.eigenvectors.transpose();
                let sqrt = DMatrix::from_diagonal(&sqrt_diagonal) * &vt;
                let pseudo = &eigen.eigenvectors * DMatrix::from_diagonal(&inverse_diagonal) * &vt;
                let offset = -(pseudo * gradient);
                Ok((sqrt, offset, rank))
            }
        }
    }
}

/// Moore–Penrose pseudo-inverse of a symmetric matrix, clamping small
/// eigenvalues to zero. `None` when every eigenvalue is clamped.
fn pseudo_inverse(matrix: &DMatrix<f64>, relative_tolerance: f64) -> Option<DMatrix<f64>> {
    if matrix.nrows() == 0 {
        return Some(DMatrix::zeros(0, 0));
    }
    let eigen = SymmetricEigen::new(matrix.clone());
    let max = eigen
        .eigenvalues
        .iter()
        .fold(0.0f64, |acc, v| acc.max(v.abs()));
    if max <= 0.0 {
        return None;
    }
    let floor = relative_tolerance * max;
    let mut inverse = DVector::zeros(eigen.eigenvalues.len());
    let mut rank = 0usize;
    for (index, value) in eigen.eigenvalues.iter().enumerate() {
        if value.abs() > floor {
            inverse[index] = 1.0 / value;
            rank += 1;
        }
    }
    if rank == 0 {
        return None;
    }
    Some(&eigen.eigenvectors * DMatrix::from_diagonal(&inverse) * eigen.eigenvectors.transpose())
}

/// The Gaussian left behind by eliminating a set of variables.
///
/// `Clone` because a sliding window that rebuilds its `Problem` every step has
/// to re-register the same prior each time. [`Self::to_factor`] does that
/// without consuming the marginal; [`Self::into_factor`] is the one-shot form.
#[derive(Clone)]
pub struct Marginal {
    /// Kept variables, in the order the prior's blocks must be registered.
    pub kept: Vec<VarKey>,
    /// Tangent dimension of each kept block, parallel to [`Self::kept`].
    pub dims: Vec<usize>,
    /// `Λ_p = Λ_kk − Λ_km·Λ_mm⁻¹·Λ_mk`, symmetric positive semi-definite.
    pub information: DMatrix<f64>,
    /// `g_p = g_k − Λ_km·Λ_mm⁻¹·g_m`, with `g = Jᵀr` — the *positive* gradient.
    pub gradient: DVector<f64>,
    /// `S` with `SᵀS = Λ_p`. Square; unobservable directions are zero rows.
    pub sqrt_information: DMatrix<f64>,
    /// `b = −Λ_p⁺·g_p`, the prior's minimizer in the tangent space of `x₀`.
    pub offset: DVector<f64>,
    /// Ambient parameters of each kept block at the linearization point.
    pub linearization_point: Vec<DVector<f64>>,
    /// Manifold of each kept block, parallel to [`Self::kept`].
    pub manifolds: Vec<ManifoldType>,
    /// Numeric rank of `Λ_p`; equals `dim()` for a fully determined marginal.
    pub rank: usize,
    /// The residual blocks this marginal absorbed.
    pub absorbed: Vec<FactorKey>,
}

impl Marginal {
    /// Total kept tangent dimension.
    pub fn dim(&self) -> usize {
        self.dims.iter().sum()
    }

    /// Dimension of the unobservable subspace.
    pub fn nullity(&self) -> usize {
        self.dim().saturating_sub(self.rank)
    }

    /// Build the prior without consuming the marginal.
    ///
    /// The returned keys are [`Self::kept`], in order. **The factor addresses
    /// its blocks positionally** — the `i`-th key maps to `dims[i]`, to that
    /// slice of `S`, and to `params[i]` inside the local-log closure — so a
    /// caller whose `Problem` has been rebuilt since may substitute its own
    /// keys, provided it keeps the order. The `VarKey`s returned here are then
    /// stale and must not be used against the new problem.
    ///
    /// # Errors
    ///
    /// [`MarginalizationError::Factor`] if the factor rejects the dimensions.
    pub fn to_factor(&self) -> MarginalizationResult<(Vec<VarKey>, MarginalPriorFactor)> {
        let factor = prior_factor(
            &self.manifolds,
            &self.linearization_point,
            self.dims.clone(),
            self.sqrt_information.clone(),
            self.offset.clone(),
        )?;
        Ok((self.kept.clone(), factor))
    }

    /// The prior as a [`MarginalPriorFactorT`], for a marginal whose kept
    /// blocks all live on `G`. The returned keys are [`Self::kept`], in order,
    /// with the positional caveat documented on [`Self::to_factor`].
    ///
    /// # Errors
    ///
    /// [`MarginalizationError::GroupMismatch`] if a kept block is not on `G`, or
    /// [`MarginalizationError::Factor`] if the
    /// factor rejects the dimensions.
    pub fn to_typed_factor<G: LieGroup>(
        &self,
    ) -> MarginalizationResult<(Vec<VarKey>, MarginalPriorFactorT<G>)> {
        let wanted = ManifoldType::from_name(G::NAME);
        if let Some(other) = self.manifolds.iter().find(|m| Some(**m) != wanted) {
            return Err(MarginalizationError::GroupMismatch {
                group: G::NAME,
                found: *other,
            }
            .log());
        }
        let anchors = self
            .linearization_point
            .iter()
            .map(|x0| G::from_param_slice(x0.as_slice()))
            .collect();
        let factor =
            MarginalPriorFactorT::new(anchors, self.sqrt_information.clone(), self.offset.clone())?;
        Ok((self.kept.clone(), factor))
    }

    /// Build the prior. The returned keys are [`Self::kept`], in order, with
    /// the positional caveat documented on [`Self::to_factor`].
    ///
    /// # Errors
    ///
    /// [`MarginalizationError::Factor`] if the factor rejects the dimensions.
    pub fn into_factor(self) -> MarginalizationResult<(Vec<VarKey>, MarginalPriorFactor)> {
        let factor = prior_factor(
            &self.manifolds,
            &self.linearization_point,
            self.dims,
            self.sqrt_information,
            self.offset,
        )?;
        Ok((self.kept, factor))
    }
}

/// The prior factor of a marginal, from only the parts the factor keeps: the
/// information, gradient and absorbed blocks are never copied.
fn prior_factor(
    manifolds: &[ManifoldType],
    linearization_point: &[DVector<f64>],
    dims: Vec<usize>,
    sqrt_information: DMatrix<f64>,
    offset: DVector<f64>,
) -> MarginalizationResult<MarginalPriorFactor> {
    let logs: Vec<BlockLog> = manifolds
        .iter()
        .zip(linearization_point.iter())
        .map(|(manifold, x0)| block_local_log(*manifold, x0.as_slice()))
        .collect();
    let block_dims = dims.clone();

    let local_log: LocalLogFn = Box::new(move |params, out| {
        let mut offset = 0usize;
        for ((log, dim), param) in logs.iter().zip(block_dims.iter()).zip(params.iter()) {
            let end = (offset + dim).min(out.len());
            if offset < end {
                log(param, &mut out[offset..end]);
            }
            offset += dim;
        }
    });

    Ok(MarginalPriorFactor::new(
        dims,
        sqrt_information,
        offset,
        local_log,
    )?)
}

/// What [`Marginalizer::apply`] did.
#[derive(Debug, Clone)]
pub struct AppliedMarginal {
    /// The registered prior.
    pub prior: FactorKey,
    /// The variables it constrains.
    pub kept: Vec<VarKey>,
    /// Numeric rank of the marginal information.
    pub rank: usize,
    /// Total kept tangent dimension.
    pub dim: usize,
    /// How many residual blocks were absorbed and removed.
    pub removed_blocks: usize,
}

/// `θ = x ⊟ x₀` for one block.
type BlockLog = Box<dyn Fn(&[f64], &mut [f64]) + Send + Sync>;

/// Build the local-tangent closure for one manifold at a frozen `x₀`.
///
/// `MarginalPriorFactor` is manifold-agnostic by design, so the `⊟` it needs is
/// supplied from here, where the variable's type is known.
fn block_local_log(manifold: ManifoldType, x0: &[f64]) -> BlockLog {
    macro_rules! log_for {
        ($group:ty) => {{
            let anchor = <$group>::from_param_slice(x0);
            Box::new(move |params: &[f64], out: &mut [f64]| {
                let tangent = <$group>::from_param_slice(params).right_minus(&anchor, None, None);
                let slice = tangent.as_slice();
                let n = slice.len().min(out.len());
                out[..n].copy_from_slice(&slice[..n]);
            })
        }};
    }

    match manifold {
        ManifoldType::RN => log_for!(rn::Rn),
        ManifoldType::SO2 => log_for!(so2::SO2),
        ManifoldType::SO3 => log_for!(so3::SO3),
        ManifoldType::SE2 => log_for!(se2::SE2),
        ManifoldType::SE3 => log_for!(se3::SE3),
        ManifoldType::SE23 => log_for!(se23::SE23),
        ManifoldType::SGal3 => log_for!(sgal3::SGal3),
        ManifoldType::Sim3 => log_for!(sim3::Sim3),
    }
}

/// Why a marginalization could not be computed.
///
/// Built and logged once where the condition is found; the wrapped module
/// errors were logged by their own origin.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum MarginalizationError {
    /// No variables were requested.
    #[error("nothing to marginalize")]
    EmptyRequest,

    /// A requested key is not in the problem.
    #[error("unknown variable key {key:?}")]
    UnknownVariable { key: VarKey },

    /// A requested variable participates in no residual block.
    #[error("variable {key:?} appears in no residual block; drop it instead of marginalizing it")]
    Unobserved { key: VarKey },

    /// Every absorbed block touches only marginalized variables.
    #[error(
        "marginalizing {key:?} would leave no retained variable; the absorbed factors touch \
         nothing else, so there is nothing to summarize"
    )]
    NoKeptVariables { key: VarKey },

    /// `Λ_mm` is singular, which is a modelling error rather than a gauge
    /// freedom: a marginalized variable nothing observes, or observations that
    /// are degenerate. Drop the variable and its factors instead.
    #[error(
        "the {dof}-DOF eliminated block is singular; a marginalized variable is unobserved or \
         its observations are degenerate"
    )]
    SingularEliminatedBlock { dof: usize },

    /// `Λ_p` is rank deficient and [`SqrtInformation::Cholesky`] was requested.
    #[error(
        "the marginal information is rank deficient ({rank} of {dim}); use \
         SqrtInformation::Eigen to keep the null space"
    )]
    RankDeficient {
        /// Numeric rank.
        rank: usize,
        /// Total dimension.
        dim: usize,
    },

    /// A typed prior asked for a group that a kept block is not on.
    #[error("a kept block is on {found:?}, but the typed prior is for {group}")]
    GroupMismatch {
        group: &'static str,
        found: ManifoldType,
    },

    /// The prior factor rejected its dimensions.
    #[error("marginal prior rejected")]
    Factor(#[from] FactorError),

    /// A block could not be linearized.
    #[error("failed to linearize the absorbed blocks")]
    Linearization(#[from] LinearizerError),

    /// The problem rejected a mutation.
    #[error("the problem rejected the marginal")]
    Core(#[from] CoreError),
}

/// Result alias for this module.
pub type MarginalizationResult<T> = Result<T, MarginalizationError>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::CoreResult;
    use crate::core::noise::NoiseModel;
    use crate::factors::Factor;
    use crate::factors::pose::{BetweenFactor, EuclideanPriorFactor};
    use crate::linalg::JacobianMode;
    use crate::optimizer::levenberg_marquardt::LevenbergMarquardt;
    use apex_manifolds::rn::Rn;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn rn(values: &[f64]) -> DVector<f64> {
        DVector::from_column_slice(values)
    }

    fn solver() -> LevenbergMarquardt {
        LevenbergMarquardt::with_config(
            crate::optimizer::levenberg_marquardt::LevenbergMarquardtConfig::new()
                .with_max_iterations(200)
                .with_cost_tolerance(1e-16)
                .with_parameter_tolerance(1e-14)
                .with_gradient_tolerance(1e-16),
        )
    }

    /// A three-node chain of `Rn(2)` variables. Everything is linear, so the
    /// marginal is *exact* and equivalence can be asserted to solver tolerance
    /// rather than to a fudge factor.
    fn linear_chain(start: [f64; 3]) -> CoreResult<(Problem, Vec<VarKey>, Vec<FactorKey>)> {
        let mut problem = Problem::new(JacobianMode::Sparse);
        let keys: Vec<VarKey> = start
            .iter()
            .map(|x| problem.add_variable(ManifoldType::RN, rn(&[*x, 0.0])))
            .collect();

        let mut blocks = vec![problem.add_residual_block_with_noise(
            &[keys[0]],
            Box::new(EuclideanPriorFactor::new(rn(&[0.0, 0.0]))),
            None,
            NoiseModel::from_sigmas(&[0.1, 0.1])?,
        )?];
        for pair in keys.windows(2) {
            blocks.push(problem.add_residual_block_with_noise(
                &[pair[0], pair[1]],
                Box::new(BetweenFactor::new(Rn::from_vec(vec![1.0, 0.0]))),
                None,
                NoiseModel::from_sigmas(&[0.05, 0.05])?,
            )?);
        }
        Ok((problem, keys, blocks))
    }

    fn value(problem: &Problem, key: VarKey) -> Vec<f64> {
        problem.variable_params(key).unwrap_or(&[]).to_vec()
    }

    #[test]
    fn absorbed_blocks_are_exactly_the_incident_ones() -> TestResult {
        let (problem, keys, _blocks) = linear_chain([0.0, 1.0, 2.0])?;
        let marginal = Marginalizer::new().compute(&problem, &[keys[0]])?;
        // The prior on x0 and the x0-x1 edge; the x1-x2 edge stays.
        assert_eq!(marginal.absorbed.len(), 2);
        assert_eq!(marginal.kept, vec![keys[1]]);
        assert_eq!(marginal.dims, vec![2]);
        Ok(())
    }

    #[test]
    fn sqrt_information_squares_back_to_lambda() -> TestResult {
        let (problem, keys, _blocks) = linear_chain([0.3, 1.4, 2.1])?;
        let marginal = Marginalizer::new().compute(&problem, &[keys[0]])?;
        let reconstructed = marginal.sqrt_information.transpose() * &marginal.sqrt_information;
        let error = (&reconstructed - &marginal.information).norm();
        assert!(error < 1e-9, "SᵀS != Λ_p, error {error:.3e}");
        Ok(())
    }

    /// The sign trap. `g = Jᵀr` is positive and the solved system is
    /// `H·δ = −g`, so `b = −Λ⁺g`. Flipped, the prior's minimizer sits `2b`
    /// away — and `b` is far from zero here precisely so that shows up.
    #[test]
    fn offset_sign_reproduces_the_conditional_minimizer() -> TestResult {
        // Linearized away from the optimum, so b is large.
        let (problem, keys, _blocks) = linear_chain([2.0, 5.0, 9.0])?;
        let marginal = Marginalizer::new().compute(&problem, &[keys[0]])?;

        assert!(
            marginal.offset.norm() > 0.1,
            "b is ~zero ({:.3e}); this test would pass with either sign",
            marginal.offset.norm()
        );

        // The prior's minimizer is x0 ⊞ b. For Rn that is x0 + b, and it must
        // equal the value x1 takes when x0 is optimized out.
        let x1 = value(&problem, keys[1]);
        let predicted = x1[0] + marginal.offset[0];

        let mut full = problem;
        let result = solver().optimize(&mut full)?;
        let solved_x1 = result.parameters[keys[1]].as_param_slice()[0];

        assert!(
            (predicted - solved_x1).abs() < 1e-6,
            "prior minimizer {predicted:.6} != conditional optimum {solved_x1:.6}; \
             a flipped sign would land near {:.6}",
            x1[0] - marginal.offset[0]
        );
        Ok(())
    }

    /// First-estimate Jacobians: a kept variable already frozen at `x₀` keeps
    /// `x₀` as the new prior's linearization point, and the offset is shifted
    /// so the prior's minimizer — measured from `x₀` — is still the
    /// conditional optimum. The model is linear, so the frozen Jacobians equal
    /// the current ones and only the bookkeeping is under test.
    #[test]
    fn a_frozen_kept_variable_keeps_its_first_estimate() -> TestResult {
        let (mut problem, keys, _blocks) = linear_chain([2.0, 5.0, 9.0])?;
        let first_estimate = [4.2, 0.3];
        problem.set_linearization_point(keys[1], &first_estimate)?;
        problem.set_jacobian_evaluation(JacobianEvaluation::FirstEstimate);
        let marginal = Marginalizer::new().compute(&problem, &[keys[0]])?;

        let recorded = marginal.linearization_point.first().ok_or("no block")?;
        assert_eq!(recorded.as_slice(), &first_estimate);

        let predicted = first_estimate[0] + marginal.offset[0];
        let mut full = problem;
        full.set_jacobian_evaluation(JacobianEvaluation::CurrentEstimate);
        let result = solver().optimize(&mut full)?;
        let solved_x1 = result.parameters[keys[1]].as_param_slice()[0];
        assert!(
            (predicted - solved_x1).abs() < 1e-6,
            "prior minimizer {predicted:.6} != conditional optimum {solved_x1:.6}"
        );
        Ok(())
    }

    /// The acceptance test: a marginalized problem reproduces the full
    /// solution. Exact, because the model is linear.
    #[test]
    fn marginalization_reproduces_the_full_solution() -> TestResult {
        let (mut full, keys, _blocks) = linear_chain([2.0, 5.0, 9.0])?;
        let expected = solver().optimize(&mut full)?;
        let x1_full = expected.parameters[keys[1]].as_param_slice()[0];
        let x2_full = expected.parameters[keys[2]].as_param_slice()[0];

        let (mut reduced, keys, _blocks) = linear_chain([2.0, 5.0, 9.0])?;
        let applied = Marginalizer::new().apply(&mut reduced, &[keys[0]])?;
        assert_eq!(applied.removed_blocks, 2);
        assert_eq!(reduced.num_variables(), 2, "x0 should be gone");

        // Start the reduced problem somewhere else entirely, so the answer
        // comes from the prior rather than from where it was left.
        reduced.set_variable_params(keys[1], &[-4.0, 0.0])?;
        reduced.set_variable_params(keys[2], &[7.5, 0.0])?;
        let got = solver().optimize(&mut reduced)?;

        let x1 = got.parameters[keys[1]].as_param_slice()[0];
        let x2 = got.parameters[keys[2]].as_param_slice()[0];
        assert!(
            (x1 - x1_full).abs() < 1e-6 && (x2 - x2_full).abs() < 1e-6,
            "reduced ({x1:.6}, {x2:.6}) != full ({x1_full:.6}, {x2_full:.6})"
        );
        Ok(())
    }

    /// The typed prior is the boxed one without the closure: same residual,
    /// same Jacobian, and it reproduces the full solution when used in place
    /// of the boxed prior.
    #[test]
    fn the_typed_prior_matches_the_boxed_prior_and_the_full_solution() -> TestResult {
        let (mut full, keys, _blocks) = linear_chain([2.0, 5.0, 9.0])?;
        let expected = solver().optimize(&mut full)?;
        let x1_full = expected.parameters[keys[1]].as_param_slice()[0];

        let (mut reduced, keys, _blocks) = linear_chain([2.0, 5.0, 9.0])?;
        let marginal = Marginalizer::new().compute(&reduced, &[keys[0]])?;
        let (_, boxed) = marginal.to_factor()?;
        let (kept, typed) = marginal.to_typed_factor::<Rn>()?;

        let probe = [vec![0.7, -0.2], vec![1.9, 0.4]];
        let params: Vec<&[f64]> = probe.iter().map(Vec::as_slice).collect();
        let rows = boxed.residual_dim();
        let (mut r_boxed, mut r_typed) = (vec![0.0; rows], vec![0.0; rows]);
        let cols = boxed.jacobian_shape().1;
        let (mut j_boxed, mut j_typed) = (vec![0.0; rows * cols], vec![0.0; rows * cols]);
        boxed.linearize(
            &params,
            &mut r_boxed,
            Some(faer::mat::MatMut::from_column_major_slice_mut(
                &mut j_boxed,
                rows,
                cols,
            )),
        );
        typed.linearize(
            &params,
            &mut r_typed,
            Some(faer::mat::MatMut::from_column_major_slice_mut(
                &mut j_typed,
                rows,
                cols,
            )),
        );
        assert_eq!(r_boxed, r_typed);
        assert_eq!(j_boxed, j_typed);

        let removed = marginal.absorbed.clone();
        reduced.remove_residual_blocks(&removed);
        reduced.try_remove_variable(keys[0])?;
        reduced.add_residual_block(&kept, Box::new(typed), None)?;
        reduced.set_variable_params(keys[1], &[-4.0, 0.0])?;
        reduced.set_variable_params(keys[2], &[7.5, 0.0])?;
        let got = solver().optimize(&mut reduced)?;
        let x1 = got.parameters[keys[1]].as_param_slice()[0];
        assert!((x1 - x1_full).abs() < 1e-6, "{x1} != {x1_full}");
        Ok(())
    }

    #[test]
    fn a_typed_prior_for_the_wrong_group_is_rejected() -> TestResult {
        let (problem, keys, _blocks) = linear_chain([0.0, 1.0, 2.0])?;
        let marginal = Marginalizer::new().compute(&problem, &[keys[0]])?;
        let Err(err) = marginal.to_typed_factor::<apex_manifolds::se3::SE3>() else {
            return Err("a prior for the wrong group must be rejected".into());
        };
        assert!(
            matches!(
                err,
                MarginalizationError::GroupMismatch {
                    group: "SE3",
                    found: ManifoldType::RN
                }
            ),
            "{err}"
        );
        Ok(())
    }

    #[test]
    fn a_factor_error_keeps_the_marginalization_context() {
        use crate::error::ErrorChainExt;
        let error = MarginalizationError::from(FactorError::DimensionMismatch {
            factor: "MarginalPriorFactor",
            what: "offset",
            expected: 6,
            actual: 3,
        });
        assert_eq!(
            error.chain_compact(),
            "marginal prior rejected → MarginalPriorFactor: offset has 3 entries, expected 6"
        );
    }

    /// A variable held only by a *relative* edge carries no absolute
    /// information, so eliminating it leaves `Λ_p = 0` — nullity equal to the
    /// full dimension.
    ///
    /// This is the gauge case in its purest form, and it is the one that breaks
    /// a Cholesky square root. The eigen route must record it as zero rows in a
    /// square `S`, not fail and not fabricate information in the free
    /// directions; regularizing `Λ_p` to make Cholesky work would manufacture
    /// exactly the information this is protecting.
    #[test]
    fn a_relative_only_constraint_leaves_no_absolute_information() -> TestResult {
        let mut problem = Problem::new(JacobianMode::Sparse);
        let keys: Vec<VarKey> = [0.0, 1.0, 2.0]
            .iter()
            .map(|x| problem.add_variable(ManifoldType::RN, rn(&[*x, 0.0])))
            .collect();
        for pair in keys.windows(2) {
            problem.add_residual_block_with_noise(
                &[pair[0], pair[1]],
                Box::new(BetweenFactor::new(Rn::from_vec(vec![1.0, 0.0]))),
                None,
                NoiseModel::from_sigmas(&[0.05, 0.05]).unwrap_or_else(|e| panic!("{e}")),
            )?;
        }

        let marginal = Marginalizer::new().compute(&problem, &[keys[0]])?;
        assert_eq!(marginal.dim(), 2);
        assert_eq!(
            marginal.rank, 0,
            "a relative-only edge cannot localize the variable it leaves behind"
        );
        assert_eq!(marginal.nullity(), 2);

        // Square, finite, and identically zero — never NaN from dividing by a
        // clamped eigenvalue.
        assert_eq!(marginal.sqrt_information.nrows(), 2);
        assert_eq!(marginal.sqrt_information.ncols(), 2);
        assert!(
            marginal.sqrt_information.norm() < 1e-12,
            "expected an all-zero S, got norm {:.3e}",
            marginal.sqrt_information.norm()
        );
        assert!(
            marginal.offset.iter().all(|v| v.is_finite()),
            "the offset must not divide by a clamped eigenvalue"
        );
        Ok(())
    }

    #[test]
    fn cholesky_mode_rejects_a_rank_deficient_marginal() {
        let information = DMatrix::<f64>::zeros(3, 3);
        let marginalizer = Marginalizer::new().with_sqrt_information(SqrtInformation::Cholesky);
        let Err(MarginalizationError::RankDeficient { dim, .. }) =
            marginalizer.factor_information(&information, &DVector::zeros(3))
        else {
            panic!("expected RankDeficient on a zero information matrix");
        };
        assert_eq!(dim, 3);
    }

    #[test]
    fn an_empty_request_is_rejected() -> TestResult {
        let (problem, _keys, _blocks) = linear_chain([0.0, 1.0, 2.0])?;
        let Err(MarginalizationError::EmptyRequest) = Marginalizer::new().compute(&problem, &[])
        else {
            panic!("expected EmptyRequest");
        };
        Ok(())
    }

    #[test]
    fn an_unobserved_variable_is_named() -> TestResult {
        let (mut problem, _keys, _blocks) = linear_chain([0.0, 1.0, 2.0])?;
        let lonely = problem.add_variable(ManifoldType::RN, rn(&[9.0, 9.0]));
        let Err(MarginalizationError::Unobserved { key }) =
            Marginalizer::new().compute(&problem, &[lonely])
        else {
            panic!("expected Unobserved");
        };
        assert_eq!(key, lonely);
        Ok(())
    }

    /// Marginalizing everything the absorbed factors touch leaves nothing to
    /// summarize, and that is an error rather than an empty prior.
    #[test]
    fn marginalizing_the_whole_blanket_is_rejected() -> TestResult {
        let (problem, keys, _blocks) = linear_chain([0.0, 1.0, 2.0])?;
        let Err(MarginalizationError::NoKeptVariables { .. }) =
            Marginalizer::new().compute(&problem, &keys)
        else {
            panic!("expected NoKeptVariables");
        };
        Ok(())
    }

    /// A factor that couples an eliminated variable `x0` and a kept variable `x1`
    /// alongside a huge-gain fixed nuisance block `k` (like 16-DOF fixed
    /// `Fisheye624` distortion parameters on a stereo factor).
    struct NuisanceCouplingFactor {
        nuisance_gain: f64,
    }

    impl Factor for NuisanceCouplingFactor {
        fn linearize(
            &self,
            params: &[&[f64]],
            residual: &mut [f64],
            jacobian: Option<faer::mat::MatMut<'_, f64>>,
        ) {
            let [x0, x1, k] = params else { return };
            residual[0] = x1[0] - x0[0] + self.nuisance_gain * k[0];
            residual[1] = x1[1] - x0[1] + self.nuisance_gain * k[1];
            if let Some(mut jac) = jacobian {
                use faer::prelude::ReborrowMut;
                jac.rb_mut().fill(0.0);
                *jac.rb_mut().get_mut(0, 0) = -1.0;
                *jac.rb_mut().get_mut(1, 1) = -1.0;
                *jac.rb_mut().get_mut(0, 2) = 1.0;
                *jac.rb_mut().get_mut(1, 3) = 1.0;
                *jac.rb_mut().get_mut(0, 4) = self.nuisance_gain;
                *jac.rb_mut().get_mut(1, 5) = self.nuisance_gain;
            }
        }

        fn residual_dim(&self) -> usize {
            2
        }

        fn jacobian_shape(&self) -> (usize, usize) {
            (2, 6)
        }
    }

    /// Regression test for stereo marginalization: a fully-fixed variable
    /// (such as `SecondaryIntrinsics` when `do_secondary_intrinsics = false`)
    /// must not enter `marginal.kept` or inflate `λ_max` in `factor_information`,
    /// which otherwise clamps real kept eigenvalues to zero.
    #[test]
    fn fully_fixed_variables_are_excluded_from_kept_and_do_not_clamp_eigenvalues() -> TestResult {
        let mut problem = Problem::new(JacobianMode::Sparse);
        let x0 = problem.add_variable(ManifoldType::RN, rn(&[0.2, -0.1]));
        let x1 = problem.add_variable(ManifoldType::RN, rn(&[1.1, 0.3]));
        let fixed_k = problem.add_variable(ManifoldType::RN, rn(&[0.0, 0.0]));
        problem.fix_variable(fixed_k, 0)?;
        problem.fix_variable(fixed_k, 1)?;

        problem.add_residual_block_with_noise(
            &[x0],
            Box::new(EuclideanPriorFactor::new(rn(&[0.0, 0.0]))),
            None,
            NoiseModel::from_sigmas(&[1.0, 1.0])?,
        )?;
        // Huge nuisance Jacobian (1e6 => Λ_kk ~ 1e12, so 1e-9 * λ_max = 1e3 >> Λ_x1 ~ 0.5).
        problem.add_residual_block_with_noise(
            &[x0, x1, fixed_k],
            Box::new(NuisanceCouplingFactor { nuisance_gain: 1e6 }),
            None,
            NoiseModel::from_sigmas(&[1.0, 1.0])?,
        )?;

        let marginal = Marginalizer::new().compute(&problem, &[x0])?;
        assert_eq!(marginal.kept, vec![x1], "fixed variable must not be kept");
        assert_eq!(marginal.dims, vec![2]);
        assert_eq!(
            marginal.rank, 2,
            "real x1 information must not be clamped by fixed nuisance eigenvalues"
        );
        // Exact analytical Schur complement for two unit-sigma factors in series: Λ = 0.5 * I.
        assert!((marginal.information[(0, 0)] - 0.5).abs() < 1e-12);
        assert!((marginal.information[(1, 1)] - 0.5).abs() < 1e-12);
        Ok(())
    }

    /// A partially-fixed kept variable keeps its free DOFs intact and leaves
    /// exact zero information on its fixed coordinates.
    #[test]
    fn partially_fixed_kept_variable_zeros_only_fixed_columns() -> TestResult {
        let (mut problem, keys, _blocks) = linear_chain([0.0, 1.0, 2.0])?;
        problem.fix_variable(keys[1], 1)?;

        let marginal = Marginalizer::new().compute(&problem, &[keys[0]])?;
        assert_eq!(marginal.kept, vec![keys[1]]);
        assert_eq!(marginal.dims, vec![2]);
        assert_eq!(marginal.rank, 1);
        assert!(marginal.information[(0, 0)] > 0.0);
        assert_eq!(marginal.information[(1, 1)], 0.0);
        assert_eq!(marginal.information[(0, 1)], 0.0);
        assert_eq!(marginal.gradient[1], 0.0);
        Ok(())
    }

    #[test]
    fn apply_is_atomic_on_error_and_handles_duplicate_keys() -> TestResult {
        // 1. Failing apply leaves problem completely untouched.
        let (mut problem, keys, _blocks) = linear_chain([0.0, 1.0, 2.0])?;
        let block_count = problem.residual_blocks().len();
        let var_count = problem.variables().len();
        assert!(Marginalizer::new().apply(&mut problem, &keys).is_err());
        assert_eq!(problem.residual_blocks().len(), block_count);
        assert_eq!(problem.variables().len(), var_count);

        // 2. Duplicate key in `marginalized` succeeds without partial removal failure.
        let applied = Marginalizer::new()
            .with_sqrt_information(SqrtInformation::Cholesky)
            .apply(&mut problem, &[keys[0], keys[0]])?;
        assert_eq!(applied.kept, vec![keys[1]]);
        assert!(problem.variable(keys[0]).is_none());
        Ok(())
    }
}
