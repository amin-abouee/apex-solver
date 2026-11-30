//! Finite-difference check of a problem's Jacobians and gradient.
//!
//! An analytic Jacobian that disagrees with its residual makes Levenberg–Marquardt
//! stall far from a minimum: the gradient it builds from the Jacobian predicts a
//! decrease that no step, however small, delivers, so every trial is rejected and
//! the damping saturates while `|gradient|` stays large. This measures, per factor
//! type, how far each analytic Jacobian is from central differences of the same
//! factor's residual, and how far the gradient the solver forms (whitened and
//! robust-corrected) is from the derivative of the true robust cost.

use std::collections::BTreeMap;

use super::corrector::Corrector;
use super::problem::Problem;
use super::residual_block::ResidualBlock;
use super::variable::ManifoldVariable;
use faer::Mat;
use rayon::prelude::*;

/// The worst disagreement found for one factor type.
#[derive(Debug, Clone, PartialEq)]
pub struct JacobianCheck {
    /// The factor's type name.
    pub factor: &'static str,
    /// Blocks of this type in the problem.
    pub blocks: usize,
    /// Blocks checked.
    pub checked: usize,
    /// `‖J − J_fd‖_F / ‖J_fd‖_F` of the worst block, over free tangent columns.
    pub max_jacobian_error: f64,
    /// The median of the same over the blocks checked.
    pub median_jacobian_error: f64,
    /// `|g·d − D_fd| / (|g·d| + |D_fd|)` of the worst block: `g` the gradient the
    /// solver forms for the block, `D_fd` the central difference of the block's
    /// robust cost along a random free direction `d`.
    pub max_gradient_error: f64,
    /// The median of the same.
    pub median_gradient_error: f64,
}

impl Problem {
    /// Check up to `per_type` blocks of every factor type, with tangent step `step`.
    ///
    /// Blocks are drawn evenly over each type, so a check of a few hundred blocks
    /// covers the whole problem. Fixed tangent coordinates are skipped. A block
    /// whose residual or Jacobian is not finite is skipped too.
    #[must_use]
    pub fn check_jacobians(&self, per_type: usize, step: f64) -> Vec<JacobianCheck> {
        let mut by_type: BTreeMap<&'static str, Vec<&ResidualBlock>> = BTreeMap::new();
        for block in self.residual_blocks().values() {
            by_type
                .entry(block.factor.type_name())
                .or_default()
                .push(block);
        }
        let mut rng = Lcg(7);
        by_type
            .into_iter()
            .map(|(factor, blocks)| {
                let stride = (blocks.len() / per_type.max(1)).max(1);
                let mut jacobian_errors = Vec::new();
                let mut gradient_errors = Vec::new();
                for block in blocks.iter().step_by(stride).take(per_type) {
                    if let Some((jacobian, gradient)) = self.check_block(block, step, &mut rng) {
                        jacobian_errors.push(jacobian);
                        gradient_errors.push(gradient);
                    }
                }
                JacobianCheck {
                    factor,
                    blocks: blocks.len(),
                    checked: jacobian_errors.len(),
                    max_jacobian_error: jacobian_errors.iter().copied().fold(0.0, f64::max),
                    median_jacobian_error: median(&mut jacobian_errors),
                    max_gradient_error: gradient_errors.iter().copied().fold(0.0, f64::max),
                    median_gradient_error: median(&mut gradient_errors),
                }
            })
            .collect()
    }

    /// The Jacobian and gradient errors of one block, or `None` when it cannot be
    /// evaluated or has no free coordinate.
    fn check_block(&self, block: &ResidualBlock, step: f64, rng: &mut Lcg) -> Option<(f64, f64)> {
        let current: Vec<Box<dyn ManifoldVariable>> = block
            .variable_keys
            .iter()
            .map(|key| self.variables().get(*key).map(|v| v.clone_box()))
            .collect::<Option<_>>()?;
        let (rows, cols) = block.factor.jacobian_shape();
        let free: Vec<(usize, usize)> = current
            .iter()
            .zip(&block.variable_keys)
            .enumerate()
            .flat_map(|(index, (variable, key))| {
                // Held coordinates live on the problem until a solve copies
                // them onto its working variables.
                let fixed = self.fixed_indices(*key).cloned().unwrap_or_default();
                (0..variable.dof())
                    .filter(move |d| !fixed.contains(d))
                    .map(move |d| (index, d))
            })
            .collect();
        if free.is_empty() {
            return None;
        }
        let offsets: Vec<usize> = current
            .iter()
            .scan(0, |offset, v| {
                let at = *offset;
                *offset += v.dof();
                Some(at)
            })
            .collect();

        // Analytic Jacobian and residual at the current point.
        let mut residual = vec![0.0; rows];
        let mut jacobian = Mat::<f64>::zeros(rows, cols);
        {
            let slices: Vec<&[f64]> = current.iter().map(|v| v.as_param_slice()).collect();
            block
                .factor
                .linearize(&slices, &mut residual, Some(jacobian.as_mut()));
        }
        if residual.iter().any(|r| !r.is_finite()) {
            return None;
        }

        // Central differences of the raw residual, one free column at a time.
        let evaluate = |deltas: &[(usize, usize, f64)]| -> Vec<f64> {
            let mut moved: Vec<Box<dyn ManifoldVariable>> =
                current.iter().map(|v| v.clone_box()).collect();
            for &(index, d, h) in deltas {
                let mut tangent = vec![0.0; moved[index].dof()];
                tangent[d] = h;
                moved[index].apply_tangent_step(&tangent);
            }
            let slices: Vec<&[f64]> = moved.iter().map(|v| v.as_param_slice()).collect();
            let mut out = vec![0.0; rows];
            block.factor.linearize(&slices, &mut out, None);
            out
        };
        let (mut diff_sq, mut norm_sq) = (0.0, 0.0);
        for &(index, d) in &free {
            let plus = evaluate(&[(index, d, step)]);
            let minus = evaluate(&[(index, d, -step)]);
            let column = offsets[index] + d;
            for row in 0..rows {
                let numeric = (plus[row] - minus[row]) / (2.0 * step);
                let analytic = jacobian[(row, column)];
                diff_sq += (analytic - numeric).powi(2);
                norm_sq += numeric * numeric;
            }
        }
        let jacobian_error = diff_sq.sqrt() / norm_sq.sqrt().max(1e-12);

        // The solver's gradient for this block along a random free direction,
        // against the central difference of the robust cost.
        let direction: Vec<(usize, usize, f64)> = free
            .iter()
            .map(|&(index, d)| (index, d, rng.next_signed()))
            .collect();
        let cost = |r: Vec<f64>| -> f64 {
            let mut whitened = r;
            block.noise.whiten_residual(&mut whitened);
            let squared: f64 = whitened.iter().map(|x| x * x).sum();
            match &block.loss_func {
                Some(loss) => Corrector::new(loss.as_ref(), squared).robust_cost(),
                None => 0.5 * squared,
            }
        };
        let scaled = |sign: f64| -> Vec<(usize, usize, f64)> {
            direction
                .iter()
                .map(|&(index, d, value)| (index, d, sign * step * value))
                .collect()
        };
        let numeric = (cost(evaluate(&scaled(1.0))) - cost(evaluate(&scaled(-1.0)))) / (2.0 * step);
        // g·d = (∂cost/∂r)·(J d): whiten J d, then ρ'(s)·(S r)·(S J d).
        let mut whitened_r = residual.clone();
        block.noise.whiten_residual(&mut whitened_r);
        let mut jd = vec![0.0; rows];
        for &(index, d, value) in &direction {
            let column = offsets[index] + d;
            for (row, out) in jd.iter_mut().enumerate() {
                *out += jacobian[(row, column)] * value;
            }
        }
        let mut whitened_jd = jd;
        block.noise.whiten_residual(&mut whitened_jd);
        let squared: f64 = whitened_r.iter().map(|x| x * x).sum();
        let rho1 = block
            .loss_func
            .as_ref()
            .map_or(1.0, |loss| loss.evaluate(squared)[1]);
        let predicted: f64 = rho1
            * whitened_r
                .iter()
                .zip(&whitened_jd)
                .map(|(r, j)| r * j)
                .sum::<f64>();
        let gradient_error =
            (predicted - numeric).abs() / (predicted.abs() + numeric.abs()).max(1e-12);
        Some((jacobian_error, gradient_error))
    }
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// A small deterministic generator, so the check is reproducible without a
/// `rand` dependency.
struct Lcg(u64);

impl Lcg {
    /// The next value in `[-1, 1)`.
    fn next_signed(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // The top 53 bits as a fraction of 2^53.
        let unit = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        2.0 * unit - 1.0
    }
}

/// The robust cost and the block count of one factor type.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorTypeCost {
    /// The factor's type name.
    pub factor: &'static str,
    /// Blocks of this type.
    pub blocks: usize,
    /// Their summed robust cost `Σ 0.5·ρ(‖S·r‖²)`.
    pub cost: f64,
    /// Blocks whose whitened squared norm is above 9 (beyond 3 sigma).
    pub over_3_sigma: usize,
}

impl Problem {
    /// The cost of the current values split by factor type, to see which kind
    /// of measurement a solution pays for.
    #[must_use]
    pub fn cost_by_factor_type(&self) -> Vec<FactorTypeCost> {
        let mut by_type: BTreeMap<&'static str, FactorTypeCost> = BTreeMap::new();
        for block in self.residual_blocks().values() {
            let Some((squared, cost)) = self.block_cost(block) else {
                continue;
            };
            let entry = by_type
                .entry(block.factor.type_name())
                .or_insert_with(|| FactorTypeCost {
                    factor: block.factor.type_name(),
                    blocks: 0,
                    cost: 0.0,
                    over_3_sigma: 0,
                });
            entry.blocks += 1;
            if cost.is_finite() {
                entry.cost += cost;
            }
            if squared > 9.0 {
                entry.over_3_sigma += 1;
            }
        }
        by_type.into_values().collect()
    }

    /// The whitened squared norm `‖S·r‖²` of `block` at the current values and
    /// its robust cost `0.5·ρ(‖S·r‖²)`; `None` when one of its variables is
    /// not in the problem.
    ///
    /// One evaluation shared by [`Self::cost_by_factor_type`] and
    /// [`Self::cost_by_factor_type_grouped`], so the two splits cannot price a
    /// block differently.
    fn block_cost(&self, block: &ResidualBlock) -> Option<(f64, f64)> {
        let slices: Option<Vec<&[f64]>> = block
            .variable_keys
            .iter()
            .map(|key| self.variables().get(*key).map(|v| v.as_param_slice()))
            .collect();
        let slices = slices?;
        let mut residual = vec![0.0; block.factor.residual_dim()];
        block.factor.linearize(&slices, &mut residual, None);
        block.noise.whiten_residual(&mut residual);
        let squared: f64 = residual.iter().map(|x| x * x).sum();
        let cost = match &block.loss_func {
            Some(loss) => Corrector::new(loss.as_ref(), squared).robust_cost(),
            None => 0.5 * squared,
        };
        Some((squared, cost))
    }
}

/// The robust cost of one factor type within one group of blocks, from
/// [`Problem::cost_by_factor_type_grouped`].
#[derive(Debug, Clone, PartialEq)]
pub struct GroupedFactorCost {
    /// The group the caller assigned the blocks to; `None` is the global
    /// bucket, the blocks the grouping function returned `None` for.
    pub group: Option<u32>,
    /// The factor's type name.
    pub factor: &'static str,
    /// Blocks of this type in this group.
    pub blocks: usize,
    /// Their summed robust cost `Σ 0.5·ρ(‖S·r‖²)`, non-finite costs skipped,
    /// as in [`FactorTypeCost::cost`].
    pub cost: f64,
    /// Blocks whose whitened squared norm is above 9 (beyond 3 sigma).
    pub over_3_sigma: usize,
}

impl Problem {
    /// [`Self::cost_by_factor_type`] split further by a caller-defined group of
    /// each block, to see *where* (which stretch of a trajectory, say) a kind
    /// of measurement is paid for, not only how much.
    ///
    /// `group` maps a block's variable keys, in registration order, to its
    /// group; `None` puts the block in the global bucket (`group: None` in the
    /// output). Each block is priced exactly as [`Self::cost_by_factor_type`]
    /// prices it, so summing the entries of one factor type over all groups,
    /// the global bucket included, gives that type's entry there.
    ///
    /// The blocks are evaluated in parallel and accumulated in registration
    /// order, so the sums are deterministic. The output is sorted by group —
    /// the global bucket first — then by factor type name.
    #[must_use]
    pub fn cost_by_factor_type_grouped(
        &self,
        group: impl Fn(&[super::VarKey]) -> Option<u32> + Sync,
    ) -> Vec<GroupedFactorCost> {
        let blocks: Vec<&ResidualBlock> = self.residual_blocks().values().collect();
        let priced: Vec<Option<(Option<u32>, f64, f64)>> = blocks
            .par_iter()
            .map(|block| {
                self.block_cost(block)
                    .map(|(squared, cost)| (group(&block.variable_keys), squared, cost))
            })
            .collect();
        let mut by_group: BTreeMap<(Option<u32>, &'static str), GroupedFactorCost> =
            BTreeMap::new();
        for (block, priced) in blocks.iter().zip(priced) {
            let Some((group, squared, cost)) = priced else {
                continue;
            };
            let factor = block.factor.type_name();
            let entry = by_group
                .entry((group, factor))
                .or_insert_with(|| GroupedFactorCost {
                    group,
                    factor,
                    blocks: 0,
                    cost: 0.0,
                    over_3_sigma: 0,
                });
            entry.blocks += 1;
            if cost.is_finite() {
                entry.cost += cost;
            }
            if squared > 9.0 {
                entry.over_3_sigma += 1;
            }
        }
        by_group.into_values().collect()
    }
}

/// One factor type's share of the gradient the solver forms.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorTypeGradient {
    /// The factor's type name.
    pub factor: &'static str,
    /// Blocks of this type.
    pub blocks: usize,
    /// `‖Σ Jᵀ·ρ'·Sᵀ S r‖` of the type's blocks, over free tangent coordinates.
    pub gradient_norm: f64,
    /// The largest share of one variable in it.
    pub max_variable_gradient: f64,
    /// The tangent dimension of that variable.
    pub max_variable_dof: usize,
    /// Blocks whose whitened squared norm is above `1e6`: a penalty branch or
    /// a gross outlier.
    pub gross: usize,
}

/// A whitened squared norm above this is a penalty or a gross outlier.
const GROSS_SQUARED_NORM: f64 = 1.0e6;

impl Problem {
    /// The gradient at the current values split by factor type, to find which
    /// kind of measurement a stalled solve is pushed by.
    #[must_use]
    pub fn gradient_by_factor_type(&self) -> Vec<FactorTypeGradient> {
        struct Accumulator {
            blocks: usize,
            gross: usize,
            per_variable: std::collections::HashMap<super::VarKey, Vec<f64>>,
        }
        let mut by_type: BTreeMap<&'static str, Accumulator> = BTreeMap::new();
        for block in self.residual_blocks().values() {
            let current: Option<Vec<&Box<dyn ManifoldVariable>>> = block
                .variable_keys
                .iter()
                .map(|key| self.variables().get(*key))
                .collect();
            let Some(current) = current else {
                continue;
            };
            let (rows, cols) = block.factor.jacobian_shape();
            let mut residual = vec![0.0; rows];
            let mut jacobian = Mat::<f64>::zeros(rows, cols);
            {
                let slices: Vec<&[f64]> = current.iter().map(|v| v.as_param_slice()).collect();
                block
                    .factor
                    .linearize(&slices, &mut residual, Some(jacobian.as_mut()));
            }
            if residual.iter().any(|r| !r.is_finite()) {
                continue;
            }
            block.noise.whiten_residual(&mut residual);
            let squared: f64 = residual.iter().map(|x| x * x).sum();
            let rho1 = block
                .loss_func
                .as_ref()
                .map_or(1.0, |loss| loss.evaluate(squared)[1]);
            let entry = by_type
                .entry(block.factor.type_name())
                .or_insert_with(|| Accumulator {
                    blocks: 0,
                    gross: 0,
                    per_variable: std::collections::HashMap::new(),
                });
            entry.blocks += 1;
            if squared > GROSS_SQUARED_NORM {
                entry.gross += 1;
            }
            let mut offset = 0;
            for (variable, key) in current.iter().zip(&block.variable_keys) {
                let dof = variable.dof();
                let fixed = self.fixed_indices(*key).cloned().unwrap_or_default();
                let share = entry
                    .per_variable
                    .entry(*key)
                    .or_insert_with(|| vec![0.0; dof]);
                for (d, value) in share.iter_mut().enumerate() {
                    if fixed.contains(&d) {
                        continue;
                    }
                    let mut column: Vec<f64> =
                        (0..rows).map(|row| jacobian[(row, offset + d)]).collect();
                    block.noise.whiten_residual(&mut column);
                    *value += rho1
                        * column
                            .iter()
                            .zip(&residual)
                            .map(|(j, r)| j * r)
                            .sum::<f64>();
                }
                offset += dof;
            }
        }
        by_type
            .into_iter()
            .map(|(factor, entry)| {
                let mut total = 0.0;
                let mut max_variable_gradient = 0.0;
                let mut max_variable_dof = 0;
                for share in entry.per_variable.values() {
                    let squared: f64 = share.iter().map(|g| g * g).sum();
                    total += squared;
                    if squared.sqrt() > max_variable_gradient {
                        max_variable_gradient = squared.sqrt();
                        max_variable_dof = share.len();
                    }
                }
                FactorTypeGradient {
                    factor,
                    blocks: entry.blocks,
                    gradient_norm: total.sqrt(),
                    max_variable_gradient,
                    max_variable_dof,
                    gross: entry.gross,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factors::Factor;
    use crate::linalg::JacobianMode;
    use apex_manifolds::ManifoldType;
    use nalgebra::dvector;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// `r = x²` per coordinate, with the Jacobian right (`2x`) or wrong (`x`).
    struct Square {
        wrong: bool,
    }

    impl Factor for Square {
        fn linearize(
            &self,
            params: &[&[f64]],
            residual: &mut [f64],
            jacobian: Option<faer::mat::MatMut<'_, f64>>,
        ) {
            let x = params[0];
            residual[0] = x[0] * x[0];
            residual[1] = x[1] * x[1];
            if let Some(mut j) = jacobian {
                let k = if self.wrong { 1.0 } else { 2.0 };
                j[(0, 0)] = k * x[0];
                j[(0, 1)] = 0.0;
                j[(1, 0)] = 0.0;
                j[(1, 1)] = k * x[1];
            }
        }

        fn residual_dim(&self) -> usize {
            2
        }

        fn jacobian_shape(&self) -> (usize, usize) {
            (2, 2)
        }
    }

    #[test]
    fn a_wrong_jacobian_is_found_and_a_right_one_passes() -> TestResult {
        for wrong in [false, true] {
            let mut problem = Problem::new(JacobianMode::Sparse);
            let x = problem.add_variable(ManifoldType::RN, dvector![1.5, -0.7]);
            problem.add_residual_block(&[x], Box::new(Square { wrong }), None)?;
            let checks = problem.check_jacobians(10, 1e-6);
            let check = checks.first().ok_or("no factor type checked")?;
            assert_eq!(check.checked, 1);
            if wrong {
                assert!(check.max_jacobian_error > 0.4, "{check:?}");
                assert!(check.max_gradient_error > 0.2, "{check:?}");
            } else {
                assert!(check.max_jacobian_error < 1e-6, "{check:?}");
                assert!(check.max_gradient_error < 1e-6, "{check:?}");
            }
            let costs = problem.cost_by_factor_type();
            let cost = costs.first().ok_or("no cost")?;
            // 0.5 (1.5⁴ + 0.7⁴)
            assert!((cost.cost - 0.5 * (1.5f64.powi(4) + 0.7f64.powi(4))).abs() < 1e-12);
        }
        Ok(())
    }
}
