# Changelog

All notable changes to `apex-manifolds` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-04

### Breaking
- **Removed the `spline` module**, which has moved to the `apex-cv` crate.

### Added
- **Capability traits `HasRotation` and `HasTranslation3`** in `capability` (re-exported alongside
  `ActsOnPoints3`, `RigidPose`, `HasVelocity`, and `ConstDoF`), enabling factors to accept any
  manifold with a 3D rotation component (`SO3`, `SE3`, `SE23`, `Sim3`, `SGal3`) or 3D translation
  component (`SE3`, `SE23`, `Sim3`, `SGal3`). The rotation block of `HasRotation` starts at
  `ROTATION_OFFSET` (named apart from `HasVelocity::ROTATION_AT`, so both traits can bound one type).
- **`#[derive(Debug)]` on all Lie group and tangent structs** (`SO2`, `SO2Tangent`, `SE2`,
  `SE2Tangent`, `SO3`, `SO3Tangent`, `SE3`, `SE3Tangent`, `SE23`, `SE23Tangent`, `SGal3`,
  `SGal3Tangent`, `Sim3`, `Sim3Tangent`, `Rn`, `RnTangent`).

### Fixed
- **`SGal3Tangent::right_jacobian` / `left_jacobian`**: eliminated heap allocations and simplified
  `left_jacobian` via the identity `Jl(ξ) = Jr(-ξ)`.
- **`SE2::act` Jacobian wrt self**: fixed rotation column sign/components and set the bottom-right
  corner to `0.0`.
- **`SO2::act`**: now populates `jacobian_vector` (`R(θ)` embedded in 3D) when requested.
- **`Rn::normalize`**: now a true no-op on unconstrained Euclidean space (while `RnTangent::normalize`
  normalizes non-zero tangent vectors to unit norm).
- Deduplicated shared `so3_q_matrix` and `skew` helpers across `SO3`, `SE3`, `SE23`, `SGal3`, and
  `Sim3`, and unified `Sim3`'s regularized inverse helpers via `const N: usize`.

### Documentation
- Updated the `apex-manifolds` cookbook for `0.6.0` (`SGal3`, `SE2::act`/`SO2::act` Jacobians,
  `Rn::normalize`, capability traits `HasRotation`/`HasTranslation3`, and removal of `spline`).

## [0.5.0] - 2026-11-04

### Breaking
- **Hierarchical errors.** `ManifoldError` is now a root over `ElementError`, `TangentError`,
  `RnError` and `ManifoldTypeError` (all with typed fields, no `String`), in the new `error`
  module with the crate's own `ErrorLogging` / `ErrorChainExt`. `SO3::try_from_quaternion_wxyz`
  returns a `ManifoldResult` instead of an `Option`.
- **`SE23::from_components` and `SGal3::from_components` take one array** (`[f64; 9]` /
  `[f64; 10]`) instead of a long argument list.
- **Capability traits replace the runtime group whitelist.** `ActsOnPoints3`, `RigidPose`,
  `HasVelocity` and `ConstDoF` (module `capability`) say what a group can do, so generic code
  is bounded by a trait instead of matching on a fixed set of groups; `zero_jacobian_for` is
  added. The SE₂(3) twins are generic over `RigidPose`.

### Added
- **Checked constructors** for parameter slices, tangent slices, quaternions, axes and the
  Sim(3) scale (`try_from_axis_angle`, `Sim3::try_new` / `try_from_components` /
  `try_normalize`, ...), and fallible `Rn` operations (`try_compose`, `try_right_plus`,
  `try_right_minus`, `try_interp`, `try_act`) that report a dimension mismatch.
  `ManifoldType::try_from_name` reports an unknown name as an error.
- **`util::skew`**: the one public home of the skew-symmetric matrix, replacing three copies
  in the solver crates.

### Fixed
- **SGal(3) group law** (`compose`, `adjoint`, `exp`): the time–velocity coupling was
  backwards (`t1 + v1·s2` on translation, none on velocity is correct); `matrix()` follows.
  The `act` Jacobian's time column is twice the velocity.
- **No panics or NaN** in the tangent generators, `Rn` dimension mismatches, the SE(3)
  tangent `normalize` and the SE(2) Jacobian inverses.
- The Sim(3) and SGal(3) singular-Jacobian fallbacks are logged on the first hit and then
  on each power of ten, instead of on every call.

### Documentation
- Cookbook chapters *Capabilities* (the `ActsOnPoints3`, `RigidPose`, `HasVelocity` and `ConstDoF` traits) and
  *Errors and Checked Constructors* (the `ManifoldError` hierarchy and every `try_*` constructor).

## [0.4.0] - 2026-09-29

### Added
- **`SO3::slerp`** — spherical linear interpolation between two rotations.
- **`SO3::try_from_quaternion_wxyz`** — checked quaternion constructor that rejects
  non-finite or non-normalizable inputs instead of silently producing a broken rotation.
- **`ManifoldType::from_name`** — parse a manifold name (`"SE3"`, `"Sim3"`, …) back to its
  discriminant.
- **Test batteries**: one-parameter subgroup law tests for every manifold
  (`exp(aξ)∘exp(bξ) = exp((a+b)ξ)`) and a cross-group Jacobian identity suite.

### Fixed
- **SE(3) / SE₂(3) right Jacobians used the left convention**; both `right_jacobian*`
  families (and their inverses) are now consistent with the documented right-perturbation
  model.
- **SE(3) / SE₂(3) Q-block Jacobian coupling term** was wrong in the between/compose
  chains.
- **SGal(3) exponential is now the group exponential** — the old map dropped the
  time–velocity coupling (`ρ' = Jl(θ)·ρ + s·M(θ)·ν`), so `exp∘log ≠ id` and the subgroup
  law failed whenever `s·ν ≠ 0`. `log` inverts the corrected map exactly and the
  left/right Jacobians (and inverses) are its derivatives by definition.
- **SGal(3) adjoint** entries were stale relative to the corrected group law (ρ-row/ν-column
  sign, θ-column `ρ̂R` → `(ρ−tν)̂R`, s-column `−ν` → `+ν`); now verified against
  `Log(g∘exp(ξ)∘g⁻¹)`.
- **Sim(3) action, adjoint, and Jacobian differentials** were inconsistent with the group
  law; the scale-coupled `V` matrix and its inverse are corrected.
- **Sim(3) `right/left_jacobian_inv` and `V⁻¹` no longer silently fall back to identity**
  on singular inputs — they use a Tikhonov-regularized inverse and emit a `tracing::warn!`.
- **`SO3::log` returned the wrong sign near the negative-`w` identity** (small-angle branch
  returned `+s` for a rotation by `−s`).
- **`Rn` between-Jacobian was sized 3×3** regardless of the runtime dimension.
- **`left_plus`'s `jacobian_self`** in the cross-group Jacobian chain (F9).
- **`is_valid` now checks every state field for finiteness**, not just the rotation part.

### Deprecated
- **`Rn::DIM` / `Rn::DOF` / `Rn::REP_SIZE`** — `0` sentinels for a dynamic manifold, not
  dimensions. Use `is_dynamic()` / `tangent_dim()`.

## [0.3.0] - 2026-07-30

### Added
- **Cookbook** (`doc/cookbook`, mdBook + KaTeX) — a complete mathematical reference for every
  manifold and every operation defined in the crate: composition, inverse, exponential and
  logarithmic maps, adjoints, left/right Jacobians and their inverses, and the ⊞/⊟ retraction.
  - One chapter per group (SO(2), SO(3), SE(2), SE(3), SE₂(3), SGal(3), Sim(3), Rⁿ) on a
    unified template (Representation → Group Operations → Hat/Vee → Exp → Log → Adjoint →
    Jacobians → Plus/Minus → Example → References).
  - A shared **Conventions** page documenting notation, storage layout (w-first quaternions,
    `[ρ, θ]` twist order), the ⊞/⊟ operators, and the SO(3) Jacobians reused by the higher
    groups.
  - All formulas derived from the implementation (e.g. the Sim(3) scale-coupled V matrix).

### Notes
- No public API changes; this release adds documentation only.

## [0.2.0] - 2026-04-29

First release prepared for publishing to crates.io. This version promotes the crate from an
internal workspace dependency to a standalone publishable library, and consolidates all
improvements made since v0.1.0: three new higher-dimensional manifolds, coordinate convention
alignment, Jacobian correctness fixes, numerical stability improvements, and a complete unit
test suite.

### Added

- **`SE_2(3)`** (`se23` module) — Extended special Euclidean group encoding rotation,
  translation, and velocity (9 DOF, 10-scalar representation). Natural state manifold for
  IMU preintegration in visual-inertial odometry. Based on Barrau & Bonnabel (2017).

- **`SGal(3)`** (`sgal3` module) — Special Galilean group extending SE_2(3) with a scalar
  time parameter (10 DOF, 11-scalar representation). Used in inertial navigation systems
  where time is part of the optimization state.

- **`Sim(3)`** (`sim3` module) — Similarity transformation group extending SE(3) with a
  positive scale factor λ (7 DOF, 8-scalar representation). Group action is λRx + t.
  Intended for monocular SLAM and structure-from-motion where metric scale is unobservable.

- **`ManifoldType`** enum — variants `SE2`, `SE3`, `SO2`, `SO3`, `SE23`, `SGal3`, `Sim3`,
  `RN`; used by the solver to dispatch variable construction at graph-build time.

- **`RnTangent`** `From<DVector<f64>>` / `Into<DVector<f64>>` for ergonomic conversion
  between the Euclidean tangent type and nalgebra dynamic vectors.

- **Unit test suite** for all eight manifolds:
  - Identity, composition, inverse, and `between` correctness
  - Round-trip `exp ∘ log` and `log ∘ exp` consistency
  - Numerical Jacobian verification (finite-difference vs. analytic) for `plus`, `minus`,
    `compose`, `act`, and `inverse`
  - `ManifoldError` display, clone, and equality

### Changed

- **SO(3) quaternion convention** aligned to w-first (Hamilton) `[qw, qx, qy, qz]` —
  was previously inconsistent between construction and serialization paths.
- **SO(3) Jacobian inverse** numerical stability improved near θ = 0 and θ = π.
- **SE(3) Q-matrix** sign error in `right_minus` Jacobian block corrected.
- **Sim(3) Jacobian and V-matrix** computations refactored; safety docs added for the
  inverse Jacobian near degenerate scale values.
- **SGal(3) tangent space adjoint** representation fixed.
- Module `se_2_3` renamed to `se23` for naming consistency.
- Version bumped from `0.1.0` to `0.2.0` in `Cargo.toml`.
- Workspace `Cargo.toml` dependency updated to `apex-manifolds = "0.2.0"`.
- README updated with new manifold table, usage examples for SE_2(3) / SGal(3) / Sim(3),
  and additional academic references.

---

## [0.1.0] - 2026-01-30

Initial creation of the `apex-manifolds` crate as part of the `apex-solver` workspace
restructuring ([apex-solver v1.1.0](../../CHANGELOG.md#110---2026-02-21)). Extracted
from the monolithic `apex-solver` crate to be independently publishable and reusable by
downstream robotics and computer vision crates.

### Added

- **`LieGroup` trait** — core interface for all manifold types:
  - `identity()`, `random()`, `inverse()`, `compose()`, `log()`, `act()`
  - `plus()` / `minus()` (right perturbation, default)
  - `left_plus()` / `left_minus()` (left perturbation)
  - `between()`, `adjoint()`, `normalize()`, `is_valid()`
  - All operations accept optional `&mut JacobianMatrix` for analytic derivatives

- **`Tangent` trait** — Lie algebra operations:
  - `exp()`, `hat()`, `small_adj()`, `lie_bracket()`, `generator()`
  - `right_jacobian()`, `left_jacobian()`, `right_jacobian_inv()`, `left_jacobian_inv()`

- **`Interpolatable` trait** — `interp()` and `slerp()` for smooth manifold interpolation.

- **Five manifold implementations**:
  - **`SE3`** — 3D rigid transformations (6 DOF, quaternion + translation)
  - **`SO3`** — 3D rotations (3 DOF, unit quaternion)
  - **`SE2`** — 2D rigid transformations (3 DOF, angle + translation)
  - **`SO2`** — 2D rotations (1 DOF, unit complex number)
  - **`Rn`** — Euclidean vector space with dynamic dimension (n DOF)

- **`ManifoldError`** — structured error type: `InvalidTangentDimension`,
  `NumericalInstability`, `InvalidElement`, `DimensionMismatch`, `InvalidNumber`,
  `NormalizationFailed`.

- **`SMALL_ANGLE_THRESHOLD`** (1e-10) — guards Taylor series approximations in all
  trigonometric operations to prevent division-by-zero near θ = 0.

---

*For the top-level apex-solver workspace changelog see [../../CHANGELOG.md](../../CHANGELOG.md)*
