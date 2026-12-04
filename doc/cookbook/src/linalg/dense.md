# Dense Linear Solvers

A dense problem is one the solver can hold in a single matrix: a few hundred
unknowns, a handful of residual blocks, no structure worth exploiting. The
crate's dense path is deliberately simple — Cholesky, QR, and a dense Schur —
and this chapter is what each one assumes, what it costs, and when the
assembly mode itself is the wrong choice.

## 1. The dense path

`JacobianMode::Dense` builds the Jacobian as a `faer::Mat<f64>` in full. The
doc comment's guidance: "Best for small-to-medium problems (< ~500 DOF)". The
linear solvers available on it:

| Solver | Assumes | Notes |
|---|---|---|
| `DenseCholeskySolver` | $H = J^\top J$ is symmetric positive definite | fast path with retained scratch buffers and staged Hessian/gradient publishing; fails on semi-definite $H$ |
| `DenseQRSolver` | $H = J^\top J$ may be rank-deficient | forms normal equations $H = J^\top J$, then runs column-pivoted QR on $H$ |
| `ExplicitDenseSchur` | an eliminable subset exists | Ceres' `DENSE_SCHUR` equivalent |

## 2. Cholesky

The normal equations $H\delta = -g$ are symmetric by construction, so a
Cholesky factorization $H = LL^\top$ costs $\tfrac13 n^3$ flops and yields
$\delta = -L^{-T}L^{-1}g$. It requires $H$ to be positive definite, which a
least-squares problem's $H$ is only when the system is well determined.

`DenseCholeskySolver` retains its `factor`, `rhs`, and `scratch` (`MemBuffer`)
buffers across iterations of the same dimension, and provides
`solve_augmented_equation_ref` to return `&Mat<f64>` without allocating a fresh
step vector. Candidate normal matrices are assembled into `staged_hessian` and
`staged_gradient` first and swapped into `hessian` / `gradient` only after
factorization and solve succeed, so a failed trial step preserves the previously
published diagnostics.

A rank-deficient $H$ — a gauge freedom, a variable no residual observes —
makes the factorization fail. The dense path's answer is not to regularize
silently: it is to use the QR solver, or to fix the gauge.

## 3. QR

`DenseQRSolver` also forms the normal equations $H = J^\top J$ and
$g = J^\top \tilde{r}$, then factors $H$ (or $H + \lambda D$) with
column-pivoted QR (`col_piv_qr()`). Unlike Cholesky, column-pivoted QR handles
rank-deficient or singular $H$ without failing, at higher factorization cost;
it does still square the condition number by forming $H = J^\top J$.

## 4. Dense Schur

`ExplicitDenseSchur` eliminates the marked variables and solves the reduced
system densely. It is the dense counterpart of the sparse Schur of the next
chapter: same mathematics, same requirement that the eliminated block be
block-diagonal, but with no sparse machinery. Its use is for small problems
where the sparsity would not pay for itself.

## 5. Worked example

A 300-DoF problem: 6 poses (36 DoF) and 264 landmarks. The dense Jacobian is
$800\times300$ — 1.9 MB, unremarkable — and a dense Cholesky is $9$ Mflops,
under a millisecond. Sparse assembly would spend more time in the symbolic
bookkeeping than the factorization. At 10 000 DoF the same reasoning inverts:
the dense Jacobian is $80\,000 \times 10\,000$ — 6.4 GB — and the sparse path
is the only option.

## 6. The catch

<div class="apx-warning">
<span class="apx-title">Warning — dense hides the structure you paid for</span>

A dense assembly of a sparse problem is not just slower; it loses the block
sparsity that sparse Cholesky and sparse Schur exploit. Because both
`DenseCholeskySolver` and `DenseQRSolver` form $H = J^\top J$, ill-conditioned
problems behave similarly numerically across the two, with `DenseQRSolver`
tolerating rank deficiency where Cholesky rejects non-positive pivots.

</div>

<div class="apx-note">
<span class="apx-title">Note — the mode is chosen once</span>

`JacobianMode` is a property of the `Problem`, chosen at construction, and
the optimizer reads it to dispatch. The same problem cannot be solved densely
and sparsely in turn without rebuilding it — the assembly path and the solver
type are coupled by design, so that a dense Jacobian is never fed to a
sparse solver.

</div>
