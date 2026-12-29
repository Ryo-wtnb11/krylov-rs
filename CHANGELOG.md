# Changelog

## 0.5.1 (2026-12-29)

### Changed

- The small dense problems depend on `colmat` 0.37.1 (previously 0.34.0),
  as a caret requirement instead of an exact pin, so that a crate that also
  uses colmat 0.37 resolves to one copy of it. The MSRV stays at Rust 1.96;
  colmat needs 1.89. The tridiagonal and Hermitian eigensolvers now use
  divide and conquer for n > 16 (previously n > 128), and the bidiagonal SVD
  rounds differently, so Ritz and singular values can differ in the last
  bits and projected eigenvectors in sign or phase. The private scratch for
  those two eigensolvers is larger for 16 ≤ n < 128.

## 0.5.0 (2026-12-22)

### Breaking

- The execution context moves from the first to the last argument of every
  solver and workspace constructor: `eigsolve`, `block_eigsolve`,
  `davidson_eigsolve`, `svdsolve`, `linsolve` (and `LinearSolver::solve`),
  `exponentiate`, `expintegrator`, `schursolve`, `arnoldi_eigsolve`,
  `realeigsolve`, `Workspace::with_capacity`, `Workspace::new` and
  `VecBasis::with_capacity`. With the context first, rustc checks it before
  the vector type is inferred, so a concrete engine argument cannot coerce to
  an unsized `Vector::Context` such as `dyn Engine` (E0271) and callers had
  to erase it beforehand. Trait methods (`Vector`, `Basis`, `LinearMap`,
  `AdjointMap`) keep `cx` after the receiver.

Migration: move the context argument to the end, e.g.
`eigsolve(&mut op, &x0, 1, which, &alg, &mut ws, &mut cx)` and
`Workspace::with_capacity(&x0, k, &mut cx)`.

## 0.4.0 (2026-11-21)

### Changed

- The declared MSRV is Rust 1.96 (previously 1.85 in 0.3.0), the floor of
  tenferro so that crates depending on both keep tenferro's MSRV. colmat
  0.34.0 needs 1.89. Regular CI runs on the latest stable; the MSRV rises
  only when a language feature or a dependency requires it.
- The small dense problems depend on `colmat` 0.34.0, the renamed
  `t4a-faer` (previously 0.33.0). krylov does not re-export its types.
  colmat 0.34.0 also changes the bidiagonal SVD (recursive from n = 40)
  and the tridiagonal deflation test, so singular and Ritz values can
  differ in the last bits; tests pass at their existing tolerances.

### Added

- `davidson_eigsolve` with `Davidson` settings and the `Preconditioner`
  trait (closures implement it): the preconditioned block Davidson method
  for Hermitian maps, with a caller-supplied correction such as the guarded
  diagonal `rᵢ/(θ − dᵢ)`, and Olsen's correction (`Correction`, default
  `Olsen`). It takes two workspaces (basis and images).

## 0.3.0 (2026-10-31)

### Breaking

- `Vector` gains `type Context: ?Sized`, the caller's execution context
  (`()` for host vectors). Every operation that touches vector data takes
  `cx: &mut V::Context`, and krylov forwards that one borrow sequentially
  without storing it:
  - `Vector::{similar, copy_from, inner, norm, axpby}`;
  - `Basis::{push, project, combine_into, rotate, inner_at, axpy_at}`
    (metadata methods `len`, `is_empty`, `capacity`, `truncate` are unchanged);
  - `LinearMap::apply_into`, `AdjointMap::apply_adjoint_into`, and the
    closure implementation, now `FnMut(&mut V::Context, &V, &mut W)`;
  - `VecBasis::with_capacity`, `Workspace::new`, `Workspace::with_capacity`;
  - every solver, as the first argument: `eigsolve`, `block_eigsolve`,
    `svdsolve`, `linsolve` (and `LinearSolver::solve`), `exponentiate`,
    `expintegrator`, `schursolve`, `arnoldi_eigsolve`, `realeigsolve`.
- `LinearMap<V, W>` and `AdjointMap<V, W>` require `W::Context = V::Context`.
- `Basis::inner_at` and `Basis::axpy_at` are required methods. Their former
  defaults ran a full `project`/`combine_into` per coefficient, which made
  MGS2 cost `O(k³)` instead of `O(k²)` vector operations per Krylov space of
  size `k`; implement them with one inner product and one vector update.
  Their `scratch` parameter is removed: `inner_at(cx, i, x)` and
  `axpy_at(cx, i, a, y)`.

Migration for host vectors: add `type Context = ();`, take `_: &mut ()` in
each vector method and closure map, and pass `&mut ()` to solvers and
workspace constructors. A custom `Basis` implements `inner_at(cx, i, x)`
and `axpy_at(cx, i, a, y)` (now required, without the former `scratch`
argument).

### Fixed

- `block_eigsolve` scales each residual vector by a power of two near its
  own norm before forming the residual Gram matrix and norms, so residual
  norms whose squares leave the floating-point range (e.g. `1e∓200` in
  `f64`, `1e∓30` in `f32`, or residual vectors of very different sizes) are
  no longer reported as zero with a false convergence. A residual norm that
  is not finite, or a non-finite Gram quadratic form, is
  `Error::NonFiniteIterate` instead of an `Ok` result with an infinite norm
  or a norm clamped to zero. Each convergence check adds one norm and one
  scaled copy per residual vector.
