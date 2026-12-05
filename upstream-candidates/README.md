# Upstream candidates: what this fork could give back to NGSolve

**Contributing back (Edoardo, 2026-11-09):** no pull requests to NGSolve on GitHub. Bugs and fixes are written down
here and fixed locally in the fork (one local branch per fix, with a test). Later Edoardo asks for merging on the
NGSolve **GitLab**, as merge requests of **cherry-picked** commits, never the whole fork.

Fork branch `ngsolve` at a4b5bfd04 (upstream master merged on 2026-11-09) against pristine upstream
master 6e701b568 (netgen 9d852668). Both built the same way (RelWithDebInfo, no GUI, OCC, UMFPACK,
Accelerate) on the Mac (M1 Max, 10 cores, 32 GB). Everything here reruns with one command:

```bash
./run_ab.sh 2>&1 | tee results/run_ab.log      # tests + benchmarks, upstream then fork
```

`source env.sh fork|upstream` selects the build (`install-dev` or `../../upstream-ref/install`).
Every result is a JSON in `results/` with wall time, peak memory, machine, threads, command and commit.

## Regression tests: master fails, the fork passes

`tests_ab.py` runs the fork's 19 test files, each in its own process. Fork: all pass. Upstream master:

| test file | upstream master | what it shows |
|---|---|---|
| test_tangential_simd_bbnd | 1 of 3 fail | `specialcf.tangential` is 0 in SIMD edge (BBND) forms: the matrix assembles to zero |
| test_edgefacetangential_simd | 1 of 2 fail | `EdgeFaceTangentialVectors` has no SIMD Evaluate; the integrator switches to scalar for good |
| test_other_bnd_assembled | 2 of 2 fail | `u.Other(bnd=g)` boundary-facet term missing from the assembled matrix |
| test_irspace_set | 6 of 6 fail | `IntegrationRuleSpace(order>=6).Set` in 3D: SIMD blocks of 64 points land on wrong dofs (garbage/NaN) |
| test_equivalence_keys | 1 of 1 fail | `code_uses_equivalence_keys=True`: generated C++ does not compile (12 compiler errors) |
| test_periodic | 4 of 8 fail | `.Other()` on periodic facets evaluated at wrong points when the translation reorders vertex numbers |
| test_l2prolongation_refined | 8 of 15 fail | L2/VectorL2/SurfaceL2 `hoprolongation` on spaces created after `Refine` (L2 error 1e-5 → 9e-2) |
| test_device_krylov | 5 of 7 fail | DeviceCG/DeviceTFQMR give NaN after exact convergence between residual checks |
| test_localhoprolongation | 9 of 11 fail | feature: `H1(localhoprolongation=True)` |
| test_hcurlcurl_prolongation, _trig | 15 of 15 fail | feature: HCurlCurl has no prolongation |
| test_refine1d (ngsolve + netgen) | 15 of 15 fail | feature: 1D adaptive bisection and exact L2 prolongation |
| test_solvers | 3 of 6 fail | feature: GPLHR |
| test_tendexlines | error | feature: TendexLines |
| netgen test_split_alfeld | 1 of 3 fail | `ngmesh.SplitAlfeld()` puts the 3D vertex outside the tet (inverted elements, volume 2 on the unit cube) |
| test_multivector_orthogonalize | 30 of 64 fail | `MultiVector.Orthogonalize()` without `ipmat` not orthonormal from 4 vectors on |
| test_real_operator_complex_vector | 1 of 6 fail | a real BDDC applied to a complex vector raises (matrix, Cholesky, UMFPACK, Jacobi already work on master) |
| test_complex_realcompile_apply | crash (segfault) in every complex case | a `realcompile`d integrand on a complex space: `Apply` of a `nonassemble` form reads the trial values from the real store of `ProxyUserData`, which the complex `Apply` never allocates (`ProxyFunction::GenerateCode`, 8 lines); also fixes `SIMD<double> - SIMD<Complex>` compile errors of linear complex integrands |

## Measured speed-ups (same machine, same options)

| item | setup | upstream master | fork | gain |
|---|---|---|---|---|
| Field lines (netgen `FieldLineCalc`) | 2000 lines, 46,531 tets, `bench_fieldlines.py` | 9.26 s | 0.49 s (10 threads); 1.91 s (1 thread) | **19×**; 4.9× from the element hint alone |
| H1 high-order transfer under adaptive refinement | L-shape, p = 4, 5 levels to 2.28 M dofs, `bench_hoprol.py` | 1.23 s, 636 MB (`hoprolongation`) | 0.47 s, 407 MB (`localhoprolongation`) | **2.6×**, −36 % memory; exact (1.4e-14) |
| Non-Hermitian eigenvalues near a target | −Δu + b·∇u = λu, unit cube, H1 p = 2, 4 eigenvalues, `bench_gplhr.py` | Arnoldi + UMFPACK, 20 vectors: 83.4 s, 10.5 GB | GPLHR + BDDC: 48.0 s, 9.5 GB | **1.7×** at 147k dofs; slower below ~50k dofs |
| Edge form with `EdgeFaceTangentialVectors` | VectorH1 p = 3, 137k dofs, `bench_simd_edgeface.py` | 0.172 s (scalar fallback) | 0.106 s (SIMD) | **1.6×**, identical matrix |
| Complex system, real BDDC preconditioner | 62,821 dofs, GMRES, `bench_complex_precond.py` | raises `SparseCholesky::MultAdd: illegal combination of scalar types` | 17 iterations, true residual 2.8e-11 | works vs. does not |
| `mesh.Refine()` (netgen cluster update skipped) | 3D, `bench_refine.py` | 1.42 s (3.2 M tets), 15.07 s (20.4 M) | 1.36 s, 14.58 s | 3–4 % |
| `mesh.Refine()` in an adaptive loop (netgen local bisection) | 3D graded, 45 levels to 947k tets, ≈ 25k changed per level, `bench_local_bisection.py` | netgen 8.14 s (Mac), 29.5 s (tensor) | 1.01 s, 3.39 s; per graded level at 12.8M tets 16.5 s → 0.27 s | **8–9×**, 60× per level at 12.8M |

Notes on the numbers:
- Field lines: the traced length agrees (1429.105 vs 1428.993); the fork has 3.6 % more segments because
  upstream carries the RK step size and critical value from one line into the next. The fork's output is the
  same at 1 and 10 threads.
- GPLHR: GPLHR and Arnoldi(20) agree on 58.609 and the triple 88.217 at every size. Times (Arnoldi / GPLHR):
  1.9 / 3.4 s at 19k dofs, 5.9 / 8.8 s at 37k, 15.3 / 13.4 s at 63k, 83.4 / 48.0 s at 147k. Memory is close
  because BDDC's own factorization dominates; a multigrid preconditioner would be needed to show a memory gain.
  With only 5 vectors Arnoldi returned values that are not eigenvalues (119.5, 133.5, 5256; exact: 88.22 ×3,
  117.83 ×3), since it has no convergence test. First run with num = 5: `results/gplhr_n5_first_run/`.
- Equivalence keys: correctness only here (master fails to compile, fork compiles; compile 2.17 s without keys,
  2.04 s with). The earlier measurement on the XCTS source term in the NR repo was 46.1 s → 13.9 s with keys.
- `mesh.Refine` at 154 M tets ran 248 s vs 164 s, but that level was near the memory limit; not claimed.
- Also found: `ngsolve.webgui.FieldLines(start_points=<numpy array>)` fails on its own `assert`
  (truth value of an array). One-line fix: `start_points is not None`.

## Small / medium / large on MUSICA (2026-11-09)

Proposal PDF for Joachim: `report/proposal.pdf` (2 pages; `report/proposal.tex`, built with
`latexmk -lualatex`). Figure and table: `python3 plot_sweep.py` from `results/musica/*.json`.

Both variants built on MUSICA with identical options (Release, CPU only, UMFPACK; `musica/remote-setup-ab.sh`)
from pinned clones (fork ddcd4c270, master 6e701b568; `musica/ab.sh`). One CPU node share per job (48 cores,
192 GB); each upstream/fork pair runs back to back in the same job. The regular CPU queue had multi-day waits,
so the sweep ran as eleven 10-minute jobs on the dev QOS (`musica/submit_sweep.sh`, chunks in
`musica/sweep_ab.py`), several sharing a node: expect a few % of timing noise. Times are the operation only.
Commit names: the fork commits were rewritten before they were published (sources unchanged), and the
result JSONs keep the names of the run: `ngsolve_version` …-g**cfd8f92b6** is ddcd4c270, and
`script_commit` **bdcda8481** is 77e38beb8.

| item | small | medium | large |
|---|---|---|---|
| Field lines, 48 threads | 0.774 → 0.0137 s, **56×** | 5.45 → 0.0747 s, **73×** | 75.2 → 0.976 s, **77×** |
| H1 p = 4 transfer, `localhoprolongation` | 0.0084 → 0.0048 s, **1.8×** | 0.162 → 0.103 s, **1.6×** | 1.09 → 0.605 s, **1.8×** (2.4 → 1.3 GB) |
| 4 eigenvalues: Arnoldi(20) + UMFPACK → GPLHR + geometric multigrid | 2.10 → 2.62 s, **0.80×** | 15.1 → 7.18 s, **2.1×** | 135 → 21.7 s, **6.2×** (14.6 → 1.8 GB) |
| SIMD edge form | 0.0069 → 0.0042 s, **1.6×** | 0.032 → 0.026 s, **1.25×** | 0.185 → 0.132 s, **1.4×** |
| complex system, best complex BDDC → real BDDC | 0.045 → 0.053 s, **0.85×** | 0.373 → 0.341 s, **1.09×** | 7.11 → 4.59 s, **1.55×** (5.5 → 3.9 GB) |
| `mesh.Refine()` | 1.01 → 0.963 s, **1.05×** | 11.1 → 10.6 s, **1.05×** | 121 → 116 s, **1.05×** |

Sizes: field lines 500 / 2 000 / 10 000 lines on 6 k / 47 k / 379 k tets; H1 transfer to 0.14 / 2.3 / 14.3 M dofs;
eigenproblem H1 p = 2 with 20 / 83 / 287 k dofs (and 5 k: 0.26 vs 0.77 s); edge form VectorH1 p = 3 with
18 / 137 / 987 k dofs; complex system H1 p = 3 with 9 / 63 / 443 k dofs; `Refine` to 3.2 / 20 / 154 M tets
(levels of one run; the separate large refine run exceeds 10 minutes and timed out by design).

Notes:
- Field lines on one thread (fork): 0.198 / 1.51 / 24.8 s, i.e. 3.9× / 3.6× / 3.0× from the element hint alone.
- GPLHR: at order 2 every H1 dof is a vertex or edge dof, so BDDC's wirebasket is the whole space and BDDC costs a
  full direct solve: that is why GPLHR + BDDC lost below 50k dofs on the Mac. With geometric multigrid (nested
  meshes, `--pre multigrid --levels k`) GPLHR wins from about 30k dofs and uses less memory at every size
  (−37 % at 20k, −66 % at 83k, −88 % at 287k). Eigenvalues agree to the printed digits at every size. On the Mac
  at 20k dofs the two tie with 4 threads (1.69 vs 1.65 s).
- Complex system: master's two workarounds (complex BDDC of the same form; BDDC of the complex system) need the
  same iterations (16 / 17 / 19) as the fork's real BDDC; the fork saves the complex factorizations.
- Every fork result matches master: matrix norms identical, eigenvalues equal, interpolation errors 1e-14 in both.

## Does each change apply to today's master?

Cherry-pick of the original commits onto 6e701b568 (2026-11-09):
applies cleanly: Other(bnd=g), IRSpace split rules, ZeroCF key, periodic facets, DeviceCG SafeDiv,
L2 prolongation on refined meshes, GPLHR, local H1 prolongation, HCurlCurl prolongation, HDiv 2D prolongation,
AdjMatrix, 1D refinement; netgen: SplitAlfeld, parallel field lines, Refine cluster skip, 1D bisection.
Needs a small rebase: SIMD edge forms (upstream reworked `intrule.cpp` on 2026-11-03), real operators on complex
vectors (sparsecholesky/umfpack), block-selective smoothing (blockjacobi).
Already upstream: OCC < 7.8 shape hasher, NG_TCL macros.

## Fixed in the fork today because of the upstream merge
- `ComputeNormalAndMeasureET` (new in master, ba256c2e2) sets the edge tangent only for `double`, so the SIMD
  tangent is 0 again: 8e7f19d9f. **This is a bug in current master.**
- Master merges the facet rules of an element into one SIMD rule (11e5bb11c); the fork's SIMD
  `EdgeFaceTangentialVectors` now takes the edge per point: a4b5bfd04.
- HDiv `RT` became per element type (`et_RT[]`); the fork's HDiv hoprolongation follows: b7308a62d.
- Master caches the inverse duality matrix per vertex-order class (b97daf6ac) and picks the class from the mesh
  vertex numbers, which `PeriodicFESpace::GetFE` then renumbers: `Set(cf, dual=True)` and `Interpolate` on
  `Periodic(H1/HCurl/HDiv/HCurlCurl)` are wrong from order 3/2/2/1. Fix on branch `fix-periodic-dual-inverse`
  (b878c4c28, on master), merged here; test `test_periodic.py::test_periodic_dual_set` (8 of 10 fail on master).
  Merge-request text (for GitLab, later): `pr-periodic-dual-inverse.md`. **This is a bug in current master.**
  Sent as GitHub PR NGSolve/ngsolve#102 on 2026-11-09: leave it as it is (do not modify). Later fixes follow the rule above.
- `MultiVector.Orthogonalize()` **without `ipmat`** (found 2026-11-09 on 6.2.2608-332): the block-recursive branch of
  `MultiVector::T_Orthogonalize` (`linalg/multivector.cpp`, `ipmat == nullptr`) passed `InnerProduct(mv1, mv2)`, which
  is (size2 × size1), to `mv2->Add(mv1, ·)`, which expects (size1 × size2): the projection used the transposed block.
  With one vector in the first half (n = 2, 3) the transpose has the same memory layout, so the vectors stayed
  orthonormal there; from n = 4 they did not. The R factor got the block below the diagonal, so V = Q R failed
  already for n = 2, 3. Fix on branch `fix-multivector-orthogonalize` (5643b8bb7, on master 6e701b568), merged here
  (c7460854f); fixed in the fork from 6.2.2608-340. Test `tests/pytest/test_multivector_orthogonalize.py`
  (n = 1…16, real and complex, with and without `ipmat`; Gram error and V = Q R both < 1e-12).
  Before (6.2.2608-337): 30 of 64 cases fail, every case without `ipmat` and n ≥ 2; max |G − I| from 4.75e-02 (n = 4)
  to 3.46e-01 (n ≤ 16). After (6.2.2608-340): 64 of 64 pass; over n = 1…16 the worst max |G − I| is 1.1e-15 (real),
  6.7e-16 (complex), and the worst |V_old − V_new R| / |V_old| is 4.0e-16. **This is a bug in current master.**
  Not sent anywhere (rule above).

## New features on local branches
- **Constant-D path of the host matrix-free operator** (2026-11-17): branch `feature-btdtb-constd` (on `ngsolve`
  6bd2ba548), not merged yet. `MatrixFreeBTDTB` (`comp/matrixfree.cpp`, behind `BilinearForm(..., mf=MFOpts())`)
  applies A_T = sum_ab G_ab(T) K_ab with K_ab = sum_q w_q By_a,q Bx_b,q^T contracted once per element class when the
  element is affine and D does not depend on the integration point: one matrix product per 32 elements, no
  integration points. `MFOpts(constd=False)` keeps the point-wise path; curved elements and varying coefficients
  fall back. D is compared on its stored values, so region-wise and tensor coefficients qualify.
  Test `tests/pytest/test_matfree_constd.py` (H1 2D/3D, region-wise, tensor, non-symmetric, mass, convection,
  HCurl, VectorH1, fall-backs). Measured per application of the Laplacian on 8 cores of a 2 x 64-core Linux server:
  2D p = 4/6/10 at 0.75-1.7e7 dofs 2.9x / 3.6x / 6.0x; 3D p = 4/6/10 at 2.5-8.5e6 dofs 2.8x / 8.1x / 27x; the
  matrix-free operator becomes faster than the assembled matrix from p = 4 on (Apple M1 Max, 8 threads: 2.8-4.4x in
  2D, 2.1-15x in 3D).
  **Device kernel** (95e4bd4e2): `GPU_BTDTBMatrix` (`comp/gpu_btdtb.hpp`) gets the kernel `apply_btdtb_constd`
  (y_T = sum_k G_k(T) K_k x_T as warp tiles, no integration points, no B^T stage) when the host operator has the
  constant-D data. Test `tests/pytest/test_matfree_constd_device.py` passes on the host reference backend
  (fp64, fp32, block sizes 8-32, several forms; 23 tests with the host file). **CUDA (2026-11-17, one H100,
  this branch at 707cffcdd)**: compiles unchanged with NVRTC, the 23 tests pass, and the result equals the
  point-wise kernel to 2-8e-16 (fp64) / 1-2e-7 (fp32). Per application of the Laplacian on nested meshes, fp64,
  point-wise / constant-D at the largest size: 2D p = 4/6/10 (1.2e8/6.8e7/4.7e7 dofs) 1.07x / 1.56x / 1.83x;
  3D p = 4/6/10 (2.0e7/6.8e7/3.9e7 dofs) 1.10x / 1.65x / 3.80x, and 2.1x / 4.1x for p = 6/10 at 8.5e6/4.9e6 dofs.
  Open: in 3D below ~1e7 dofs the apply is launch-bound, because the 24 element classes are launched one after
  the other with ~10 groups each (p = 10: ~0.3 ms per launch, 7.6 ms at 6.3e5 dofs, 9.9 ms at 4.9e6); one launch
  over all classes would fix it. The fp32 warp-tile path is slower than fp64 there (17.4 against 7.6 ms). Not
  run with Metal. Found on the way: `ElementwiseConstant()` is false for region-wise (`MaterialCF`) and matrix
  coefficients; `DiffOpDivVectorH1` has no `DimRef` (div-div on VectorH1 cannot be matrix-free).
- **Dense linear algebra on `bla.Matrix`** (2026-11-09, gap `ngs-dense-linalg`): branch `feature-bla-dense-linalg`
  (356a2a604 + test fix f6e645036, on master 6e701b568), merged here (18694a474); in the fork from 6.2.2608-343.
  New `basiclinalg/dense_linalg.{hpp,cpp}` (C++: `DenseEigh`, `DenseEig`, `DenseSVD`, `DenseQR`, `DenseCholesky`,
  `DenseSolve`, double and Complex) on top of LAPACK, and the Python methods of `FlatMatrixD`/`FlatMatrixC` (so of
  `MatrixD`/`MatrixC`), with numpy's conventions and bla results:
  - `Eigh()` → (lam ascending, V), A = V diag(lam) V^H (`?syevd`/`?heevd`);
  - `Eig()` → complex (lam, V), A V = V diag(lam) (`?geev`);
  - `SVD(full_matrices=False)` → (U, s, Vh) (`?gesdd`; reduced by default, unlike numpy);
  - `QR(pivoting=False)` → (Q, R) reduced; `pivoting=True` → (Q, R, perm), A[:, perm] = Q R, rank revealing
    (`?geqp3`), which numpy does not offer;
  - `Cholesky()` → L lower, A = L L^H (`?potrf`); `Solve(b)` for a vector or matrix b (`?gesv`).

  The input is never modified. Test `tests/pytest/test_bla_dense_linalg.py`: 61 cases (real and complex, square
  and rectangular, rank-deficient pivoted QR, error cases), all agree with numpy to 1e-12, 0.7 s.
  Speed (`bench_bla_dense.py`, `results/bla_dense_fork.json`, best of 20, the Mac; numpy 2.2.6 also on Accelerate):
  parity, so the gain is NGSolve-native code and pivoted QR, not time.

  | call | bla.Matrix | numpy.linalg | agreement |
  |---|---|---|---|
  | SVD 200 × 200 | 4.46 ms | 4.33 ms (`full_matrices=False`) | s to 1.5e-15 |
  | SVD 2000 × 200 | 21.7 ms | 21.2 ms | s to 5.7e-15 |
  | QR with pivoting 200 × 200 | 1.21 ms | 0.90 ms (plain QR, no pivoting) | – |
  | Eigh 200 × 200 | 2.59 ms | 2.63 ms | lam to 3.6e-15 |
  | Solve 200 × 200 | 0.165 ms | 0.182 ms | x to 1.2e-14 |

- **Fix: `SVD` on Apple Accelerate gave negative/NaN singular values** (2026-11-15, KG `ngs-bug-bla-svd`): branch
  `fix-bla-svd-accelerate` (415deb5e8, on `feature-bla-dense-linalg` f6e645036), **not yet merged here**. Accelerate
  has a legacy LAPACK (3.2.1, `dgesdd_` …), which NGSolve links, and a current one (macOS ≥ 13.3,
  `dgesdd$NEWLAPACK` …), which numpy uses. The legacy `dgesdd` returns negative and NaN singular values with
  info = 0 on two rank-deficient 0/±1 matrices (4365 × 4235 rank 3296: 6 negative, min −1.84; 1125 × 4365 rank 1069:
  1 NaN, 30 negative), and the legacy `zgesdd` reports non-convergence (info = 1) on the second one; the current
  `dgesdd`, legacy `dgesvd` and legacy `dgesdd` without vectors are right. `DenseSVD` now calls `?gesdd$NEWLAPACK`
  when Accelerate has it (`dlsym` at run time; link line and deployment target unchanged) and, for any LAPACK,
  recomputes with `?gesvd` when `?gesdd` reports info > 0 or returns negative, non-finite or unsorted values.
  Test `test_bla_dense_linalg.py::test_svd_rank_deficient` (both matrices, real and complex; 31 KB triplet file
  `bla_svd_rank_deficient.npz`): 3 fail before, all 64 of the file pass after (32 s), and also with the
  new-LAPACK lookup disabled (fallback only, 106 s). Built in `../install-bla-svd`. Upstream relevance: every macOS
  build of NGSolve that links Accelerate has the legacy `?gesdd` (whether the PyPI wheels do: not checked); upstream master has no
  `DenseSVD`, but the same applies to any of its legacy-LAPACK calls.

## Found, not fixed yet (local fix to do)
**mesh.Refine() with a live HCurl GridFunction crashes (2026-11-14).** Reproducer `checks/ngs-repro/refine_live_spaces.py` in the
Knowledge repo (one HCurl GridFunction on a mesh refined 6 times, then Refine(): bus error / segfault in 9 of 12 runs, nondeterministic,
also on one thread; no crash with H1/HDiv/L2 GridFunctions or a bare HCurl space). Workaround: delete GridFunctions before Refine().
The "realcompile of nested Diff crashes" seen in the same script does not reproduce alone; it only raises the crash rate of this bug.
Not located yet (ASAN build to do). KG `ngs-bug-refine-live-hcurl-gf`.
**Located and fixed (2026-11-18), branch `mr/fix-hcurl-refined-space`:** `NedelecFESpace::Update` kept one `nelevel` entry
per update, so a space created on a refined mesh had too few; `EdgeProlongation::ProlongateInline` then read
`GetNDofLevel(L+1)` beyond the array. Reproducer: master 10/12 crashes, branch 0/12; test `test_hcurl_refined_space.py`.
Not yet merged into `ngsolve`.

## keep_internal=False: harmonic_extension / harmonic_extension_trans / inner_solve segfault (2026-11-13)
Reproducer `keep_internal_operators.py` (HDG Poisson). With `condense=True, keep_internal=False` the three static-
condensation operators crash when applied; `ComputeInternal` works. Proposal: recompute the element matrices on demand
in those operators (as the flag doc promises) or raise a Python error. Workaround in use (DSS `hdg.py`,
`keep_internal=False`): condensed RHS = r − A·ComputeInternal(0, r) with the matrix-free Jacobian, interiors by
`ComputeInternal(x, r)`. Not fixed in the fork yet. KG `ngs-bug-keep-internal-operators`.
**2026-11-18:** upstream master no longer crashes (the properties return None). Branch
`mr/fix-keep-internal-operators-error` raises a ValueError naming ComputeInternal and corrects the flag doc
(`test_keep_internal_operators.py`). Not yet merged into `ngsolve`.

## SparseMatrix.Extract(rows, cols) (2026-11-13; branch feature-sparse-extract, 896199643)
Native submatrix A[rows, cols] (real and complex), numpy int arrays read directly, ParallelFor count and fill, sorted
columns; test `tests/pytest/test_sparse_extract.py`. Motivation: cutting strip blocks out of a large condensed HDG trace
matrix took 0.3 µs per entry via COO + CreateFromCOO (31 s at 2M unknowns); with Extract 5.3 s. Built against the dev
prefix base (1a293621e), installed in `install-extract`. Not yet rebased onto the `ngsolve` tip (the change is
self-contained). KG `ngs-sparse-slicing`.

## la.BlockForwardSubstitution (2026-11-13; branch feature-block-forward-substitution, 035467b62, on feature-sparse-extract)
BaseMatrix y = L⁻¹x for block lower-triangular L (diagonal-block inverses + couplings to earlier blocks), loop in C++ on
`VFlatVector` views; constructor size checks; test `tests/pytest/test_block_forward_substitution.py`. Measured: same
speed as a Python loop over native block solves (the block UMFPACK solves dominate), so its value is API convenience and
C++ reuse, not speed.

## la.BlockTridiagonalInverse (2026-11-13; branch feature-block-tridiagonal, 026800e5a, on the two above)
Block LU (Thomas) for a SparseMatrix<double> that is tridiagonal over given dof groups (checked), dense diagonal blocks
via LapackInverse; test `tests/pytest/test_block_tridiagonal_inverse.py`. On one column of a condensed HDG trace system
(4716 dofs, 66 groups of ≤ 72): same solution as UMFPACK to 1e-15, solve 8× faster (0.2 vs 1.7 ms), factor 3× faster.
Within a causal strip sweep: a 2M-unknown bordered HDG solve in 18 s instead of 33 s with a global UMFPACK LU.

## ComputeInternal (keep_internal=False): LU solve instead of inverse (2026-11-13; branch feature-lean-condensation-lu, 34e360ed8)
The recompute path of `S_BilinearForm::ComputeInternal` inverted every interior block (getrf+getri) for one vector; now
getrf+getrs on the row-major block (solve with 'T'), real case. HDG with 324 interior dofs per element: 1.32 s → 0.77 s
per pass, identical solution. Related: `ngs-bug-keep-internal-operators` (harmonic_extension(_trans)/inner_solve
segfault in this mode) is not fixed yet.

## Lazy element colouring and lazy, parallel element-block colouring (2026-11-18; branch `feature-lazy-block-coloring`)
`FESpace::FinalizeUpdate` built the locality-preserving element blocks and their greedy colouring
(`BuildBlockColoring`, `comp/fespace.cpp`: serial `QuickSortI` + serial colouring that calls `GetDofNrs` twice per
element and round) for every space on every update. Under `mesh.Refine()` every autoupdate space paid for it, also
spaces that are never assembled, and `fes.Update()` after an autoupdate paid twice.
Change: `ElementBlocks()` / `BlockColoring()` build the tables on first use after `FinalizeUpdate` (double-checked,
per-space mutex; the build checks that the space is up to date with its mesh), `FinalizeUpdate` only invalidates them;
spaces with a low-order space use its tables as before; TP spaces opt out with `ClearElementBlocks()`. The build itself:
stable counting sort by smallest vertex, the deduplicated dofs of each block gathered in parallel (one `GetDofNrs` per
element), the serial greedy then runs over flat arrays and gives the same colours for the same block order.
Second commit (3ed029ed4): the element colourings of VOL/BND/BBND/BBBND, which `FinalizeUpdate` also built for every
space (parallel greedy with a mutex per dof), are built on the first `ElementColoring(vb)` call too; TP spaces set
theirs with `SetElementColoring`. `IterateElements` picks blocks without building the element colouring whenever
tblocks ≤ 1.5·nels/nt: every element colouring of the same elements takes at least nels/nt, so the old rule
(tblocks ≤ 1.5·tels) gives the same answer; only otherwise it builds the element colouring to compare. Fixed on the
way: the parallel greedy updated `maxcolor` from several threads without synchronisation (a lost update would size
`cntcol` too small); now a per-range maximum merged with `AtomicMax`.
Header change (`FESpace` members), so add-ons must be rebuilt.
Test: `tests/pytest/test_lazy_block_coloring.py` (9 cases, 5 s): no block or element colouring during `Refine` for an
unassembled space, one block colouring on the first assembly and none on the second; after 3 local refinements the
matrix equals that of a fresh space and of a serial assembly (H1 p1/p3, VectorH1 p2, L2 p1, compound), uᵀAu equals
`Integrate`, and a form with a boundary term (element colouring of BND) equals that of a fresh space, serial and
parallel. The old build fails the two laziness cases and passes the correctness cases. Full suite on the new build
(Mac): 2340 passed, 56 skipped, 0 failed (6 min 14 s).

Measured on tensor, 8 threads, a 3D graded bisection hierarchy (45 levels, 947 364 tets and 164 481 dofs at the end,
≈ 25 000 tets changed per level), autoupdate H1 P1 (assembled every level) + autoupdate L2 P0 (never assembled), summed
over the levels (`results/lazy_block_coloring_tensor.json`; before = 20e64c748, then 20e64c748 + the first commit,
then + both; two runs each after):

| summed over 45 levels | before | lazy blocks (run 1 / 2) | + lazy element colouring (run 1 / 2) | gain |
|---|---|---|---|---|
| `mesh.Refine` | 51.4 s | 33.1 / 29.8 s | 28.7 / 28.4 s | **−45 %** |
| of it netgen | 24.6 s | 26.2 / 23.4 s | 25.2 / 25.0 s | (unchanged, tensor load 13–24) |
| of it fes autoupdate signal | 26.8 s | 6.9 / 6.3 s | 3.5 / 3.4 s | **7.8×** |
| block colouring inside Refine | 19.7 s | 0 | 0 | |
| block colouring, whole run | 22.8 s | 1.08 / 1.02 s | 1.06 / 1.06 s | 22× |
| element colouring, whole run | in FinalizeUpdate (untimed) | same | never built | |
| explicit `fes.Update()` | 4.4 s | 1.07 / 0.99 s | 0.32 / 0.32 s | 14× |
| full P1 assembly (now builds the block colouring once) | 6.5 s | 7.6 / 7.0 s | 7.5 / 7.4 s | +0.9–1.0 s |
| run wall time | 196 s | 175 / 172 s | 170 / 172 s | −12 % |

Block colouring split (whole run): sort 0.41 s, block dofs 0.57–0.60 s, greedy 0.04 s.

Matrices exact (incremental vs. full assembly: max rel. diff 1.3e-15 on every level, same as before). After both
changes netgen's bisection and topology rebuild (≈ 25 s) are 88 % of `Refine`; the remaining 3.4 s of the fes signal
(dof tables, free dofs, GridFunction updates, ...) are not split further. Incremental block colouring (only the blocks of new
elements) is not done: the colouring costs 1 s over all 45 levels, about 4 % of what netgen takes on the same levels.

## Incremental assembly after mesh refinement (2026-11-19; branch `feature-incremental-assembly`)
After a local `mesh.Refine()` a few per cent of the elements change, but `Assemble()` rebuilds the matrix graph,
colours the space and recomputes every element matrix: O(N) per level. `dx(definedonelements=...)` does not help (its
element loop still visits every element, and the graph is rebuilt).
Change (three pieces, `linalg/sparsematrix.cpp`, `comp/incremental_assembly.cpp`, bindings):
- `ReplaceRows(mat, height, width, rows, cols, vals)`: a new sparse matrix whose listed rows are replaced and whose
  other rows are copied in contiguous blocks (one memcpy per block); rows may only be appended; symmetric storage and
  the matrix flags are kept. Python `SparseMatrix.ReplaceRows(height, width, rows, rowptr, cols, vals)`. With it,
  `MatrixGraph(Array<size_t>&& firsti, width)`, a graph whose column numbers the caller writes once.
- `S_BilinearForm::CalcElementMatrices(vb, elements, lh, func)`: the element matrices of a list of elements (all
  integrators, in element dofs as `AddElementMatrix` gets them), threaded over the list only. Python
  `BilinearForm.ElementMatricesCOO(elements, vb=VOL)`.
- `BilinearForm::AssembleIncremental(lh, changed, check_coefficients, max_fraction)`, Python
  `a.AssembleIncremental(changed=None, check_coefficients=True, max_fraction=0.9)` and `a.incremental_info`: after one
  refinement, the rows of the dofs of the changed elements are rebuilt from the element matrices of every element
  touching them (the "ring": the vertex patches of the changed elements), and every other row is copied. Exact: it
  forms the same sums as the full assembly, in a fixed (element-number) order. The changed elements come from netgen's
  multilevel parent array in O(#new): the elements appended by the refinement and the slots they were bisected from
  (bisection keeps unchanged elements in their slots and the first child in the parent's slot). Rows of untouched
  dofs cannot change, since every element touching them is unchanged. Falls back to `ReAssemble` (reason in
  `incremental_info`) on the first call, after more than one refinement, when the matrix was replaced outside, when
  the ring exceeds `max_fraction` of the elements (uniform refinement: the full assembly is cheaper), for forms with
  condensation, boundary/skeleton/special elements, registered preconditioners, a low-order form, nonassemble/
  matrix-free, deformations, and when an integrand holds a GridFunction or Parameter (unless
  `check_coefficients=False`). Spaces: scalar H1 of order 1 only (dof = vertex, old vertices keep their numbers);
  order p needs a dof map old → new for the edge/face dofs, which netgen renumbers.
  `T_BilinearForm(Symmetric)::InstallAssembledMatrix` keeps the matrix the form adds into in sync, so a later
  `Assemble()` at the same level is correct. The incremental path never builds the block or element colouring.
Header change (`BilinearForm` members), so add-ons must be rebuilt.
Test: `tests/pytest/test_incremental_assembly.py` (10 cases, 15 s on the Mac): 3D graded bisection hierarchy (two
cubes at a vertex, K = 1e6, 1 uniform + 6 graded levels), non-symmetric and symmetric storage, serial and with the
TaskManager: equal to a fresh full assembly to ≤ 1e-12 relative with identical CSR arrays on every level, and the
changed set from the parent array equals a comparison of the element arrays; 2D with an x-dependent stiffness + mass
form; `Assemble()` after `AssembleIncremental()`; the fallbacks; `ReplaceRows` against a dense reference and its
checks; `ElementMatricesCOO` summed equals the matrix. Full suite on the Mac (first commit): 2360 passed, 58 skipped,
0 failed (10 min).

Measured on tensor, 8 threads (machine load 46–95 during the runs), the 3D graded hierarchy of the lazy-colouring
entry (per level: `AssembleIncremental()`, then `a.Assemble()` of a second persistent form, both `nonmultilevel`;
the full assembly pays the block colouring, the incremental one never does):

| | levels | Σ full `Assemble()` | Σ incremental | gain | ideal (Σ full · changed/N) |
|---|---|---|---|---|---|
| middle: 164 481 dofs at the end, 947 364 tets, 25 296 changed per level | 43 graded | 11.90 s | 0.59 s | 20× | 0.60 s |
| big: 2.2 M dofs, 12.9 M tets, 32.6 M nonzeros, 25 296 changed per level (0.2 %) | 15 graded (after 4 uniform) | 109.4 s | 1.86 s | 59× | 0.22 s |

Middle size, summed: full = graph 2.21 + colouring 1.24 + element work 6.51 s (+ rest); incremental = identify 0.13 +
element matrices 0.25 + rows 0.15 + new matrix 0.07 s. Per level ≈ 14 ms, flat in N (the full assembly grows from
0.05 to 0.56 s). The first two graded levels change more than half of the mesh and fall back (max_fraction). Max.
rel. difference 1.6e-16, identical pattern on every level.
Big size, summed over the 15 graded levels: full = graph 29.6 + colouring 19.9 + element work 62.9 s; incremental =
identify 0.10 + element matrices 0.08 + rows 0.05 + new matrix 1.62 s. The local work is ≈ 15 ms per level; the rest
is the O(nnz) floor of a copying update: the new matrix is written into fresh memory (profile: `ReplaceRows` 94 ms
per level, of which the copy 82 ms and the allocation 12 ms) and the old 400 MB matrix is freed (≈ 60 ms). Next step:
update in place (rows with slack, or reuse the buffers of the previous matrix when nothing else holds it), or
transparent huge pages for the matrix arrays (tensor runs THP in `madvise` mode). The four uniform levels fall back
to the full assembly (max_fraction). Max. rel. difference 1.8e-17 on the checked levels (every 5th and the last),
identical pattern. First commit only (v1, load 95–100): middle 1.18 s against 18.1 s, big 2.95 s against 177 s.
2D AFEM loop (L-shape, P1, θ = 0.5, a fast MRC solver, Mac M1 Max, 8 threads, to 1.88 M dofs in 21 levels; same
iterates in every variant): about 60 % of the elements change per level, the ring is 65–73 %. Loop 16.8 s with
`a.Assemble()` (assembly phase 4.2 s) → 14.8 s with `AssembleIncremental()` (assembly phase 1.8 s, 2.4× faster at
70 % ring: it skips the graph and the colouring). With the first default max_fraction = 0.5 every level fell back
and paid the ring for nothing (17.4 s), hence the default 0.9 and the fallback decided on the changed count before
the ring is built. 3D uniform refinement (ring 100 %) is ≈ 1.2× slower than the full assembly and falls back.
Results: `results/incremental_assembly_tensor.json` (per level and summed; `v1` = the first commit, before the
row-merge and copy optimisations).

## Incremental block colouring and a cheap dof-consistency check after a local refinement (2026-11-19; branch `feature-incremental-fes-update`)
On top of the lazy colouring (merged as 96495910a). Commits 6f6aa2146 and 0fb70bbfb.

**Incremental block colouring.** After a bisection `Refine` netgen keeps every unchanged volume element in its slot
with the same vertex list, puts one child of a bisected element into its slot, appends the other children, and keeps
the old vertex numbers (checked: a slot either keeps its exact vertex list or holds a child with a new vertex). For
spaces whose dofs are shared only through common vertices (new virtual `FESpace::BlockConflictsByVertices()`: true
for H1HighOrder, NodalFESpace, L2HighOrder, ElementFESpace and compounds of these; false for everything else,
e.g. HCurl, periodic, number spaces):
- `FinalizeUpdate` keeps the last built blocks and colouring, with the vertices of the elements they were built for
  (4 ints per tet, only for spaces assembled with blocks);
- the next build compares the element vertices slot by slot, takes the changed and appended elements out of their old
  blocks (old blocks keep their colours: removing elements adds no conflict, unchanged elements conflict as before),
  puts them into new blocks sorted by smallest vertex, and colours only the new blocks greedily against the colours of
  the blocks at their vertices (vertex-element table of the topology), each vertex once per block;
- full build when more than 30 % of the elements moved, when the blocks got too fragmented (more than twice a fresh
  build), and for periodic meshes.

**`CheckDofConsistency`** (fork, runs on the first assembly after every mesh change) built the element-class table
(sorting the vertices of every element) only to pick one element per class and region. It now finds one element per
element type and region with a parallel scan.

Test hooks `fes._CheckBlockColoring()` (every element in one block, every block in one colour, no dof in two blocks
of one colour) and `fes._LastBlockBuild()`. Test `tests/pytest/test_incremental_block_coloring.py` (10 cases, 27 s):
H1 p1/p3, VectorH1 p2, L2 p1, compound, 6 levels of graded refinement towards a vertex: colouring valid, built
incrementally, matrix equal to a fresh space and to a serial assembly on every level; two refinements and an extra
`fes.Update()` between builds; uniform refinement falls back to a full build; H1 `definedon` one of two materials,
refined at the interface; HCurl and periodic H1 stay on the full build. Full suite (Mac): 2360 passed, 0 failed.

Measured on tensor, 8 threads, `run_localasm_cost.py --depth 45` with every full assembly done twice
(`results/incremental_fes_update_tensor.json`; before = 96495910a installed, after = + the two commits; tensor
under heavy load from other jobs, load 52–126, so absolute times vary by ±30 %, netgen alone 34–52 s against 24 s on a
quiet machine; summed over the 45 levels):

| | before (3 runs) | after (2 runs) |
|---|---|---|
| first minus second assembly after each Refine | 6.3 / 8.1 / 4.7 s | **0.81 / 0.58 s** |
| block colouring (in the first assembly) | 1.67 / 2.44 / 1.38 s | 0.58 / 0.47 s (incremental on 41 of 45 levels) |
| `CheckDofConsistency` | ≈ 3 s (untimed: the rest of the difference) | 0.05 / 0.04 s |
| first / second full assembly | 19.0 / 12.7, 22.4 / 14.3, 13.7 / 9.0 s | 12.2 / 11.4, 10.0 / 9.4 s |
| fes autoupdate signal in Refine | 7.4 / 8.7 / 5.4 s | 6.1 / 5.0 s (unchanged code) |

At the last level (947 364 tets) the first assembly costs 0.29–0.54 s and the second 0.30–0.50 s; the colouring
0.011–0.023 s against 0.045–0.077 s before. Matrices exact on every level (rel. diff ≤ 1.3e-15). The first assembly
after a Refine now costs what the second does plus 13–18 ms per level.

**What stays O(N) in the fes update, and why** (profile of 15 Refines at 0.3–0.8 M tets, Mac; tensor timers):
`H1HighOrderFESpace::Update` 2.9 s of the 5–8 s signal on tensor (dof tables 0.85 s, coupling types 0.1 s, the
rest 1.9 s: used flags and orders over all elements, edges and faces, and the low-order space), L2 update, free dofs, prolongations and GridFunction updates (untimed).
These cannot become O(changed) on their own:
- netgen's topology update renumbers all edges and faces from scratch, so every array indexed by edge, face or dof
  (orders, used flags, first dofs, coupling types, free dofs, prolongation tables) has to be recomputed; only vertex
  numbers and element slots survive;
- even with stable edge/face numbers, H1's dof layout (all vertex dofs, then all edge dofs, then faces, then cells)
  shifts every face and cell dof when edges are appended, so for order ≥ 2 the dof numbers change globally. Only
  vertex-dof spaces (P1) have stable dof numbers.
An O(changed) fes update needs netgen's incremental topology with stable numbering (the local-bisection work) and,
for higher orders, a dof layout that appends new nodes' dofs.
The "cold first element loop" seen on the Mac was the colouring itself: the element loop of the first and second
assembly differ by the colouring time.

## netgen: bisection and topology update in O(#changed elements) (2026-11-19; netgen branch `feature-local-bisection`)
`mesh.Refine()` with marked elements cost O(N) per level in netgen, whatever the number of marks:
`Refinement::Bisect` (`libsrc/meshing/bisect.cpp`) swept all tets in every bisection round (bisect loop,
`MarkHangingTets` with 6 hash lookups per tet), sized its cut-edge hash table by the whole mesh, copied every tet and
surface element back into the mesh, and `MeshTopology::Update` rebuilt the edges, faces and vertex tables from scratch
(74 % of netgen's part). In an adaptive loop that changes 0.2–3 % of the mesh per level this is most of `Refine`.

Change (netgen branch `feature-local-bisection`: 452af26f on fe3ecde8, plus f636f652: the marks scan writes only the
flagged tets; the NGSolve branch of the same name adds only the test, the benchmark and the results, and does not bump
the submodule: that comes with the netgen merge):
- `BisectLocal`: the same rounds in the same order as the sweep (ascending element numbers), so the new points, the
  children and their slots are identical, but it visits only the marked tets, the children of the round, and the tets
  at the edges cut since the last check (found by intersecting the two sorted vertex-to-element rows of the up-to-date
  topology, plus an array-indexed map of the slots written in this call). It writes back only the changed slots and
  the appended children and passes the changed slots, with their old vertices, to the topology. Used for pure tet
  meshes with trig surfaces, no identifications, no hp/p refinement, one rank, from the second refinement on, and if at
  most 10 % of the tets are marked (`NETGEN_BISECT_LOCAL_MAXFRAC`; a near-uniform refinement is faster on the parallel
  full path). Otherwise the old sweep runs; `NETGEN_BISECT_FULL=1` forces it (A/B switch).
- `MeshTopology::UpdateLocal`: the vertex-to-element / surface element / segment tables are growable CSR tables
  (`GrowTable`, slack per row); only the touched rows change. The edges and faces of the changed and new elements are
  looked up (in parallel) in tables keyed by their largest vertex with the other vertices inline (a row stops growing
  once its vertex exists; keyed by the smallest vertex, the coarse vertices at a singularity collect every retired
  edge and face). New edges and faces are appended sorted by their vertices: the numbers the full update gives them,
  including the edges between the parents of new points (cut in a later round of the same call, they belong to no
  final element). Element edge/face numbers, `face2surfel`, `edge2segment` and `surf2volelement` are updated for the
  touched elements only. Full update when parent-edge/face tables are enabled (HDiv/facet prolongation), with MPI, or
  when the tables do not match the old mesh.
- `AnisotropicClusters` are built on first use after a topology change, not in every `UpdateTopology` (O(N) each).
- `Mesh::UpdateTopology` computes the number of vertices only if the topology is out of date (the second call from
  `Ngx_Mesh::Refine` did an O(N) reduction for nothing).
Header changes (`MeshTopology`, `AnisotropicClusters`): NGSolve and add-ons must be rebuilt against them.

What NGSolve relies on, and why it still holds: old edges and faces keep their numbers and new ones are appended in
sorted order (as before: H1/HCurl/HDiv dof numbering by edge/face, `GetParentVertices`/`mlbetweennodes` for P1
prolongation, parent elements for high-order prolongation); `GetVertexElements` rows stay sorted; `GetParentEdges` /
`GetParentFaces` (HDiv, facet spaces) force the full update.

Test: `tests/pytest/test_local_bisection.py` (7 cases, 10 s on the Mac): six meshes/markings (structured graded
towards the centre, the same with `onlyonce`, random marks, CSG and OCC cubes refined at a boundary face — surface
triangles and segments —, CSG after a uniform step), each refined twice in one process, with the old sweep and with
the local path on every level; after every level both have the same elements and materials in the same slots, surface
elements, segments, points, parent elements, parent surface elements, parent vertices, edge and face vertex lists and
element-to-edge/face tables. A seventh case checks that the local path really runs (and the 10 % switch); 7/7 on the
Mac and on tensor (452af26f and f636f652). Full NGSolve suite on the new build (Mac, 452af26f and 7c4f1b05): 2357 passed, 58 skipped,
2 xfailed, 0 failed (10 min). netgen's own pytest: 247 passed, 85 skipped (test_occ, test_csg2d not collected: they need
the `pytest_check` module, not installed here).

Benchmark `bench_local_bisection.py`: the graded hierarchy of the local-assembly study without the PDE (structured
(−1/2,1/2)³ mesh, 8³ cubes, each level bisects every tet with a vertex within 2h of the centre; 45 levels, 947 364 tets
and 164 481 vertices at the end, ≈ 25 000 tets new or changed per level), autoupdate H1 P1, summed over the levels
(`results/local_bisection_L45_u0_*.json`):

| summed over 45 levels | Mac, old sweep (8 thr.) | Mac, local (8 / 1 thr.) | tensor, old sweep | tensor, local |
|---|---|---|---|---|
| netgen part of `Refine` | 8.14 s | **1.01 / 1.22 s** | 29.5 s (base build 31.2 s) | **3.39 s** |
| of it topology update | 6.15 s | 0.54 / 0.67 s | 21.5 s | 1.91 s |
| of it bisection rounds (hanging check) | 1.11 s (`Bisect 1`) | 0.37 (0.29) s | 5.15 s | 1.05 (0.70) s |
| whole `Refine` (with the H1 autoupdate) | 8.85 s | 1.70 / 2.67 s | 31.2 s | 5.69 s |
| peak memory (process) | 1089 MB | 1624 / 1615 MB | 527 MB | 603 MB |

Mac M1 Max, load ≈ 20 (other jobs); tensor 8 threads, load 60–65 (old sweep and local of the same build, run back to
back). A later pair at load 28: old sweep 25.9 s, local 2.68 s (9.7×); the fes autoupdate is the same in both
(1.54 / 1.57 s), also with `numactl --interleave=all`. The local path keeps more memory: the lookup tables (≈ 12 bytes
per edge and face), slack in the vertex rows, and arrays that grow by doubling instead of being rebuilt to size.
What is left per level is O(#changed) (Mac profile: the sort of the new faces and edges, the cut-edge hash lookups of
the hanging check, the slot lists) plus a few O(N) passes that cost little: the scan of the refinement flags, one
`ComputeNVertices`, `CalcSurfacesOfNode`, `RebuildSurfaceElementLists` (surface only). f636f652 drops the largest
one (the marks scan wrote `marked = 0` into every tet): Mac 1.01 → 0.89 s.

2D and the full path (7c4f1b05): `Bisect` renumbered the new points for periodic consistency also on meshes without
identifications, where the order is the identity (a map entry per new point and a pass over all elements); now skipped
then. 2D L-shape AFEM loop (P1, θ = 0.5, MRC, Mac, 8 threads, to 1.88e6 dofs in 21 levels): refine 7.62 → 5.97 s,
same mesh as the old code over 10 levels (elements, segments, points, parents). The local path itself is 3D only; in
that 2D run the mesh grows 1.73× per level, so ~42 % of the elements are new on every level anyway.

In the AFEM study's own script (`run_localasm_cost`: H1 P1 + autoupdate L2 P0, full and incremental P1 assembly every
level; tensor, 8 threads; before = the same NGSolve with netgen fe3ecde8; summary `results/local_bisection_localasm_tensor.json`):

| | 164k dofs, 45 graded levels: before | after | before (2nd) | after (2nd, f636f652) | 2.2M dofs (4 uniform + 15 graded): before | after |
|---|---|---|---|---|---|---|
| `Refine`, all levels | 29.3 s | 9.6 s | 31.5 s | 8.2 s | 254.6 s | 69.9 s |
| netgen part | 25.4 s | **3.5 s** | 27.4 s | **3.3 s** | 205.7 s | **21.6 s** |
| of it topology | 18.9 s | 1.9 s | 20.6 s | 1.8 s | 114.6 s | 9.7 s |
| netgen, graded levels only | = | = | = | = | 192.7 s | **8.3 s** |
| netgen, last level | 1.18 s | 0.074 s | | | 16.5 s | 0.27 s |
| fes autoupdate signal | 3.9 s | 6.1 s | 4.1 s | 4.9 s | 48.7 s | 48.1 s |
| full assembly | 10.3 s | 15.8 s | 11.1 s | 12.6 s | 112.2 s | 113.6 s |
| peak memory | 1.1 GB | 1.2 GB | | | 31.8 GB | 31.7 GB |

Matrices exact in every run (incremental vs full ≤ 1.3e-15, same pattern). Load 30–60 (shared machine). At 2.2M dofs
the uniform steps take the full path (12.1 s for the step to 12.6M tets) and the first graded level after them 4.0 s
(the lookup tables are built once after a full update); every later graded level 0.24–0.36 s instead of 11–17 s.
Open point: at 164k dofs the NGSolve-side times are higher after (fes signal +0.8 s, full assembly +1.5 s in the 2nd
pair). The same build with `NETGEN_BISECT_FULL=1` gives 4.35 s / 11.3 s, so part of it comes with the local path; at
2.2M dofs and on the Mac there is no such difference. Not explained yet; a guess is memory placement on this 4-socket
machine (the local path grows the element and topology arrays by single-threaded copies, the full path refills them
in parallel). The net gain is 21–24 s of 30 s at 164k.

## netgen: `GeometryEdge::PointBetween` noise under deep bisection (branch `fix-pointbetween-deep-bisection`, netgen submodule)

`PointBetween` re-evaluated every bisection midpoint on the OCC curve (`newp = GetPoint(t)`), whose evaluation carries
absolute noise of ~1e-16. Refining repeatedly towards a point on an OCC edge, midpoints of neighbouring segments
coincide once the element size reaches ~1e-16 (depth ~53): zero-determinant elements, NaN in the assembled matrix,
and a misleading "CalcLU: matrix singular" from the block-Jacobi smoother of `Preconditioner(a, "multigrid")` in `Assemble`.
Fix: if `|p2 - p1| < 1e4·eps·max(1, edge length)`, keep the linear midpoint (the sag at that size is far below
resolution). Larger segments follow the old path; circle, `Curve(3)`, 5 refinements: coordinates identical to the
bit (max difference 0.0).
Test: `tests/pytest/test_occ_deep_bisection.py` (OCC 2×2 checkerboard, bisection towards the cross point to depth 85,
assemble with the multigrid preconditioner at every step). Before: fails at depth 53 (1 297 dofs, 0.3 s). After: passes
to depth 85, 1.1 s. Mac, dev build 6.2.2608-457.
Possible follow-up (not done): a degenerate-element / NaN check in `Assemble` naming the element.

## Stack update 2026-11-18: old fork build against the merged one (`bench_stack_ab.py`, `ab_stack.sh`)
Old = 6.2.2608-457-g8066f9df1 (`install-dev`, the fork before the merge), new = 6.2.2608-525-g800993af9 (upstream
d759c94ee merged, plus fix-bla-svd-accelerate, feature-btdtb-constd, fix-prolongation-leveldofs). −Δu+u=1, H1 order 2,
unit cube, nested refinement, 8 threads, Mac M1 Max; minimum over 4 processes × 5 repetitions
(`results/stack_ab_summary.txt`, `python3 compare_stack_ab.py` for the round-off check).
- Same numbers: solution of the multigrid-CG solve, block Gauss-Seidel with `patches`, matrix-free apply, Eigh, SVD
  agree to ≤ 1.4e-14 relative at every size (2.8e3 … 1.17e6 dofs); CG iterations identical (10, 13, 14, 16).
- Times at 1.17e6 dofs (old → new): assembly 0.24 → 0.24 s (focused rerun, 3×15 repetitions; the ×1.2 of the
  first pass was noise), MG-CG 2.16 → 2.03 s, Smooth with patches 0.087 → 0.085 s, matrix-free apply 0.140 → 0.083 s
  (constant-D path), sparse apply 7.3 → 7.2 ms; Eigh 400 and SVD 2000×300 unchanged. Process wall 9.3 → 8.7 s.
- `tests_ab.py` (test files of the new tree): new passes all; old fails `test_bla_dense_linalg.py` (3, the Accelerate
  SVD fix) and segfaults in upstream's `test_fuzz_la.py`.

**Inverse keep_alive withdrawn (2026-11-18).** The fork's `py::keep_alive` on `BaseMatrix.Inverse` (c07ffbefc) is
reverted: upstream now raises "the matrix does not exist anymore" instead of crashing when the matrix of a sparse
factorization is gone (`test_fuzz_la.py::test_inverse_update_after_matrix_died`), and the keep_alive contradicted
that test. `test_inverse_temporary.py` went with it.

## GitLab merge requests (2026-11-18)

**Where.** The official projects are `ngsolve/ngsolve` and `ngsolve/netgen` on `gitlab.tuwien.ac.at` (TU Wien SSO, not
public; GitHub NGSolve/* is a mirror: on 2026-11-18 both masters were identical, d759c94ee and netgen 6612bca8).
Evidence: upstream merge commits e6b0c0d8a ("…of ssh://gitlab.tuwien.ac.at:822/ngsolve/ngsolve") and f20bde6ca, and
"See merge request ngsolve/netgen!N". CONTRIBUTING.md itself only says "pull request on GitHub". Remotes `gitlab` =
`ssh://git@gitlab.tuwien.ac.at:822/ngsolve/{ngsolve,netgen}.git` (SSH port 822, key `~/.ssh/id_ed25519`); Edoardo
(`edoardo.bonetti`) has push rights on both, so MR branches go into the projects directly.

**Branches.** One local branch `mr/<slug>` per change (29 ngsolve, 5 netgen), cherry-picked onto GitLab master;
conflicts resolved to the fork's merged version of the files. Commit messages cleaned (no unpublished names, no
fork-only hashes); `public-check` clean on every branch and MR text. List, bases, tests, conflicts and results:
`~/Applications/ngsuite/mr/TABLE.md`; MR texts `~/Applications/ngsuite/mr/texts/<slug>.md`.
Stacks (an MR that needs another): fix-prolongation-leveldofs on fix-l2-prolongation-refined (H1 hoprolongation on a
refined mesh goes through the L2 prolongation and crashed once the level check let it through); fix-hdiv-hoprolongation-2d
and feature-hcurlcurl-prolongation on fix-prolongation-leveldofs; fix-svd-accelerate on feature-bla-dense-linalg;
feature-block-forward-substitution on feature-sparse-extract, feature-block-tridiagonal on that; feature-tendexlines
needs netgen feature-fieldlines-parallel, feature-refine1d needs netgen feature-bisect-1d.

**Tests** (side build `~/Applications/ngsuite/mr/install`, Mac M1 Max, RelWithDebInfo, 5 build jobs; every branch built
and tested alone, plus its test files on unmodified master): all 34 branches pass; every bug-fix test fails on master
(e.g. Orthogonalize 30/64, IRSpace 6/6, dual inverse 8/13, prolongation levels 25/40). Perf-only branches
(condensation LU, refine cluster skip, netgen field lines) give the same test results on master and branch.
Field lines against today's master (which traces in parallel since 2231ddaf), 46,531 tets, 2000 lines:
1 thread 9.23 → 1.71 s, 8 threads 1.31 → 0.36 s, same segments (`bench_fieldlines.py`, results
`fieldlines_mr{master,branch}_t{1,8}_*.json`).

**Pitfall found on the way.** A second superbuild found Netgen.app through PATH (`/Applications/Netgen.app/Contents/MacOS`),
not only through NETGENDIR: NGSolve compiled against the fork's netgen headers and segfaulted in `Mesh()`.
`mr/build.sh` removes Netgen.app from PATH, pins `Netgen_DIR`, refuses a wrong cache and smoke-tests a mesh.

Later the same day: refine-cluster MR reduced to one commit (the profiling timers dropped), two new MR branches for the
bugs above (`fix-hcurl-refined-space`, `fix-keep-internal-operators-error`), the NGSolve-update session's duplicate
`mr/<slug>` branches deleted (SHAs in `mr/deleted_duplicate_branches.txt`), `update.sh` merges `gitlab/master`.

**Not pushed.** Each MR is pushed and opened only on Edoardo's yes for that MR. Open points: the dual-inverse fix is also
GitHub PR NGSolve/ngsolve#102 (left untouched); the netgen field-lines MR replaces the loop of Schöberl's 2231ddaf
(5 days old), worth asking him first.

## Stack update 2026-11-25: GitLab master merged (variable H1 orders), one merge bug fixed

Merged into `ngsolve`: `origin/master` f81e5bdf8 (5d5cfe6eb) and `gitlab/master` 92e1dab52 (87fda35b0); netgen fork
merged first (c94abd40, contains upstream 47e97178 and the fork's 449bb149). One textual conflict
(`basiclinalg/CMakeLists.txt`: the fork's `dense_linalg.cpp` and upstream's `gemm_sme.cpp`, both kept).

**Merge bug, fixed in 27de66115.** Upstream c70289416 uses the fixed-order H1 elements (`H1HighOrderFEFO`, orders 1-3,
trigs and tets) whenever the order is constant (before: only with `fixedorder=True`). They pass the cached D⁻¹ to
`H1HighOrderFE` in `Generic()`; upstream hands over the slot of the vertex-order class, while the fork's
`H1HighOrderFE::SetDualInverse` takes the table and adds the class itself (b878c4c28). So the class was added twice:
`Set(cf, dual=True)` gave NaN on tets at orders 2 and 3. Seen as 4 failures of NGSolve's own suite
(`test_fespace_diffops::test_fespaces_3d`, `test_evaluate::test_eval_curved_surface`,
`test_mesh::test_mixedregion_gridfunction_setitem`, one `test_bem` case) that pass on pristine 92e1dab52 and on the
pre-merge fork. Fix: the space passes the table to the fixed-order elements too. New test
`tests/pytest/test_h1_dual_set_polynomial.py` (dual Set reproduces degree-k polynomials, orders 1-4, 2D/3D): 3/8 fail
before, 8/8 after; pristine upstream 8/8.
**Consequence for the MR:** `mr/fix-periodic-dual-inverse` replays cleanly onto 92e1dab52 but alone it would create
this NaN there (upstream's fixed-order path is now the default): 27de66115 has to go into that MR. Upstream still
fails `test_periodic_dual_set` 8/10 (H1 from order 3, HCurl/HDiv/HCurlCurl from order 2); the fork passes 10/10.

**Other checks (Mac, dev build 6.2.2608-587-g27de66115).** NGSolve's suite file by file: 2521 passed, no failures.
`test_fuzz_comp.py::test_huge_sizes` (upstream, 15 Nov) allocates ~13 GB on purpose: killed by the 12G cap of
`update.sh` on the fork and on pristine upstream alike, 30/30 with a 22G cap (6 s, peak 13.2 GB); `update.sh` now
deselects it. Upstream `test_h1_orders.py` 63/63. MR branches against 92e1dab52: all 31 `mr/*` replay cleanly except
`mr/feature-bla-dense-linalg` and `mr/fix-svd-accelerate` (the one-line CMakeLists conflict above).

## ngsjit: classes, parallel loops, integer arrays (2026-11-19; ngsolve-jit branch `jitclass`)

Gap (KG `ngs-jit-parallel-classes`): NGSolve has no Python-level parallel loop, `CompilePythonModule` pastes a
snippet inside `init()` (no namespace-scope code, so no C++ classes), and pybind11's `py::array_t` default
(`forcecast`) hands a kernel a converted copy whose writes are lost. A multithreaded, stateful kernel therefore had
to be hand-written C++. Fixed in the jit submodule (not in NGSolve itself), design in `jit/JITCLASS.md`:
- `IntArray` / `Int32Array` / `FloatArray`: buffer-protocol views (`FlatArray<T>`), dtype/1-D/contiguous/writable
  checked once per call, never copied;
- `for i in prange(n, grain=…)`: `ParallelForRange`, `+=` reductions (one atomic add per task), `atomic_add(a, i, x)`,
  `a[distinct(i)] += x`; races refused at decoration time;
- `@ngsjit.jitclass`: fields + compiled methods in one C++ struct, a `module_local` pybind11 class, on-disk cache,
  `ngsjit.reference(cls)` as the interpreted oracle.
Tests: `jit/tests/test_ndarray.py`, `test_prange.py`, `test_jitclass.py` (42). A multilevel solver's level sweeps
rewritten as one jitclass match the hand-written C++ in iterates (2e-14) and speed (one step at 1.02e6 dofs,
Mac, 8 threads: 16.2 ms jit vs 17.5 ms C++; 1.1e5 dofs: 2.56 vs 2.52 ms; numbers in `jit/JITCLASS.md` §6).
Upstream candidate (NGSolve, later): a `CompilePythonModule` variant that accepts namespace-scope code, and a
documented `ParallelFor` usable from compiled snippets.

## Static condensation in assembly: LU instead of the explicit inverse, optional block partition (2026-11-25; proposed, not implemented)
`BilinearForm(condense=True)` eliminates the LOCAL dofs of each element with one dense LapackInverse (getrf+getri) in
the assembly loop (comp/bilinearform.cpp, timers "static condensation", "static condensation mult"), and with
keep_internal stores that inverse as `inner_solve`. Measured on real element matrices of a 7-field space-time HDG
system (n_i = 1575 interior, n_b = 420 coupling dofs per quad, order 14; one thread): explicit inverse + the two
products 1.25e10 flops, 0.17 s (Mac M1) / 0.55–0.75 s (Xeon E7-8867 v3); LU + getrs for the n_b columns only, no API
change, 0.093 s (1.8× on the Mac). With a block partition of the local dofs by FESpace component in which the matrix is
block lower-triangular plus one border group (full row, a few column blocks), block forward substitution over the
nonzero blocks plus a Schur complement on the border group needs 4.4e9 flops (2.8× fewer), same result to 1e-14 … 1e-11.
API sketch: `BilinearForm(fes, condense=True, condense_blocks=[[2, 5], [3, 6], [1, 4], [0]], condense_border=1)` (component
groups in elimination order; the last `condense_border` groups form the border); without it, (1) LU + getrs. Store LU
factors instead of `inner_solve` and apply them with getrs. Gauss–Seidel on the border instead of the Schur complement is
not accurate enough there. Prototype: `scripts/rt_block_condense.py` (private research repo). KG `ngs-condense-block-elimination`.

## Dense product without a BLAS switch (2026-11-30; measured, proposed, not implemented)
ngbla multiplies dense matrices with its own SIMD kernel at every size; `CalcInverse` switches to LAPACK from n = 100,
the product has no such switch. `bench_dense_kernels.py` (one thread per process, k processes at once; results in
`results/dense_kernels_fork.json` and `results/dense_kernels_tensor_fork.json`), product C = A B in GFlop/s, ngbla / BLAS:

| machine | k at once | n = 32 | 128 | 256 | 1024 | 2048 | 1183 × 1183 × 364 |
|---|---|---|---|---|---|---|---|
| Mac M1 Max, Accelerate | 1 | 31 / 44 | 46 / 280 | 47 / 329 | 47 / 291 | 44 / 243 | 45 / 300 (6.7×) |
| Mac M1 Max, Accelerate | 8 | 211 / 207 | 335 / 687 | 338 / 740 | 311 / 440 | 263 / 397 | 279 / 448 (1.6×) |
| Xeon E7-8867 v3, OpenBLAS (numpy) | 1 | 17 / 10 | 30 / 28 | 32 / 33 | 31 / 36 | 27 / 34 | 30 / 35 (1.1×) |
| Xeon E7-8867 v3, OpenBLAS (numpy) | 16 | 152 / 91 | 221 / 264 | 219 / 311 | 222 / 399 | 234 / 467 | 234 / 381 (1.6×) |

Categories: below n ≈ 64 ngbla is faster; from n ≈ 128 on Apple silicon BLAS is 5–7× faster on one thread and 1.4–2.2×
in a parallel loop (Accelerate's kernel scales 1.5–2.4× from 1 to 8 at once, ngbla's 6–7×); on the x86 server the two are
equal on one thread (measured on a shared machine at load 30, ±30 %; MKL not measured). The dense inverse is already on
the fast path (as fast or faster than numpy at every size). Results agree to 1e-10, so this is an optimisation, not a bug.
Proposal: a size switch to `dgemm` in the matrix product (`BASE_LapackMult` exists in `ng_lapack.hpp`) for
min(n, m, k) ≳ 128, at least on Apple silicon. For static condensation with element blocks of about 1000 unknowns:
5–7× on the three products in a serial loop, 1.4–2.2× in a parallel one.

## A GPU unsymmetric sparse direct solver via cuDSS (2026-12-02; proposed, not implemented)
`ngscuda` provides `DeviceSparseMatrix` (SpMV), `DeviceBlockGaussSeidel` and `DeviceSparseCholesky`, but the GPU direct
solver is **SPD only** — there is no GPU *unsymmetric* sparse direct solver. Non-symmetric sparse systems from upwind /
DG discretisations (structurally symmetric pattern, numerically unsymmetric) therefore have no GPU factorisation path:
they stay on the CPU UMFPACK, which dominates the cost at ~1e6 unknowns (tens of seconds per factor, super-linear).
GPU iterative (`DeviceSparseMatrix` + `DeviceBlockGaussSeidel`) needs a preconditioner that indefinite systems of this
kind lack (element-block Gauss–Seidel takes hundreds of iterations). CPU-side ordering does not help either: such a
condensed trace matrix is dense-blocked (fill ≈ 16× independent of COLAMD vs METIS) and irreducible (its block-triangular
form is a single block), so KLU and nested dissection give no win, and UMFPACK's multifrontal BLAS-3 is already optimal.

Proposal: a `DeviceSparseLU : BaseMatrix` linked against NVIDIA **cuDSS** (analyse → factor → solve on the device),
registered as `inverse="cudss"` in the `sparsematrix.cpp` inverse dispatch and the `python_linalg` solver list, mirroring
`UmfpackInverse`; keep the device CSR across a Newton step to reuse the factor. Scope the PCIe-transfer and device-memory
cost on an H100 before building — this is a large effort with uncertain payoff. Alternative if cuDSS is not wired in: a
GPU batched-dense path (`cuda_ngbla`) for the static-condensation element blocks, which speeds assembly but not the
trace factor.

## Fixed in the fork (HDivDivFacet edge shapes: merged into `ngsolve` 2026-12-05, not upstream)
- **`HDivDivFacetSpace`: wrong barycentric coordinate in the tet edge shapes on BBND** (found 2026-11-09 by reading
  the source, element catalogue). `comp/Hddf.cpp:432` (`HDivDivFacetHOElement<ET_TET>::CalcShape`, `VB == BBND`)
  built the edge bubbles `λ_a λ_b P_i(λ_a − λ_b) t⊗t` from `lam[4] = {ip(0), ip(1), ip(3), 1-ip(0)-ip(1)-ip(2)}`.
  `ip(3)` reads past the three coordinates of `IntegrationPoint::pi[3]` and returns the weight, so the three edge
  shapes at vertex 2 were wrong. Same typo in the commented-out block of `CalcDivShape` (line 501), fixed too.
  **This is a bug in current master** (6e701b568 has the same lines; `comp/Hddf.cpp` is identical in the fork, so the
  commit cherry-picks cleanly). Fix: `ip(3)` → `ip(2)`, branch `fix-hddf-edge-ip` (c80d85a53, on `ngsolve`
  1a293621e). Test `tests/pytest/test_hddf_edge_shapes.py`: on the reference tet (identity map) the BBND mass-matrix
  diagonal of each edge shape must be `|e|^5/30` (i = 0) and `|e|^5/210` (i = 1), orders 1 and 2.
  Before (dev build 6.2.2608-343, order 1): edges at vertex 2 give 0.0239 instead of 1/30 = 0.0333 and 0.1353 instead
  of √2^5/30 = 0.1886; the other three edges are exact. 2 of 2 fail. After: 2 of 2 pass; full `tests/pytest`
  (without `mpi_only`) 685 passed, 33 skipped (`update_20261109_hddf_dev_ngsolve_pytest.log`). Merged into
  `ngsolve` on 2026-12-05; not sent upstream (rule above).

## Found, not fixed yet (local fix to do)
- **`HDivDivFacetSpace::GetDofNrs` in 3D does not match the element** (found 2026-11-09 while testing the fix above;
  reproduced on one reference tet, order 1). `comp/Hddf.cpp:964`: (1) the face dofs are `dofs_per_face * f + i`
  without `first_facet_dof`, so they overlap the edge dofs (one tet gives dnums
  `[2,4,5,0,1,3, 9,10,11,6,7,8,3,4,5,0,1,2]`, ndof 18); (2) the list is edges then faces, while
  `HDivDivFacetHOElement<ET_TET>` numbers face shapes first (`base = facenr*ndoftrig`) and edge shapes after
  (`base = 4*TetNDofFace + enr*order`). Assembled BBND mass on that tet: the global diagonal at an edge dof differs
  from the local edge-shape entry (e.g. 0.1886 vs 0.0333). Any assembled 3D problem with this space is affected.
  The documented `bubble` flag is also never read. Status: not fixed, no branch yet.
