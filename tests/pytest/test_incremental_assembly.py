"""test_incremental_assembly: BilinearForm.AssembleIncremental after mesh.Refine, SparseMatrix.ReplaceRows and
BilinearForm.ElementMatricesCOO.

Purpose: after a local refinement the incremental matrix (rows of the dofs of the changed elements rebuilt from
the element matrices of the elements touching them, every other row copied) equals a full assembly on every
level, entrywise up to roundoff (<= 1e-12 relative) and with the same sparsity pattern (same CSR column arrays).

Checks:
- 3D graded hierarchy (two cubes touching at a vertex, K = 1e6 on them, P1, 1 uniform + 6 graded levels, bisection
  towards the vertex), non-symmetric and symmetric storage, serial and with the TaskManager;
- the changed elements found from netgen's parent array equal those of a comparison of the element arrays;
- 2D graded hierarchy, a stiffness + mass form with an x-dependent coefficient;
- a later full Assemble() at the same level gives the same matrix (the form adds into the new matrix);
- fallbacks: first call, two refinements between calls, H1 order 2, a GridFunction coefficient (and
  check_coefficients=False for a prolongated P0 coefficient), a call without refinement is a no-op;
- ReplaceRows against a dense reference and its checks; ElementMatricesCOO summed equals the full matrix.
Command: python3 -m pytest -q test_incremental_assembly.py (about 10 s).
"""
import numpy as np
import pytest
from netgen.csg import CSGeometry, OrthoBrick, Pnt
from netgen.geom2d import unit_square
from ngsolve import *


def two_cubes_mesh(maxh=0.25):
    """(-1/2, 1/2)^3 with the cubes (-1/2, 0)^3 and (0, 1/2)^3 as material "c" (they touch at the origin)."""
    geo = CSGeometry()
    c1 = OrthoBrick(Pnt(-0.5, -0.5, -0.5), Pnt(0, 0, 0)).mat("c")
    c2 = OrthoBrick(Pnt(0, 0, 0), Pnt(0.5, 0.5, 0.5)).mat("c")
    box = OrthoBrick(Pnt(-0.5, -0.5, -0.5), Pnt(0.5, 0.5, 0.5))
    geo.Add(c1)
    geo.Add(c2)
    geo.Add((box - c1 - c2).mat("bg"))
    return Mesh(geo.GenerateMesh(maxh=maxh))


def elements(mesh):
    """(ne, nv) 0-based vertex numbers of the volume elements of the netgen mesh"""
    ng = mesh.ngmesh
    if mesh.dim == 3:
        e = ng.Elements3D().NumPy()
        return e["nodes"][:, :4].astype(np.int64) - 1
    e = ng.Elements2D().NumPy()
    return e["nodes"][:, :3].astype(np.int64) - 1


def mark_graded(mesh, uniform):
    """refinement flags: everything (uniform), or the elements with a vertex within 2 diameters of the origin"""
    ng = mesh.ngmesh
    els = ng.Elements3D() if mesh.dim == 3 else ng.Elements2D()
    flags = els.NumPy()["refine"]
    if uniform:
        flags[:] = True
        return
    pts = np.asarray(ng.Coordinates())
    T = elements(mesh)
    d = np.linalg.norm(pts, axis=1)
    near = T[np.flatnonzero(d[T].min(axis=1) < 1e-14)]
    X = pts[near]
    h = np.max(np.linalg.norm(X[:, :, None, :] - X[:, None, :, :], axis=-1))
    flags[:] = d[T].min(axis=1) <= 2 * h


def changed_by_compare(T0, T1):
    """the slots whose vertex set changed, and the appended ones (the reference for the parent-array rule)"""
    ne0 = len(T0)
    s0, s1 = np.sort(T0, axis=1), np.sort(T1[:ne0], axis=1)
    return np.concatenate([np.flatnonzero(np.any(s0 != s1, axis=1)), np.arange(ne0, len(T1))])


def assert_same(A, B, tol=1e-12):
    """same CSR pattern, entries equal up to tol relative to ||B||_F"""
    va, ca, fa = (np.array(x) for x in A.CSR())  # NGS-GAP: ngs-sparse-slicing (pattern check)
    vb, cb, fb = (np.array(x) for x in B.CSR())  # NGS-GAP: ngs-sparse-slicing (pattern check)
    assert A.height == B.height and A.width == B.width
    assert np.array_equal(fa, fb), "row pointers differ"
    assert np.array_equal(ca, cb), "column indices differ"
    assert np.linalg.norm(va - vb) <= tol * np.linalg.norm(vb)


@pytest.mark.parametrize("symmetric_storage", [False, True])
@pytest.mark.parametrize("threads", [0, 4])
def test_graded_3d_equals_full(symmetric_storage, threads):
    mesh = two_cubes_mesh()
    K = mesh.MaterialCF({"c": 1e6, "bg": 1.0})
    fes = H1(mesh, order=1, dirichlet=".*")
    u, v = fes.TnT()
    flags = dict(symmetric=symmetric_storage, symmetric_storage=symmetric_storage)
    a = BilinearForm(fes, **flags)
    a += K * grad(u) * grad(v) * dx

    def run():
        a.AssembleIncremental()
        info = a.incremental_info
        assert not info["incremental"] and info["reason"] == "first assembly"
        for level, uniform in enumerate([True] + [False] * 6):
            T0 = elements(mesh)
            mark_graded(mesh, uniform)
            mesh.Refine()
            a.AssembleIncremental(max_fraction=1.0)          # incremental even where everything changed
            info = a.incremental_info
            assert info["incremental"], info["reason"]
            assert info["changed"] == len(changed_by_compare(T0, elements(mesh)))
            if level >= 4:                                # local: on the fine graded levels most elements are untouched
                assert info["changed"] < mesh.ne / 2
                assert info["ring"] < mesh.ne / 2
            b = BilinearForm(fes, **flags)
            b += K * grad(u) * grad(v) * dx
            b.Assemble()
            assert_same(a.mat, b.mat)
            assert a.mat.height == fes.ndof

    if threads:
        SetNumThreads(threads)
        with TaskManager():
            run()
    else:
        run()


def test_changed_elements_match_compare():
    """netgen's parent array gives exactly the slots whose vertex set changed, plus the appended elements"""
    mesh = two_cubes_mesh(0.3)
    fes = H1(mesh, order=1)
    u, v = fes.TnT()
    a = BilinearForm(grad(u) * grad(v) * dx)
    a.AssembleIncremental()
    for uniform in [False, True, False, False]:
        T0 = elements(mesh)
        mark_graded(mesh, uniform)
        mesh.Refine()
        ref = changed_by_compare(T0, elements(mesh))
        a.AssembleIncremental(changed=ref, max_fraction=1.0)     # explicit list
        assert a.incremental_info["incremental"]
        assert a.incremental_info["changed"] == len(ref)
        b = BilinearForm(grad(u) * grad(v) * dx)
        b.Assemble()
        assert_same(a.mat, b.mat)


def test_graded_2d_stiffness_mass_x_dependent():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.2))
    fes = H1(mesh, order=1)
    u, v = fes.TnT()
    c = 1 + x * x + y          # fixed (not changing) but not constant: still exact, the ring is recomputed
    form = c * grad(u) * grad(v) * dx + (2 + x) * u * v * dx
    a = BilinearForm(form)
    a.AssembleIncremental()
    for uniform in [True, False, False, False, False]:
        mark_graded(mesh, uniform)
        mesh.Refine()
        a.AssembleIncremental()
        info = a.incremental_info
        if uniform:      # everything changed: the full assembly is cheaper and is done
            assert not info["incremental"] and "max_fraction" in info["reason"]
            assert info["ring"] == 0     # decided before the ring was built
        else:
            assert info["incremental"], info["reason"]
        b = BilinearForm(form)
        b.Assemble()
        assert_same(a.mat, b.mat)


def test_full_assemble_after_incremental():
    """a later Assemble() at the same level adds into the new matrix"""
    mesh = two_cubes_mesh(0.3)
    fes = H1(mesh, order=1)
    u, v = fes.TnT()
    a = BilinearForm(grad(u) * grad(v) * dx)
    a.AssembleIncremental(max_fraction=1.0)
    mark_graded(mesh, False)
    mesh.Refine()
    a.AssembleIncremental(max_fraction=1.0)
    assert a.incremental_info["incremental"]
    A = a.mat
    a.Assemble()
    assert a.mat is not None
    b = BilinearForm(grad(u) * grad(v) * dx)
    b.Assemble()
    assert_same(a.mat, b.mat)
    assert_same(A, b.mat)         # the same object, reassembled in place


def test_fallbacks():
    mesh = two_cubes_mesh(0.3)
    fes = H1(mesh, order=1)
    u, v = fes.TnT()
    a = BilinearForm(grad(u) * grad(v) * dx)
    a.AssembleIncremental(max_fraction=1.0)
    a.AssembleIncremental(max_fraction=1.0)                                  # nothing changed: no-op
    assert a.incremental_info["incremental"] and a.incremental_info["changed"] == 0
    for _ in range(2):
        mark_graded(mesh, False)
        mesh.Refine()
    a.AssembleIncremental(max_fraction=1.0)
    assert not a.incremental_info["incremental"]
    assert "not exactly one refinement" in a.incremental_info["reason"]
    mark_graded(mesh, False)
    mesh.Refine()
    a.AssembleIncremental(max_fraction=1.0)                                  # back on track after the full assembly
    assert a.incremental_info["incremental"]

    # matrix replaced by a plain Assemble: the next call assembles fully
    mark_graded(mesh, False)
    mesh.Refine()
    a.Assemble()
    mark_graded(mesh, False)
    mesh.Refine()
    a.AssembleIncremental(max_fraction=1.0)
    assert "outside AssembleIncremental" in a.incremental_info["reason"]

    mark_graded(mesh, True)                                  # uniform: everything changes
    mesh.Refine()
    a.AssembleIncremental()
    assert not a.incremental_info["incremental"] and "max_fraction" in a.incremental_info["reason"]
    b = BilinearForm(grad(u) * grad(v) * dx)
    b.Assemble()
    assert_same(a.mat, b.mat)

    fes2 = H1(mesh, order=2)
    u2, v2 = fes2.TnT()
    a2 = BilinearForm(grad(u2) * grad(v2) * dx)
    assert "order 1" in a2.IncrementalAssemblyUnsupported()

    # a GridFunction coefficient: full assembly unless the caller says it did not change
    L2c = L2(mesh, order=0)
    k = GridFunction(L2c)
    k.Set(1 + mesh.MaterialCF({"c": 1e3, "bg": 0}))
    a3 = BilinearForm(k * grad(u) * grad(v) * dx)
    assert "GridFunction" in a3.IncrementalAssemblyUnsupported()
    assert a3.IncrementalAssemblyUnsupported(check_coefficients=False) == ""
    a3.AssembleIncremental(max_fraction=1.0)
    mark_graded(mesh, False)
    mesh.Refine()                    # the L2 P0 GridFunction is prolongated: unchanged on unchanged elements
    a3.AssembleIncremental(max_fraction=1.0)
    assert not a3.incremental_info["incremental"] and "GridFunction" in a3.incremental_info["reason"]
    mark_graded(mesh, False)
    mesh.Refine()
    a3.AssembleIncremental(check_coefficients=False, max_fraction=1.0)
    assert a3.incremental_info["incremental"]
    b3 = BilinearForm(k * grad(u) * grad(v) * dx)
    b3.Assemble()
    assert_same(a3.mat, b3.mat)


def test_replace_rows():
    rng = np.random.default_rng(1)
    n, m = 7, 10
    D = np.zeros((n, n))
    for _ in range(20):
        D[rng.integers(n), rng.integers(n)] = rng.normal()
    np.fill_diagonal(D, 1.0)
    r, c = np.nonzero(D)
    A = la.SparseMatrixd.CreateFromCOO(r, c, D[r, c], n, n)
    rows = np.array([1, 4, 7, 9])
    newrows = {1: {0: 2.0, 3: -1.0}, 4: {}, 7: {2: 5.0, 7: 1.0, 8: 3.0}, 9: {9: 4.0}}
    ptr = np.cumsum([0] + [len(newrows[i]) for i in rows])
    cols = np.concatenate([sorted(newrows[i]) for i in rows]).astype(np.int32)
    vals = np.concatenate([[newrows[i][j] for j in sorted(newrows[i])] for i in rows])
    B = A.ReplaceRows(m, m, rows, ptr, cols, vals)
    ref = np.zeros((m, m))
    ref[:n, :n] = D
    for i in rows:
        ref[i, :] = 0
        for j, val in newrows[i].items():
            ref[i, j] = val
    rb, cb, vb = (np.array(x) for x in B.COO())  # NGS-GAP: ngs-sparse-slicing (pattern check)
    dense = np.zeros((m, m))
    dense[rb, cb] = vb
    assert np.array_equal(dense, ref)
    assert B.height == m and B.width == m
    assert B.nze == np.count_nonzero(D[[i for i in range(n) if i not in rows]]) + len(cols)
    with pytest.raises(Exception, match="sorted"):
        A.ReplaceRows(m, m, rows[::-1].copy(), ptr, cols, vals)
    with pytest.raises(Exception, match="appended"):
        A.ReplaceRows(n - 1, n, rows[:1], ptr[:2], cols[:2], vals[:2])


def test_element_matrices_coo():
    mesh = two_cubes_mesh(0.3)
    K = mesh.MaterialCF({"c": 10.0, "bg": 1.0})
    fes = H1(mesh, order=1)
    u, v = fes.TnT()
    a = BilinearForm(K * grad(u) * grad(v) * dx + u * v * dx)
    a.Assemble()
    r, c, val = a.ElementMatricesCOO(np.arange(mesh.ne))
    assert len(r) == 16 * mesh.ne
    B = la.SparseMatrixd.CreateFromCOO(np.array(r), np.array(c), np.array(val), fes.ndof, fes.ndof)
    rb, cb, vb = (np.array(x) for x in B.COO())  # NGS-GAP: ngs-sparse-slicing (pattern check)
    ra, ca, va = (np.array(x) for x in a.mat.COO())  # NGS-GAP: ngs-sparse-slicing (pattern check)
    Da, Db = np.zeros((fes.ndof,) * 2), np.zeros((fes.ndof,) * 2)
    Da[ra, ca] = va
    Db[rb, cb] = vb
    assert np.linalg.norm(Da - Db) <= 1e-12 * np.linalg.norm(Da)
