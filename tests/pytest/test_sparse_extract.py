"""SparseMatrix.Extract(rows, cols): the submatrix A[rows, cols] as a new SparseMatrix."""
import numpy as np
import pytest
from ngsolve import H1, BilinearForm, Mesh, dx, grad, x, y
from ngsolve.la import SparseMatrixd
from netgen.geom2d import unit_square


def _random_sparse(n, m, density, rng):
    mask = rng.random((n, m)) < density
    if n == m:
        mask[np.arange(n), np.arange(n)] = True          # with a dominant diagonal below: square blocks invertible
    i, j = np.nonzero(mask)
    v = rng.standard_normal(len(i)) + 10.0 * (i == j)
    A = SparseMatrixd.CreateFromCOO(list(i), list(j), list(v), n, m)
    dense = np.zeros((n, m))
    dense[i, j] = v
    return A, dense


def _dense(B):
    i, j, v = B.COO()                                   # NGS-GAP: ngs-sparse-slicing (test oracle: dense copy of the result)
    out = np.zeros((B.height, B.width), dtype=np.asarray(v).dtype)
    out[np.asarray(i), np.asarray(j)] = np.asarray(v)
    return out


def test_extract_matches_dense():
    rng = np.random.default_rng(1)
    A, D = _random_sparse(60, 50, 0.15, rng)
    rows = rng.permutation(60)[:23]
    cols = rng.permutation(50)[:17]                    # unsorted: the result must still be a valid (sorted) matrix
    B = A.Extract(rows, cols)
    assert (B.height, B.width) == (23, 17)
    assert np.allclose(_dense(B), D[np.ix_(rows, cols)])
    xv = rng.standard_normal(17)                        # products work on the new matrix
    vx = B.CreateRowVector(); vx.FV().NumPy()[:] = xv
    yv = B.CreateColVector(); yv.data = B * vx
    assert np.allclose(yv.FV().NumPy(), D[np.ix_(rows, cols)] @ xv)


def test_extract_complex_assembled():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    V = H1(mesh, order=2, complex=True)
    u, v = V.TnT()
    a = BilinearForm(grad(u) * grad(v) * dx + (1 + 1j * x) * u * v * dx).Assemble()
    D = _dense(a.mat)
    rng = np.random.default_rng(4)
    rows = rng.permutation(V.ndof)[:15]
    cols = rng.permutation(V.ndof)[:11]
    B = a.mat.Extract(rows, cols)
    assert np.allclose(_dense(B) if B.nze else np.zeros((15, 11)), D[np.ix_(rows, cols)])


def test_extract_repeated_rows_and_contiguous_blocks():
    rng = np.random.default_rng(2)
    A, D = _random_sparse(40, 40, 0.2, rng)
    rows = np.array([3, 3, 7, 0])
    B = A.Extract(rows, np.arange(40))
    assert np.allclose(_dense(B), D[rows])
    blk = A.Extract(np.arange(10, 25), np.arange(10, 25))
    assert np.allclose(_dense(blk), D[10:25, 10:25])
    inv = blk.Inverse(inverse="umfpack")               # the block is a usable SparseMatrix
    xv = blk.CreateColVector(); xv.FV().NumPy()[:] = 1.0
    z = (inv * xv).Evaluate()
    assert np.allclose(D[10:25, 10:25] @ z.FV().NumPy(), 1.0)


def test_extract_errors():
    rng = np.random.default_rng(3)
    A, _ = _random_sparse(10, 10, 0.3, rng)
    with pytest.raises(IndexError):
        A.Extract(np.array([10]), np.array([0]))
    with pytest.raises(IndexError):
        A.Extract(np.array([0]), np.array([-1]))
    with pytest.raises(ValueError):
        A.Extract(np.array([0]), np.array([1, 1]))
