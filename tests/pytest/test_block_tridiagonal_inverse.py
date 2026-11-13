"""la.BlockTridiagonalInverse: inverse of a sparse matrix that is block tridiagonal over given groups of dofs."""
import numpy as np
import pytest
from ngsolve.la import BlockTridiagonalInverse, SparseMatrixd


def _chain(sizes, rng, perm=True, density=0.5):
    """random sparse matrix, block tridiagonal over consecutive groups of the given sizes, dofs randomly renumbered"""
    n = sum(sizes)
    grp = np.repeat(np.arange(len(sizes)), sizes)
    mask = (rng.random((n, n)) < density) & (np.abs(grp[:, None] - grp[None, :]) <= 1)
    mask[np.arange(n), np.arange(n)] = True
    i, j = np.nonzero(mask)
    v = rng.standard_normal(len(i)) + 5.0 * (i == j)
    p = rng.permutation(n) if perm else np.arange(n)     # dof k of the chain is dof p[k] of the matrix
    A = SparseMatrixd.CreateFromCOO(list(p[i]), list(p[j]), list(v), n, n)
    starts = np.r_[0, np.cumsum(sizes)]
    groups = [p[starts[g]:starts[g + 1]].astype(np.int32) for g in range(len(sizes))]
    return A, groups


@pytest.mark.parametrize("sizes,perm", [([5, 7, 3, 9, 4], True), ([12] * 10, False), ([1, 1, 1], True), ([20], True)])
def test_matches_umfpack(sizes, perm):
    rng = np.random.default_rng(sum(sizes))
    A, groups = _chain(sizes, rng, perm)
    Binv = BlockTridiagonalInverse(A, groups)
    Uinv = A.Inverse(inverse="umfpack")
    x = A.CreateColVector(); x.FV().NumPy()[:] = rng.standard_normal(A.height)
    y1 = (Binv * x).Evaluate(); y2 = (Uinv * x).Evaluate()
    d = y1.CreateVector(); d.data = y1 - y2
    assert d.Norm() < 1e-10 * y2.Norm()
    r = (A * y1).Evaluate(); r.data -= x
    assert r.Norm() < 1e-10 * x.Norm()
    assert Binv.ngroups == len(sizes)


def test_outside_dofs_are_zero():
    rng = np.random.default_rng(3)
    A, groups = _chain([4, 4, 4], rng, perm=False)
    Binv = BlockTridiagonalInverse(A, groups[:2])            # only the first 8 dofs; they must not couple to group 2
    x = A.CreateColVector(); x[:] = 1.0
    y = (Binv * x).Evaluate()
    assert np.all(y.FV().NumPy()[8:] == 0.0)


def test_rejects_non_neighbour_coupling():
    A = SparseMatrixd.CreateFromCOO([0, 1, 2, 0], [0, 1, 2, 2], [2.0, 2.0, 2.0, 1.0], 3, 3)
    with pytest.raises(Exception):
        BlockTridiagonalInverse(A, [np.array([0], np.int32), np.array([1], np.int32), np.array([2], np.int32)])
    with pytest.raises(Exception):
        BlockTridiagonalInverse(A, [np.array([0, 1], np.int32), np.array([1, 2], np.int32)])   # dof in two groups
