"""la.BlockForwardSubstitution: y = L^{-1} x for a block lower-triangular L (block inverses + lower couplings)."""
import numpy as np
import pytest
from ngsolve.la import BlockForwardSubstitution, SparseMatrixd


def _block_lower(bounds, density, rng):
    n = bounds[-1]
    blk = np.searchsorted(bounds, np.arange(n), side="right") - 1
    mask = (rng.random((n, n)) < density) & (blk[:, None] >= blk[None, :])   # block lower triangular
    mask[np.arange(n), np.arange(n)] = True
    i, j = np.nonzero(mask)
    v = rng.standard_normal(len(i)) + 10.0 * (i == j)
    return SparseMatrixd.CreateFromCOO(list(i), list(j), list(v), n, n)


@pytest.mark.parametrize("bounds", [[0, 7, 15, 30, 31, 45], [0, 20], [0, 5, 5, 12]])
def test_forward_substitution_solves(bounds):
    rng = np.random.default_rng(len(bounds))
    A = _block_lower(np.array(bounds), 0.3, rng)
    K = len(bounds) - 1
    inv, low = [], []
    for k in range(K):
        r = np.arange(bounds[k], bounds[k + 1])
        inv.append(A.Extract(r, r).Inverse(inverse="umfpack") if len(r) else A.Extract(r, r))
        low.append(A.Extract(r, np.arange(bounds[k])) if bounds[k] and len(r) else None)
    L = BlockForwardSubstitution(bounds, inv, low)
    x = L.CreateColVector(); x.FV().NumPy()[:] = rng.standard_normal(bounds[-1])
    y = (L * x).Evaluate()
    r = (A * y).Evaluate(); r.data -= x
    assert r.Norm() < 1e-11 * x.Norm()
    z = x.CreateVector(); z[:] = 1.0                  # MultAdd: z += 2 L^{-1} x
    z.data += 2 * L * x
    assert np.allclose(z.FV().NumPy(), 1.0 + 2 * y.FV().NumPy())


def test_forward_substitution_errors():
    rng = np.random.default_rng(0)
    A = _block_lower(np.array([0, 4, 8]), 0.3, rng)
    r0, r1 = np.arange(0, 4), np.arange(4, 8)
    i0 = A.Extract(r0, r0).Inverse(inverse="umfpack")
    i1 = A.Extract(r1, r1).Inverse(inverse="umfpack")
    with pytest.raises(Exception):
        BlockForwardSubstitution([0, 4], [i0, i1], [None, None])           # K+1 bounds needed
    with pytest.raises(Exception):
        BlockForwardSubstitution([0, 4, 8], [i0, i1], [None, A.Extract(r1, r0[:2])])   # lower must be 4 x 4 (= bounds[1])
    with pytest.raises(Exception):
        BlockForwardSubstitution([0, 5, 8], [i0, i1], [None, None])        # inverse size mismatch
