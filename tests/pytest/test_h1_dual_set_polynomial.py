"""test_h1_dual_set_polynomial: Set(p, dual=True) on H1(order k) reproduces a polynomial p of degree k.

The dual interpolant is a projection onto the element space, so a polynomial of degree k is reproduced to
rounding. This covers the cached inverse duality matrices of both element families of H1: the fixed-order
elements (orders 1-3 on trigs and tets, used whenever the order is constant) and H1HighOrderFE (order 4).
Run: python3 -m pytest -q tests/pytest/test_h1_dual_set_polynomial.py
Correct: every error below 1e-10.
"""
import pytest
from ngsolve import H1, GridFunction, Integrate, sqrt, x, y, z
from ngsolve.meshes import MakeStructured2DMesh, MakeStructured3DMesh


def _mesh(dim):
    if dim == 2:
        return MakeStructured2DMesh(quads=False, nx=3, ny=3,
                                    mapping=lambda x, y: (x * (0.6 + 0.3 * y), 0.8 * y + 0.1 * x))
    return MakeStructured3DMesh(hexes=False, nx=2, ny=2, nz=2, prism=False,
                                mapping=lambda x, y, z: (x * (0.4 + 0.4 * y), 0.75 * y, 1.25 * z + 0.1 * x))


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_h1_dual_set_reproduces_polynomials(dim, order):
    mesh = _mesh(dim)
    r = x + 0.5 * y + (0.25 * z if dim == 3 else 0) + 0.3
    p = r ** order + (x * y if order >= 2 else 0) + 0.2
    gf = GridFunction(H1(mesh, order=order))
    gf.Set(p, dual=True)
    err = sqrt(Integrate((gf - p) ** 2, mesh))
    assert err < 1e-10, f"H1 order {order}, {dim}D: |Set(p, dual=True) - p| = {err}"
