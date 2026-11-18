"""test_hcurl_refined_space: an HCurl GridFunction whose space was created on an already refined mesh survives
further mesh.Refine() calls. NedelecFESpace kept one entry of its per-level edge count per Update, so for a space
created at mesh level L the prolongation read GetNDofLevel(L+1) beyond the array: heap corruption, a segfault or bus
error in mesh.Refine() in most runs. Correct: no crash, and the lowest-order transfer is exact (the spaces are
nested), so integrals against fixed fields do not change under refinement."""
import pytest
from ngsolve import *
from netgen.geom2d import unit_square
from netgen.csg import unit_cube

FIELDS2 = [CF((sin(3 * x) * y, cos(2 * y) + x * x)), CF((x * y * y, exp(x) - y))]
FIELDS3 = [CF((sin(3 * x) * y, cos(2 * y) + x * z, z * z)), CF((x * y, exp(x) - y, y * z))]


def moments(gf, fields):
    return [Integrate(InnerProduct(gf, g), gf.space.mesh, order=10) for g in fields]


@pytest.mark.parametrize("dim,pre", [(2, 4), (2, 6), (3, 2)])
def test_lowest_order_exact_after_refine(dim, pre):
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.5) if dim == 2 else unit_cube.GenerateMesh(maxh=0.5))
    for _ in range(pre):
        mesh.Refine()
    fields = FIELDS2 if dim == 2 else FIELDS3
    gf = GridFunction(HCurl(mesh, order=0))
    gf.Set(fields[0])
    before = moments(gf, fields)
    for _ in range(2):
        mesh.Refine()
        after = moments(gf, fields)
        for b, a in zip(before, after):
            assert abs(a - b) < 1e-10 * max(1, abs(b))


@pytest.mark.parametrize("order", [1, 2])
def test_higher_order_space_survives_refine(order):
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.5))
    for _ in range(6):
        mesh.Refine()
    gf = GridFunction(HCurl(mesh, order=order))
    gf.Set(FIELDS2[0])
    for _ in range(3):
        mesh.Refine()
    assert gf.vec.size == gf.space.ndof
    assert Norm(gf.vec) == Norm(gf.vec)      # finite (no NaN from garbage levels)
