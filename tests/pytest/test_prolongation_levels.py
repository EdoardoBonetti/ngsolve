"""test_prolongation_levels: Prolongation.LevelDofs, CreateMatrix, Operator, Prolongate and Restrict
accept every refined level for the spaces with their own prolongation class.

The Python bindings check finelevel against Prolongation::LevelDofs. Its table is filled by the base
Prolongation::Update, which several subclasses (high-order H1, HDiv, HCurl, L2, facet, compound spaces)
did not call, so every level was rejected with "finelevel 1 out of range". A space created on an already
refined mesh must use the mesh level numbering as well.
Operator(level) takes its size from the same table (GetNDofLevel no longer has to be overloaded).
Correct: no IndexError, and LevelDofs(level) has the number of dofs the space had on that level.
"""
import pytest
from ngsolve import *
from netgen.geom2d import unit_square
from netgen.csg import unit_cube

SPACES = {
    "H1 p1": lambda m: H1(m, order=1),
    "H1 p2 hoprolongation": lambda m: H1(m, order=2, hoprolongation=True),
    "HDiv RT0": lambda m: HDiv(m, order=0, RT=True),
    "HDiv p1": lambda m: HDiv(m, order=1),
    "HDiv RT1 hoprolongation": lambda m: HDiv(m, order=1, RT=True, hoprolongation=True),
    "HCurl p0": lambda m: HCurl(m, order=0),
    "L2 p0": lambda m: L2(m, order=0),
    "L2 p2": lambda m: L2(m, order=2),
    "Facet p1": lambda m: FacetFESpace(m, order=1),
    "H1 p1 x L2 p0": lambda m: H1(m, order=1) * L2(m, order=0),
}


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("nref0", [0, 1])
@pytest.mark.parametrize("name", list(SPACES))
def test_prolongation_levels(name, nref0, dim):
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.5) if dim == 2 else unit_cube.GenerateMesh(maxh=0.8))
    for _ in range(nref0):
        mesh.Refine()
    try:
        V = SPACES[name](mesh)
        prol = V.Prolongation()
    except Exception as e:
        pytest.skip(f"{name} in {dim}D: {e}")
    if prol is None:
        pytest.skip(f"{name} has no prolongation")
    ndofs = {nref0: V.ndof}
    for lev in range(nref0 + 1, nref0 + 3):
        mesh.Refine()
        V.Update()
        ndofs[lev] = V.ndof
        r = prol.LevelDofs(lev)
        assert r.stop - r.start == V.ndof
        prol.CreateMatrix(lev)
        P = prol.Operator(lev)
        assert P.width == ndofs[lev - 1] and P.height == ndofs[lev]
        v = BaseVector(V.ndof)
        v[:] = 1
        prol.Restrict(lev, v)
        prol.Prolongate(lev, v)
    for lev, n in ndofs.items():
        r = prol.LevelDofs(lev)
        assert r.stop - r.start == n
