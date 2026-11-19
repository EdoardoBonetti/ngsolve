"""test_incremental_block_coloring: after a local mesh.Refine (bisection), the element blocks of spaces whose dofs are
shared only through vertices (H1, L2, compounds of them) are updated incrementally: unchanged elements keep their
blocks and colors, the changed and new elements form new blocks colored against their vertex neighbours.

Checks, on every level of a local refinement:
- the block coloring is valid for the current dofs (fes._CheckBlockColoring: every element in one block, every block
  in one color, no dof in two blocks of one color);
- the update was incremental where it should be (fes._LastBlockBuild()["incremental"]), and full otherwise
  (uniform refinement, spaces without the property such as HCurl, periodic spaces);
- the matrix assembled in parallel equals that of a fresh space (full coloring) and a serial assembly.
"""
import pytest
from ngsolve import *
from netgen.csg import CSGeometry, OrthoBrick, Pnt, unit_cube


def refine_at(mesh, point=(0, 0, 0)):
    """bisect the elements at a mesh vertex: graded refinement towards it, a few % of the mesh changes per level"""
    def at(v):
        p = mesh[v].point
        return sum((p[i] - point[i]) ** 2 for i in range(3)) < 1e-20
    for el in mesh.Elements(VOL):
        mesh.SetRefinementFlag(el, any(at(v) for v in el.vertices))
    mesh.Refine()


def form(fes):
    u, v = fes.TnT()
    a = BilinearForm(fes)
    if fes.type == "":   # compound FESpace([...])
        for ui, vi in zip(u, v):
            a += (grad(ui) * grad(vi) + ui * vi) * dx
    elif fes.type == "hcurlho":
        a += (curl(u) * curl(v) + u * v) * dx
    elif fes.type == "l2ho":
        a += u * v * dx
    else:
        a += (InnerProduct(grad(u), grad(v)) + InnerProduct(u, v)) * dx
    return a


def assemble(fes, parallel=True):
    a = form(fes)
    if parallel:
        with TaskManager():
            a.Assemble()
    else:
        a.Assemble()
    return a.mat


def mat_diff(A, B):
    d, x = A.CreateVector(), A.CreateVector()
    err = 0.0
    for k in range(3):
        x.FV().NumPy()[:] = [((i * 7 + 3 * k) % 11) - 5.0 for i in range(len(x))]
        d.data = A * x - B * x
        err = max(err, Norm(d) / Norm(x))
    return err


def check_level(fes, make, mesh, expect_incremental, level):
    A = assemble(fes)
    info = fes._LastBlockBuild()
    assert fes._CheckBlockColoring(), f"level {level}: invalid block coloring {info}"
    assert info["incremental"] == expect_incremental, f"level {level}: {info}"
    B = assemble(make(mesh))
    assert mat_diff(A, B) < 1e-13, f"level {level}: matrix differs from a fresh space"
    S = assemble(fes, parallel=False)
    assert mat_diff(A, S) < 1e-13, f"level {level}: parallel and serial assembly differ"
    return info


SPACES = {
    "h1p1": lambda m: H1(m, order=1, autoupdate=True),
    "h1p3": lambda m: H1(m, order=3, autoupdate=True),
    "vectorh1p2": lambda m: VectorH1(m, order=2, autoupdate=True),
    "l2p1": lambda m: L2(m, order=1, autoupdate=True),
    "compound": lambda m: FESpace([H1(m, order=2), H1(m, order=1)], autoupdate=True),
}


@pytest.fixture
def mesh():
    SetNumThreads(4)
    return Mesh(unit_cube.GenerateMesh(maxh=0.12))


@pytest.mark.parametrize("name", list(SPACES))
def test_local_refinement_incremental(mesh, name):
    make = SPACES[name]
    fes = make(mesh)
    check_level(fes, make, mesh, False, 0)          # first build: full
    moved = []
    for level in range(1, 7):
        refine_at(mesh)
        moved.append(check_level(fes, make, mesh, True, level)["moved"])
    assert all(m > 0 for m in moved)


def test_refine_twice_and_update_without_assembly(mesh):
    """the saved state is from the last build: two refinements and an extra fes.Update() in between"""
    make = SPACES["h1p1"]
    fes = make(mesh)
    check_level(fes, make, mesh, False, 0)
    refine_at(mesh)
    refine_at(mesh)
    fes.Update()
    check_level(fes, make, mesh, True, 2)


def test_uniform_refinement_falls_back(mesh):
    make = SPACES["h1p1"]
    fes = make(mesh)
    check_level(fes, make, mesh, False, 0)
    mesh.Refine()                                   # every element changes: full build
    check_level(fes, make, mesh, False, 1)
    refine_at(mesh)
    check_level(fes, make, mesh, True, 2)


def test_hcurl_not_incremental(mesh):
    make = lambda m: HCurl(m, order=1, autoupdate=True)
    fes = make(mesh)
    check_level(fes, make, mesh, False, 0)
    refine_at(mesh)
    check_level(fes, make, mesh, False, 1)


def test_definedon_two_materials():
    SetNumThreads(4)
    geo = CSGeometry()
    geo.Add(OrthoBrick(Pnt(0, 0, 0), Pnt(0.5, 1, 1)).mat("a"))
    geo.Add(OrthoBrick(Pnt(0.5, 0, 0), Pnt(1, 1, 1)).mat("b"))
    mesh = Mesh(geo.GenerateMesh(maxh=0.07))
    make = lambda m: H1(m, order=2, definedon="a", autoupdate=True)
    fes = make(mesh)
    check_level(fes, make, mesh, False, 0)
    for level in range(1, 4):
        refine_at(mesh, (0.5, 0, 0))                # a vertex on the material interface
        check_level(fes, make, mesh, True, level)


def test_periodic_not_incremental():
    SetNumThreads(4)
    from netgen.csg import Plane, Vec
    geo = CSGeometry()
    left, right = Plane(Pnt(0, 0, 0), Vec(-1, 0, 0)), Plane(Pnt(1, 0, 0), Vec(1, 0, 0))
    brick = left * right * Plane(Pnt(0, 0, 0), Vec(0, -1, 0)) * Plane(Pnt(0, 1, 0), Vec(0, 1, 0)) \
        * Plane(Pnt(0, 0, 0), Vec(0, 0, -1)) * Plane(Pnt(0, 0, 1), Vec(0, 0, 1))
    geo.Add(brick)
    geo.PeriodicSurfaces(left, right)
    mesh = Mesh(geo.GenerateMesh(maxh=0.2))
    make = lambda m: Periodic(H1(m, order=1), autoupdate=True)
    fes = make(mesh)
    A = assemble(fes)
    assert fes._CheckBlockColoring()
    refine_at(mesh)
    A = assemble(fes)
    assert fes._CheckBlockColoring()
    assert not fes._LastBlockBuild()["incremental"]
    assert mat_diff(A, assemble(make(mesh))) < 1e-13
