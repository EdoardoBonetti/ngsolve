"""test_lazy_block_coloring: the element colourings and the element blocks with their colouring (used by the parallel
assembly) are built on first use after FinalizeUpdate, not in it.

Checks:
- a space that is never assembled builds no block colouring and no element colouring, also across mesh.Refine
  (autoupdate);
- boundary terms (no blocks, element colouring) after Refine equal those of a fresh space;
- the first assembly builds it once, a second assembly reuses it;
- after Refine an autoupdate space is coloured again on its next assembly: the matrix equals the one of a space
  created fresh on the refined mesh, and u^T A u equals the integral computed without any colouring;
- serial (no TaskManager) and parallel assembly give the same matrix;
- high-order spaces (which take the colouring of their low-order space), L2, VectorH1 and compound spaces.
"""
import pytest
from ngsolve import *
from netgen.csg import unit_cube

TIMER = "FESpace - block coloring"
ELTIMER = "FESpace - element coloring"


def coloring_time(name=TIMER):
    """accumulated time of a colouring timer (NGSolve timers do not record counts); changes iff it ran.
    The block colouring counts its full and its incremental build."""
    names = (name, TIMER + ", incremental") if name == TIMER else (name,)
    return sum(t["time"] for t in Timers() if t["name"] in names)


def refine_corner(mesh, times):
    for _ in range(times):
        for el in mesh.Elements(VOL):
            p = mesh[el.vertices[0]].point
            mesh.SetRefinementFlag(el, p[0] + p[1] + p[2] < 0.6)
        mesh.Refine()


def laplace_mass(fes):
    u, v = fes.TnT()
    a = BilinearForm(fes)
    if fes.type == "l2ho":
        a += u * v * dx
    elif fes.type == "":   # compound space FESpace([...])
        for ui, vi in zip(u, v):
            a += (grad(ui) * grad(vi) + ui * vi) * dx
    else:
        a += (InnerProduct(grad(u), grad(v)) + InnerProduct(u, v)) * dx
    return a


def assemble(fes, parallel=True):
    a = laplace_mass(fes)
    if parallel:
        with TaskManager():
            a.Assemble()
    else:
        a.Assemble()
    return a.mat


def mat_diff(A, B):
    d = A.CreateVector()
    x = A.CreateVector()
    err = 0.0
    for k in range(3):
        x.FV().NumPy()[:] = [((i * 7 + 3 * k) % 11) - 5.0 for i in range(len(x))]
        d.data = A * x - B * x
        err = max(err, Norm(d) / Norm(x))
    return err


@pytest.fixture
def mesh():
    SetNumThreads(4)
    return Mesh(unit_cube.GenerateMesh(maxh=0.3))


def test_unassembled_space_pays_nothing(mesh):
    fes = H1(mesh, order=2, autoupdate=True)
    p0 = L2(mesh, order=0, autoupdate=True)
    c0, e0 = coloring_time(), coloring_time(ELTIMER)
    refine_corner(mesh, 3)
    assert coloring_time() == c0, "Refine (fes autoupdate) built a block colouring"
    assert coloring_time(ELTIMER) == e0, "Refine (fes autoupdate) built an element colouring"
    assemble(fes)
    c1 = coloring_time()
    assert c1 > c0, "the first parallel assembly did not build the block colouring"
    assemble(fes)
    assert coloring_time() == c1, "the second assembly rebuilt the block colouring"
    assert p0.ndof == mesh.ne


@pytest.mark.parametrize("make", [
    lambda m: H1(m, order=1, autoupdate=True),
    lambda m: H1(m, order=3, autoupdate=True),
    lambda m: VectorH1(m, order=2, autoupdate=True),
    lambda m: L2(m, order=1, autoupdate=True),
    lambda m: FESpace([H1(m, order=2), H1(m, order=1)], autoupdate=True),
], ids=["h1p1", "h1p3", "vectorh1p2", "l2p1", "compound"])
def test_assemble_after_refine(mesh, make):
    fes = make(mesh)
    assemble(fes)                    # colouring of the coarse mesh is built and used
    for level in range(3):
        refine_corner(mesh, 1)       # autoupdate: blocks of the coarse mesh must not be reused
        A = assemble(fes)
        fresh = make(mesh)
        assert fresh.ndof == fes.ndof
        B = assemble(fresh)
        assert mat_diff(A, B) < 1e-13, f"level {level}: matrix differs from a fresh space"
        S = assemble(fes, parallel=False)
        assert mat_diff(A, S) < 1e-13, f"level {level}: parallel and serial assembly differ"
    if fes.type in ("h1ho",):
        gfu = GridFunction(fes)
        f = x * x + y * z + 1
        gfu.Set(f)
        energy = InnerProduct(gfu.vec, A * gfu.vec)
        exact = Integrate(grad(gfu) * grad(gfu) + gfu * gfu, mesh, order=2 * fes.globalorder)
        assert abs(energy - exact) < 1e-11 * abs(exact)


def test_space_update_without_refine(mesh):
    """fes.Update() (Update + FinalizeUpdate) on an unchanged mesh invalidates and rebuilds lazily, same matrix."""
    fes = H1(mesh, order=2)
    A = assemble(fes)
    fes.Update()
    c0 = coloring_time()
    B = assemble(fes)
    assert coloring_time() > c0
    assert mat_diff(A, B) < 1e-13


@pytest.mark.parametrize("parallel", [True, False])
def test_boundary_terms_after_refine(mesh, parallel):
    """boundary integrals use the element colouring of BND (there are no boundary blocks)"""
    fes = H1(mesh, order=2, autoupdate=True)

    def form(V):
        u, v = V.TnT()
        a = BilinearForm(V)
        a += grad(u) * grad(v) * dx + (1 + x) * u * v * ds
        if parallel:
            with TaskManager():
                a.Assemble()
        else:
            a.Assemble()
        return a.mat

    form(fes)
    for level in range(2):
        refine_corner(mesh, 1)
        A = form(fes)
        B = form(H1(mesh, order=2))
        assert mat_diff(A, B) < 1e-13, f"level {level}: matrix with boundary term differs from a fresh space"
