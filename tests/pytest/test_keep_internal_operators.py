"""test_keep_internal_operators: with BilinearForm(condense=True, keep_internal=False) the static-condensation
operators harmonic_extension, harmonic_extension_trans and inner_solve are not stored. Accessing them raises a
ValueError that names ComputeInternal (it returned None, which failed later as a type error in an expression).
keep_internal=True and condense=False are unchanged, and the workaround named in the message gives the same
solution: condensed right-hand side r - A ComputeInternal(0, r), interior dofs by ComputeInternal(u, r)."""
import pytest
from ngsolve import *
from netgen.geom2d import unit_square


def hdg(keep_internal, condense=True):
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.25))
    V = L2(mesh, order=3)
    F = FacetFESpace(mesh, order=3, dirichlet=".*")
    X = V * F
    (u, uh), (v, vh) = X.TnT()
    n = specialcf.normal(2)
    h = specialcf.mesh_size
    dS = dx(element_boundary=True)
    a = BilinearForm(X, condense=condense, keep_internal=keep_internal)
    a += grad(u) * grad(v) * dx + (-grad(u) * n * (v - vh) - grad(v) * n * (u - uh)
                                   + 10 * 4 ** 2 / h * (u - uh) * (v - vh)) * dS
    f = LinearForm((1 + x * y) * v * dx).Assemble()
    a.Assemble()
    return X, a, f


@pytest.mark.parametrize("name", ["harmonic_extension", "harmonic_extension_trans", "inner_solve"])
def test_operator_not_stored_raises(name):
    X, a, f = hdg(keep_internal=False)
    with pytest.raises(ValueError, match="ComputeInternal"):
        getattr(a, name)


def test_keep_internal_and_no_condense_unchanged():
    X, a, f = hdg(keep_internal=True)
    for name in ("harmonic_extension", "harmonic_extension_trans", "inner_solve"):
        assert getattr(a, name) is not None
    X, a, f = hdg(keep_internal=True, condense=False)
    assert a.harmonic_extension is None


def test_compute_internal_workaround_matches():
    X, a, f = hdg(keep_internal=True)
    ref = GridFunction(X)
    r = f.vec.CreateVector()
    r.data = f.vec
    r.data += a.harmonic_extension_trans * r
    ref.vec.data = a.mat.Inverse(X.FreeDofs(True)) * r
    ref.vec.data += a.harmonic_extension * ref.vec
    ref.vec.data += a.inner_solve * r

    X2, a2, f2 = hdg(keep_internal=False)
    gf = GridFunction(X2)
    w = f2.vec.CreateVector()
    w[:] = 0
    a2.ComputeInternal(w, f2.vec)                 # interior solve of r with zero trace
    full = BilinearForm(X2)                       # the uncondensed operator, to form r - A w
    (u, uh), (v, vh) = X2.TnT()
    n = specialcf.normal(2)
    h = specialcf.mesh_size
    dS = dx(element_boundary=True)
    full += grad(u) * grad(v) * dx + (-grad(u) * n * (v - vh) - grad(v) * n * (u - uh)
                                      + 10 * 4 ** 2 / h * (u - uh) * (v - vh)) * dS
    full.Assemble()
    rc = f2.vec.CreateVector()
    rc.data = f2.vec - full.mat * w
    gf.vec.data = a2.mat.Inverse(X2.FreeDofs(True)) * rc
    a2.ComputeInternal(gf.vec, f2.vec)
    d = gf.vec.CreateVector()
    d.data = gf.vec - ref.vec
    assert Norm(d) < 1e-10 * Norm(ref.vec)
