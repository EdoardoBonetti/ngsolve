"""Realcompiled integrands on complex spaces: Apply of a nonassemble form and Assemble must equal the plain evaluation.

Before the fix, Apply segfaulted: the generated code read the trial values from the real store of ProxyUserData
(GetAMemory), which the complex Apply never allocates (it fills GetAMemoryC).
"""
import pytest
from ngsolve import (L2, H1, BilinearForm, GridFunction, Mesh, Parameter, unit_square, dx, grad, x, y, IfPos)

mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))


def integrands(u, v, c):
    return {
        "mass": u * v,
        "grad": grad(u)[0] * v + u * grad(v)[1],
        "real_parameter": c * u * v,
        "complex_parameter": (c + 1j * Parameter(0.2)) * u * v,
        "ifpos": IfPos(x - 0.5, u, 2 * u) * v,
        "nonlinear": (u * u + u) * v,
    }


def apply(fes, cf, gf, compiled, assemble):
    a = BilinearForm(fes, nonassemble=not assemble)
    a += (cf.Compile(realcompile=True, wait=True) if compiled else cf) * dx
    r = gf.vec.CreateVector()
    if assemble:
        a.Assemble()
        r.data = a.mat * gf.vec
    else:
        a.Apply(gf.vec, r)
    return r.FV().NumPy().copy()


@pytest.mark.parametrize("cplx", [False, True])
@pytest.mark.parametrize("space", [L2, H1])
@pytest.mark.parametrize("case", ["mass", "grad", "real_parameter", "complex_parameter", "ifpos", "nonlinear"])
def test_realcompile_matches_plain(cplx, space, case):
    if case == "complex_parameter" and not cplx:
        pytest.skip("a real bilinear form refuses a complex coefficient (compiled or not)")
    fes = space(mesh, order=2, complex=cplx)
    u, v = fes.TnT()
    cf = integrands(u, v, Parameter(0.3))[case]
    gf = GridFunction(fes)
    gf.Set((1 + 0.5j) * (1 + x * y) if cplx else 1 + x * y)
    linear = case != "nonlinear"
    for assemble in ([False, True] if linear else [False]):
        ref = apply(fes, cf, gf, False, assemble)
        res = apply(fes, cf, gf, True, assemble)
        assert abs(res - ref).max() <= 1e-12 * max(1.0, abs(ref).max()), (case, assemble)
