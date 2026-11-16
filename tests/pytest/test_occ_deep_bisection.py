"""Regression test (name: occ_deep_bisection): bisection towards a cross point of an OCC-built 2x2 checkerboard
must not create coincident vertices. GeometryEdge::PointBetween used to re-evaluate each midpoint on the OCC
curve (rounding noise ~1e-16), so beyond depth ~53 neighbouring midpoints coincided (det = 0 elements, NaN in the
matrix, 'CalcLU: matrix singular' in the multigrid preconditioner).
Correct: assembles with Preconditioner "multigrid" at every depth up to 85, and all elements keep det > 0."""
import numpy as np
import pytest
from ngsolve import *
from netgen.occ import *

DEPTH = 85


def checkerboard(n=2, lo=-1.0, hi=1.0):
    L = hi - lo
    faces = []
    for i in range(n):
        for j in range(n):
            fc = MoveTo(lo + i * L / n, lo + j * L / n).Rectangle(L / n, L / n).Face()
            fc.faces.name = ("g" if (i + j) % 2 == 0 else "w") + f"{i}_{j}"
            faces.append(fc)
    shape = Glue(faces)
    for e in shape.edges:
        if min(abs(e.center.x - lo), abs(e.center.x - hi), abs(e.center.y - lo), abs(e.center.y - hi)) < 1e-9:
            e.name = "outer"
    return Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh=0.5 * L / n))


def _elements(ng):
    pts = np.array(ng.Coordinates())
    els = np.array([[v.nr - 1 for v in e.vertices] for e in ng.Elements2D()])
    return pts, els


def test_deep_bisection_towards_cross_point():
    mesh = checkerboard()
    pts, els = _elements(mesh.ngmesh)
    cross = int(np.argmin(np.abs(pts).sum(axis=1)))
    K = mesh.MaterialCF({m: (161.4 if m.startswith("g") else 1.0) for m in mesh.GetMaterials()})
    fes = H1(mesh, order=1, dirichlet="outer")
    u, v = fes.TnT()
    a = BilinearForm(K * grad(u) * grad(v) * dx)
    Preconditioner(a, "multigrid")
    a.Assemble()
    for d in range(1, DEPTH + 1):
        pts, els = _elements(mesh.ngmesh)
        mark = np.zeros(len(pts), bool)
        mark[cross] = True
        mesh.ngmesh.Elements2D().NumPy()["refine"] = mark[els].any(axis=1)
        mesh.Refine()
        fes.Update()
        a.Assemble()   # raised 'CalcLU: matrix singular' at depth 53 before the fix
        pts, els = _elements(mesh.ngmesh)
        P = pts[els]
        e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        assert np.all(det != 0), f"degenerate element at depth {d}"
    assert fes.ndof > 100


def test_curved_occ_refinement_unchanged():
    """Ordinary refinement of a curved edge still projects onto the circle."""
    mesh = Mesh(OCCGeometry(WorkPlane().Circle(0, 0, 1).Face(), dim=2).GenerateMesh(maxh=0.5))
    for _ in range(4):
        mesh.Refine()
    c = np.array(mesh.ngmesh.Coordinates())
    bnd = np.array([[v.nr - 1 for v in e.vertices] for e in mesh.ngmesh.Elements1D()]).ravel()
    r = np.hypot(c[bnd, 0], c[bnd, 1])
    assert np.abs(r - 1).max() < 1e-12
