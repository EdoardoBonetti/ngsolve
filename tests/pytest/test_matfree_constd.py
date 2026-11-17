"""Constant-D path of the host matrix-free operator (MatrixFreeBTDTB, MFOpts(constd=True), the default):
on affine elements with an element-wise constant coefficient the apply uses precontracted reference matrices.
It must give the assembled matrix, be used exactly when it applies, and fall back otherwise."""
import pytest
from netgen.csg import unit_cube
from netgen.geom2d import SplineGeometry, unit_square
from ngsolve import (H1, BilinearForm, CoefficientFunction, HCurl, InnerProduct, Mesh, TaskManager, VectorH1, curl, dx,
                     grad, x, y)
from ngsolve.comp import MFOpts


def two_region_mesh(maxh=0.3):
    geo = SplineGeometry()
    geo.AddRectangle((0, 0), (1, 1), leftdomain=1, bc="outer")
    geo.AddCircle((0.5, 0.5), 0.25, leftdomain=2, rightdomain=1)
    geo.SetMaterial(1, "a")
    geo.SetMaterial(2, "b")
    return Mesh(geo.GenerateMesh(maxh=maxh))


def check(fes, form, expect_constd, opts=None, tol=1e-12):
    """(mf operator) x = (assembled matrix) x for a random x; returns whether the constant-D path is in use."""
    u, v = fes.TnT()
    a = BilinearForm(form(u, v)).Assemble()
    amf = BilinearForm(form(u, v), mf=opts or MFOpts()).Assemble()
    xv = a.mat.CreateColVector()
    xv.SetRandom(1)
    y0, y1 = a.mat.CreateColVector(), a.mat.CreateColVector()
    with TaskManager():
        y0.data = a.mat * xv
        y1.data = amf.mat * xv
    y1.data -= y0
    assert y1.Norm() <= tol * y0.Norm(), (y1.Norm(), y0.Norm())
    used = "constD" in str(amf.mat.GetOperatorInfo())
    assert used == expect_constd, str(amf.mat.GetOperatorInfo())
    return used


@pytest.mark.parametrize("order", [1, 3, 6])
def test_laplace_2d(order):
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    check(H1(mesh, order=order), lambda u, v: grad(u) * grad(v) * dx, True)


@pytest.mark.parametrize("order", [2, 4])
def test_laplace_3d(order):
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.5))
    check(H1(mesh, order=order), lambda u, v: grad(u) * grad(v) * dx, True)


def test_regionwise_coefficient_and_tensor():
    mesh = two_region_mesh()
    coef = mesh.MaterialCF({"a": 1.0, "b": 37.0})
    check(H1(mesh, order=4), lambda u, v: coef * grad(u) * grad(v) * dx, True)
    K = CoefficientFunction((2.0, 0.5, 0.5, 1.0), dims=(2, 2))          # symmetric tensor
    check(H1(mesh, order=3), lambda u, v: (K * grad(u)) * grad(v) * dx, True)
    N = CoefficientFunction((2.0, 0.7, -0.3, 1.0), dims=(2, 2))         # not symmetric: all d^2 reference matrices
    check(H1(mesh, order=3), lambda u, v: (N * grad(u)) * grad(v) * dx, True)


def test_mass_and_convection():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    check(H1(mesh, order=4), lambda u, v: u * v * dx, True)
    b = CoefficientFunction((1.0, -2.0))
    check(H1(mesh, order=3), lambda u, v: (b * grad(u)) * v * dx, True)   # trial and test operators differ


def test_vector_spaces():
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.6))
    check(HCurl(mesh, order=2), lambda u, v: curl(u) * curl(v) * dx + u * v * dx, True)
    mesh2 = Mesh(unit_square.GenerateMesh(maxh=0.3))
    check(VectorH1(mesh2, order=3), lambda u, v: InnerProduct(grad(u), grad(v)) * dx, True)


def test_falls_back():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    fes = H1(mesh, order=4)
    check(fes, lambda u, v: (1 + x * y) * grad(u) * grad(v) * dx, False)          # coefficient varies in the element
    check(fes, lambda u, v: grad(u) * grad(v) * dx, False, MFOpts(constd=False))  # switched off
    geo = SplineGeometry()
    geo.AddCircle((0, 0), 1, bc="outer")
    cmesh = Mesh(geo.GenerateMesh(maxh=0.4))
    cmesh.Curve(3)
    # curved boundary elements are a class of their own and keep the point-wise path; straight ones use constant D
    u, v = H1(cmesh, order=3).TnT()
    a = BilinearForm(grad(u) * grad(v) * dx).Assemble()
    amf = BilinearForm(grad(u) * grad(v) * dx, mf=MFOpts()).Assemble()
    xv = a.mat.CreateColVector()
    xv.SetRandom(1)
    y0, y1 = a.mat.CreateColVector(), a.mat.CreateColVector()
    y0.data = a.mat * xv
    y1.data = amf.mat * xv
    y1.data -= y0
    assert y1.Norm() <= 1e-12 * y0.Norm()
    info = str(amf.mat.GetOperatorInfo())
    assert "MatrixFreeBTDTB-constD" in info and info.count("MatrixFreeBTDTB") > info.count("MatrixFreeBTDTB-constD")
