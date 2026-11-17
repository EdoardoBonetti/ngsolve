"""Constant-D kernel of the device matrix-free operator (GPU_BTDTBMatrix; the host reference backend when no GPU is
there): MFOpts() must give the assembled matrix, use the constant-D kernel where it applies, and agree with the
point-wise kernel (MFOpts(constd=False))."""
import pytest
from netgen.csg import unit_cube
from netgen.geom2d import unit_square
from ngsolve import H1, BilinearForm, CoefficientFunction, HCurl, Mesh, curl, dx, grad
from ngsolve.comp import MFOpts
from ngsolve.la import CreateVVector

gpu = pytest.importorskip("ngsolve.gpu")


def device_apply(form, fes, opts):
    u, v = fes.TnT()
    amf = BilinearForm(form(u, v), mf=opts).Assemble()
    D = amf.mat.CreateDeviceMatrix()
    xh = CreateVVector(fes.ndof)
    xh.SetRandom(1)
    xd, yd = D.CreateRowVector(), D.CreateColVector()
    xd.data = xh
    yd.data = D * xd
    yh = CreateVVector(fes.ndof)
    yh.data = yd
    return xh, yh, str(D.GetOperatorInfo())


def check(form, fes, fp32=False, bs_els=16, bs_ipts=8):
    u, v = fes.TnT()
    a = BilinearForm(form(u, v)).Assemble()
    tol = 2e-5 if fp32 else 1e-12
    for constd in (True, False):
        xh, yh, info = device_apply(form, fes, MFOpts(constd=constd, fp32=fp32, BS_els=bs_els, BS_ipts=bs_ipts))
        y0 = a.mat.CreateColVector()
        y0.data = a.mat * xh
        yh.data -= y0
        assert yh.Norm() <= tol * y0.Norm(), (constd, yh.Norm() / y0.Norm())
        assert ("constD" in info) == constd, info


@pytest.mark.parametrize("order", [1, 2, 5, 8])
@pytest.mark.parametrize("fp32", [False, True])
def test_laplace_2d(order, fp32):
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.25))
    check(lambda u, v: grad(u) * grad(v) * dx, H1(mesh, order=order), fp32)


@pytest.mark.parametrize("order", [2, 4])
def test_laplace_3d(order):
    mesh = Mesh(unit_cube.GenerateMesh(maxh=0.5))
    check(lambda u, v: grad(u) * grad(v) * dx, H1(mesh, order=order))


@pytest.mark.parametrize("bs_els,bs_ipts", [(8, 8), (16, 16), (32, 8)])
def test_block_sizes(bs_els, bs_ipts):
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.25))
    check(lambda u, v: grad(u) * grad(v) * dx, H1(mesh, order=4), bs_els=bs_els, bs_ipts=bs_ipts)


def test_other_forms():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    N = CoefficientFunction((2.0, 0.7, -0.3, 1.0), dims=(2, 2))            # non-symmetric: d^2 reference matrices
    check(lambda u, v: (N * grad(u)) * grad(v) * dx, H1(mesh, order=3))
    check(lambda u, v: u * v * dx, H1(mesh, order=4))
    b = CoefficientFunction((1.0, -2.0))
    check(lambda u, v: (b * grad(u)) * v * dx, H1(mesh, order=3))
    mesh3 = Mesh(unit_cube.GenerateMesh(maxh=0.6))
    check(lambda u, v: curl(u) * curl(v) * dx + u * v * dx, HCurl(mesh3, order=2))
