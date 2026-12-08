import numpy as np
import pytest

from sheetdie import CarreauYasuda, PowerLaw, design_constant_stress, solve_tdie
from sheetdie.reference import hele_shaw_die

PP = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, T_ref=503.15)
B, H = 0.5, 1.5e-3
Q_HALF = 300.0 / 3600.0 / 750.0 / 2


def exit_widths(y):
    return np.r_[np.diff(y) / 2, 0.0] + np.r_[0.0, np.diff(y) / 2]


def test_mass_conservation_and_agreement_with_1d():
    r2 = hele_shaw_die(Q_HALF, B, H, lambda y: 0.03, lambda y: 0.02, PP, Nx=11, Ny=81)
    assert np.sum(r2.q_exit * exit_widths(r2.y)) == pytest.approx(Q_HALF, rel=1e-12)
    r1 = solve_tdie(Q_HALF, B, 0.02, H, 0.03, PP)
    assert r2.q_exit[-1] / r1.q[-1] == pytest.approx(1.0, abs=2e-3)
    assert r2.newton_iters < 15


def test_coat_hanger_design_is_exact_linear_field():
    d = design_constant_stress(Q_HALF, B, H, 0.03, PP, 0.5)
    r = hele_shaw_die(Q_HALF, B, H, d.L, d.R, PP, Nx=6, Ny=81)
    inner = r.Ynode < 0.4
    assert np.max(np.abs(r.p[inner] - d.G_s * r.Xnode[inner])) / (d.G_s * d.L(0.0)) < 3e-5
    assert np.max(np.abs(r.q_exit[r.y < 0.4] / (Q_HALF / B) - 1)) < 1e-4


def test_newtonian_corner_correction():
    newt = PowerLaw(m=1000.0, n=1.0)
    kb, L = 0.773, 0.03
    kap = kb / B
    R = (2 * H**3 / (3 * np.pi * kap**2 * L)) ** 0.25
    r = hele_shaw_die(Q_HALF, B, H, lambda y: L, lambda y: R, newt, Nx=11, Ny=161, cluster=1.0)
    gap = r.q_exit[-1] / r.q_exit[0] - 1 / np.cosh(kb)
    pred = (1 / np.cosh(kb)) * 2 * np.log(2) / np.pi * kap * L * np.tanh(kb)
    assert gap == pytest.approx(pred, rel=0.05)


def test_second_order_mesh_convergence_at_the_end():
    ends = [hele_shaw_die(Q_HALF, B, H, lambda y: 0.03, lambda y: 0.02, PP, Nx=nx, Ny=ny).q_exit[-1]
            for nx, ny in ((6, 41), (11, 81), (21, 161))]
    d = np.abs(np.diff(ends))
    assert np.log2(d[0] / d[1]) == pytest.approx(2.0, abs=0.15)
