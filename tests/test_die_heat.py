import numpy as np
import pytest

from sheetdie import CarreauYasuda, MeltThermal, design_constant_stress, march_averaged, march_coupled, slit_gradient
from sheetdie.reference import die_heat, hele_shaw_die

MELT = MeltThermal(rho=750.0, cp=2100.0, k=0.18)
PP = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, alpha=0.02, T_ref=230.0)
PP0 = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, alpha=0.0, T_ref=230.0)
H_GAP, B = 1.5e-3, 0.5
Q300 = 300.0 / 3600.0 / 750.0
DIE = design_constant_stress(Q300 * B, B, H_GAP, 0.03, PP, 0.5, T=230.0)


def test_averaged_march_adiabatic_energy():
    a = march_averaged(Q300, H_GAP, 0.03, PP, MELT, 230.0, 230.0, Bi=0.0, n_steps=100)
    assert a.T[-1] - 230.0 == pytest.approx(a.pressure_drop[-1] / (MELT.rho * MELT.cp), rel=5e-3)


def test_isothermal_mode_is_chapter_4():
    r = die_heat(Q300 * B, B, H_GAP, DIE.L, DIE.R, PP, MELT, 230.0, 230.0, model="isothermal", Nx=11, Ny=41)
    r4 = hele_shaw_die(Q300 * B, B, H_GAP, DIE.L, DIE.R, PP, 230.0, Nx=11, Ny=41)
    assert np.allclose(r.q_exit, r4.q_exit, rtol=1e-9)


def test_straight_streamlines_match_one_dimensional_march():
    r = die_heat(Q300 * B, B, H_GAP, DIE.L, DIE.R, PP0, MELT, 230.0, 220.0, model="resolved", Nx=21, Ny=21)
    c = march_coupled(Q300, H_GAP, float(DIE.L(0.0)), PP0, MELT, r.T_manifold[0], 220.0, n_cells=30, n_steps=300)
    assert r.T_exit[0] == pytest.approx(c.T_bulk[-1], abs=0.05)


@pytest.mark.parametrize("model", ["averaged", "resolved"])
def test_whole_die_adiabatic_energy(model):
    q = 1200.0 / 3600.0 / 750.0
    r = die_heat(q * B, B, H_GAP, DIE.L, DIE.R, PP, MELT, 230.0, 230.0, model=model, Bi=0.0, Nx=16, Ny=41)
    w = np.zeros_like(r.y)
    w[:-1] += 0.5 * np.diff(r.y)
    w[1:] += 0.5 * np.diff(r.y)
    assert np.sum(w * r.q_exit) == pytest.approx(q * B, rel=1e-8)
    Tmix = np.sum(w * r.q_exit * r.T_exit) / np.sum(w * r.q_exit)
    assert Tmix - 230.0 == pytest.approx(r.p_inlet / (MELT.rho * MELT.cp), rel=3e-3)


def test_averaged_gradient_follows_mean_temperature():
    a = march_averaged(Q300, H_GAP, 0.03, PP, MELT, 230.0, 220.0, n_steps=50)
    assert a.G[-1] == pytest.approx(slit_gradient(Q300, H_GAP, PP, a.T[-1]), rel=2e-3)
