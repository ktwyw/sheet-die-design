import numpy as np
import pytest

from sheetdie import (CarreauYasuda, MeltThermal, PowerLaw, gap_grid, march_coupled, march_gap, slit_gradient,
                      slit_profile)

MELT = MeltThermal(rho=750.0, cp=2100.0, k=0.18)
PP = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, alpha=0.02, T_ref=230.0)
H_GAP = 1.5e-3
Q300 = 300.0 / 3600.0 / 750.0


def test_adiabatic_walls_keep_all_the_work():
    r = march_coupled(Q300, H_GAP, 0.03, PP, MELT, 230.0, 230.0, Bi=0.0, n_cells=20, n_steps=40)
    dT = r.pressure_drop[1:] / (MELT.rho * MELT.cp)
    assert np.allclose(r.T_bulk[1:] - 230.0, dT, rtol=5e-5)
    assert np.all(r.q_wall == 0.0)


def test_fully_developed_brinkman_profile():
    fl = PowerLaw(m=4231.0, n=0.364)
    r = march_coupled(Q300, H_GAP, 2.0, fl, MELT, 230.0, 230.0, n_cells=40, n_steps=200)
    G = slit_gradient(Q300, H_GAP, fl)
    tw = G * H_GAP / 2
    dTB = tw * float(fl.shear_rate(tw)) * (H_GAP / 2) ** 2 / MELT.k
    c = 0.5 * (r.faces[-1, 1:] + r.faces[-1, :-1])
    n = fl.n
    exact = dTB * (1 - c ** (3 + 1 / n)) / ((2 + 1 / n) * (3 + 1 / n))
    assert np.abs(r.T[-1] - 230.0 - exact).max() < 2e-3 * exact.max()
    assert r.q_wall[-1] == pytest.approx(G * Q300 / 2, rel=1e-4)


def test_without_heating_and_coupling_reproduces_chapter_6():
    pp0 = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, alpha=0.0, T_ref=230.0)
    r = march_coupled(Q300, H_GAP, 0.03, pp0, MELT, 230.0, 220.0, n_cells=80, n_steps=200, heating=False)
    assert r.T_bulk[-1] == pytest.approx(227.68, abs=0.01)
    assert np.allclose(r.G, r.G[0], rtol=1e-12)
    zeta = MELT.alpha * 0.03 / ((Q300 / H_GAP) * (H_GAP / 2) ** 2)
    ref = march_gap(gap_grid(slit_profile(Q300, H_GAP, pp0), n_cells=160), zeta, 1.0, 0.0, n_steps=400)
    assert r.T_bulk[-1] == pytest.approx(220.0 + 10.0 * ref.T_bulk[-1], abs=2e-3)


def test_heating_lowers_pressure_drop_as_in_chapter_7():
    q = Q300
    p0 = slit_gradient(q, H_GAP, PP, 230.0) * 0.03
    r = march_coupled(q, H_GAP, 0.03, PP, MELT, 230.0, 230.0, n_cells=40, n_steps=100)
    assert r.pressure_drop[-1] / p0 - 1 == pytest.approx(-0.0030, abs=1e-4)
    assert r.T_bulk[-1] - 230.0 == pytest.approx(0.406, abs=2e-3)
