from math import gamma

import numpy as np
import pytest

from sheetdie import CarreauYasuda, gap_grid, march_gap, nusselt, slit_profile, thomas
from sheetdie.reference import graetz_series

NEWT = lambda x: 1.5 * (1 - np.asarray(x) ** 2)


def test_thomas_solves_tridiagonal_system():
    rng = np.random.default_rng(1)
    n = 8
    a, c = rng.uniform(-1, 0, n), rng.uniform(-1, 0, n)
    b = 3 + rng.uniform(0, 1, n)
    d = rng.uniform(-1, 1, n)
    a[0] = c[-1] = 0.0
    M = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    assert np.allclose(thomas(a, b, c, d), np.linalg.solve(M, d), atol=1e-13)


def test_gap_grid_weights_sum_to_one():
    g = gap_grid(NEWT, n_cells=40)
    assert g.uc.sum() == pytest.approx(1.0, abs=1e-12)
    assert g.faces[0] == 0.0 and g.faces[-1] == 1.0


def test_newtonian_and_plug_fully_developed_nusselt():
    nu = nusselt(march_gap(gap_grid(NEWT, n_cells=160), 1.5, 1.0, 0.0, n_steps=600))[-1]
    assert nu == pytest.approx(3.7704, abs=2e-4)
    nu_plug = nusselt(march_gap(gap_grid(lambda x: np.ones_like(np.asarray(x, dtype=float)), n_cells=160),
                                1.5, 1.0, 0.0, n_steps=600))[-1]
    assert nu_plug == pytest.approx(np.pi**2 / 2, abs=3e-4)


def test_energy_balance_and_leveque():
    r = march_gap(gap_grid(NEWT, n_cells=160), 0.5, 1.0, 0.0, n_steps=800)
    heat = np.sum(0.5 * (r.flux[1:] + r.flux[:-1]) * np.diff(r.zeta))
    assert r.T_bulk[-1] - 1.0 == pytest.approx(heat, rel=5e-4)
    F = -np.interp(1e-4, r.zeta, r.flux)
    assert F == pytest.approx((3.0 / 9e-4) ** (1 / 3) / gamma(4 / 3), rel=0.02)


def test_march_matches_eigenfunction_series():
    beta, A, W, D = graetz_series(NEWT, n_modes=6)
    assert 2 * beta[0] == pytest.approx(3.77035, abs=1e-4)
    r = march_gap(gap_grid(NEWT, n_cells=160), 0.3, 1.0, 0.0, n_steps=400)
    assert r.T_bulk[-1] == pytest.approx(np.sum(A * W * np.exp(-beta * 0.3)), rel=2e-5)


def test_shear_thinning_raises_nusselt():
    pp = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, T_ref=503.15)
    g = gap_grid(slit_profile(300 / 3600 / 750, 1.5e-3, pp), n_cells=160)
    assert nusselt(march_gap(g, 1.5, 1.0, 0.0, n_steps=600))[-1] == pytest.approx(4.064, abs=2e-3)
