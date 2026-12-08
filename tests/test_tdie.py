import numpy as np
import pytest

from sheetdie import (CarreauYasuda, FluxTable, PowerLaw, pipe_gradient, slit_flux, solve_tdie,
                      tdie_newtonian)
from sheetdie.reference import tdie_ivp

PP = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, T_ref=503.15)
B, H, L = 0.5, 1.5e-3, 0.030
Q_HALF = 300.0 / 3600.0 / 750.0 / 2


def test_flux_table_accuracy_and_inverse():
    slit = FluxTable("slit", H, PP)
    pipe = FluxTable("pipe", 0.01, PP)
    for G in (1e2, 5e7):
        assert float(slit.flux(G)) == pytest.approx(float(slit_flux(G, H, PP)), rel=2e-5)
    for Q in (1e-7, Q_HALF):
        assert float(pipe.gradient(Q)) == pytest.approx(pipe_gradient(Q, 0.01, PP), rel=2e-5)
    G = np.array([-3e5, 0.0, 1e-3, 4e6, 1e12])
    assert np.allclose(slit.gradient(slit.flux(G)), G, rtol=1e-9, atol=0)
    with pytest.raises(ValueError):
        FluxTable("annulus", H, PP)


def test_newtonian_tdie_fourth_order():
    newt = PowerLaw(m=1000.0, n=1.0)
    err = []
    for N in (25, 50):
        r = solve_tdie(Q_HALF, B, 0.01, H, L, newt, n_steps=N)
        _, _, q_ex, kappa = tdie_newtonian(r.y, Q_HALF, B, 0.01, H, L, 1000.0)
        err.append(np.max(np.abs(r.q / q_ex - 1)))
    assert err[1] < 1e-9
    assert np.log2(err[0] / err[1]) == pytest.approx(4.0, abs=0.1)
    assert r.end_to_centre == pytest.approx(1 / np.cosh(kappa * B), rel=1e-9)


def test_mass_conservation():
    trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    r = solve_tdie(Q_HALF, B, 0.02, H, L, PP)
    assert trapezoid(r.q, r.y) == pytest.approx(Q_HALF, rel=1e-5)
    assert r.Q[0] == pytest.approx(Q_HALF, rel=1e-10)


def test_power_law_distribution_independent_of_throughput_and_consistency():
    pl = PowerLaw(m=4231.0, n=0.364)
    a = solve_tdie(Q_HALF, B, 0.02, H, L, pl).end_to_centre
    b = solve_tdie(4 * Q_HALF, B, 0.02, H, L, pl).end_to_centre
    c = solve_tdie(Q_HALF, B, 0.02, H, L, PowerLaw(m=900.0, n=0.364)).end_to_centre
    assert b == pytest.approx(a, rel=1e-5)
    assert c == pytest.approx(a, rel=1e-5)


def test_chapter2_numbers():
    assert solve_tdie(Q_HALF, B, 0.010, H, L, PP).end_to_centre == pytest.approx(0.136, abs=5e-4)
    assert solve_tdie(Q_HALF, B, 0.040, H, L, PP).end_to_centre == pytest.approx(0.951, abs=5e-4)


def test_shooting_matches_independent_reference():
    y, Q, p, q = tdie_ivp(Q_HALF, B, 0.02, H, L, PP)
    r = solve_tdie(Q_HALF, B, 0.02, H, L, PP)
    assert np.max(np.abs(np.interp(y, r.y, r.q) / q - 1)) < 1e-5
