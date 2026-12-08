import numpy as np
import pytest
from scipy.integrate import quad

from sheetdie import (CarreauYasuda, PowerLaw, design_constant_stress, pipe_flux, solve_manifold_die,
                      solve_tdie)
from sheetdie.reference import tdie_ivp

PP = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, T_ref=503.15)
B, H, L_E = 0.5, 1.5e-3, 0.030


def qh(thr):
    return thr / 3600.0 / 750.0 / 2


def test_closed_form_profile_matches_quadrature():
    for beta in (0.25, 0.5, 0.75):
        d = design_constant_stress(qh(300.0), B, H, L_E, PP, beta)
        H_quad, _ = quad(lambda y: -float(d.dLdy(y)), 0.0, d.y_c, limit=200, epsabs=1e-15)
        assert H_quad == pytest.approx(d.height, rel=1e-12)


def test_constant_wall_stress_and_end_of_manifold():
    d = design_constant_stress(qh(300.0), B, H, L_E, PP, 0.5)
    y = np.array([0.0, 0.2, 0.4, 0.49])
    Q = qh(300.0) / B * (B - y)
    phi = Q / (np.pi * d.R(y) ** 3)
    assert np.allclose(phi, phi[0], rtol=1e-12)
    assert float(pipe_flux(2 * 0.5 * d.tau_s, 1.0, PP)) / np.pi == pytest.approx(phi[0], rel=1e-10)
    assert float(d.R(d.y_c)) == pytest.approx(H, rel=1e-12)
    assert float(-d.dLdy(d.y_c * (1 - 1e-12))) == pytest.approx(0.5 / np.sqrt(0.75), rel=1e-6)
    assert d.height == pytest.approx(1.5 * d.a * B, rel=0.02)
    with pytest.raises(ValueError):
        design_constant_stress(qh(300.0), B, H, L_E, PP, 1.0)


def test_general_solver_reduces_to_tdie():
    r1 = solve_tdie(qh(300.0), B, 0.02, H, L_E, PP)
    r2 = solve_manifold_die(qh(300.0), B, H, lambda y: 0.02, lambda y: L_E, lambda y: 0.0, PP, stretch=1.0)
    assert r2.end_to_centre == pytest.approx(r1.end_to_centre, rel=1e-5)


def test_design_is_uniform_at_design_point():
    d = design_constant_stress(qh(300.0), B, H, L_E, PP, 0.5)
    r = solve_manifold_die(qh(300.0), B, H, d.R, d.L, d.dLdy, PP)
    dev = r.q / (qh(300.0) / B) - 1
    assert np.max(np.abs(dev[r.y < B - 0.02])) < 3e-4
    assert np.max(np.abs(dev[r.y < d.y_c])) < 2e-3


def test_power_law_design_independent_of_throughput():
    pl = PowerLaw(m=4231.0, n=0.364)
    d = design_constant_stress(qh(300.0), B, H, L_E, pl, 0.5)
    r300 = solve_manifold_die(qh(300.0), B, H, d.R, d.L, d.dLdy, pl)
    r30 = solve_manifold_die(qh(30.0), B, H, d.R, d.L, d.dLdy, pl)
    assert np.allclose(r30.q / qh(30.0), r300.q / qh(300.0), rtol=1e-9, atol=0)


def test_coat_hanger_against_reference():
    d = design_constant_stress(qh(300.0), B, H, L_E, PP, 0.5)
    y, Q, p, q = tdie_ivp(qh(30.0), B, None, H, None, PP, geometry=(d.R, d.dRdy, d.L, d.dLdy), y_break=d.y_c)
    r = solve_manifold_die(qh(30.0), B, H, d.R, d.L, d.dLdy, PP)
    assert np.max(np.abs(np.interp(y, r.y, r.q) / q - 1)) < 1e-4
    assert q[-1] / q[0] == pytest.approx(1.345, abs=1e-3)
