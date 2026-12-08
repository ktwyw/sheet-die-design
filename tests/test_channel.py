import numpy as np
import pytest

from sheetdie import (CarreauYasuda, PowerLaw, pipe_flux, pipe_flux_power_law, pipe_gradient,
                      pipe_gradient_power_law, simpson_weights, slit_flux, slit_flux_power_law,
                      slit_gradient, slit_gradient_power_law, slit_velocity, slit_velocity_power_law,
                      slit_wall_shear_rate_power_law)

PP = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, T_ref=503.15)
H_GAP, L_LAND = 1.5e-3, 0.030
Q_DESIGN = 300.0 / 3600.0 / 750.0


def test_simpson_weights_integrate_cubics_exactly():
    x = np.linspace(0, 1, 11)
    assert np.sum(simpson_weights(11) * x**3) == pytest.approx(0.25, abs=1e-14)


def test_newtonian_slit_and_pipe():
    newt = PowerLaw(m=1000.0, n=1.0)
    G, h, R = 1e7, 1e-3, 5e-3
    assert float(slit_flux_power_law(G, h, newt)) == pytest.approx(G * h**3 / 12000.0, rel=1e-12)
    assert float(pipe_flux_power_law(G, R, newt)) == pytest.approx(np.pi * G * R**4 / 8000.0, rel=1e-12)
    assert float(slit_wall_shear_rate_power_law(1e-4, h, 1.0)) == pytest.approx(6e-4 / h**2)


def test_quadrature_matches_closed_form_fourth_order():
    pl = PowerLaw(m=4231.0, n=0.364)
    exact = float(slit_flux_power_law(5e7, H_GAP, pl))
    e = [abs(float(slit_flux(5e7, H_GAP, pl, n_points=k)) / exact - 1) for k in (21, 41, 81)]
    assert e[2] < 2e-8
    assert np.log2(e[0] / e[1]) == pytest.approx(4.0, abs=0.1)
    exact_p = float(pipe_flux_power_law(5e6, 0.01, pl))
    assert float(pipe_flux(5e6, 0.01, pl, n_points=201)) == pytest.approx(exact_p, rel=1e-8)


def test_gradient_inversions():
    pl = PowerLaw(m=4231.0, n=0.364)
    assert slit_gradient(Q_DESIGN, H_GAP, pl) == pytest.approx(
        float(slit_gradient_power_law(Q_DESIGN, H_GAP, pl)), rel=1e-6)
    assert pipe_gradient(1e-4, 0.01, pl) == pytest.approx(float(pipe_gradient_power_law(1e-4, 0.01, pl)), rel=1e-6)


def test_chapter1_design_numbers():
    G = slit_gradient(Q_DESIGN, H_GAP, PP)
    assert G * L_LAND / 1e5 == pytest.approx(15.81, abs=0.005)
    gd_w = float(PP.shear_rate(G * H_GAP / 2))
    assert gd_w == pytest.approx(463.0, abs=0.5)
    pl = PP.power_law_at(gd_w)
    assert pl.n == pytest.approx(0.364, abs=5e-4)
    assert float(slit_gradient_power_law(Q_DESIGN, H_GAP, pl)) / G - 1 == pytest.approx(0.0048, abs=2e-4)


def test_velocity_profile():
    G = slit_gradient(Q_DESIGN, H_GAP, PP)
    xi = np.linspace(-1, 1, 2001)
    u = slit_velocity(xi, G, H_GAP, PP)
    trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    assert trapezoid(u, xi) * H_GAP / 2 == pytest.approx(Q_DESIGN, rel=1e-4)
    assert float(slit_velocity_power_law(0.0, 1.0, 1.0, 1.0)) == pytest.approx(1.5)
