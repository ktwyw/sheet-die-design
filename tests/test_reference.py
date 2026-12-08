import numpy as np
import pytest

from sheetdie import CarreauYasuda, PowerLaw, slit_flux_power_law, slit_gradient_power_law
from sheetdie.reference import duct_flow


def series(Wh, kmax=401):
    k = np.arange(1, kmax, 2)
    return 1 - 192 / np.pi**5 / Wh * np.sum(np.tanh(k * np.pi * Wh / 2) / k**5)


def test_duct_newtonian_second_order():
    newt, h, G = PowerLaw(m=1000.0, n=1.0), 1.5e-3, 1e7
    q = h**3 * G / 12000.0
    e = [abs(duct_flow(G, 10 * h, h, newt, Nx=10 * Nz, Nz=Nz, max_iter=5).Q / (q * 10 * h) / series(10) - 1)
         for Nz in (10, 20)]
    assert e[1] < 1.5e-3
    assert np.log2(e[0] / e[1]) == pytest.approx(2.0, abs=0.05)


def test_side_wall_coefficient_power_law():
    pp = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, T_ref=503.15)
    pl = pp.power_law_at(463.0)
    h = 1.5e-3
    G = float(slit_gradient_power_law(300 / 3600 / 750, h, pl))
    r = duct_flow(G, 50 * h, h, pl, Nx=500, Nz=40)
    assert r.q_centre / float(slit_flux_power_law(G, h, pl)) - 1 == pytest.approx(-1e-3, abs=3e-4)
    c = (1 - r.Q / (r.q_centre * 50 * h)) * 50
    assert c == pytest.approx(1.297, abs=0.005)
