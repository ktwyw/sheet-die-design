import numpy as np
import pytest

from sheetdie import CarreauArrhenius, CarreauYasuda, MeltThermal
from sheetdie.channel import FluxTable, slit_gradient
from sheetdie.reference import die_heat

HDPE = CarreauArrhenius(eta0=78200.0, lam=7.34, n=0.36, a=2.0, E1_R=2900.0, E2_R=3250.0, T0_C=463.0 - 273.15)
MELT = MeltThermal(750.0, 2400.0, 0.26)


def test_carreau_arrhenius_reduces_to_shifted_carreau():
    m = CarreauArrhenius(eta0=1000.0, lam=0.5, n=0.4, a=2.0, E1_R=3000.0, E2_R=3000.0, T0_C=200.0)
    gd = np.logspace(-2, 4, 13)
    T = 220.0
    aT = np.exp(3000.0 * (1 / (T + 273.15) - 1 / 473.15))
    ref = aT * 1000.0 * (1 + (aT * 0.5 * gd) ** 2) ** ((0.4 - 1) / 2)
    assert np.allclose(m.viscosity(gd, T), ref, rtol=1e-12)
    tau = m.viscosity(gd, T) * gd
    assert np.allclose(m.shear_rate(tau, T), gd, rtol=1e-9)


def test_gap_scaling_identity():
    pp = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7)
    t1, t2 = FluxTable("slit", 1.0e-3, pp), FluxTable("slit", 1.3e-3, pp)
    G = np.logspace(5, 8, 7)
    assert np.allclose(1.3**2 * t1.flux(1.3 * G), t2.flux(G), rtol=2e-5)


def test_land_in_series_with_preland():
    Q_half, b, h, hl = 13.84 / 3600 / 750 / 2, 0.102, 2.5e-3, 1.235e-3
    r = die_heat(Q_half, b, h, lambda y: 0.095 + 0 * np.asarray(y), lambda y: 0.08, HDPE, MELT, 198.9, 185.0,
                 model="isothermal", Nx=31, Ny=21, land=(0.026, hl), newton_tol=1e-8)
    q = Q_half / b
    p = slit_gradient(q, hl, HDPE, 198.9) * 0.026 + slit_gradient(q, h, HDPE, 198.9) * 0.069
    assert np.abs(r.q_exit / q - 1).max() < 2e-4
    assert r.p_inlet == pytest.approx(p, rel=2e-4)


def test_varying_land_gap_needs_isothermal_model():
    with pytest.raises(ValueError):
        die_heat(1e-6, 0.102, 2.5e-3, lambda y: 0.095 + 0 * np.asarray(y), lambda y: 3.5e-3, HDPE, MELT, 190.0, 185.0,
                 model="resolved", Nx=11, Ny=11, land=(0.026, lambda y: 1.2e-3 + 0 * np.asarray(y)))
