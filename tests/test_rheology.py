import numpy as np
import pytest

from sheetdie import CarreauYasuda, PowerLaw


def test_power_law_inverse():
    pl = PowerLaw(m=4000.0, n=0.36)
    gd = np.logspace(-2, 4, 13)
    tau = pl.viscosity(gd) * gd
    assert np.allclose(pl.shear_rate(tau), gd, rtol=1e-12)


def test_carreau_yasuda_inverse_and_limits():
    cy = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7)
    gd = np.logspace(-4, 5, 19)
    tau = cy.viscosity(gd) * gd
    assert np.allclose(cy.shear_rate(tau), gd, rtol=1e-9)
    assert cy.viscosity(1e-14) == pytest.approx(3000.0, rel=1e-6)
    assert cy.power_law_at(1e5).n == pytest.approx(0.35, abs=2e-3)


def test_local_power_law_is_tangent():
    cy = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7)
    pl = cy.power_law_at(463.0)
    assert float(pl.viscosity(463.0)) == pytest.approx(float(cy.viscosity(463.0)), rel=1e-10)


def test_temperature_shift():
    cy = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, alpha=0.02, T_ref=503.15)
    assert float(cy.viscosity(1e-14, T=513.15)) == pytest.approx(3000.0 * np.exp(-0.2), rel=1e-6)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        PowerLaw(m=1.0, n=1.5)
    with pytest.raises(ValueError):
        CarreauYasuda(eta0=-1.0, lam=0.5, n=0.35, a=0.7)
