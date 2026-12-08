"""Regression tests for numerical fixes, physical consistency and input validation."""
import math

import numpy as np
import pytest

from sheetdie import (
    CarreauArrhenius,
    CarreauYasuda,
    MeltThermal,
    PowerLaw,
    design_constant_stress,
    gap_grid,
    march_averaged,
    march_coupled,
    march_gap,
    pipe_flux,
    pipe_gradient,
    slit_flux,
    slit_gradient,
    slit_profile,
    slit_velocity_power_law,
    solve_manifold_die,
    solve_tdie,
    throughput_response,
)
from sheetdie.reference import die_heat, duct_flow, graetz_series, tdie_ivp

TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")

PP = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, alpha=0.02, T_ref=230.0)
HDPE = CarreauArrhenius(eta0=78200.0, lam=7.34, n=0.36, a=2.0, E1_R=2900.0, E2_R=3250.0, T0_C=463.0 - 273.15)
MELT = MeltThermal(rho=750.0, cp=2100.0, k=0.18)
H_GAP, L_LAND, B = 1.5e-3, 0.030, 0.5
Q300 = 300.0 / 3600.0 / 750.0
Q1200 = 1200.0 / 3600.0 / 750.0


def test_march_coupled_finite_bi_energy_balance_and_isothermal_limit():
    # Global energy balance holds for finite Biot numbers even on coarse grids.
    for Bi in (1.0, 10.0, 100.0, 1000.0):
        r = march_coupled(Q1200, H_GAP, L_LAND, PP, MELT, 230.0, 230.0, Bi=Bi, n_cells=10, n_steps=100)
        P_sens = MELT.rho * MELT.cp * (Q1200 / 2.0) * (r.T_bulk[-1] - r.T_bulk[0])
        P_wall = float(TRAPEZOID(r.q_wall, r.l))
        P_work = (Q1200 / 2.0) * r.pressure_drop[-1]
        assert (P_sens + P_wall) == pytest.approx(P_work, rel=5e-4)

    # Large finite Bi approaches Bi=inf continuously in both T_face and q_wall.
    r_inf = march_coupled(Q300, H_GAP, L_LAND, PP, MELT, 230.0, 220.0, Bi=np.inf, n_cells=20, n_steps=80)
    r_big = march_coupled(Q300, H_GAP, L_LAND, PP, MELT, 230.0, 220.0, Bi=1e6, n_cells=20, n_steps=80)
    assert r_big.T_face[-1] == pytest.approx(220.0, abs=1e-3)
    assert r_big.q_wall[-1] == pytest.approx(r_inf.q_wall[-1], rel=2e-4)


def test_power_law_at_matches_temperature_derivative():
    dT = 1e-4
    gd = 463.0
    pl_cy = PP.power_law_at(gd, 230.0)
    s_cy = (math.log(float(PP.viscosity(gd, 230.0 + dT))) - math.log(float(PP.viscosity(gd, 230.0 - dT)))) / (2 * dT)
    s_pl = (math.log(float(pl_cy.viscosity(gd, 230.0 + dT))) - math.log(float(pl_cy.viscosity(gd, 230.0 - dT)))) / (2 * dT)
    assert s_pl == pytest.approx(s_cy, rel=1e-5)

    pl_ca = HDPE.power_law_at(100.0, 200.0)
    s_ca = (math.log(float(HDPE.viscosity(100.0, 200.0 + dT))) - math.log(float(HDPE.viscosity(100.0, 200.0 - dT)))) / (2 * dT)
    s_plca = (math.log(float(pl_ca.viscosity(100.0, 200.0 + dT))) - math.log(float(pl_ca.viscosity(100.0, 200.0 - dT)))) / (2 * dT)
    assert s_plca == pytest.approx(s_ca, rel=1e-5)


@pytest.mark.parametrize("n", [0.364, 0.25])
def test_tdie_ivp_power_law_conserves_mass_and_matches_shooting(n):
    pl = PowerLaw(m=4231.0, n=n)
    Q_half = Q300 * B
    r_sh = solve_tdie(Q_half, B, 0.020, H_GAP, L_LAND, pl)
    y, Q, p, q = tdie_ivp(Q_half, B, 0.020, H_GAP, L_LAND, pl)
    assert np.all(np.isfinite(q))
    assert Q[0] == pytest.approx(Q_half, rel=1e-8)
    assert float(TRAPEZOID(q, y)) == pytest.approx(Q_half, rel=1e-4)
    assert q[-1] / q[0] == pytest.approx(r_sh.end_to_centre, rel=5e-4)


def test_graetz_series_small_bi_adiabatic_and_unnormalized_profile():
    newt = lambda x: 1.5 * (1.0 - np.asarray(x) ** 2)
    # Adiabatic Bi = 0 includes beta_0 = 0, A_0 W_0 = 1.
    b0, A0, W0, D0 = graetz_series(newt, n_modes=3, Bi=0.0)
    assert b0[0] == 0.0 and A0[0] * W0[0] == pytest.approx(1.0) and D0[0] == 0.0

    # Small Bi < 0.04 captures the dominant eigenvalue beta_0 ~ Bi.
    bs, As, Ws, _ = graetz_series(newt, n_modes=3, Bi=0.02)
    assert 2.0 * bs[0] == pytest.approx(0.03961, rel=2e-3)
    assert float(np.sum(As * Ws)) == pytest.approx(1.0, abs=1e-3)

    # Unnormalized physical slit_profile works cleanly and matches Chapter 6 Nu_h = 4.064.
    bp, Ap, Wp, _ = graetz_series(slit_profile(Q300, H_GAP, PP, 230.0), n_modes=3)
    assert 2.0 * bp[0] == pytest.approx(4.064, abs=2e-3)

    # march_gap with Bi = 0 keeps T_bulk constant without ZeroDivisionError.
    rm0 = march_gap(gap_grid(newt, n_cells=40), 0.5, 1.0, 0.0, Bi=0.0, n_steps=40)
    assert rm0.T_bulk[-1] == pytest.approx(1.0, abs=1e-12)
    assert np.all(rm0.flux == 0.0)


def test_throughput_response_at_design_point():
    Q_half = Q300 * B
    die = design_constant_stress(Q_half, B, H_GAP, L_LAND, PP, 0.5, T=230.0)
    y, ds, eps, n_s, n_m = throughput_response(die, Q_half, 1.0, PP, T=230.0)
    assert eps == 0.0
    assert np.allclose(ds, 0.0)
    assert 0.35 < n_s < n_m < 0.5
    with pytest.raises(ValueError):
        throughput_response(die, Q_half, 0.0, PP, T=230.0)


def test_extreme_stresses_and_auto_expanding_gradient_brackets():
    # Extreme low stress does not underflow to zero.
    tau = 1e-200
    gd = float(PP.shear_rate(tau, 230.0))
    assert gd == pytest.approx(tau / PP.eta0, rel=1e-10)

    # Non-zero eta_inf works accurately across Newtonian, power-law and upper-plateau regimes.
    cy_inf = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, eta_inf=10.0)
    taus = np.array([1e-12, 1.0, 1e4, 1e8])
    gds = cy_inf.shear_rate(taus)
    assert np.allclose(cy_inf.viscosity(gds) * gds, taus, rtol=1e-10)

    # Auto-expanding brackets invert gradients outside [1e-3, 1e12].
    pl_low = PowerLaw(m=1e-4, n=1.0)
    G_lo = slit_gradient(1e-8, 0.05, pl_low)
    assert float(slit_flux(G_lo, 0.05, pl_low)) == pytest.approx(1e-8, rel=1e-9)
    Gp_lo = pipe_gradient(1e-9, 0.1, pl_low)
    assert float(pipe_flux(Gp_lo, 0.1, pl_low)) == pytest.approx(1e-9, rel=1e-9)


def test_input_guards_and_nonconvergence_errors():
    with pytest.raises(ValueError):
        CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, eta_inf=-1.0)
    with pytest.raises(ValueError):
        CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, eta_inf=3000.0)
    with pytest.raises(ValueError):
        HDPE.viscosity(10.0, T=-273.15)
    with pytest.raises(ValueError):
        HDPE.viscosity(10.0, T=-300.0)
    with pytest.raises(ValueError):
        MeltThermal(rho=-1.0, cp=2100.0, k=0.18)
    with pytest.raises(ValueError):
        slit_velocity_power_law(1.5, Q300, H_GAP, 0.5)
    with pytest.raises(ValueError):
        march_gap(gap_grid(lambda x: 1.5 * (1 - np.asarray(x) ** 2), n_cells=20), 0.1, 1.0, 0.0, Bi=-1.0)
    with pytest.raises(ValueError):
        die_heat(Q300 * B, B, H_GAP, lambda y: L_LAND, lambda y: 0.02, PP, MELT, 230.0, 230.0, model="typo", Nx=6, Ny=11)
    with pytest.raises(ValueError):
        die_heat(Q300 * B, B, H_GAP, lambda y: 0.095 + 0 * np.asarray(y), lambda y: 0.005, PP, MELT, 230.0, 230.0,
                 model="isothermal", Nx=10, Ny=11, land=(0.026, 1e-3), Nx_land=10)

    # march_averaged handles Nu=0 with finite Bi cleanly.
    r_nu0 = march_averaged(Q300, H_GAP, L_LAND, PP, MELT, 230.0, 220.0, Bi=5.0, Nu=0.0, n_steps=10)
    assert np.all(r_nu0.q_wall == 0.0)

    # Non-convergence raises RuntimeError rather than returning unconverged output.
    with pytest.raises(RuntimeError):
        solve_tdie(Q300 * B, B, 0.01, H_GAP, L_LAND, PP, max_shots=3)
    with pytest.raises(RuntimeError):
        solve_manifold_die(Q300 * B, B, H_GAP, lambda y: 0.01, lambda y: L_LAND, lambda y: 0.0, PP, max_shots=3)
    with pytest.raises(RuntimeError):
        duct_flow(5e7, 0.015, H_GAP, PowerLaw(m=4231.0, n=0.364), Nx=20, Nz=10, max_iter=2)
