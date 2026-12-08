import numpy as np
import pytest

from sheetdie import CarreauYasuda, MeltThermal, PowerLaw, design_constant_stress, solve_manifold_die, throughput_response
from sheetdie.reference import die_heat

PP = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, alpha=0.02, T_ref=230.0)
H_GAP, B, LE = 1.5e-3, 0.5, 0.03
QH = 300.0 / 3600.0 / 750.0 * B


def test_power_law_has_no_mismatch():
    pl = PowerLaw(m=4231.0, n=0.364)
    d = design_constant_stress(QH, B, H_GAP, LE, pl, 0.5)
    y, ds, eps, n_s, n_m = throughput_response(d, QH, 4.0, pl)
    assert abs(eps) < 1e-6
    assert n_s == pytest.approx(0.364, abs=1e-6) and n_m == pytest.approx(0.364, abs=1e-6)
    assert np.abs(ds).max() < 1e-5


def test_linear_theory_matches_solver_near_design():
    d = design_constant_stress(QH, B, H_GAP, LE, PP, 0.5, T=230.0)
    r0 = solve_manifold_die(QH, B, H_GAP, d.R, d.L, d.dLdy, PP, T=230.0, n_steps=200)
    r = solve_manifold_die(1.25 * QH, B, H_GAP, d.R, d.L, d.dLdy, PP, T=230.0, n_steps=200)
    y, ds, eps, n_s, n_m = throughput_response(d, QH, 1.25, PP, T=230.0)
    o0, o = np.argsort(r0.y), np.argsort(r.y)
    change = np.interp(y, r.y[o], r.q[o] / (1.25 * QH / B)) - np.interp(y, r0.y[o0], r0.q[o0] / (QH / B))
    inner = y < d.y_c
    assert np.abs(change - ds)[inner].max() < 1e-4
    assert np.abs(change)[inner].max() > 0.01
    trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    assert trapezoid(ds, y) == pytest.approx(0.0, abs=1e-12)


def test_wall_temperature_function_equals_constant():
    melt = MeltThermal(750.0, 2100.0, 0.18)
    d = design_constant_stress(QH, B, H_GAP, LE, PP, 0.5, T=230.0)
    r1 = die_heat(QH, B, H_GAP, d.L, d.R, PP, melt, 230.0, 225.0, Nx=11, Ny=21)
    r2 = die_heat(QH, B, H_GAP, d.L, d.R, PP, melt, 230.0, lambda y: np.full_like(np.asarray(y, float), 225.0),
                  Nx=11, Ny=21)
    assert np.allclose(r1.q_exit, r2.q_exit, rtol=1e-12)
    assert np.allclose(r1.T_exit, r2.T_exit, rtol=1e-12)
