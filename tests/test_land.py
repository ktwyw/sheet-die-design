import numpy as np
import pytest

from sheetdie import CarreauYasuda, FluxTable
from sheetdie.reference import hele_shaw_slab

PP = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, T_ref=503.15)
Q_BAR = 300.0 / 3600.0 / 750.0


def layer(h):
    t = FluxTable("slit", h, PP)
    G = float(t.gradient(Q_BAR))
    n = 1.0 / (np.log(t.flux(G * 1.001) / t.flux(G / 1.001)) / np.log(1.001**2))
    return G, n, Q_BAR / (n * G)


def amplitude(lam, layers, eps=1e-3):
    k, W = 2 * np.pi / lam, lam / 2
    y = np.linspace(0.0, W, 41)
    yy, q, _ = hele_shaw_slab(Q_BAR * (1 + eps * np.cos(k * y)), W, layers, PP, Nx_layer=31, Ny=41)
    return (q[0] - q[-1]) / (2 * Q_BAR) / eps, q, yy


def test_slab_conserves_mass():
    _, q, y = amplitude(0.1, [(1.5e-3, 0.03)], eps=0.2)
    w = np.r_[np.diff(y) / 2, 0.0] + np.r_[0.0, np.diff(y) / 2]
    assert np.sum(q * w) == pytest.approx(Q_BAR * 0.05, rel=1e-10)


def test_land_transfer_matches_sech():
    G, n, c = layer(1.5e-3)
    for lam in (0.2, 0.05):
        a, _, _ = amplitude(lam, [(1.5e-3, 0.03)])
        assert a == pytest.approx(1 / np.cosh(2 * np.pi / lam * np.sqrt(n) * 0.03), rel=4e-3)


def test_two_layer_transfer():
    G_l, n_l, c_l = layer(1.5e-3)
    G_p, n_p, c_p = layer(3.0e-3)
    k = 2 * np.pi / 0.1
    kl, kp = k * np.sqrt(n_l), k * np.sqrt(n_p)
    theory = 1 / (np.cosh(kl * 0.03) * np.cosh(kp * 0.05) + c_p * kp / (c_l * kl) * np.sinh(kl * 0.03) * np.sinh(kp * 0.05))
    a, _, _ = amplitude(0.1, [(1.5e-3, 0.03), (3.0e-3, 0.05)])
    assert a == pytest.approx(theory, rel=5e-3)


def test_velocity_index_floor():
    trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    xi = np.linspace(0.0, 1.0, 200001)
    for n in (0.3, 0.6, 1.0):
        phi = (2 * n + 1) / (n + 1) * (1 - xi ** (1 + 1 / n))
        floor = 2 * n / (2 * n + 1) * (n / (2 * n + 1)) ** (n / (n + 1))
        assert trapezoid(np.abs(phi - 1), xi) == pytest.approx(floor, abs=1e-9)
