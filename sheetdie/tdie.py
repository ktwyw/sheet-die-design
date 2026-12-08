"""The T-die: a manifold of constant radius feeding a slit of constant gap and length.

One half of the die, 0 <= y <= b, is modelled; the melt enters at the centre y = 0.
With s = b - y the distance from the closed end of the manifold,

    dQ/ds = q(p / L)      the manifold gains the flow that the slit would carry
    dp/ds = G(Q)          the manifold pressure falls towards the end

with Q = 0 at the end (s = 0) and Q = Q_half at the centre (s = b). The end pressure p_e is
unknown: the equations are integrated from the end with a guess for p_e (fourth-order
Runge-Kutta), and p_e is adjusted until Q reaches Q_half at the centre (shooting).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .channel import FluxTable


@dataclass
class TDieResult:
    """Flow distribution of a manifold die, from `solve_tdie` or `solve_manifold_die`."""
    y: np.ndarray            # position across the half width, from the centre [m]
    Q: np.ndarray            # flow rate in the manifold [m3/s]
    p: np.ndarray            # manifold pressure above the exit pressure [Pa]
    q: np.ndarray            # flow rate per unit width through the slit [m2/s]
    shots: int               # number of shots needed

    @property
    def end_to_centre(self):
        """Ratio of the slit flow at the end of the die to that at the centre."""
        return float(self.q[-1] / self.q[0])


def _shoot(p_e, b, L, slit, pipe, n_steps):
    """Integrate from the closed end (s = 0) to the centre (s = b); return s, Q, p."""
    ds = b / n_steps
    s = np.linspace(0.0, b, n_steps + 1)
    Q = np.zeros(n_steps + 1)
    p = np.zeros(n_steps + 1)
    p[0] = p_e

    def rhs(Qi, pi):
        return float(slit.flux(pi / L)), float(pipe.gradient(Qi))

    for i in range(n_steps):
        k1 = rhs(Q[i], p[i])
        k2 = rhs(Q[i] + 0.5 * ds * k1[0], p[i] + 0.5 * ds * k1[1])
        k3 = rhs(Q[i] + 0.5 * ds * k2[0], p[i] + 0.5 * ds * k2[1])
        k4 = rhs(Q[i] + ds * k3[0], p[i] + ds * k3[1])
        Q[i + 1] = Q[i] + ds / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        p[i + 1] = p[i] + ds / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return s, Q, p


def solve_tdie(Q_half, b, R, h, L, fluid, T=None, n_steps=400, n_grid=2000, tol=1e-12, max_shots=100):
    """Flow distribution of a T-die carrying Q_half in each half of width b.

    The end pressure is found by the Illinois (safeguarded secant) method on ln p_e:
    Q(centre) rises monotonically with p_e, so the root is bracketed and unique."""
    if not (Q_half > 0.0 and b > 0.0 and R > 0.0 and h > 0.0 and L > 0.0):
        raise ValueError("Q_half, b, R, h and L must be positive")
    if max_shots < 3:
        raise ValueError("max_shots must be at least 3")
    slit = FluxTable("slit", h, fluid, T, n_grid=n_grid)
    pipe = FluxTable("pipe", R, fluid, T, n_grid=n_grid)
    q_mean = Q_half / b
    p_u = L * float(slit.gradient(q_mean))       # end pressure if the flow were uniform: an upper bound

    def miss(lp):
        return np.log(_shoot(np.exp(lp), b, L, slit, pipe, n_steps)[1][-1] / Q_half)

    a = np.log(p_u) + 1e-9
    fa = miss(a)
    shots = 1
    if abs(fa) < tol:
        x, fx = a, fa
    else:
        step = -1.0 if fa > 0.0 else 1.0
        c = a + step
        fc = miss(c)
        shots += 1
        for _ in range(100):
            if fa * fc <= 0.0:
                break
            a, fa = c, fc
            c = c + 2.0 * step
            fc = miss(c)
            shots += 1
        else:
            raise RuntimeError("solve_tdie failed to bracket the end pressure")
        x, fx = (c, fc) if abs(fc) < abs(fa) else (a, fa)
        side = 0
        while abs(fx) >= tol and shots < max_shots:
            x = (a * fc - c * fa) / (fc - fa)    # secant point between the brackets
            fx = miss(x)
            shots += 1
            if abs(fx) < tol:
                break
            if fx * fa > 0:
                a, fa = x, fx
                if side == -1:
                    fc *= 0.5
                side = -1
            else:
                c, fc = x, fx
                if side == 1:
                    fa *= 0.5
                side = 1
    if abs(fx) >= tol:
        raise RuntimeError(f"solve_tdie did not converge after {shots} shots (residual {fx:.2e})")
    s, Q, p = _shoot(np.exp(x), b, L, slit, pipe, n_steps)
    q = slit.flux(p / L)
    return TDieResult(y=(b - s)[::-1], Q=Q[::-1], p=p[::-1], q=q[::-1], shots=shots)


def tdie_newtonian(y, Q_half, b, R, h, L, mu):
    """Exact solution for a Newtonian melt: p = p_e cosh[kappa (b - y)], Eqs. (2.6)-(2.8)."""
    kappa = np.sqrt(2.0 * h**3 / (3.0 * np.pi * R**4 * L))
    c_p = 8.0 * mu / (np.pi * R**4)              # manifold: G = c_p Q
    p_e = c_p * Q_half / (kappa * np.sinh(kappa * b))
    s = b - np.asarray(y, dtype=float)
    p = p_e * np.cosh(kappa * s)
    Q = p_e * kappa * np.sinh(kappa * s) / c_p
    q = h**3 * p / (12.0 * mu * L)
    return Q, p, q, kappa


def solve_manifold_die(Q_half, b, h, R_of_y, L_of_y, dLdy_of_y, fluid, T=None, n_steps=400,
                       n_grid=2000, stretch=3.0, tol=1e-12, max_shots=100):
    """Flow distribution of a centre-fed die whose manifold radius R(y) and slit length L(y)
    vary across the width (a coat-hanger die; the T-die is the case of constant R and L).

    The manifold axis runs at x = L(y) upstream of the exit, so along y its length grows by
    sqrt(1 + L'^2) dy:   dQ/ds = q(p / L),   dp/ds = G_m(Q, R) sqrt(1 + L'^2),   s = b - y.
    The pipe flow law of any radius follows from one table at R = 1, because the Rabinowitsch
    integral gives Q(G, R) = R^3 Q(G R, 1).

    The Runge-Kutta nodes are graded towards the edge, s = b sigma^stretch with sigma uniform,
    because a coat-hanger manifold turns parallel to the flow just before the edge."""
    if not (Q_half > 0.0 and b > 0.0 and h > 0.0):
        raise ValueError("Q_half, b and h must be positive")
    if max_shots < 3:
        raise ValueError("max_shots must be at least 3")
    slit = FluxTable("slit", h, fluid, T, n_grid=n_grid)
    pipe1 = FluxTable("pipe", 1.0, fluid, T, G_min=1e-4, G_max=1e10, n_grid=n_grid)
    s_grid = b * np.linspace(0.0, 1.0, n_steps + 1) ** stretch

    def rhs(si, Qi, pi):
        y = b - si
        R = R_of_y(y)
        G_m = float(pipe1.gradient(Qi / R**3)) / R
        return float(slit.flux(pi / L_of_y(y))), G_m * np.sqrt(1.0 + dLdy_of_y(y) ** 2)

    def shoot(p_e):
        Q = np.zeros(n_steps + 1)
        p = np.zeros(n_steps + 1)
        p[0] = p_e
        for i in range(n_steps):
            si, ds = s_grid[i], s_grid[i + 1] - s_grid[i]
            k1 = rhs(si, Q[i], p[i])
            k2 = rhs(si + 0.5 * ds, Q[i] + 0.5 * ds * k1[0], p[i] + 0.5 * ds * k1[1])
            k3 = rhs(si + 0.5 * ds, Q[i] + 0.5 * ds * k2[0], p[i] + 0.5 * ds * k2[1])
            k4 = rhs(si + ds, Q[i] + ds * k3[0], p[i] + ds * k3[1])
            Q[i + 1] = Q[i] + ds / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            p[i + 1] = p[i] + ds / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        return Q, p

    def miss(lp):
        return np.log(shoot(np.exp(lp))[0][-1] / Q_half)

    # bracket ln p_e, starting from the end pressure of a uniform die
    q_mean = Q_half / b
    x0 = np.log(L_of_y(b) * float(slit.gradient(q_mean)))
    a, fa = x0, miss(x0)
    shots = 1
    if abs(fa) < tol:
        x, fx = a, fa
    else:
        step = -1.0 if fa > 0 else 1.0
        c, fc = a + step, miss(a + step)
        shots += 1
        for _ in range(100):
            if fa * fc <= 0.0:
                break
            a, fa = c, fc
            c = c + step
            fc = miss(c)
            shots += 1
        else:
            raise RuntimeError("solve_manifold_die failed to bracket the end pressure")
        x, fx = (c, fc) if abs(fc) < abs(fa) else (a, fa)
        side = 0
        while abs(fx) >= tol and shots < max_shots:
            x = (a * fc - c * fa) / (fc - fa)
            fx = miss(x)
            shots += 1
            if abs(fx) < tol:
                break
            if fx * fa > 0:
                a, fa = x, fx
                if side == -1:
                    fc *= 0.5
                side = -1
            else:
                c, fc = x, fx
                if side == 1:
                    fa *= 0.5
                side = 1
    if abs(fx) >= tol:
        raise RuntimeError(f"solve_manifold_die did not converge after {shots} shots (residual {fx:.2e})")
    Q, p = shoot(np.exp(x))
    y = b - s_grid
    q = np.array([float(slit.flux(pi / L_of_y(yi))) for pi, yi in zip(p, y)])
    return TDieResult(y=y[::-1], Q=Q[::-1], p=p[::-1], q=q[::-1], shots=shots)
