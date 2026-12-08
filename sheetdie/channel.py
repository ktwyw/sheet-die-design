"""Pressure-driven flow of a generalized Newtonian melt in a slit and in a circular pipe.

Notation: slit gap h (half gap H = h/2), pipe radius R, pressure-gradient magnitude G.
In both channels the shear stress grows linearly from the centre, tau = tau_w xi, with

    slit: tau_w = G H,     pipe: tau_w = G R / 2,

and xi = z/H or r/R.  Integrating the velocity by parts gives, for ANY flow curve gd(tau),

    slit flow rate per unit width   q = 2 H^2  int_0^1 xi   gd(tau_w xi) dxi
    pipe flow rate                  Q = pi R^3 int_0^1 xi^2 gd(tau_w xi) dxi

For a power-law melt both integrals have closed forms (functions marked *_power_law).
"""
from __future__ import annotations

import numpy as np

from .rheology import PowerLaw


def simpson_weights(n: int) -> np.ndarray:
    """Composite Simpson weights on [0, 1] for an odd number of equally spaced points."""
    if n < 3 or n % 2 == 0:
        raise ValueError("Simpson's rule needs an odd number of points >= 3")
    w = np.ones(n)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return w / (3.0 * (n - 1))


# ---------------------------------------------------------------- power law
def slit_flux_power_law(G, h, fluid: PowerLaw, T=None):
    """Flow rate per unit width [m^2/s] in a slit of gap h at pressure gradient G [Pa/m]."""
    H = 0.5 * h
    n = fluid.n
    gd_w = fluid.shear_rate(np.asarray(G, dtype=float) * H, T)
    return 2.0 * n / (2.0 * n + 1.0) * H ** 2 * gd_w


def slit_wall_shear_rate_power_law(q, h, n):
    """Wall shear rate of a power-law melt in a slit carrying q per unit width."""
    return 2.0 * (2.0 * n + 1.0) / n * np.asarray(q, dtype=float) / h ** 2


def slit_gradient_power_law(q, h, fluid: PowerLaw, T=None):
    """Pressure gradient [Pa/m] needed to push q per unit width through a slit."""
    gd_w = slit_wall_shear_rate_power_law(q, h, fluid.n)
    tau_w = fluid.viscosity(gd_w, T) * gd_w
    return tau_w / (0.5 * h)


def slit_velocity_power_law(xi, q, h, n):
    """Velocity profile u(xi), xi = z/(h/2) in [-1, 1], for a power-law melt carrying q per unit width."""
    if not (h > 0.0 and 0.0 < n <= 1.0):
        raise ValueError("h must be positive and n must lie in (0, 1]")
    xi_arr = np.asarray(xi, dtype=float)
    if np.any(np.abs(xi_arr) > 1.0 + 1e-12):
        raise ValueError("xi must lie in [-1, 1]")
    u_mean = q / h
    p = 1.0 + 1.0 / n
    return u_mean * (2.0 * n + 1.0) / (n + 1.0) * (1.0 - np.minimum(np.abs(xi_arr), 1.0) ** p)


def pipe_flux_power_law(G, R, fluid: PowerLaw, T=None):
    """Flow rate [m^3/s] in a pipe of radius R at pressure gradient G [Pa/m]."""
    n = fluid.n
    gd_w = fluid.shear_rate(0.5 * np.asarray(G, dtype=float) * R, T)
    return np.pi * n / (3.0 * n + 1.0) * R ** 3 * gd_w


def pipe_wall_shear_rate_power_law(Q, R, n):
    """Wall shear rate of a power-law melt in a pipe, (3n + 1)/n Q/(pi R^3)."""
    return (3.0 * n + 1.0) / n * np.asarray(Q, dtype=float) / (np.pi * R ** 3)


def pipe_gradient_power_law(Q, R, fluid: PowerLaw, T=None):
    """Pressure gradient that drives the flow rate Q through a pipe of radius R (power law, closed form)."""
    gd_w = pipe_wall_shear_rate_power_law(Q, R, fluid.n)
    tau_w = fluid.viscosity(gd_w, T) * gd_w
    return 2.0 * tau_w / R


# ---------------------------------------------------------- any flow curve
def slit_flux(G, h, fluid, T=None, n_points: int = 201):
    """Flow rate per unit width for any melt model, by Simpson quadrature across the half gap."""
    H = 0.5 * h
    xi = np.linspace(0.0, 1.0, n_points)
    w = simpson_weights(n_points)
    G = np.asarray(G, dtype=float)
    tau = (G * H)[..., None] * xi
    gd = fluid.shear_rate(tau, T)
    return 2.0 * H ** 2 * np.sum(w * xi * gd, axis=-1)


def pipe_flux(G, R, fluid, T=None, n_points: int = 201):
    """Flow rate in a pipe for any melt model, by Simpson quadrature across the radius."""
    xi = np.linspace(0.0, 1.0, n_points)
    w = simpson_weights(n_points)
    G = np.asarray(G, dtype=float)
    tau = (0.5 * G * R)[..., None] * xi
    gd = fluid.shear_rate(tau, T)
    return np.pi * R ** 3 * np.sum(w * xi ** 2 * gd, axis=-1)


def _invert_monotone(f, target, lo, hi, tol=1e-12, max_iter=200):
    """Bisection on log(G) for f(G) = target, with f increasing; auto-expands the bracket if needed."""
    if not (np.isfinite(target) and target > 0.0):
        raise ValueError("target flux must be positive and finite")
    a, b = np.log(lo), np.log(hi)
    step = np.log(1e3)
    for _ in range(40):
        fa = f(np.exp(a))
        if np.isfinite(fa) and fa < target:
            break
        a -= step
    else:
        raise ValueError("target outside the lower bracketing bound")
    for _ in range(40):
        fb = f(np.exp(b))
        if np.isfinite(fb) and fb > target:
            break
        b += step
    else:
        raise ValueError("target outside the upper bracketing bound")
    for _ in range(max_iter):
        c = 0.5 * (a + b)
        if f(np.exp(c)) < target:
            a = c
        else:
            b = c
        if b - a < tol:
            break
    return float(np.exp(0.5 * (a + b)))


def slit_gradient(q, h, fluid, T=None, n_points: int = 201):
    """Pressure gradient that pushes q per unit width through a slit, for any melt model."""
    if not (q > 0.0 and h > 0.0):
        raise ValueError("q and h must be positive")
    return _invert_monotone(lambda G: float(slit_flux(G, h, fluid, T, n_points)), float(q), 1e-3, 1e12)


def pipe_gradient(Q, R, fluid, T=None, n_points: int = 201):
    """Pressure gradient that pushes Q through a pipe, for any melt model."""
    if not (Q > 0.0 and R > 0.0):
        raise ValueError("Q and R must be positive")
    return _invert_monotone(lambda G: float(pipe_flux(G, R, fluid, T, n_points)), float(Q), 1e-3, 1e12)


def slit_velocity(xi, G, h, fluid, T=None, n_points: int = 401):
    """Velocity profile u(xi) for any melt model (cumulative trapezoid from the wall)."""
    H = 0.5 * h
    s = np.linspace(0.0, 1.0, n_points)
    gd = fluid.shear_rate(G * H * s, T)
    seg = 0.5 * (gd[1:] + gd[:-1]) * (s[1] - s[0])
    u = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) * H
    return np.interp(np.abs(np.asarray(xi, dtype=float)), s, u)


# ---------------------------------------------------------- tabulated flow laws
class FluxTable:
    """Flow law of a slit or pipe tabulated once, for fast repeated use.

    The flux is computed by quadrature on a logarithmic grid of pressure gradients and
    interpolated linearly in log-log coordinates. Below the first grid point the melt is
    extrapolated with the local slope of the table (Newtonian for a Carreau-Yasuda melt).

    kind  : "slit" (size = gap h, flux per unit width) or "pipe" (size = radius R)
    """

    def __init__(self, kind, size, fluid, T=None, G_min=1e-1, G_max=1e11, n_grid=2000):
        if kind not in ("slit", "pipe"):
            raise ValueError("kind must be 'slit' or 'pipe'")
        self.kind, self.size = kind, size
        G = np.logspace(np.log10(G_min), np.log10(G_max), n_grid)
        f = slit_flux if kind == "slit" else pipe_flux
        Q = f(G, size, fluid, T)
        self.lnG, self.lnQ = np.log(G), np.log(Q)
        self.s0 = (self.lnQ[1] - self.lnQ[0]) / (self.lnG[1] - self.lnG[0])      # low-end slope
        self.s1 = (self.lnQ[-1] - self.lnQ[-2]) / (self.lnG[-1] - self.lnG[-2])  # high-end slope

    def flux(self, G):
        """Flux at pressure gradient G (odd in G: a negative gradient gives a negative flux)."""
        G = np.asarray(G, dtype=float)
        a = np.maximum(np.abs(G), 1e-300)
        lg = np.log(a)
        lq = np.interp(lg, self.lnG, self.lnQ)
        lq = np.where(lg < self.lnG[0], self.lnQ[0] + self.s0 * (lg - self.lnG[0]), lq)
        lq = np.where(lg > self.lnG[-1], self.lnQ[-1] + self.s1 * (lg - self.lnG[-1]), lq)
        return np.where(G == 0, 0.0, np.sign(G) * np.exp(lq))

    def gradient(self, Q):
        """Pressure gradient that drives the flux Q (inverse of `flux`)."""
        Q = np.asarray(Q, dtype=float)
        lq = np.log(np.maximum(np.abs(Q), 1e-300))
        lg = np.interp(lq, self.lnQ, self.lnG)
        lg = np.where(lq < self.lnQ[0], self.lnG[0] + (lq - self.lnQ[0]) / self.s0, lg)
        lg = np.where(lq > self.lnQ[-1], self.lnG[-1] + (lq - self.lnQ[-1]) / self.s1, lg)
        return np.where(Q == 0, 0.0, np.sign(Q) * np.exp(lg))
