"""Coat-hanger die with a constant-wall-stress manifold.

Uniform flow q(y) = q_bar needs (i) a manifold that carries Q = q_bar (b - y), (ii) a manifold
pressure p = L(y) G_s, so that every slit sees the gradient G_s of the mean flow, and (iii) a
manifold that loses pressure along its axis at the rate the slit length falls:
    G_s dL/dy = -G_m sqrt(1 + (dL/dy)^2).
If the manifold wall stress is kept at tau_m = beta tau_s (tau_s the slit wall stress), the
manifold wall shear rate is constant, so Q / R^3 is constant: R = R0 (1 - y/b)^(1/3), and
G_m / G_s = beta h / R. The slit-length profile then follows in closed form, Eq. (3.8).

A manifold cannot be narrower than the slit it feeds, so the shaped manifold ends where R = h,
at y_c = b [1 - (h / R0)^3]; beyond it, in a strip of width b (h / R0)^3, the manifold radius and
the slit length are held constant. With beta < 1 the manifold axis is then never parallel to the
flow (the slope -beta / sqrt(1 - beta^2) at y_c is finite).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .channel import slit_gradient, pipe_flux


@dataclass
class ConstantStressDesign:
    """Geometry of a coat-hanger die with constant manifold wall stress, from `design_constant_stress`."""
    b: float                 # half width [m]
    h: float                 # slit gap [m]
    L_edge: float            # slit length at the edge of the manifold [m]
    beta: float              # manifold wall stress / slit wall stress
    R0: float                # manifold radius at the centre [m]
    G_s: float               # slit pressure gradient of the mean flow [Pa/m]
    tau_s: float             # slit wall stress [Pa]

    @property
    def a(self):
        """G_m / G_s at the centre, beta h / R0."""
        return self.beta * self.h / self.R0

    @property
    def w_c(self):
        """1 - y_c / b, where the shaped manifold ends (R = h)."""
        return (self.h / self.R0) ** 3

    @property
    def y_c(self):
        """End of the shaped manifold, where its radius has fallen to the slit gap h."""
        return self.b * (1.0 - self.w_c)

    def R(self, y):
        """Manifold radius, R0 (1 - y/b)^(1/3); constant beyond y_c."""
        w = np.clip(1.0 - np.asarray(y, dtype=float) / self.b, self.w_c, 1.0)
        return self.R0 * w ** (1.0 / 3.0)

    def dRdy(self, y):
        """Slope of the manifold radius dR/dy (zero beyond y_c)."""
        w = 1.0 - np.asarray(y, dtype=float) / self.b
        return np.where(w > self.w_c, -self.R0 / (3.0 * self.b) * np.maximum(w, 1e-300) ** (-2.0 / 3.0), 0.0)

    def _g(self, v):
        a = self.a
        root = np.sqrt(np.maximum(v * v - a * a, 0.0))
        return 0.5 * v * root + 0.5 * a * a * np.log(v + root)

    def L(self, y):
        """Slit length, Eq. (3.8); constant (L_edge) beyond y_c."""
        w = np.clip(1.0 - np.asarray(y, dtype=float) / self.b, self.w_c, 1.0)
        v = w ** (1.0 / 3.0)
        return self.L_edge + 3.0 * self.a * self.b * (self._g(v) - self._g(self.w_c ** (1.0 / 3.0)))

    def dLdy(self, y):
        """Slope of the slit length, Eq. (3.4) (zero beyond y_c)."""
        w = 1.0 - np.asarray(y, dtype=float) / self.b
        r = np.where(w > self.w_c, self.a * np.maximum(w, 1e-300) ** (-1.0 / 3.0), 0.0)
        return -r / np.sqrt(1.0 - r * r)

    @property
    def height(self):
        """Difference in slit length between the centre and the edge [m]."""
        return float(self.L(0.0) - self.L_edge)

    @property
    def volume(self):
        """Projected manifold volume of the whole die (both halves) [m3]: 2 pi R0^2 (3/5) b.

        Integrates pi R(y)^2 dy across the half width (neglecting the curved-axis factor
        sqrt(1 + L'(y)^2) and the narrow edge strip y > y_c; within 0.4 % of the curved-axis
        volume for beta <= 0.5 and 1.8-3.7 % below it for beta = 0.75-0.90)."""
        return 2.0 * np.pi * self.R0 ** 2 * 0.6 * self.b


def design_constant_stress(Q_half, b, h, L_edge, fluid, beta, T=None):
    """Coat-hanger design with manifold wall stress beta times the slit wall stress."""
    if not (Q_half > 0.0 and b > 0.0 and h > 0.0 and L_edge > 0.0):
        raise ValueError("Q_half, b, h and L_edge must be positive")
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie in (0, 1)")
    q_bar = Q_half / b
    G_s = slit_gradient(q_bar, h, fluid, T)
    tau_s = 0.5 * G_s * h
    tau_m = beta * tau_s
    phi = float(pipe_flux(2.0 * tau_m, 1.0, fluid, T)) / np.pi   # Q / (pi R^3) at wall stress tau_m
    R0 = (Q_half / (np.pi * phi)) ** (1.0 / 3.0)
    if R0 <= h:
        raise ValueError("the manifold would be narrower than the slit; lower beta")
    return ConstantStressDesign(b=b, h=h, L_edge=L_edge, beta=beta, R0=R0, G_s=G_s, tau_s=tau_s)


def throughput_response(design, Q_half_design, k, fluid, T=None, n_points=401):
    """Linear theory of how the exit flow of a constant-stress die changes when the die, designed
    for Q_half_design, runs at k times that flow.

    Relative to its design state the slit at y keeps carrying q_bar (1 + ds(y)); to first order in
    ds, with the manifold pressure gradient g_m(y) = -G_s L'(y) of the design,

        n_s G_s L(y) ds(y) = dp_0 - int_0^y g_m [eps + n_m dQ/Q] dy',
        dQ(y) = q_bar int_y^b ds dy',   int_0^b ds dy = 0,

    where eps = (G_m(kQ)/G_m(Q)) / (G_s(kq)/G_s(q)) - 1 measures how much faster the manifold
    pressure gradient changes than the slit gradient, and n_s, n_m are the secant indices
    ln(gradient ratio)/ln k of the slit and of the manifold (the manifold works at one wall stress
    everywhere, so eps and n_m are the same along it). The integral equation is discretized with
    the trapezoidal rule on nodes graded towards the edge and solved as one linear system.
    Returns y, ds, eps, n_s, n_m."""
    from .channel import pipe_gradient
    if not (Q_half_design > 0.0 and k > 0.0):
        raise ValueError("Q_half_design and k must be positive")
    if n_points < 3:
        raise ValueError("n_points must be at least 3")
    b, h = design.b, design.h
    q_bar = Q_half_design / b
    N = n_points
    y = b * (1.0 - (1.0 - np.linspace(0.0, 1.0, N)) ** 2)
    if abs(k - 1.0) < 1e-8:
        # Smooth limit k -> 1: local tangent indices and zero perturbation.
        dk = 1e-4
        n_s = np.log(slit_gradient(q_bar * (1.0 + dk), h, fluid, T)
                     / slit_gradient(q_bar * (1.0 - dk), h, fluid, T)) / np.log((1.0 + dk) / (1.0 - dk))
        n_m = np.log(pipe_gradient(Q_half_design * (1.0 + dk), design.R0, fluid, T)
                     / pipe_gradient(Q_half_design * (1.0 - dk), design.R0, fluid, T)) / np.log((1.0 + dk) / (1.0 - dk))
        return y, np.zeros(N), 0.0, float(n_s), float(n_m)
    Gs_ratio = slit_gradient(k * q_bar, h, fluid, T) / design.G_s
    Gm1 = pipe_gradient(Q_half_design, design.R0, fluid, T)
    Gm_ratio = pipe_gradient(k * Q_half_design, design.R0, fluid, T) / Gm1
    n_s = np.log(Gs_ratio) / np.log(k)
    n_m = np.log(Gm_ratio) / np.log(k)
    eps = Gm_ratio / Gs_ratio - 1.0
    L = np.asarray(design.L(y), dtype=float)
    L0 = float(design.L(0.0))
    gm = -np.asarray(design.dLdy(y), dtype=float) * design.G_s
    dy = np.diff(y)
    C = np.zeros((N, N))                      # cumulative integral from the centre
    Tl = np.zeros((N, N))                     # integral from y to the edge
    for i in range(1, N):
        C[i, :i] += 0.5 * dy[:i]
        C[i, 1:i + 1] += 0.5 * dy[:i]
    for i in range(N - 1):
        Tl[i, i:-1] += 0.5 * dy[i:]
        Tl[i, i + 1:] += 0.5 * dy[i:]
    Q = q_bar * (b - y)
    Q[-1] = Q[-2]
    w = np.zeros(N)
    w[:-1] += 0.5 * dy
    w[1:] += 0.5 * dy
    scale = design.G_s * L0
    A = np.zeros((N + 1, N + 1))
    rhs = np.zeros(N + 1)
    A[:N, :N] = (np.diag(n_s * design.G_s * L) + C @ np.diag(gm * n_m * q_bar / Q) @ Tl) / scale
    A[:N, N] = -1.0
    rhs[:N] = -(C @ (gm * eps)) / scale
    A[N, :N] = w / b
    sol = np.linalg.solve(A, rhs)
    return y, sol[:N], float(eps), float(n_s), float(n_m)
