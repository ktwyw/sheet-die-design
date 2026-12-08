"""Shear-thinning melt models (generalized Newtonian fluids).

Every model offers the same two functions, which the rest of the package uses:

    viscosity(gd, T)   shear viscosity [Pa s] at shear rate gd [1/s] and temperature T
    shear_rate(tau, T) shear rate at shear-stress magnitude tau [Pa]: the inverse flow curve

In PowerLaw and CarreauYasuda temperature enters through the shift factor
a_T = exp[-alpha (T - T_ref)], so the viscosity falls as the melt warms (alpha > 0); only
differences T - T_ref matter, so T and T_ref need only share a unit (Chapters 1-6 use
kelvin, Chapters 7-9 degrees Celsius).
CarreauArrhenius takes T in degrees Celsius and shifts the zero-shear viscosity and the
time constant with two Arrhenius factors (activation temperatures E1/R and E2/R in kelvin).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _check_positive(name, value):
    if not np.all(np.asarray(value) > 0):
        raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class PowerLaw:
    """eta = m a_T gd^(n - 1)  (Ostwald-de Waele)."""
    m: float                 # consistency at T_ref [Pa s^n]
    n: float                 # power-law index, 0 < n <= 1
    alpha: float = 0.0       # temperature sensitivity [1/K]
    T_ref: float = 0.0       # reference temperature (same unit as T)

    def __post_init__(self):
        _check_positive("m", self.m)
        if not 0.0 < self.n <= 1.0:
            raise ValueError("the power-law index must lie in (0, 1]")
        if not (np.isfinite(self.m) and np.isfinite(self.alpha) and np.isfinite(self.T_ref)):
            raise ValueError("m, alpha and T_ref must be finite")

    def shift(self, T):
        """Temperature shift factor a_T = exp[-alpha (T - T_ref)]."""
        return np.exp(-self.alpha * (np.asarray(T, dtype=float) - self.T_ref))

    def viscosity(self, gd, T=None):
        """Shear viscosity [Pa s] at shear rate gd [1/s] and temperature T."""
        T = self.T_ref if T is None else T
        gd = np.asarray(gd, dtype=float)
        _check_positive("shear rate", gd)
        return self.m * self.shift(T) * gd ** (self.n - 1.0)

    def shear_rate(self, tau, T=None):
        """Shear rate at shear stress tau, in closed form."""
        T = self.T_ref if T is None else T
        tau = np.maximum(np.asarray(tau, dtype=float), 0.0)
        return (tau / (self.m * self.shift(T))) ** (1.0 / self.n)


@dataclass(frozen=True)
class CarreauYasuda:
    """eta = a_T [eta_inf + (eta0 - eta_inf) (1 + (a_T lam gd)^a)^((n - 1)/a)]."""
    eta0: float              # zero-shear viscosity at T_ref [Pa s]
    lam: float               # time constant [s]
    n: float                 # power-law index of the shear-thinning branch
    a: float                 # Yasuda transition parameter
    eta_inf: float = 0.0     # infinite-shear viscosity [Pa s]
    alpha: float = 0.0       # temperature sensitivity [1/K]
    T_ref: float = 0.0       # reference temperature (same unit as T)

    def __post_init__(self):
        for name in ("eta0", "lam", "a"):
            val = getattr(self, name)
            _check_positive(name, val)
            if not np.isfinite(val):
                raise ValueError(f"{name} must be finite")
        if not 0.0 < self.n <= 1.0:
            raise ValueError("the power-law index must lie in (0, 1]")
        if not (0.0 <= self.eta_inf < self.eta0):
            raise ValueError("eta_inf must satisfy 0 <= eta_inf < eta0")
        if not (np.isfinite(self.alpha) and np.isfinite(self.T_ref)):
            raise ValueError("alpha and T_ref must be finite")

    def shift(self, T):
        """Temperature shift factor a_T = exp[-alpha (T - T_ref)]."""
        return np.exp(-self.alpha * (np.asarray(T, dtype=float) - self.T_ref))

    def viscosity(self, gd, T=None):
        """Shear viscosity [Pa s] at shear rate gd [1/s] and temperature T."""
        T = self.T_ref if T is None else T
        aT = self.shift(T)
        x = aT * self.lam * np.maximum(np.asarray(gd, dtype=float), 0.0)
        return aT * (self.eta_inf + (self.eta0 - self.eta_inf) * (1.0 + x ** self.a) ** ((self.n - 1.0) / self.a))

    def power_law_at(self, gd, T=None):
        """Local power-law approximation (tangent in log-log and in temperature) at shear rate gd."""
        gd = float(gd)
        _check_positive("shear rate", gd)
        h = 1e-4
        e1 = float(self.viscosity(gd * np.exp(-h), T))
        e2 = float(self.viscosity(gd * np.exp(h), T))
        n_loc = 1.0 + (np.log(e2) - np.log(e1)) / (2 * h)
        m_loc = float(self.viscosity(gd, T)) * gd ** (1.0 - n_loc)
        # Under TTS, eta(gd, T) = a_T eta_ref(a_T gd) => d ln(eta)/dT|_gd = -alpha * n_loc.
        return PowerLaw(m=m_loc, n=n_loc, alpha=self.alpha * n_loc,
                        T_ref=self.T_ref if T is None else float(T))

    def shear_rate(self, tau, T=None, tol: float = 1e-12, max_iter: int = 100):
        """Inverse flow curve by Newton's method on log(gd); written out so it can be read.

        The stress tau = eta(gd) gd increases monotonically with gd, so the root is unique."""
        T = self.T_ref if T is None else T
        tau = np.maximum(np.asarray(tau, dtype=float), 0.0)
        T = np.broadcast_to(np.asarray(T, dtype=float), tau.shape)
        aT = self.shift(T)
        out = np.zeros_like(tau)
        pos = tau > 0
        if not np.any(pos):
            return out
        t, Tp, a_T = tau[pos], T[pos], aT[pos]
        # Work in log space to avoid underflow/overflow at extreme stresses.
        ln_t = np.log(t)
        lg_newt = ln_t - np.log(a_T * self.eta0)
        ln_mpl = np.log(a_T * (self.eta0 - self.eta_inf)) + (self.n - 1.0) * np.log(a_T * self.lam)
        lg_pl = (ln_t - ln_mpl) / self.n
        if self.eta_inf > 0.0:
            lg_inf = ln_t - np.log(a_T * self.eta_inf)
            lg = np.maximum(lg_newt, np.minimum(lg_pl, lg_inf))
        else:
            lg = np.maximum(lg_newt, lg_pl)
        h = 1e-7
        f = np.full_like(lg, np.inf)
        for _ in range(max_iter):
            g = np.exp(lg)
            ln_eta = np.log(self.viscosity(g, Tp))
            f = ln_eta + lg - ln_t
            if np.max(np.abs(f)) < tol:
                break
            slope = (np.log(self.viscosity(g * np.exp(h), Tp)) - ln_eta) / h + 1.0
            step = f / np.maximum(slope, 1e-6)
            lg = lg - np.clip(step, -5.0, 5.0)
        else:
            g = np.exp(lg)
            f = np.log(self.viscosity(g, Tp)) + lg - ln_t
            if np.max(np.abs(f)) >= tol:
                raise RuntimeError(
                    f"CarreauYasuda.shear_rate did not converge after {max_iter} iterations "
                    f"(max residual {np.max(np.abs(f)):.2e})"
                )
        out[pos] = np.exp(lg)
        return out


@dataclass(frozen=True)
class CarreauArrhenius:
    """eta = eta0 A(T) / (1 + (lam B(T) gd)^a)^((1 - n)/a), with two Arrhenius shifts

        A(T) = exp[E1_R (1/T - 1/T0)],   B(T) = exp[E2_R (1/T - 1/T0)],

    absolute temperatures in kelvin; T is given in degrees Celsius like the rest of the book
    (T0_C is the reference temperature in degrees Celsius). When E1_R = E2_R this is
    time-temperature superposition; otherwise the zero-shear viscosity and the time constant
    shift differently, as in the fits of Arpin, Lafleur and Sanschagrin (1994)."""
    eta0: float              # zero-shear viscosity at T0 [Pa s]
    lam: float               # time constant at T0 [s]
    n: float                 # power-law index
    a: float                 # transition parameter
    E1_R: float              # activation temperature of the zero-shear viscosity [K]
    E2_R: float              # activation temperature of the time constant [K]
    T0_C: float              # reference temperature [C]

    def __post_init__(self):
        for name in ("eta0", "lam", "a"):
            val = getattr(self, name)
            _check_positive(name, val)
            if not np.isfinite(val):
                raise ValueError(f"{name} must be finite")
        if not 0.0 < self.n <= 1.0:
            raise ValueError("the power-law index must lie in (0, 1]")
        if not (np.isfinite(self.T0_C) and self.T0_C > -273.15):
            raise ValueError("T0_C must be above absolute zero (-273.15 C)")
        if not (np.isfinite(self.E1_R) and np.isfinite(self.E2_R)):
            raise ValueError("E1_R and E2_R must be finite")

    def _AB(self, T):
        TK = np.asarray(T, dtype=float) + 273.15
        if not np.all(TK > 0.0):
            raise ValueError("temperature must be above absolute zero (-273.15 C)")
        T0K = self.T0_C + 273.15
        return np.exp(self.E1_R * (1.0 / TK - 1.0 / T0K)), np.exp(self.E2_R * (1.0 / TK - 1.0 / T0K))

    def viscosity(self, gd, T=None):
        """Shear viscosity [Pa s] at shear rate gd [1/s] and temperature T [C]."""
        T = self.T0_C if T is None else T
        A, B = self._AB(T)
        x = self.lam * B * np.maximum(np.asarray(gd, dtype=float), 0.0)
        return self.eta0 * A * (1.0 + x ** self.a) ** ((self.n - 1.0) / self.a)

    def power_law_at(self, gd, T=None):
        """Local power-law approximation (tangent in log-log and in temperature) at shear rate gd."""
        gd = float(gd)
        _check_positive("shear rate", gd)
        T_eval = self.T0_C if T is None else float(T)
        TK = T_eval + 273.15
        if TK <= 0.0:
            raise ValueError("temperature must be above absolute zero (-273.15 C)")
        h = 1e-4
        e1 = float(self.viscosity(gd * np.exp(-h), T_eval))
        e2 = float(self.viscosity(gd * np.exp(h), T_eval))
        n_loc = 1.0 + (np.log(e2) - np.log(e1)) / (2 * h)
        m_loc = float(self.viscosity(gd, T_eval)) * gd ** (1.0 - n_loc)
        # Local thermal sensitivity: -d ln(eta)/dT|_gd = [E1/R + (n_loc - 1) E2/R] / T_K^2.
        alpha_loc = (self.E1_R + (n_loc - 1.0) * self.E2_R) / (TK * TK)
        return PowerLaw(m=m_loc, n=n_loc, alpha=float(alpha_loc), T_ref=T_eval)

    def shear_rate(self, tau, T=None, tol: float = 1e-12, max_iter: int = 100):
        """Inverse flow curve by Newton's method on log(gd), as for CarreauYasuda."""
        T = self.T0_C if T is None else T
        tau = np.maximum(np.asarray(tau, dtype=float), 0.0)
        T = np.broadcast_to(np.asarray(T, dtype=float), tau.shape)
        self._AB(T)  # validate temperatures even when tau == 0
        out = np.zeros_like(tau)
        pos = tau > 0
        if not np.any(pos):
            return out
        t, Tp = tau[pos], T[pos]
        A, B = self._AB(Tp)
        ln_t = np.log(t)
        lg_newt = ln_t - np.log(self.eta0 * A)
        ln_mpl = np.log(self.eta0 * A) + (self.n - 1.0) * np.log(self.lam * B)
        lg_pl = (ln_t - ln_mpl) / self.n
        lg = np.maximum(lg_newt, lg_pl)
        h = 1e-7
        f = np.full_like(lg, np.inf)
        for _ in range(max_iter):
            g = np.exp(lg)
            ln_eta = np.log(self.viscosity(g, Tp))
            f = ln_eta + lg - ln_t
            if np.max(np.abs(f)) < tol:
                break
            slope = (np.log(self.viscosity(g * np.exp(h), Tp)) - ln_eta) / h + 1.0
            step = f / np.maximum(slope, 1e-6)
            lg = lg - np.clip(step, -5.0, 5.0)
        else:
            g = np.exp(lg)
            f = np.log(self.viscosity(g, Tp)) + lg - ln_t
            if np.max(np.abs(f)) >= tol:
                raise RuntimeError(
                    f"CarreauArrhenius.shear_rate did not converge after {max_iter} iterations "
                    f"(max residual {np.max(np.abs(f)):.2e})"
                )
        out[pos] = np.exp(lg)
        return out
