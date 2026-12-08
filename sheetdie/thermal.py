"""Temperature of the melt in a slit, marched along the flow (NumPy only).

Across the half gap, xi = z/H in [0, 1], the energy equation of a melt flowing along l is

    rho c_p u(xi) dT/dl = (k / H^2) d2T/dxi2 + s(xi),

with symmetry at the mid-plane and, at the wall, either a prescribed temperature or a Robin
condition. Axial conduction is neglected (large Peclet number). The half gap is divided into
finite volumes refined towards the wall; each cell carries the exact flow rate through it.
Steps along l use the second-order backward differentiation formula (BDF2) with variable steps,
started with two backward-Euler half steps. BDF2 is chosen over Crank-Nicolson because the thin
cells at the wall are stiff: Crank-Nicolson lets them oscillate, BDF2 damps them.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .channel import slit_gradient, slit_velocity

_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


@dataclass(frozen=True)
class MeltThermal:
    """Thermal properties of the melt; `alpha` is the thermal diffusivity [m2/s]."""
    rho: float               # density [kg/m3]
    cp: float                # specific heat capacity [J/(kg K)]
    k: float                 # thermal conductivity [W/(m K)]

    def __post_init__(self):
        for name in ("rho", "cp", "k"):
            val = getattr(self, name)
            if not (np.isfinite(val) and val > 0.0):
                raise ValueError(f"{name} must be positive and finite")

    @property
    def alpha(self):
        """Thermal diffusivity k / (rho c_p) [m2/s]."""
        return self.k / (self.rho * self.cp)


def thomas(a, b, c, d):
    """Solve a tridiagonal system (a: sub-, b: main, c: super-diagonal), written out to be read."""
    n = b.size
    cp, dp = np.empty(n), np.empty(n)
    cp[0], dp[0] = c[0] / b[0], d[0] / b[0]
    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den
    x = np.empty(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


@dataclass
class GapGrid:
    """Finite volumes across the half gap, refined towards the wall, from `gap_grid`."""
    faces: np.ndarray        # cell faces in xi, 0 = mid-plane, 1 = wall
    centres: np.ndarray      # cell centres
    width: np.ndarray        # cell widths
    uc: np.ndarray           # cell flow rate / mean velocity: integral of u/u_bar over the cell
    u_profile: tuple         # (xi, u/u_bar) on a fine grid, for plots


def gap_grid(velocity, n_cells=60, cluster=2.0, n_fine=20001):
    """Finite-volume grid across the half gap for a velocity profile velocity(xi) (any scale).

    Faces are xi_f = 1 - (1 - s)^cluster with s uniform, so cells shrink towards the wall.
    The cell weights are the exact integrals of u/u_bar over each cell, so sum(uc) = 1."""
    s = np.linspace(0.0, 1.0, n_cells + 1)
    faces = 1.0 - (1.0 - s) ** cluster
    xf = np.linspace(0.0, 1.0, n_fine)
    u = np.asarray(velocity(xf), dtype=float)
    u = u / _trapezoid(u, xf)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (u[1:] + u[:-1]) * np.diff(xf))])
    uc = np.diff(np.interp(faces, xf, cum))
    return GapGrid(faces=faces, centres=0.5 * (faces[1:] + faces[:-1]), width=np.diff(faces), uc=uc,
                   u_profile=(xf, u))


@dataclass
class SlitTemperature:
    """Temperature marched along a slit with a given velocity profile, from `march_gap`."""
    zeta: np.ndarray         # Graetz coordinate alpha l / (u_bar H^2) at the stations
    T: np.ndarray            # cell temperatures, shape (n_stations, n_cells)
    T_bulk: np.ndarray       # mixing-cup temperature
    flux: np.ndarray         # wall heat flux into the melt, dT/dxi at the wall (units of k T / H)
    grid: GapGrid
    T_wall: float


def march_gap(grid, zeta_end, T_in, T_wall, source=None, Bi=np.inf, n_steps=400, grade=3.0):
    """March the dimensionless energy equation  uc_i dT_i/dzeta = [F_{i+1/2} - F_{i-1/2}] + S_i
    along the Graetz coordinate zeta = alpha l / (u_bar H^2), from T = T_in at zeta = 0.

    F is dT/dxi at the faces; at the wall F = (T_wall - T_N)/(1 - xi_N) for an isothermal wall
    or a Robin condition dT/dxi = -Bi (T_w - T_wall) with the wall temperature T_w eliminated.
    source(xi_lo, xi_hi) returns the integral of the heat source over a cell (same units).
    Steps are graded, zeta_m = zeta_end (m/n)^grade, to resolve the entrance."""
    if not (zeta_end > 0.0 and n_steps >= 1):
        raise ValueError("zeta_end must be positive and n_steps >= 1")
    if Bi < 0.0 or np.isnan(Bi):
        raise ValueError("Bi must be non-negative")
    g = grid
    n = g.centres.size
    dc = np.diff(g.centres)
    w_wall = 1.0 - g.centres[-1]
    if np.isinf(Bi):
        cw = 1.0 / w_wall                                  # wall conductance
    else:
        cw = 1.0 / (w_wall + 1.0 / Bi) if Bi > 0.0 else 0.0  # cell centre -> wall -> surroundings
    lo = np.r_[0.0, 1.0 / dc]                              # coupling to the cell below (mid-plane side)
    up = np.r_[1.0 / dc, cw]                               # coupling to the cell above (wall side)
    S = np.zeros(n) if source is None else np.array([source(a, b) for a, b in zip(g.faces[:-1], g.faces[1:])])

    def solve(T_hist, coefs, dz):
        """(a0 T_new + sum a_j T_hist_j) uc = dz (L T_new + wall + S), solved for T_new."""
        a0 = coefs[0]
        a = -dz * lo
        c = -dz * up
        bdiag = a0 * g.uc + dz * (lo + up)
        d = -g.uc * sum(cj * Tj for cj, Tj in zip(coefs[1:], T_hist)) + dz * (np.r_[np.zeros(n - 1), cw * T_wall] + S)
        a[0] = 0.0
        c[-1] = 0.0
        return thomas(a, bdiag, c, d)

    zs = zeta_end * (np.arange(n_steps + 1) / n_steps) ** grade
    T = np.full(n, float(T_in))
    out_T = [T.copy()]
    for m in range(n_steps):
        dz = zs[m + 1] - zs[m]
        if m == 0:                                         # start: two backward-Euler half steps
            T = solve([solve([T], (1.0, -1.0), 0.5 * dz)], (1.0, -1.0), 0.5 * dz)
        else:                                              # variable-step BDF2
            w = dz / (zs[m] - zs[m - 1])
            coefs = ((1 + 2 * w) / (1 + w), -(1 + w), w * w / (1 + w))
            T = solve([out_T[-1], out_T[-2]], coefs, dz)
        out_T.append(T.copy())
    Ts = np.array(out_T)
    Tb = Ts @ g.uc
    flux = cw * (T_wall - Ts[:, -1])
    return SlitTemperature(zeta=zs, T=Ts, T_bulk=Tb, flux=flux, grid=g, T_wall=float(T_wall))


def slit_profile(q, h, fluid, T=None, n_points=2001):
    """Velocity profile function u(xi) of the slit flow carrying q per unit width (isothermal)."""
    G = slit_gradient(q, h, fluid, T)
    s = np.linspace(0.0, 1.0, n_points)
    u = slit_velocity(s, G, h, fluid, T, n_points=n_points)
    return lambda xi: np.interp(np.abs(np.asarray(xi, dtype=float)), s, u)


def nusselt(res):
    """Local Nusselt number Nu_h = h_c h / k of an isothermal wall, with h_c defined by the
    per-wall heat flux and the mixing-cup temperature: Nu_h = 2 F_wall / (T_wall - T_bulk)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2.0 * res.flux / (res.T_wall - res.T_bulk)


# ---------------------------------------------------------------- coupled flow and temperature
@dataclass
class CoupledSlit:
    """Flow and temperature solved together in layers that follow the flow, from `march_coupled`."""
    l: np.ndarray            # stations along the flow [m]
    T: np.ndarray            # layer temperatures [K or C, as given], shape (n_stations, n_cells)
    faces: np.ndarray        # layer faces in xi at each station, shape (n_stations, n_cells + 1)
    G: np.ndarray            # pressure gradient [Pa/m]
    T_bulk: np.ndarray       # mixing-cup temperature
    q_wall: np.ndarray       # heat flux from the melt into one wall [W/m2]
    T_face: np.ndarray       # melt temperature at the wall
    U: np.ndarray            # flow fraction of each layer (fixed)

    @property
    def pressure_drop(self):
        """Pressure drop from the entrance to each station [Pa]."""
        return np.concatenate([[0.0], np.cumsum(0.5 * (self.G[1:] + self.G[:-1]) * np.diff(self.l))])


def _gap_state(G, xi_f, T_f, h, fluid):
    """Shear rate, velocity, half-gap flow and dissipation integrals on a fine grid xi_f
    for the pressure gradient G and the temperature profile T_f (values on xi_f)."""
    H = 0.5 * h
    gd = fluid.shear_rate(G * H * xi_f, T_f)
    seg = 0.5 * (gd[1:] + gd[:-1]) * np.diff(xi_f)
    u = H * np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])            # u = 0 at the wall
    cum_u = np.concatenate([[0.0], np.cumsum(0.5 * (u[1:] + u[:-1]) * np.diff(xi_f))])
    phi = G * H * xi_f * gd                                                # dissipation tau * gd
    cum_phi = np.concatenate([[0.0], np.cumsum(0.5 * (phi[1:] + phi[:-1]) * np.diff(xi_f))])
    return u, cum_u, cum_phi                                               # half-gap flow = H cum_u[-1]


def march_coupled(q, h, L, fluid, melt, T_in, T_wall, Bi=np.inf, n_cells=60, n_steps=300, grade=2.0,
                  n_fine=1601, picard=2, heating=True):
    """Coupled flow and temperature in a slit of gap h carrying q per unit width, over a length L.

    The half gap is divided into layers that each carry a fixed fraction U_i of the flow (von
    Mises layers): their faces move across the gap when the velocity profile changes, so
    convection across the gap is accounted for and the energy balance is exact:

        rho c_p (U_i q/2) dT_i/dl = (k/H) [F_{i+1/2} - F_{i-1/2}] + H D_i,

    with F = dT/dxi at the layer faces and D_i the integral of the dissipation tau * gd over the
    layer. At every station the pressure gradient G is found such that the flow rate stays q,
    with the viscosity evaluated at the local temperature (fluid.shear_rate(tau, T)). Steps are
    BDF2 (two backward-Euler half steps to start), with `picard` updates of G, the layer faces
    and the dissipation per step. heating=False drops the dissipation."""
    if not (q > 0.0 and h > 0.0 and L > 0.0):
        raise ValueError("q, h and L must be positive")
    if Bi < 0.0 or np.isnan(Bi):
        raise ValueError("Bi must be non-negative")
    if n_cells < 2 or n_steps < 1:
        raise ValueError("n_cells must be >= 2 and n_steps >= 1")
    H = 0.5 * h
    xi_f = np.linspace(0.0, 1.0, n_fine)
    T_in = float(T_in)
    # initial layers: faces graded towards the wall, flow fractions from the inlet profile
    G0 = slit_gradient(q, h, fluid, T_in)
    s = np.linspace(0.0, 1.0, n_cells + 1)
    faces0 = 1.0 - (1.0 - s) ** 2
    u0, cu0, _ = _gap_state(G0, xi_f, np.full(n_fine, T_in), h, fluid)
    U = np.diff(np.interp(faces0, xi_f, cu0 / cu0[-1]))
    cumU = np.concatenate([[0.0], np.cumsum(U)])
    cumU[-1] = 1.0
    if np.isinf(Bi):
        wall_c = lambda wn: 1.0 / wn
    else:
        wall_c = lambda wn: 1.0 / (wn + 1.0 / Bi) if Bi > 0 else 0.0

    def _wall_face(T_last, wn):
        if not np.isfinite(Bi):
            return float(T_wall)
        return float((T_last + Bi * wn * T_wall) / (1.0 + Bi * wn))

    def state(T, G_guess):
        """Pressure gradient, faces and dissipation for the layer temperatures T."""
        G = G_guess
        faces = faces0.copy()
        for _ in range(3):                                   # faces depend on the profile, which depends on faces
            centres = 0.5 * (faces[1:] + faces[:-1])
            wn = 1.0 - centres[-1]
            T_face = _wall_face(T[-1], wn)
            T_prof = np.interp(xi_f, np.r_[0.0, centres, 1.0], np.r_[T[0], T, T_face])
            # Newton on ln G for the flow rate (secant slope), written out
            lg = np.log(G)
            for _ in range(30):
                u, cu, cphi = _gap_state(np.exp(lg), xi_f, T_prof, h, fluid)
                f = np.log(2 * H * cu[-1] / q)
                if abs(f) < 1e-12:
                    break
                u2, cu2, _ = _gap_state(np.exp(lg + 1e-6), xi_f, T_prof, h, fluid)
                slope = (np.log(2 * H * cu2[-1] / q) - f) / 1e-6
                lg -= f / slope
            G = np.exp(lg)
            faces = np.interp(cumU, cu / cu[-1], xi_f)
            faces[0], faces[-1] = 0.0, 1.0
        wn_final = 1.0 - 0.5 * (faces[-1] + faces[-2])
        T_face = _wall_face(T[-1], wn_final)
        D = np.diff(np.interp(faces, xi_f, cphi))
        return G, faces, D, T_face

    def solve(T_hist, coefs, dl, faces, D):
        centres = 0.5 * (faces[1:] + faces[:-1])
        dc = np.diff(centres)
        wn = 1.0 - centres[-1]
        cw = wall_c(wn)
        lo = np.r_[0.0, 1.0 / dc]
        up = np.r_[1.0 / dc, cw]
        cap = melt.rho * melt.cp * U * q / 2 / (melt.k / H)        # capacity in units of k/H
        a0 = coefs[0]
        a = -dl * lo
        c = -dl * up
        bdiag = a0 * cap + dl * (lo + up)
        d = -cap * sum(cj * Tj for cj, Tj in zip(coefs[1:], T_hist)) + dl * (
            np.r_[np.zeros(n_cells - 1), cw * T_wall] + (H * D if heating else 0.0) / (melt.k / H))
        a[0] = 0.0
        c[-1] = 0.0
        return thomas(a, bdiag, c, d)

    ls = L * (np.arange(n_steps + 1) / n_steps) ** grade
    T = np.full(n_cells, T_in)
    G, faces, D, T_face = state(T, G0)
    out = {"T": [T.copy()], "faces": [faces.copy()], "G": [G], "Tf": [T_face]}
    for m in range(n_steps):
        dl = ls[m + 1] - ls[m]
        Tn = T.copy()
        for _ in range(picard + 1):                          # Picard: update G, faces and D with the new T
            if m == 0:
                Th = solve([T], (1.0, -1.0), 0.5 * dl, faces, D)
                Tn = solve([Th], (1.0, -1.0), 0.5 * dl, faces, D)
            else:
                w = dl / (ls[m] - ls[m - 1])
                Tn = solve([out["T"][-1], out["T"][-2]], ((1 + 2 * w) / (1 + w), -(1 + w), w * w / (1 + w)), dl,
                           faces, D)
            G, faces, D, T_face = state(Tn, G)
        T = Tn
        out["T"].append(T.copy())
        out["faces"].append(faces.copy())
        out["G"].append(G)
        out["Tf"].append(T_face)
    Ts = np.array(out["T"])
    Fs = np.array(out["faces"])
    Tf = np.array(out["Tf"])
    cen = 0.5 * (Fs[:, 1:] + Fs[:, :-1])
    q_wall = melt.k / H * (Ts[:, -1] - Tf) / (1.0 - cen[:, -1])
    return CoupledSlit(l=ls, T=Ts, faces=Fs, G=np.array(out["G"]), T_bulk=Ts @ U, q_wall=q_wall, T_face=Tf, U=U)


# ---------------------------------------------------------------- gap-averaged temperature
@dataclass
class AveragedSlit:
    """Gap-averaged temperature and flow along a slit, from `march_averaged`."""
    l: np.ndarray            # stations along the flow [m]
    T: np.ndarray            # gap-averaged (mixing-cup) temperature
    G: np.ndarray            # pressure gradient [Pa/m]
    q_wall: np.ndarray       # heat flux into one wall [W/m2]
    Nu_h: np.ndarray         # Nusselt number used at each station

    @property
    def pressure_drop(self):
        """Pressure drop from the entrance to each station [Pa]."""
        return np.concatenate([[0.0], np.cumsum(0.5 * (self.G[1:] + self.G[:-1]) * np.diff(self.l))])


def march_averaged(q, h, L, fluid, melt, T_in, T_wall, Bi=np.inf, Nu=None, n_steps=300, grade=2.0, heating=True):
    """Gap-averaged temperature along a slit at fixed flow q per unit width:

        rho c_p q dT/dl = q G(T) - 2 h_c (T - T_wall),   h_c = Nu_h k / h  (in series with Bi k/H),

    with the pressure gradient G of the slit evaluated at the mean temperature T. Nu may be a
    number, a function of the distance l, or None (the fully developed value for the inlet velocity
    profile). Backward-Euler steps graded towards the entrance, with two fixed-point updates of G."""
    if not (q > 0.0 and h > 0.0 and L > 0.0):
        raise ValueError("q, h and L must be positive")
    if Bi < 0.0 or np.isnan(Bi):
        raise ValueError("Bi must be non-negative")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    H = 0.5 * h
    if Nu is None:
        grid = gap_grid(slit_profile(q, h, fluid, T_in), n_cells=80)
        Nu = float(nusselt(march_gap(grid, 3.0, 1.0, 0.0, n_steps=300))[-1])
    nu_of = Nu if callable(Nu) else (lambda l: Nu)

    def hc(l):
        c = nu_of(l) * melt.k / h
        if c <= 0.0 or Bi == 0.0:
            return 0.0
        if np.isfinite(Bi):
            return 1.0 / (1.0 / c + H / (Bi * melt.k))
        return c

    ls = L * (np.arange(n_steps + 1) / n_steps) ** grade
    T = np.empty(n_steps + 1)
    G = np.empty(n_steps + 1)
    T[0] = float(T_in)
    G[0] = slit_gradient(q, h, fluid, T[0])
    mc = melt.rho * melt.cp * q
    for m in range(n_steps):
        dl = ls[m + 1] - ls[m]
        c = hc(ls[m + 1])
        Tn, Gn = T[m], G[m]
        for _ in range(2):
            Tn = (mc * T[m] + dl * ((q * Gn if heating else 0.0) + 2 * c * T_wall)) / (mc + 2 * c * dl)
            Gn = slit_gradient(q, h, fluid, Tn)
        T[m + 1], G[m + 1] = Tn, Gn
    q_wall = np.array([hc(l) for l in ls]) * (T - T_wall)
    return AveragedSlit(l=ls, T=T, G=G, q_wall=q_wall, Nu_h=np.array([nu_of(l) for l in ls]))
