"""Reference solutions used in the Checks sections and the later chapters (SciPy allowed here).

duct_flow       fully developed flow of a generalized Newtonian melt in a rectangular duct of
                width W and gap h (finite volumes, Picard iteration on the viscosity); it keeps
                the side walls that the slit formula leaves out.
tdie_ivp        the T-die or a manifold die of varying radius and slit length, integrated by an
                adaptive solver (solve_ivp) on the exact flow laws, without tables.
hele_shaw_die   two-dimensional flow in the slit of a die (Hele-Shaw, linear finite elements),
                coupled to a one-dimensional manifold, solved by Newton's method.
die_heat        flow and temperature of the whole die: the two-dimensional flow with a fluidity
                factor per element, the temperature gap-averaged or resolved in layers and marched
                along the streamlines, the manifold with a mixing-cup temperature; optional land
                with a gap of its own.
hele_shaw_slab  two-dimensional flow through slabs of different gaps in series (preland and land).
graetz_series   eigenfunction series of the Graetz problem for a given velocity profile.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


@dataclass
class DuctResult:
    """Fully developed flow in a rectangular duct, from `duct_flow`."""
    Q: float                 # flow rate through the whole duct [m^3/s]
    u: np.ndarray            # velocity in the quarter section, shape (Nz, Nx)
    x: np.ndarray            # cell centres across the half width
    z: np.ndarray            # cell centres across the half gap
    iterations: int
    q_centre: float          # flow rate per unit width in the cells next to the mid-plane x = 0


def duct_flow(G, W, h, fluid, T=None, Nx=200, Nz=40, tol=1e-11, max_iter=500, relax=0.7):
    """Solve d/dx(eta du/dx) + d/dz(eta du/dz) = -G on the quarter section
    0 < x < W/2, 0 < z < h/2 with symmetry at x = 0 and z = 0 and no slip on the walls."""
    a, H = 0.5 * W, 0.5 * h
    dx, dz = a / Nx, H / Nz
    x = (np.arange(Nx) + 0.5) * dx
    z = (np.arange(Nz) + 0.5) * dz
    N = Nx * Nz
    idx = np.arange(N).reshape(Nz, Nx)
    # Newtonian start with the viscosity at the mean slit shear rate
    eta = np.full((Nz, Nx), float(fluid.viscosity(G * H / float(fluid.viscosity(1.0, T)) + 1e-12, T)))
    u = np.zeros((Nz, Nx))
    Q_old = 0.0
    for it in range(1, max_iter + 1):
        # face viscosities (harmonic mean), wall faces use the adjacent cell value
        ex = np.zeros((Nz, Nx + 1))
        ex[:, 1:-1] = 2.0 / (1.0 / eta[:, 1:] + 1.0 / eta[:, :-1])
        ex[:, -1] = eta[:, -1]
        ez = np.zeros((Nz + 1, Nx))
        ez[1:-1, :] = 2.0 / (1.0 / eta[1:, :] + 1.0 / eta[:-1, :])
        ez[-1, :] = eta[-1, :]
        # conductances (symmetry faces at x = 0 and z = 0 carry no flux)
        cW = ex[:, :-1] / dx ** 2
        cE = ex[:, 1:] / dx ** 2
        cS = ez[:-1, :] / dz ** 2
        cN = ez[1:, :] / dz ** 2
        cW[:, 0] = 0.0
        cS[0, :] = 0.0
        cE[:, -1] *= 2.0              # wall half a cell away
        cN[-1, :] *= 2.0
        diag = cW + cE + cS + cN
        rows, cols, vals = [idx.ravel()], [idx.ravel()], [diag.ravel()]
        for c, sl_from, sl_to in [(cW, (slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                                  (cE, (slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                                  (cS, (slice(1, None), slice(None)), (slice(None, -1), slice(None))),
                                  (cN, (slice(None, -1), slice(None)), (slice(1, None), slice(None)))]:
            rows.append(idx[sl_from].ravel())
            cols.append(idx[sl_to].ravel())
            vals.append(-c[sl_from].ravel())
        A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
        u = spsolve(A.tocsc(), np.full(N, G)).reshape(Nz, Nx)
        Q = 4.0 * u.sum() * dx * dz
        # update the viscosity from the shear rate at the cell centres
        # ghost cells: mirror at the symmetry planes, odd reflection at the walls (u = 0 on the face)
        ug = np.zeros((Nz + 2, Nx + 2))
        ug[1:-1, 1:-1] = u
        ug[1:-1, 0] = u[:, 0]
        ug[1:-1, -1] = -u[:, -1]
        ug[0, 1:-1] = u[0, :]
        ug[-1, 1:-1] = -u[-1, :]
        ux = (ug[1:-1, 2:] - ug[1:-1, :-2]) / (2 * dx)
        uz = (ug[2:, 1:-1] - ug[:-2, 1:-1]) / (2 * dz)
        gd =np.maximum(np.hypot(ux, uz), 1e-9 * max(np.max(np.abs(uz)), 1e-30))
        eta_new = fluid.viscosity(gd, T)
        eta = np.exp((1 - relax) * np.log(eta) + relax * np.log(eta_new))
        if it > 3 and abs(Q - Q_old) < tol * abs(Q):
            break
        Q_old = Q
    else:
        rel = abs(Q - Q_old) / max(abs(Q), 1e-300)
        if it <= 3 or rel >= tol:
            raise RuntimeError(
                f"duct_flow did not converge after {max_iter} iterations (relative change {rel:.2e})"
            )
    return DuctResult(Q=float(Q), u=u, x=x, z=z, iterations=it, q_centre=float(2.0 * u[:, 0].sum() * dz))




def tdie_ivp(Q_half, b, R, h, L, fluid, T=None, rtol=1e-10, geometry=None, y_break=None):
    """T-die flow distribution by adaptive integration (scipy DOP853) and Brent's method.

    Independent of `sheetdie.tdie`: the unknowns are the manifold pressure gradient G and the
    pressure p, the flow laws are evaluated by quadrature at every step (no tables), the step
    size is adaptive and the end pressure is found with scipy's brentq. With Q = pipe_flux(G),
    the mass balance dQ/ds = q becomes dG/ds = q / (dQ/dG), where the Rabinowitsch form gives
    dQ/dG = [pi R^3 f(G R / 2) - 3 Q] / G exactly. Returns y, Q, p, q from the centre to the end.

    For a coat-hanger die pass geometry = (R(y), dR/dy(y), L(y), dL/dy(y)); R and L are then
    ignored. G is the gradient along the inclined manifold axis, and with a varying radius
    dQ/ds = (dQ/dG) dG/ds + (dQ/dR) dR/ds with dQ/dR = 3Q/R + (G/R) dQ/dG. A known kink in the
    geometry (y_break) is integrated across in two pieces."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq
    from sheetdie.channel import slit_flux, slit_gradient, pipe_flux, pipe_gradient_power_law
    from sheetdie.rheology import PowerLaw

    if geometry is None:
        R_y, dR_y = (lambda y: R), (lambda y: 0.0)
        L_y, dL_y = (lambda y: L), (lambda y: 0.0)
    else:
        R_y, dR_y, L_y, dL_y = geometry

    pieces = [(0.0, b)] if y_break is None else [(0.0, b - y_break), (b - y_break, b)]

    if isinstance(fluid, PowerLaw):
        # For a power-law fluid (n < 1), eta(0) = inf makes dG/ds singular at s = 0;
        # integrating (Q, p) directly avoids the singularity completely.
        def rhs_qp(s, Y):
            Q_cur, p_cur = Y
            y = b - s
            Rr = float(R_y(y))
            q = float(slit_flux(max(p_cur, 0.0) / float(L_y(y)), h, fluid, T))
            G_m = float(pipe_gradient_power_law(Q_cur, Rr, fluid, T)) if Q_cur > 0.0 else 0.0
            return [q, G_m * np.sqrt(1.0 + float(dL_y(y)) ** 2)]

        def integrate(ln_pe, dense=False):
            Y0, sols = [0.0, np.exp(ln_pe)], []
            for s0, s1 in pieces:
                sol = solve_ivp(rhs_qp, (s0, s1), Y0, method="DOP853", rtol=rtol,
                                atol=[1e-15, 1e-6], dense_output=dense)
                if not sol.success:
                    raise RuntimeError(f"tdie_ivp integration failed: {sol.message}")
                sols.append(sol)
                Y0 = sol.y[:, -1]
            return sols

        def centre(ln_pe):
            Q_c = integrate(ln_pe)[-1].y[0, -1]
            return np.log(max(Q_c, 1e-300) / Q_half)
    else:
        eta0 = float(fluid.viscosity(1e-12, T))

        def dQdG(G, Rr):
            if G < 1e-6:
                return np.pi * Rr**4 / (8.0 * eta0)
            Q = float(pipe_flux(G, Rr, fluid, T))
            return (np.pi * Rr**3 * float(fluid.shear_rate(0.5 * G * Rr, T)) - 3.0 * Q) / G

        def rhs(s, Y):
            G, p = Y
            y = b - s
            Rr = float(R_y(y))
            q = float(slit_flux(max(p, 0.0) / float(L_y(y)), h, fluid, T))
            dRds = -float(dR_y(y))
            dqg = dQdG(G, Rr)
            dQdR = 3.0 * float(pipe_flux(max(G, 0.0), Rr, fluid, T)) / Rr + G * dqg / Rr
            return [(q - dQdR * dRds) / dqg, G * np.sqrt(1.0 + float(dL_y(y)) ** 2)]

        def integrate(ln_pe, dense=False):
            Y0, sols = [0.0, np.exp(ln_pe)], []
            for s0, s1 in pieces:
                sol = solve_ivp(rhs, (s0, s1), Y0, method="DOP853", rtol=rtol,
                                atol=[1e-12, 1e-6], dense_output=dense)
                if not sol.success:
                    raise RuntimeError(f"tdie_ivp integration failed: {sol.message}")
                sols.append(sol)
                Y0 = sol.y[:, -1]
            return sols

        def centre(ln_pe):
            G_c = integrate(ln_pe)[-1].y[0, -1]
            return np.log(float(pipe_flux(G_c, float(R_y(0.0)), fluid, T)) / Q_half)

    p_u = float(L_y(b)) * slit_gradient(Q_half / b, h, fluid, T)
    lo = hi = np.log(p_u)
    for _ in range(100):
        if centre(hi) >= 0.0:
            break
        hi += 1.0
    else:
        raise RuntimeError("tdie_ivp failed to bracket upper end pressure")
    for _ in range(100):
        if centre(lo) <= 0.0:
            break
        lo -= 1.0
    else:
        raise RuntimeError("tdie_ivp failed to bracket lower end pressure")
    ln_pe = brentq(centre, lo, hi, xtol=1e-13, rtol=1e-13)
    sols = integrate(ln_pe, dense=True)
    s_out = np.linspace(0.0, b, 401)
    y_out = b - s_out
    if isinstance(fluid, PowerLaw):
        Qo, po = np.zeros_like(s_out), np.zeros_like(s_out)
        for (s0, s1), sol in zip(pieces, sols):
            m = (s_out >= s0) & (s_out <= s1)
            Qo[m], po[m] = sol.sol(s_out[m])
        Qo = np.maximum(Qo, 0.0)
    else:
        Go, po = np.zeros_like(s_out), np.zeros_like(s_out)
        for (s0, s1), sol in zip(pieces, sols):
            m = (s_out >= s0) & (s_out <= s1)
            Go[m], po[m] = sol.sol(s_out[m])
        Qo = np.array([float(pipe_flux(max(G, 0.0), float(R_y(y)), fluid, T)) for G, y in zip(Go, y_out)])
    qo = np.array([float(slit_flux(max(p, 0.0) / float(L_y(y)), h, fluid, T)) for p, y in zip(po, y_out)])
    return y_out[::-1], Qo[::-1], po[::-1], qo[::-1]


# ------------------------------------------------------------------ two-dimensional slit flow
@dataclass
class HeleShawResult:
    """Two-dimensional slit flow coupled to the manifold, from `hele_shaw_die`."""
    y: np.ndarray            # lateral stations of the exit nodes, from the centre [m]
    q_exit: np.ndarray       # flow rate per unit width leaving the exit at those stations [m2/s]
    p: np.ndarray            # nodal pressure, shape (Nx, Ny) [Pa]
    Ynode: np.ndarray        # lateral coordinate of the nodes, shape (Nx, Ny) [m]
    Xnode: np.ndarray        # distance of the nodes from the exit, shape (Nx, Ny) [m]
    tri: np.ndarray          # triangles (node indices into the flattened (Nx, Ny) arrays)
    q_vec: np.ndarray        # flux per unit width in each triangle, (lateral, streamwise) [m2/s]
    Q_manifold: np.ndarray   # flow rate along each manifold element [m3/s]
    newton_iters: int
    residual: float


def _table_law(table, G):
    """flux and its slope dq/dG from a log-log FluxTable (piecewise linear in the logarithms)."""
    q = table.flux(G)
    lg = np.log(G)
    k = np.clip(np.searchsorted(table.lnG, lg) - 1, 0, table.lnG.size - 2)
    slope = (table.lnQ[k + 1] - table.lnQ[k]) / (table.lnG[k + 1] - table.lnG[k])
    slope = np.where(lg < table.lnG[0], table.s0, np.where(lg > table.lnG[-1], table.s1, slope))
    return q, slope * q / G


def _mapped_mesh(Ynode, Xnode):
    """Linear triangles on a mapped grid of nodes (i streamwise, j lateral)."""
    Nx, Ny = Ynode.shape
    idx = np.arange(Nx * Ny).reshape(Nx, Ny)
    tris = []
    for i in range(Nx - 1):
        for j in range(Ny - 1):
            a, bb, c, d = idx[i, j], idx[i, j + 1], idx[i + 1, j], idx[i + 1, j + 1]
            if (i + j) % 2 == 0:
                tris += [(a, bb, d), (a, d, c)]
            else:
                tris += [(a, bb, c), (bb, d, c)]
    tri = np.array(tris)
    Py, Px = Ynode.ravel()[tri], Xnode.ravel()[tri]
    det = (Py[:, 1] - Py[:, 0]) * (Px[:, 2] - Px[:, 0]) - (Py[:, 2] - Py[:, 0]) * (Px[:, 1] - Px[:, 0])
    Bm = np.zeros((tri.shape[0], 2, 3))          # gradients (d/dy, d/dx) of the shape functions
    Bm[:, 0, 0] = (Px[:, 1] - Px[:, 2]) / det
    Bm[:, 0, 1] = (Px[:, 2] - Px[:, 0]) / det
    Bm[:, 0, 2] = (Px[:, 0] - Px[:, 1]) / det
    Bm[:, 1, 0] = (Py[:, 2] - Py[:, 1]) / det
    Bm[:, 1, 1] = (Py[:, 0] - Py[:, 2]) / det
    Bm[:, 1, 2] = (Py[:, 1] - Py[:, 0]) / det
    return idx, tri, 0.5 * np.abs(det), Bm


def _newton_hele_shaw(N, tri, area, Bm, laws, group, S0, f_ext, free, scale, pipes=None, tol=1e-10, max_iter=60,
                      fac=None, fac_pipe=None, p0=None, gap_scale=None):
    """Solve the generalized Hele-Shaw equations (and manifold line elements) by Newton's method.

    laws     : list of FluxTable objects; group[e] says which one element e uses
    S0       : Newtonian conductance per element for the starting solution
    pipes    : None or (pa, pb, seg_len, seg_R, pipe_table_at_R1, kp0)
    fac      : None or a factor per element multiplying its flow law (fluidity of a warmer melt)
    fac_pipe : the same for the manifold elements
    p0       : None or a starting pressure field (warm start)
    gap_scale: None or a gap ratio s per element relative to its table's gap; since
               q(G, s h) = s^2 q(s G, h) for any generalized Newtonian fluid, one table serves all gaps"""
    r_ = np.repeat(tri, 3, axis=1).ravel()
    c_ = np.tile(tri, (1, 3)).ravel()
    rows, cols = [r_], [c_]
    if pipes is not None:
        pa, pb, seg_len, seg_R, pipe1, kp0 = pipes
        rows += [pa, pa, pb, pb]
        cols += [pa, pb, pa, pb]
    rows, cols = np.concatenate(rows), np.concatenate(cols)

    def assemble(p):
        g = np.einsum("eij,ej->ei", Bm, p[tri])
        G = np.maximum(np.hypot(g[:, 0], g[:, 1]), 1e-6)
        q, dq = np.zeros_like(G), np.zeros_like(G)
        for k, table in enumerate(laws):
            m = group == k
            if gap_scale is None:
                q[m], dq[m] = _table_law(table, G[m])
            else:
                sm = gap_scale[m]
                qq, dd = _table_law(table, sm * G[m])
                q[m], dq[m] = sm**2 * qq, sm**3 * dd
        if fac is not None:
            q, dq = q * fac, dq * fac
        S = q / G
        e = g / G[:, None]
        F = np.zeros(N)
        np.add.at(F, tri, area[:, None] * np.einsum("eia,ei->ea", Bm, S[:, None] * g))
        D = S[:, None, None] * np.eye(2)[None] + (dq - S)[:, None, None] * np.einsum("ei,ej->eij", e, e)
        vals = [(area[:, None, None] * np.einsum("eia,eij,ejb->eab", Bm, D, Bm)).ravel()]
        Qm = None
        if pipes is not None:
            dP = p[pa] - p[pb]
            Gm = np.maximum(np.abs(dP) / seg_len, 1e-6)
            Q1, dQ1 = _table_law(pipe1, Gm * seg_R)
            if fac_pipe is not None:
                Q1, dQ1 = Q1 * fac_pipe, dQ1 * fac_pipe
            Qm = seg_R**3 * Q1 * np.sign(dP)
            kp = seg_R**4 * dQ1 / seg_len
            np.add.at(F, pa, Qm)
            np.add.at(F, pb, -Qm)
            vals += [kp, -kp, -kp, kp]
        J = sparse.csr_matrix((np.concatenate(vals), (rows, cols)), shape=(N, N))
        return F, J, g, S, Qm

    vals0 = [(area[:, None, None] * S0[:, None, None] * np.einsum("eia,eib->eab", Bm, Bm)).ravel()]
    if pipes is not None:
        vals0 += [kp0, -kp0, -kp0, kp0]
    K0 = sparse.csr_matrix((np.concatenate(vals0), (rows, cols)), shape=(N, N))
    if p0 is None:
        p = np.zeros(N)
        p[free] = spsolve(K0[free][:, free].tocsc(), f_ext[free])
    else:
        p = np.array(p0, dtype=float)
    F, J, *_ = assemble(p)
    res = np.linalg.norm((F - f_ext)[free]) / scale
    it = 0
    while res > tol and it < max_iter:
        it += 1
        dp = np.zeros(N)
        dp[free] = spsolve(J[free][:, free].tocsc(), -(F - f_ext)[free])
        lam = 1.0
        while True:
            p_try = p + lam * dp
            F_try, J_try, *_ = assemble(p_try)
            r_try = np.linalg.norm((F_try - f_ext)[free]) / scale
            if r_try < (1 - 1e-4 * lam) * res or lam < 1e-4:
                break
            lam *= 0.5
        p, F, J, res = p_try, F_try, J_try, r_try
    if res > tol:
        raise RuntimeError(f"Newton did not converge: residual {res:.2e} after {it} iterations")
    F, J, g, S, Qm = assemble(p)
    return p, F, g, S, Qm, it, res


def hele_shaw_die(Q_half, b, h, L_of_y, R_of_y, fluid, T=None, Nx=21, Ny=161, cluster=2.0,
                  tol=1e-10, max_iter=60, n_grid=2000):
    """Two-dimensional flow in the slit of a centre-fed die, coupled to the manifold.

    The slit 0 <= y <= b, 0 <= x <= L(y) (x measured upstream from the exit) is a
    generalized Hele-Shaw medium: the flux per unit width is q = -S(G) grad p with the
    secant conductance S = q(G)/G of the slit flow law and G = |grad p|. Conservation,
    div q = 0, is solved with linear triangles on a mapped grid (Nx nodes from exit to
    manifold, Ny nodes across the half width, graded towards the edge y = b). The manifold
    lies along x = L(y) and is represented by line elements with the pipe flow law of radius
    R(y). The melt enters at the centre of the manifold; p = 0 at the exit; the centre plane
    and the side y = b carry no flux. Newton's method with the consistent tangent
    D = S I + (dq/dG - S) e e^T and a backtracking line search solves the nonlinear system.
    The exit flux is taken from the nodal reactions, so it sums to Q_half to round-off.
    """
    from sheetdie.channel import FluxTable
    slit = FluxTable("slit", h, fluid, T, n_grid=n_grid)
    pipe1 = FluxTable("pipe", 1.0, fluid, T, G_min=1e-4, G_max=1e10, n_grid=n_grid)
    s = np.linspace(0.0, 1.0, Ny)
    yj = b * (1.0 - (1.0 - s) ** cluster)
    eta = np.linspace(0.0, 1.0, Nx)
    Lj = np.array([float(L_of_y(v)) for v in yj])
    Ynode = np.broadcast_to(yj[None, :], (Nx, Ny)).copy()
    Xnode = eta[:, None] * Lj[None, :]
    N = Nx * Ny
    idx, tri, area, Bm = _mapped_mesh(Ynode, Xnode)
    top, exit_nodes = idx[-1, :], idx[0, :]
    seg_len = np.hypot(np.diff(yj), np.diff(Lj))
    Rj = np.array([float(R_of_y(v)) for v in yj])
    seg_R = 0.5 * (Rj[:-1] + Rj[1:])
    free = np.setdiff1d(np.arange(N), exit_nodes)
    f_ext = np.zeros(N)
    f_ext[top[0]] = Q_half
    eta_ref = float(fluid.viscosity(6.0 * (Q_half / b) / h**2, T))
    S0 = np.full(tri.shape[0], h**3 / (12 * eta_ref))
    kp0 = np.pi * seg_R**4 / (8 * eta_ref * seg_len)
    p, F, g, S, Qm, it, res = _newton_hele_shaw(
        N, tri, area, Bm, [slit], np.zeros(tri.shape[0], dtype=int), S0, f_ext, free, Q_half,
        pipes=(top[:-1], top[1:], seg_len, seg_R, pipe1, kp0), tol=tol, max_iter=max_iter)
    react = -F[exit_nodes]                       # flow leaving through each exit node
    w = np.zeros(Ny)
    w[:-1] += 0.5 * np.diff(yj)
    w[1:] += 0.5 * np.diff(yj)
    return HeleShawResult(y=yj, q_exit=react / w, p=p.reshape(Nx, Ny), Ynode=Ynode, Xnode=Xnode, tri=tri,
                          q_vec=-S[:, None] * g, Q_manifold=Qm, newton_iters=it, residual=res)


# ------------------------------------------------------------------ flow and temperature in the whole die
@dataclass
class DieHeatResult:
    """Flow and temperature of the whole die, from `die_heat`."""
    y: np.ndarray            # lateral stations of the exit nodes [m]
    q_exit: np.ndarray       # exit flow per unit width [m2/s]
    T_exit: np.ndarray       # mixing-cup temperature leaving the exit at those stations
    T_manifold: np.ndarray   # mixing-cup temperature in the manifold at the top nodes
    T: np.ndarray            # node temperatures: (Nx, Ny) averaged, (Nx, Ny, n_layers) resolved
    faces: np.ndarray | None # layer faces in xi at every node (resolved model), (Nx, Ny, n_layers + 1)
    U: np.ndarray | None     # flow share of each layer (resolved model)
    p: np.ndarray            # nodal pressure (Nx, Ny) [Pa]
    p_inlet: float           # pressure at the centre of the manifold [Pa]
    Xnode: np.ndarray        # distance of the nodes from the exit (Nx, Ny) [m]
    q_node: np.ndarray       # flux magnitude at the nodes (Nx, Ny) [m2/s]
    outer_iters: int
    dT_last: float
    Nu_h: float | None       # Nusselt number of the averaged model


def _rows_interp(xq, xp, fp):
    """Row-wise linear interpolation: query xq (n, m) in increasing xp (n, k) with values fp (n, k)."""
    n, k = xp.shape
    j = np.clip((xp[:, None, :] <= xq[:, :, None]).sum(axis=2) - 1, 0, k - 2)
    r = np.arange(n)[:, None]
    x0, x1 = xp[r, j], xp[r, j + 1]
    t = np.clip((xq - x0) / np.maximum(x1 - x0, 1e-300), 0.0, 1.0)
    return fp[r, j] + t * (fp[r, j + 1] - fp[r, j])


def _thomas_rows(a, b, c, d):
    """Tridiagonal solves for many systems at once (rows)."""
    n = b.shape[1]
    cp, dp = np.empty_like(c), np.empty_like(d)
    cp[:, 0], dp[:, 0] = c[:, 0] / b[:, 0], d[:, 0] / b[:, 0]
    for i in range(1, n):
        den = b[:, i] - a[:, i] * cp[:, i - 1]
        cp[:, i] = c[:, i] / den
        dp[:, i] = (d[:, i] - a[:, i] * dp[:, i - 1]) / den
    x = np.empty_like(d)
    x[:, -1] = dp[:, -1]
    for i in range(n - 2, -1, -1):
        x[:, i] = dp[:, i] - cp[:, i] * x[:, i + 1]
    return x


def die_heat(Q_half, b, h, L_of_y, R_of_y, fluid, melt, T_in, T_wall, model="resolved", Bi=np.inf, Nu_m=3.66,
             Nu_h=None, Nx=31, Ny=81, cluster=2.0, n_layers=30, n_xi=41, tol_T=1e-3, max_outer=150, relax=0.7,
             n_grid=2000, land=None, Nx_land=None, newton_tol=1e-10):
    """Flow and temperature in the slit and manifold of a centre-fed die, solved together.

    The flow is the generalized Hele-Shaw problem of `hele_shaw_die`, with the flow law of every
    element multiplied by a fluidity factor f = q(G, T)/q(G, T_in), the ratio of the flow at the
    local temperature to that at the inlet temperature, both at the element's pressure gradient.
    The temperature is marched from the manifold to the exit along the in-plane streamlines (a
    semi-Lagrangian step from mesh row to mesh row), in one of two models:

    model = "averaged": one temperature per point across the gap; the heat generated is q G per
        unit area and the heat lost through the two walls 2 h_c (T - T_w), with h_c = Nu_h k/h
        (Nu_h fully developed, computed from the inlet velocity profile if not given) in series
        with the wall, h_e = Bi k/H.
    model = "resolved": layers that each carry a fixed share of the flow (the faces follow the
        velocity profile), as in `sheetdie.thermal.march_coupled`, with the heat generated in each
        layer and conduction between layers and to the wall.
    model = "isothermal": the flow at T_in.

    T_wall may be a number or a function of the lateral position y (heating zones).

    land = (L_land, h_land) adds a land of length L_land next to the exit with its own gap h_land;
    the gap h then holds between the land and the manifold (a preland), and Nx_land of the Nx mesh
    rows lie in the land (default Nx // 3). The wall conductance h_e = Bi k/H uses the preland gap.
    With model = "isothermal", h_land may also be a function of y (a land gap that varies across
    the width, for instance lips opened by the pressure).

    The manifold carries one mixing-cup temperature, heated by Q G_m and exchanging heat with the
    wall through Nu_m (circular duct, assumed) in series with h_e. The melt enters each slit
    path uniform at the manifold temperature. Outer (Picard) iterations with relaxation couple the
    flow and the temperature until the largest temperature change is below tol_T."""
    from sheetdie.channel import FluxTable
    from sheetdie.thermal import gap_grid, march_gap, nusselt, slit_profile
    if model not in ("isothermal", "averaged", "resolved"):
        raise ValueError(f"model must be 'isothermal', 'averaged', or 'resolved' (got {model!r})")
    if Bi < 0.0 or np.isnan(Bi):
        raise ValueError("Bi must be non-negative")
    if Nx < 2 or Ny < 2:
        raise ValueError("Nx and Ny must be at least 2")
    T_in = float(T_in)
    T_wall_of = T_wall if callable(T_wall) else (lambda y, c=float(T_wall): np.full_like(np.asarray(y, dtype=float), c))
    H = 0.5 * h
    slit = FluxTable("slit", h, fluid, T_in, n_grid=n_grid)
    land_gap_of = None
    if land is not None and callable(land[1]):
        if model != "isothermal":
            raise ValueError("a land gap that varies across the width needs model='isothermal'")
        land_gap_of = land[1]
        land = (land[0], float(np.mean(np.asarray(land_gap_of(np.linspace(0.0, b, 101)), dtype=float))))
    if land is not None:
        L_l, h_l = float(land[0]), float(land[1])
        if not (L_l > 0.0 and h_l > 0.0):
            raise ValueError("land length and gap must be positive")
        H_l = 0.5 * h_l
        Nl = int(Nx_land) if Nx_land is not None else max(3, Nx // 3)
        if not (2 <= Nl < Nx):
            raise ValueError(f"Nx_land must satisfy 2 <= Nx_land < Nx (got Nx_land={Nl}, Nx={Nx})")
        tables = [slit, FluxTable("slit", h_l, fluid, T_in, n_grid=n_grid)]
    else:
        L_l, h_l, H_l, Nl = 0.0, h, H, 0
        tables = [slit]
    pipe1 = FluxTable("pipe", 1.0, fluid, T_in, G_min=1e-4, G_max=1e10, n_grid=n_grid)
    s = np.linspace(0.0, 1.0, Ny)
    yj = b * (1.0 - (1.0 - s) ** cluster)
    Lj = np.array([float(L_of_y(v)) for v in yj])
    if land is not None:                       # rows: Nl in the land (x up to L_l), the rest up to L(y)
        if np.any(Lj <= L_l):
            raise ValueError("every slit path must be longer than the land")
        eta_p = np.linspace(0.0, 1.0, Nx - Nl + 1)[1:]
        row_a = np.r_[np.linspace(0.0, 1.0, Nl) * L_l, L_l * (1.0 - eta_p)]
        row_b = np.r_[np.zeros(Nl), eta_p]
    else:
        row_a, row_b = np.zeros(Nx), np.linspace(0.0, 1.0, Nx)
    Ynode = np.broadcast_to(yj[None, :], (Nx, Ny)).copy()
    Xnode = row_a[:, None] + row_b[:, None] * Lj[None, :]
    N = Nx * Ny
    idx, tri, area, Bm = _mapped_mesh(Ynode, Xnode)
    top, exit_nodes = idx[-1, :], idx[0, :]
    seg_len = np.hypot(np.diff(yj), np.diff(Lj))
    Rj = np.array([float(R_of_y(v)) for v in yj])
    seg_R = 0.5 * (Rj[:-1] + Rj[1:])
    Tw_j = np.asarray(T_wall_of(yj), dtype=float)                  # wall temperature of each column
    Tw_seg = np.asarray(T_wall_of(0.5 * (yj[:-1] + yj[1:])), dtype=float)
    free = np.setdiff1d(np.arange(N), exit_nodes)
    f_ext = np.zeros(N)
    f_ext[top[0]] = Q_half
    eta_ref = float(fluid.viscosity(6.0 * (Q_half / b) / h**2, T_in))
    kp0 = np.pi * seg_R**4 / (8 * eta_ref * seg_len)
    pipes = (top[:-1], top[1:], seg_len, seg_R, pipe1, kp0)
    group = (tri.max(axis=1) // Ny <= Nl - 1).astype(int) if land is not None else np.zeros(tri.shape[0], dtype=int)
    gap_scale = None
    if land_gap_of is not None:
        yc = Ynode.reshape(N)[tri].mean(axis=1)
        gap_scale = np.where(group == 1, np.asarray(land_gap_of(yc), dtype=float) / h_l, 1.0)
    S0 = np.where(group == 1, h_l**3, h**3) / (12 * eta_ref) * (1.0 if gap_scale is None else gap_scale**3)
    H_step = np.array([H_l if i + 1 <= Nl - 1 else H for i in range(Nx)])   # gap of the step into row i
    w_exit = np.zeros(Ny)
    w_exit[:-1] += 0.5 * np.diff(yj)
    w_exit[1:] += 0.5 * np.diff(yj)
    # node weights for element-to-node averages
    wn = np.zeros(N)
    np.add.at(wn, tri, np.repeat(area[:, None], 3, axis=1))
    rc, k_m = melt.rho * melt.cp, melt.k
    h_e = Bi * k_m / H if np.isfinite(Bi) else np.inf
    xi = np.linspace(0.0, 1.0, n_xi)
    if model == "averaged" and Nu_h is None:
        grid = gap_grid(slit_profile(Q_half / b, h, fluid, T_in), n_cells=80)
        Nu_h = float(nusselt(march_gap(grid, 3.0, 1.0, 0.0, n_steps=300))[-1])
    if model == "resolved":
        sl = np.linspace(0.0, 1.0, n_layers + 1)
        psi_f = 1.0 - (1.0 - sl) ** 3                     # flow-share faces, clustered at the wall
        U = np.diff(psi_f)
    else:
        U = None

    def flux_ratio(G, Tx, Hg=H):
        """q(G, T(xi)) / q(G, T_in) by the trapezoidal rule on xi (rows: nodes), half gap Hg."""
        num = fluid.shear_rate((G * Hg)[:, None] * xi, Tx)
        den = fluid.shear_rate((G * Hg)[:, None] * xi, np.full_like(Tx, T_in))
        return _trapezoid(xi * num, xi, axis=1) / np.maximum(_trapezoid(xi * den, xi, axis=1), 1e-300)

    def pipe_ratio(G, T):
        den = fluid.shear_rate((G * 1.0)[:, None] * 0.5 * xi * np.maximum(seg_R, 1e-9)[:, None],
                               np.full((G.size, n_xi), T_in))
        num = fluid.shear_rate((G * 1.0)[:, None] * 0.5 * xi * np.maximum(seg_R, 1e-9)[:, None],
                               np.repeat(np.asarray(T, dtype=float)[:, None], n_xi, axis=1))
        return _trapezoid(xi**2 * num, xi, axis=1) / np.maximum(_trapezoid(xi**2 * den, xi, axis=1), 1e-300)

    def to_xi(Tl, fc, Tw_face):
        """Layer temperatures (n, Nc) with faces fc (n, Nc+1) onto the xi grid, wall face value Tw_face."""
        c = 0.5 * (fc[:, 1:] + fc[:, :-1])
        n = Tl.shape[0]
        xp = np.concatenate([np.zeros((n, 1)), c, np.ones((n, 1))], axis=1)
        fp = np.concatenate([Tl[:, :1], Tl, Tw_face[:, None]], axis=1)
        return _rows_interp(np.broadcast_to(xi, (n, n_xi)), xp, fp)

    def wall_face(T_last, c_last, Tw, Hg=H):
        if not np.isfinite(Bi):
            return np.broadcast_to(Tw, T_last.shape).astype(float).copy()
        if Bi == 0:
            return T_last.copy()
        g_in = k_m / (np.asarray(Hg) * np.maximum(1.0 - c_last, 1e-12))
        return (g_in * T_last + h_e * Tw) / (g_in + h_e)

    # initial state
    if model == "resolved":
        Tn = np.full((Nx, Ny, n_layers), T_in)
        gd0 = fluid.shear_rate(1e5 * H * xi, np.full(n_xi, T_in))[None, :]
        u0 = np.concatenate([np.cumsum((0.5 * (gd0[:, 1:] + gd0[:, :-1]) * np.diff(xi))[:, ::-1], axis=1)[:, ::-1],
                             np.zeros((1, 1))], axis=1)
        F0 = np.concatenate([np.zeros((1, 1)), np.cumsum(0.5 * (u0[:, 1:] + u0[:, :-1]) * np.diff(xi), axis=1)], axis=1)
        f0 = _rows_interp(psi_f[None, :], F0 / F0[:, -1:], xi[None, :])[0]
        faces = np.broadcast_to(f0, (Nx, Ny, n_layers + 1)).copy()
    else:
        Tn = np.full((Nx, Ny), T_in)
        faces = None
    Tm = np.full(Ny, T_in)
    fac = np.ones(tri.shape[0])
    fac_pipe = np.ones(Ny - 1)
    p = None
    it, dT = 0, np.inf
    while True:
        p, F, g, S, Qm, nit, res = _newton_hele_shaw(N, tri, area, Bm, tables, group, S0, f_ext, free, Q_half,
                                                     pipes=pipes, fac=fac, fac_pipe=fac_pipe, p0=p, gap_scale=gap_scale, tol=newton_tol)
        if model == "isothermal":
            break
        it += 1
        # nodal pressure gradient and flux
        G_e = np.hypot(g[:, 0], g[:, 1])
        qv = -S[:, None] * g
        Gn = np.zeros(N)
        np.add.at(Gn, tri, np.repeat((area * G_e)[:, None], 3, axis=1))
        qn = np.zeros((N, 2))
        for d_ in range(2):
            np.add.at(qn[:, d_], tri, np.repeat((area * qv[:, d_])[:, None], 3, axis=1))
        Gn, qn = Gn / wn, qn / wn[:, None]
        Gn = Gn.reshape(Nx, Ny)
        qy, qx = qn[:, 0].reshape(Nx, Ny), qn[:, 1].reshape(Nx, Ny)
        qm = np.hypot(qx, qy)
        # manifold: one mixing-cup temperature, marched from the centre
        Tm_new = np.empty(Ny)
        Tm_new[0] = T_in
        Gm = np.abs(np.diff(p[top])) / seg_len
        for k in range(Ny - 1):
            Q = abs(Qm[k])
            if Q < 1e-12 * Q_half or seg_R[k] <= 0.0:
                Tm_new[k + 1] = Tm_new[k]
                continue
            hm = Nu_m * k_m / (2.0 * seg_R[k])
            if np.isfinite(Bi):
                hm = 1.0 / (1.0 / hm + 1.0 / h_e) if Bi > 0 else 0.0
            P = 2.0 * np.pi * seg_R[k]
            Tm_new[k + 1] = (rc * Q * Tm_new[k] + seg_len[k] * (Q * Gm[k] + P * hm * Tw_seg[k])) / (rc * Q + seg_len[k] * P * hm)
        # slit: march from the manifold row to the exit row
        Tn_new = np.empty_like(Tn)
        faces_new = None if faces is None else faces.copy()
        Tn_new[-1] = Tm_new[:, None] if model == "resolved" else Tm_new
        for i in range(Nx - 2, -1, -1):
            ex = np.where(qm[i] > 0, -qx[i] / np.maximum(qm[i], 1e-300), 1.0)     # upstream direction
            ey = np.where(qm[i] > 0, -qy[i] / np.maximum(qm[i], 1e-300), 0.0)
            small = ex < 0.15
            ex = np.where(small, 0.15, ex)
            ey = np.where(small, np.sign(ey) * np.sqrt(1 - 0.15**2), ey)
            x0, y0 = Xnode[i], yj
            t = np.zeros(Ny)
            for _ in range(5):
                yu = np.clip(y0 + t * ey, 0.0, b)
                t = np.maximum((row_a[i + 1] + row_b[i + 1] * np.interp(yu, yj, Lj) - x0) / ex, 0.0)
            yu = np.clip(y0 + t * ey, 0.0, b)
            dl = np.maximum(t, 1e-12)
            k_ = np.clip(np.searchsorted(yj, yu) - 1, 0, Ny - 2)
            wgt = (yu - yj[k_]) / (yj[k_ + 1] - yj[k_])
            q_i, G_i = qm[i], Gn[i]
            Hs = H_step[i]
            if model == "averaged":
                Tup = (1 - wgt) * Tn_new[i + 1, k_] + wgt * Tn_new[i + 1, k_ + 1]
                hc = Nu_h * k_m / (2.0 * Hs)
                if np.isfinite(Bi):
                    hc = 1.0 / (1.0 / hc + 1.0 / h_e) if Bi > 0 else 0.0
                mc = rc * q_i / dl
                Tn_new[i] = (mc * Tup + q_i * G_i + 2 * hc * Tw_j) / (mc + 2 * hc)
            else:
                Tup = (1 - wgt)[:, None] * Tn_new[i + 1, k_] + wgt[:, None] * Tn_new[i + 1, k_ + 1]
                fc_old = faces[i]
                c_old = 0.5 * (fc_old[:, 1:] + fc_old[:, :-1])
                Tx = to_xi(Tn[i], fc_old, wall_face(Tn[i, :, -1], c_old[:, -1], Tw_j, Hs))
                gd = fluid.shear_rate((G_i * Hs)[:, None] * xi, Tx)
                seg = 0.5 * (gd[:, 1:] + gd[:, :-1]) * np.diff(xi)
                u = Hs * np.concatenate([np.cumsum(seg[:, ::-1], axis=1)[:, ::-1], np.zeros((Ny, 1))], axis=1)
                Fu = np.concatenate([np.zeros((Ny, 1)), np.cumsum(0.5 * (u[:, 1:] + u[:, :-1]) * np.diff(xi), axis=1)],
                                    axis=1)
                fc = _rows_interp(np.broadcast_to(psi_f, (Ny, n_layers + 1)), Fu / np.maximum(Fu[:, -1:], 1e-300),
                                  np.broadcast_to(xi, (Ny, n_xi)))
                fc[:, 0], fc[:, -1] = 0.0, 1.0
                phi = (G_i * Hs)[:, None] * xi * gd
                Pc = Hs * np.concatenate([np.zeros((Ny, 1)),
                                         np.cumsum(0.5 * (phi[:, 1:] + phi[:, :-1]) * np.diff(xi), axis=1)], axis=1)
                D = np.diff(_rows_interp(fc, np.broadcast_to(xi, (Ny, n_xi)), Pc), axis=1)
                D *= (0.5 * q_i * G_i / np.maximum(D.sum(axis=1), 1e-300))[:, None]   # exact total q G / 2
                c = 0.5 * (fc[:, 1:] + fc[:, :-1])
                gi = k_m / (Hs * np.maximum(np.diff(c, axis=1), 1e-12))
                gw = k_m / (Hs * np.maximum(1.0 - c[:, -1], 1e-12))
                if np.isfinite(Bi):
                    gw = 1.0 / (1.0 / gw + 1.0 / h_e) if Bi > 0 else np.zeros_like(gw)
                A = rc * 0.5 * q_i[:, None] * U[None, :] / dl[:, None]
                a = np.zeros((Ny, n_layers))
                cc = np.zeros((Ny, n_layers))
                a[:, 1:] = -gi
                cc[:, :-1] = -gi
                bd = A.copy()
                bd[:, 1:] += gi
                bd[:, :-1] += gi
                bd[:, -1] += gw
                rhs = A * Tup + D
                rhs[:, -1] += gw * Tw_j
                Tn_new[i] = _thomas_rows(a, bd, cc, rhs)
                faces_new[i] = fc
        dT = max(np.abs(Tn_new - Tn).max(), np.abs(Tm_new - Tm).max())
        om = 1.0 if it == 1 else relax
        Tn = (1 - om) * Tn + om * Tn_new
        Tm = (1 - om) * Tm + om * Tm_new
        if faces is not None:
            faces = faces_new
        # new fluidity factors of the elements and the manifold
        H_node = np.repeat(np.where(np.arange(Nx) <= Nl - 2, H_l, H), Ny)
        if model == "averaged":
            Tx_all = np.repeat(Tn.reshape(N)[:, None], n_xi, axis=1)
        else:
            fl = faces.reshape(N, n_layers + 1)
            cl = 0.5 * (fl[:, 1:] + fl[:, :-1])
            Tl = Tn.reshape(N, n_layers)
            Tx_all = to_xi(Tl, fl, wall_face(Tl[:, -1], cl[:, -1], np.tile(Tw_j, Nx), H_node))
        Gflat = np.maximum(Gn.reshape(N), 1e-6)
        fn = flux_ratio(Gflat, Tx_all, H)
        fac = fn[tri].mean(axis=1)
        if land is not None:
            fn_l = flux_ratio(Gflat, Tx_all, H_l)
            fac = np.where(group == 1, fn_l[tri].mean(axis=1), fac)
        fac_pipe = pipe_ratio(np.maximum(Gm, 1e-6), 0.5 * (Tm[:-1] + Tm[1:]))
        if dT < tol_T or it >= max_outer:
            if dT >= tol_T:
                raise RuntimeError(f"flow-temperature coupling did not converge: largest change {dT:.2e} K")
            p, F, g, S, Qm, nit, res = _newton_hele_shaw(N, tri, area, Bm, tables, group, S0, f_ext, free, Q_half,
                                                         pipes=pipes, fac=fac, fac_pipe=fac_pipe, p0=p, gap_scale=gap_scale, tol=newton_tol)
            qv = -S[:, None] * g
            qn = np.zeros((N, 2))
            for d_ in range(2):
                np.add.at(qn[:, d_], tri, np.repeat((area * qv[:, d_])[:, None], 3, axis=1))
            qm = np.hypot(*(qn / wn[:, None]).T).reshape(Nx, Ny)
            break
    q_exit = -F[exit_nodes] / w_exit
    if model == "isothermal":
        T_exit = np.full(Ny, T_in)
        G_e = np.hypot(g[:, 0], g[:, 1])
        qv = -S[:, None] * g
        qn = np.zeros((N, 2))
        for d_ in range(2):
            np.add.at(qn[:, d_], tri, np.repeat((area * qv[:, d_])[:, None], 3, axis=1))
        qm = np.hypot(*(qn / wn[:, None]).T).reshape(Nx, Ny)
        Tn, faces = np.full((Nx, Ny), T_in), None
    elif model == "averaged":
        T_exit = Tn[0].copy()
    else:
        T_exit = Tn[0] @ U
    return DieHeatResult(y=yj, q_exit=q_exit, T_exit=T_exit, T_manifold=Tm, T=Tn, faces=faces, U=U,
                         p=p.reshape(Nx, Ny), p_inlet=float(p[top[0]]), Xnode=Xnode, q_node=qm,
                         outer_iters=it, dT_last=float(dT) if model != "isothermal" else 0.0,
                         Nu_h=Nu_h if model == "averaged" else None)


def hele_shaw_slab(q_in, W, layers, fluid, T=None, Nx_layer=31, Ny=41, tol=1e-11, max_iter=60, n_grid=2000):
    """Two-dimensional flow through a rectangular slab of slit, 0 <= y <= W, made of layers of
    different gap stacked from the exit upwards: layers = [(h_exit_layer, length), ...].

    The flux per unit width entering through the top edge is prescribed, q_in(y) (array of the
    node values on Ny equally spaced lateral nodes); p = 0 at the exit; the sides carry no flux.
    Returns y, the exit flux at the nodes (from the reactions) and the nodal pressure."""
    from sheetdie.channel import FluxTable
    tables = [FluxTable("slit", hl, fluid, T, n_grid=n_grid) for hl, _ in layers]
    yj = np.linspace(0.0, W, Ny)
    xs = [np.array([0.0])]
    x0 = 0.0
    for _, Ll in layers:
        xs.append(x0 + np.linspace(0.0, Ll, Nx_layer)[1:])
        x0 += Ll
    xi = np.concatenate(xs)
    Nx = xi.size
    Ynode = np.broadcast_to(yj[None, :], (Nx, Ny)).copy()
    Xnode = np.broadcast_to(xi[:, None], (Nx, Ny)).copy()
    N = Nx * Ny
    idx, tri, area, Bm = _mapped_mesh(Ynode, Xnode)
    xc = Xnode.ravel()[tri].mean(axis=1)
    bounds = np.cumsum([Ll for _, Ll in layers])
    group = np.clip(np.searchsorted(bounds, xc), 0, len(layers) - 1)
    q_in = np.asarray(q_in, dtype=float)
    f_ext = np.zeros(N)
    dy = np.diff(yj)
    top = idx[-1, :]
    # consistent nodal loads of a linearly varying inflow along the top edge
    np.add.at(f_ext, top[:-1], dy * (2 * q_in[:-1] + q_in[1:]) / 6)
    np.add.at(f_ext, top[1:], dy * (q_in[:-1] + 2 * q_in[1:]) / 6)
    q_ref = float(np.mean(q_in))
    S0 = np.zeros(tri.shape[0])
    for k, (hl, _) in enumerate(layers):
        S0[group == k] = hl**3 / (12 * float(fluid.viscosity(6.0 * q_ref / hl**2, T)))
    free = np.setdiff1d(np.arange(N), idx[0, :])
    p, F, g, S, _, it, res = _newton_hele_shaw(N, tri, area, Bm, tables, group, S0, f_ext, free,
                                               q_ref * W, tol=tol, max_iter=max_iter)
    w = np.zeros(Ny)
    w[:-1] += 0.5 * dy
    w[1:] += 0.5 * dy
    return yj, -F[idx[0, :]] / w, p.reshape(Nx, Ny)


def graetz_series(velocity, n_modes=12, Bi=np.inf, rtol=1e-12):
    """Eigenfunction (Graetz) solution of  (u/u_bar) dtheta/dzeta = d2theta/dxi2  on 0 <= xi <= 1
    with theta'(0) = 0, theta(1) = 0 (or theta'(1) = -Bi theta(1)) and theta = 1 at zeta = 0.

    Independent of `sheetdie.thermal`: each eigenvalue beta_k of  theta'' + beta u theta = 0  is
    found by shooting from the mid-plane with SciPy's DOP853 and Brent's method. The velocity
    profile is normalized internally to unit mean on [0, 1] (matching `gap_grid`). Returns beta_k
    and the coefficients A_k, W_k such that theta_bulk(zeta) = sum A_k W_k exp(-beta_k zeta)
    and the wall gradient is sum A_k theta_k'(1) exp(-beta_k zeta)."""
    from scipy.integrate import solve_ivp
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq

    if Bi < 0.0 or np.isnan(Bi):
        raise ValueError("Bi must be non-negative")
    if n_modes < 1:
        raise ValueError("n_modes must be at least 1")

    # Normalize velocity to unit mean on [0, 1] and fit a smooth C^2 spline so DOP853 handles
    # tabulated profiles (such as `slit_profile`) cleanly without stalling on piecewise-linear kinks.
    xg = np.linspace(0.0, 1.0, 2001)
    ug = np.asarray(velocity(xg), dtype=float)
    mean_u = float(_trapezoid(ug, xg))
    if not (np.isfinite(mean_u) and mean_u > 0.0):
        raise ValueError("velocity profile must have positive finite mean on [0, 1]")
    u_spline = CubicSpline(xg, ug / mean_u)

    def u(x):
        return float(u_spline(x))

    def shoot(beta):
        f = lambda x, Y: [Y[1], -beta * u(x) * Y[0], u(x) * Y[0], u(x) * Y[0] ** 2]
        sol = solve_ivp(f, (0.0, 1.0), [1.0, 0.0, 0.0, 0.0], method="DOP853", rtol=rtol, atol=1e-14)
        th, dth, I1, I2 = sol.y[:, -1]
        bc = th if np.isinf(Bi) else Bi * th + dth
        return bc, (th, dth, I1, I2)

    betas, A, W, D = [], [], [], []
    if Bi == 0.0:
        # Adiabatic wall: exact constant eigenmode beta_0 = 0, theta_0 = 1.
        betas.append(0.0)
        A.append(1.0)
        W.append(1.0)
        D.append(0.0)
        if n_modes == 1:
            return np.array(betas), np.array(A), np.array(W), np.array(D)

    # Search grid starts at beta = 0 (with a fine low-beta segment for small finite Bi where
    # beta_0 ~ Bi << 0.04) and steps in sqrt(beta) where higher eigenvalues are ~pi apart.
    hi_sqrt = 2.0 * np.pi * (n_modes + 1)
    sqrt_grid = np.linspace(0.2, hi_sqrt, 12 * (n_modes + 2))
    if np.isfinite(Bi) and Bi > 0.0:
        low_grid = np.unique(np.concatenate(([0.0], np.geomspace(min(1e-6, 0.05 * Bi), 0.04, 16))))
        grid = np.concatenate((low_grid[:-1], sqrt_grid ** 2))
    else:
        grid = np.concatenate(([1e-6], sqrt_grid ** 2))

    vals = [shoot(bv)[0] for bv in grid]
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] < 0.0:
            bk = brentq(lambda bv: shoot(bv)[0], grid[i], grid[i + 1], xtol=1e-14, rtol=1e-14)
            _, (th, dth, I1, I2) = shoot(bk)
            betas.append(bk)
            A.append(I1 / I2)            # coefficient of mode k in theta(zeta = 0) = 1
            W.append(I1)                 # bulk weight of the mode (integral of u theta_k)
            D.append(dth)                # wall gradient of the mode
            if len(betas) == n_modes:
                break
    return np.array(betas), np.array(A), np.array(W), np.array(D)
