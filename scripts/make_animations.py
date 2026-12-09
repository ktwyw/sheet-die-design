"""Generate three synchronized physics animations (GIFs) for the README and book home page,
powered directly by sheetdie's solvers and the Josey et al. (2024) colormap.

Outputs (written to docs/images/):
    coathanger_morph.gif     Part I (Chapters 2-4): 2D nonlinear Hele-Shaw pressure field
                             as a flat T-die morphs into a constant-stress coat-hanger die.
    shear_heating.gif        Part II (Chapters 6-8): coupled von Mises shear-heating march
                             along the centre slit, revealing twin hot near-wall layers that
                             a gap-averaged model misses.
    die_thermal_control.gif  Part III (Chapters 8-9): whole-die 2D coupled temperature field
                             and exit flow tilting from edge-heavy to centre-heavy as the
                             die wall temperature sweeps from 205 to 250 C.

Run from the repository root:
    python scripts/make_animations.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image

from sheetdie import CarreauYasuda, MeltThermal, design_constant_stress, march_averaged, march_coupled
from sheetdie.plotting import COLORS, JOSEY_CMAP, use_style
from sheetdie.reference import die_heat, hele_shaw_die

OUT_DIR = ROOT / "docs" / "images"


def _fig_to_pil(fig) -> Image.Image:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")


def _save_gif(frames: list[Image.Image], path: pathlib.Path, duration_ms: int = 85,
              start_hold: int = 8, end_hold: int = 16, colors: int = 128) -> None:
    """Save crisp, speckle-free scientific GIF using a shared adaptive palette."""
    all_frames = [frames[0]] * start_hold + frames + [frames[-1]] * end_hold
    sample_idx = np.linspace(0, len(frames) - 1, min(12, len(frames)), dtype=int)
    w, h = frames[0].size
    strip = Image.new("RGB", (w, h * len(sample_idx)))
    for k, idx in enumerate(sample_idx):
        strip.paste(frames[int(idx)], (0, k * h))
    master_pal = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    quantized = [f.quantize(palette=master_pal, dither=Image.Dither.NONE) for f in all_frames]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1e3:.0f} kB, {len(all_frames)} frames)")


def _mirror_die(Ynode, Xnode, field):
    """Mirror half-die arrays (Nx, Ny) across y = 0 into a full symmetric die (Nx, 2*Ny - 1)."""
    Y_full = np.concatenate([-Ynode[:, :0:-1], Ynode], axis=1)
    X_full = np.concatenate([Xnode[:, :0:-1], Xnode], axis=1)
    F_full = np.concatenate([field[:, :0:-1], field], axis=1)
    return Y_full, X_full, F_full


def _mirror_1d(y, vals):
    return np.concatenate([-y[:0:-1], y]), np.concatenate([vals[:0:-1], vals])


# ---------------------------------------------------------------------------
# 1. Hero GIF: Morphing a T-die into a coat-hanger die (Part I, Chapters 2-4)
# ---------------------------------------------------------------------------
def make_coathanger_morph() -> None:
    use_style()
    plt.rcParams.update({"figure.constrained_layout.use": False, "figure.dpi": 130, "font.size": 9.0, "axes.labelsize": 9.5})

    pp = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, alpha=0.02, T_ref=230.0)
    rho = 750.0
    b, h, L_e = 0.5, 1.5e-3, 0.030
    Qh = 300.0 / 3600.0 / rho / 2.0
    q_bar = Qh / b
    design = design_constant_stress(Qh, b, h, L_e, pp, beta=0.5, T=230.0)
    R_tdie = 0.012

    # Smooth easing from s = 0 (T-die) to s = 1 (constant-wall-stress coat-hanger)
    u = np.linspace(0.0, 1.0, 44)
    s_vals = 0.5 - 0.5 * np.cos(np.pi * u)

    sols = []
    for s in s_vals:
        L_fn = lambda y, s=s: (1.0 - s) * L_e + s * float(design.L(y))
        R_fn = lambda y, s=s: (1.0 - s) * R_tdie + s * float(design.R(y))
        sols.append(hele_shaw_die(Qh, b, h, L_fn, R_fn, pp, T=230.0, Nx=19, Ny=65))

    p_max_bar = max(float(r.p.max()) for r in sols) / 1e5
    y_t_mm, q_t_norm = _mirror_1d(sols[0].y * 1e3, sols[0].q_exit / q_bar)
    levels_fill = np.linspace(0.0, np.ceil(p_max_bar / 5.0) * 5.0, 25)
    levels_line = np.linspace(5.0, np.floor(p_max_bar / 5.0) * 5.0, int(np.floor(p_max_bar / 5.0)))

    frames: list[Image.Image] = []
    for s, res in zip(s_vals, sols):
        Y_f, X_f, P_f = _mirror_die(res.Ynode * 1e3, res.Xnode * 1e3, res.p / 1e5)
        y_mm, q_norm = _mirror_1d(res.y * 1e3, res.q_exit / q_bar)
        max_dev = float(np.max(np.abs(q_norm - 1.0))) * 100.0
        p_in_bar = float(res.p[-1, 0]) / 1e5

        fig = plt.figure(figsize=(8.6, 3.65))
        gs = GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.28, left=0.07, right=0.97, top=0.86, bottom=0.14)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1])

        # ---- Left panel: full-width 2D die planform & Hele-Shaw pressure field
        cf = ax.contourf(Y_f, X_f, P_f, levels=levels_fill, cmap=JOSEY_CMAP)
        ax.contour(Y_f, X_f, P_f, levels=levels_line, colors="#1f1f1f", linewidths=0.6, alpha=0.8)
        # Die outline + tapered manifold rim along top edge x = L(y)
        y_top = Y_f[-1, :]
        x_top = X_f[-1, :]
        ax.plot(y_top, x_top, color="#262830", lw=2.4)
        ax.plot([-500, -500, 500, 500], [x_top[0], 0.0, 0.0, x_top[-1]], color="#262830", lw=1.2)
        # Centre feed arrow at (0, L(0))
        L0_mm = float(x_top[len(x_top) // 2])
        ax.annotate("", xy=(0.0, L0_mm + 1.0), xytext=(0.0, L0_mm + 14.0),
                    arrowprops=dict(arrowstyle="-|>", color=COLORS["crimson"], lw=2.0, mutation_scale=12))
        ax.text(22.0, L0_mm + 9.5, "melt inlet", color=COLORS["crimson"], fontsize=7.8, fontweight="bold", va="center")
        ax.text(0.0, -7.0, "die lips (exit, $p = 0$)", ha="center", va="top", fontsize=7.6, color="0.35")

        stage = "T-die" if s < 0.03 else ("coat-hanger design" if s > 0.97 else f"shaping manifold ({int(round(100*s))}%)")
        ax.set_xlim(-535, 535); ax.set_ylim(-14, 102)
        ax.set_xlabel("die width $y$ (mm)"); ax.set_ylabel("upstream distance $x$ (mm)")
        ax.set_title(f"2D Hele–Shaw pressure field — {stage}\n$p_{{\\rm in}} = {p_in_bar:4.1f}$ bar  (PP, 300 kg/h, 1 m wide)",
                     loc="left", fontsize=9.1)
        cbar = fig.colorbar(cf, ax=ax, pad=0.025, fraction=0.048, ticks=np.linspace(0, levels_fill[-1], 6))
        cbar.ax.tick_params(labelsize=7.5)
        cbar.set_label("$p$ (bar)", fontsize=8.0)

        # ---- Right panel: exit flow distribution across the 1 m sheet
        bx.axhline(1.0, color="0.5", ls=":", lw=1.0)
        bx.plot(y_t_mm, q_t_norm, color=COLORS["sky"], lw=1.4, ls="--", label="T-die ($R = 12$ mm)")
        line_col = COLORS["crimson"] if max_dev < 2.0 else COLORS["cobalt"]
        bx.plot(y_mm, q_norm, color=line_col, lw=2.2, label="current die")
        bx.fill_between(y_mm, 1.0, q_norm, color=COLORS["ice"] if max_dev < 2.0 else COLORS["peach"], alpha=0.55)

        badge_col = COLORS["crimson"] if max_dev < 2.0 else COLORS["cobalt"]
        tag = "balanced!" if max_dev < 2.0 else ("edges starved" if max_dev > 45.0 else "levelling out")
        bx.text(0.5, 0.08, f"max $|\\Delta q|/\\bar{{q}} = {max_dev:.1f}\\%$  ({tag})", transform=bx.transAxes,
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=badge_col,
                bbox=dict(facecolor="white", edgecolor=badge_col, lw=1.0, alpha=0.94, boxstyle="round,pad=0.26"))

        bx.set_xlim(-500, 500); bx.set_ylim(0.20, 2.20)
        bx.set_xlabel("sheet position $y$ (mm)")
        bx.set_ylabel(r"exit flow $q(y)/\bar{q}$")
        bx.legend(loc="upper right", fontsize=8.0)
        bx.set_title("Exit flow uniformity across the sheet\nisobars straighten as manifold tapers",
                     loc="left", fontsize=9.1)

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "coathanger_morph.gif", duration_ms=90, start_hold=10, end_hold=18, colors=128)


# ---------------------------------------------------------------------------
# 2. Part II GIF: Viscous shear heating across the slit gap (Chapters 6-8)
# ---------------------------------------------------------------------------
def make_shear_heating() -> None:
    use_style()
    plt.rcParams.update({"figure.constrained_layout.use": False, "figure.dpi": 130, "font.size": 9.0, "axes.labelsize": 9.5})

    pp = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, alpha=0.02, T_ref=230.0)
    melt = MeltThermal(rho=750.0, cp=2100.0, k=0.18)
    h, L_slit, T0 = 1.5e-3, 0.0812, 230.0
    H_mm = 0.5 * h * 1e3
    q_hi = 1200.0 / 3600.0 / melt.rho

    mc = march_coupled(q_hi, h, L_slit, pp, melt, T0, T0, Bi=5.2, n_cells=50, n_steps=160, grade=2.0)
    ma = march_averaged(q_hi, h, L_slit, pp, melt, T0, T0, Bi=5.2, n_steps=160, grade=2.0)

    # Interpolate von Mises layer temperatures onto a fixed uniform grid across the full gap [-H, +H]
    xi_half = np.linspace(0.0, 1.0, 121)
    l_mm = mc.l * 1e3
    T_half = np.empty((len(mc.l), len(xi_half)))
    for i in range(len(mc.l)):
        cen = 0.5 * (mc.faces[i, 1:] + mc.faces[i, :-1])
        T_half[i] = np.interp(xi_half, np.r_[0.0, cen, 1.0], np.r_[mc.T[i, 0], mc.T[i], mc.T_face[i]])
    z_full_mm = np.concatenate([-xi_half[:0:-1], xi_half]) * H_mm
    T_full = np.concatenate([T_half[:, :0:-1], T_half], axis=1)
    L_grid, Z_grid = np.meshgrid(l_mm, z_full_mm)
    T_grid = T_full.T

    # 52 stations smoothly marching from l = 2 mm to L_slit
    l_targets = np.linspace(2.0, L_slit * 1e3, 52)
    T_min, T_max = 229.8, 239.2
    levels_fill = np.linspace(T_min, T_max, 25)
    levels_line = [231, 233, 235, 237]

    frames: list[Image.Image] = []
    for l_now in l_targets:
        idx = int(np.argmin(np.abs(l_mm - l_now)))
        l_cur = float(l_mm[idx])
        T_prof = T_full[idx]
        T_bulk_now = float(mc.T_bulk[idx])
        T_avg_now = float(ma.T[idx])
        T_peak_now = float(T_prof.max())
        G_ratio = float(mc.G[idx] / mc.G[0])

        fig = plt.figure(figsize=(8.6, 3.65))
        gs = GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.28, left=0.07, right=0.97, top=0.86, bottom=0.14)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1])

        # ---- Left panel: 2D slit temperature field revealed up to l_cur
        ax.set_facecolor("#f3f5f8")
        T_masked = np.ma.masked_where(L_grid > l_cur + 0.6, T_grid)
        cf = ax.contourf(L_grid, Z_grid, T_masked, levels=levels_fill, cmap=JOSEY_CMAP)
        if l_cur > 2.5:
            ax.contour(L_grid, Z_grid, T_masked, levels=levels_line, colors="#1f1f1f", linewidths=0.55, alpha=0.75)
        ax.axvline(l_cur, color=COLORS["crimson"], lw=1.6)
        ax.axhline(H_mm, color="#262830", lw=1.8); ax.axhline(-H_mm, color="#262830", lw=1.8)
        if l_cur > 24.0:
            ax.text(4.0, 0.0, "cool core ($230$ °C)", ha="left", va="center", fontsize=7.6,
                    color="white", fontweight="bold")
        ax.set_xlim(0.0, L_slit * 1e3); ax.set_ylim(-H_mm, H_mm)
        ax.set_xlabel("distance along slit $l$ (mm)")
        ax.set_ylabel("gap position $z$ (mm)")
        ax.set_title(f"Twin hot shear layers in the slit (steel walls, Bi = 5.2)\n$l = {l_cur:4.1f}$ mm   (PP, 1200 kg/h, $h = 1.5$ mm)",
                     loc="left", fontsize=9.1)
        cbar = fig.colorbar(cf, ax=ax, pad=0.025, fraction=0.048, ticks=[230, 232, 234, 236, 238])
        cbar.ax.tick_params(labelsize=7.5)
        cbar.set_label("$T$ (°C)", fontsize=8.0)

        # ---- Right panel: cross-gap temperature profile T(z) at station l_cur vs gap-averaged model
        bx.axvline(T0, color="0.65", ls=":", lw=1.0)
        bx.axvline(T_avg_now, color=COLORS["cobalt"], ls="--", lw=1.7, label=f"gap-averaged ({T_avg_now:.1f} °C)")
        bx.plot(T_prof, z_full_mm, color=COLORS["crimson"], lw=2.2, label="gap-resolved (Ch. 7)")
        bx.fill_betweenx(z_full_mm, T0, T_prof, color=COLORS["peach"], alpha=0.65)
        bx.text(0.97, 0.36, f"peak $T = {T_peak_now:.1f}$ °C\nbulk $T = {T_bulk_now:.1f}$ °C\n$G/G_0 = {G_ratio:.3f}$",
                transform=bx.transAxes, ha="right", va="center", fontsize=8.0, fontweight="bold",
                color=COLORS["carmine"],
                bbox=dict(facecolor="white", edgecolor=COLORS["crimson"], lw=0.9, alpha=0.95, boxstyle="round,pad=0.25"))
        bx.set_xlim(229.0, 241.0); bx.set_ylim(-H_mm, H_mm)
        bx.set_xlabel("temperature $T$ (°C)")
        bx.set_ylabel("gap position $z$ (mm)")
        bx.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), fontsize=7.6)
        bx.set_title("Cross-gap profile at moving slice $l$\naveraging misses the near-wall hot peaks",
                     loc="left", fontsize=9.1)

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "shear_heating.gif", duration_ms=85, start_hold=6, end_hold=18, colors=128)


# ---------------------------------------------------------------------------
# 3. Part III GIF: Die wall temperature as a uniformity control knob (Ch. 8-9)
# ---------------------------------------------------------------------------
def make_die_thermal_control() -> None:
    use_style()
    plt.rcParams.update({"figure.constrained_layout.use": False, "figure.dpi": 130, "font.size": 9.0, "axes.labelsize": 9.5})

    pp = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7, alpha=0.02, T_ref=230.0)
    melt = MeltThermal(rho=750.0, cp=2100.0, k=0.18)
    b, h, L_e, T_in = 0.5, 1.5e-3, 0.030, 230.0
    Qh_design = 300.0 / 3600.0 / melt.rho / 2.0
    design = design_constant_stress(Qh_design, b, h, L_e, pp, beta=0.5, T=T_in)
    Qh_run = 600.0 / 3600.0 / melt.rho / 2.0   # run at 2x design throughput (600 kg/h)
    q_bar = Qh_run / b

    Tw_vals = np.linspace(205.0, 250.0, 38)
    sols = [
        die_heat(Qh_run, b, h, design.L, design.R, pp, melt, T_in, float(Tw),
                 model="resolved", Bi=5.2, Nx=21, Ny=41, n_layers=20, n_xi=31, tol_T=5e-3)
        for Tw in Tw_vals
    ]

    # Build Ynode explicitly matching die_heat's graded lateral grid (cluster=2.0)
    s_lat = np.linspace(0.0, 1.0, 41)
    y_half = b * (1.0 - (1.0 - s_lat) ** 2.0)
    Ynode = np.broadcast_to(y_half[None, :], (21, 41))

    T_min, T_max = 227.0, 236.5
    levels_fill = np.linspace(T_min, T_max, 25)
    levels_line = [228, 229, 230, 231, 232, 233, 234, 235]

    # Reference isothermal exit flow at 600 kg/h for comparison
    iso = die_heat(Qh_run, b, h, design.L, design.R, pp, melt, T_in, T_in,
                   model="isothermal", Bi=5.2, Nx=21, Ny=41)
    y_iso_mm, q_iso = _mirror_1d(iso.y * 1e3, iso.q_exit / q_bar)

    frames: list[Image.Image] = []
    for Tw, res in zip(Tw_vals, sols):
        T_cup = np.einsum("ijk,k->ij", res.T, res.U)
        Y_f, X_f, T_f = _mirror_die(Ynode * 1e3, res.Xnode * 1e3, np.clip(T_cup, T_min + 0.05, T_max - 0.05))
        y_mm, q_norm = _mirror_1d(res.y * 1e3, res.q_exit / q_bar)
        y_mm, T_ex = _mirror_1d(res.y * 1e3, res.T_exit)
        ratio = float(res.q_exit[-1] / res.q_exit[0])
        dTw = Tw - T_in

        fig = plt.figure(figsize=(8.6, 3.85))
        gs = GridSpec(2, 2, width_ratios=[1.22, 1.05], height_ratios=[1.15, 0.85],
                      wspace=0.28, hspace=0.16, left=0.07, right=0.97, top=0.86, bottom=0.13)
        ax = fig.add_subplot(gs[:, 0])
        bx1 = fig.add_subplot(gs[0, 1])
        bx2 = fig.add_subplot(gs[1, 1], sharex=bx1)

        # ---- Left panel: whole-die 2D mixing-cup temperature field
        cf = ax.contourf(Y_f, X_f, T_f, levels=levels_fill, cmap=JOSEY_CMAP)
        ax.contour(Y_f, X_f, T_f, levels=levels_line, colors="#1f1f1f", linewidths=0.55, alpha=0.7)
        y_top = Y_f[-1, :]; x_top = X_f[-1, :]
        ax.plot(y_top, x_top, color="#262830", lw=2.2)
        ax.plot([-500, -500, 500, 500], [x_top[0], 0.0, 0.0, x_top[-1]], color="#262830", lw=1.2)
        ax.set_xlim(-535, 535); ax.set_ylim(-6, 90)
        ax.set_xlabel("die width $y$ (mm)"); ax.set_ylabel("upstream distance $x$ (mm)")
        ax.set_title(f"Whole-die melt temperature (600 kg/h, Bi = 5.2)\n$T_{{\\rm wall}} = {Tw:5.1f}$ °C  ($\\Delta T_{{\\rm wall}} = {dTw:+5.1f}$ K)",
                     loc="left", fontsize=9.1)
        cbar = fig.colorbar(cf, ax=ax, pad=0.025, fraction=0.048, ticks=[228, 230, 232, 234, 236])
        cbar.ax.tick_params(labelsize=7.5)
        cbar.set_label(r"$T_{\rm cup}$ (°C)", fontsize=8.0)

        # ---- Top right: exit flow distribution tilting across balance point
        bx1.axhline(1.0, color="0.55", ls=":", lw=1.0)
        bx1.plot(y_iso_mm, q_iso, color="0.65", ls="--", lw=1.2, label="isothermal (230 °C)")
        if abs(ratio - 1.0) < 0.015:
            q_col, tag = COLORS["plum"], "balanced"
        elif ratio > 1.0:
            q_col, tag = COLORS["cobalt"], "edge-heavy"
        else:
            q_col, tag = COLORS["crimson"], "centre-heavy"
        bx1.plot(y_mm, q_norm, color=q_col, lw=2.1, label="coupled thermal")
        bx1.fill_between(y_mm, 1.0, q_norm, color=COLORS["ice"] if ratio >= 1.0 else COLORS["peach"], alpha=0.6)
        bx1.text(0.5, 0.08, f"end / centre = {ratio:.3f}  —  {tag}", transform=bx1.transAxes,
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=q_col,
                 bbox=dict(facecolor="white", edgecolor=q_col, lw=0.9, alpha=0.94, boxstyle="round,pad=0.22"))
        bx1.set_xlim(-500, 500); bx1.set_ylim(0.84, 1.12)
        bx1.set_ylabel(r"$q(y)/\bar{q}$")
        bx1.tick_params(labelbottom=False)
        bx1.legend(loc="upper right", fontsize=7.3)
        bx1.set_title("Wall temperature tilts exit flow balance", loc="left", fontsize=9.1)

        # ---- Bottom right: exit mixing-cup temperature across width
        bx2.axhline(T_in, color="0.6", ls=":", lw=1.0)
        bx2.plot(y_mm, T_ex, color=COLORS["carmine"] if dTw > 0 else COLORS["indigo"], lw=2.0)
        bx2.set_xlim(-500, 500); bx2.set_ylim(226.5, 237.5)
        bx2.set_xlabel("sheet position $y$ (mm)")
        bx2.set_ylabel(r"$T_{\rm exit}$ (°C)")

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "die_thermal_control.gif", duration_ms=105, start_hold=8, end_hold=16, colors=128)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_coathanger_morph()
    make_shear_heating()
    make_die_thermal_control()


if __name__ == "__main__":
    main()
