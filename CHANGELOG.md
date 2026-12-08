# Changelog

## 1.0.0 — 2026-12-08

All ten chapters complete.

- Chapter 10, *Project: testing a laboratory die*: the laboratory die of Arpin, Lafleur and Sanschagrin (1994) reconstructed from its drawing; the missing land gap inferred from the measured pressures by least squares; Carreau melts with two Arrhenius shifts; predicted strip weights and McKelvey–Ito uniformity index against the measurements for HDPE and LLDPE, with isothermal, gap-resolved and adiabatic temperature descriptions; the exit temperatures, which show that the walls were hotter than their set point; lips that open under pressure tested as an explanation for the fall of uniformity with throughput. Checked against the published measurements, one-dimensional slit laws for a land in series and mesh refinement. Executed solutions to the four exercises.
- Package: `rheology.CarreauArrhenius`; `reference.die_heat` takes a land with a gap of its own (uniform, or varying across the width for an isothermal melt) and a Newton tolerance.
- Chapter 9: link to Chapter 10.
- Release review: every notebook re-executed against the final package with identical outputs; tests run on Python 3.10, 3.12 and 3.13; Chapter 1 states the local index ($n = 0.364$) behind its gap exponents; docstrings for every public class and method; `reference` and `rheology` module descriptions brought up to date; licence metadata in the current SPDX form; workflows aligned with the companion books (Python 3.13 added); `DATA_LICENSE.md` states the source of the Chapter 10 measurements.

## 0.9.0 — 2026-12-08

Part III begun.

- Chapter 9, *Can one die serve several throughputs?*: the mismatch of manifold and slit indices behind the throughput error of a constant-stress die; a linear integral equation for the slit flows with the manifold's own correction, and its leading estimate; the best design throughput and wall-stress ratio for a range of 30–1200 kg/h; the die temperature as a control that evens the flow at every throughput. Checked against the full one-dimensional solution (second order in ln k), the two-dimensional solution of Chapter 4 and mesh refinement. Executed solutions to the four exercises.
- Package: `coathanger.throughput_response`; `reference.die_heat` accepts a wall temperature that varies across the width.
- Chapter 8: names the 2022 design study whose conditions the die run hard follows; link to Chapter 9.

## 0.8.0 — 2026-12-08

Part II complete.

- Chapter 8, *Is a gap-averaged temperature enough?*: a gap-averaged temperature with a Nusselt number against the gap-resolved layers of Chapter 7; the flow responds to the temperature weighted towards the wall; single slits with isothermal, steel and adiabatic walls and a die colder than the melt; the whole coat-hanger die in two dimensions with flow and temperature coupled through a fluidity factor per element and a temperature marched along the streamlines and the manifold; the die temperature as a control of the distribution; a die run hard, reproducing an unpublished comparison in which the two models differ by an order of magnitude. Checked against one-dimensional marches on straight streamlines, the energy balance of the whole die, mesh and layer convergence and a separate research code. Executed solutions to the four exercises.
- Package: `thermal.march_averaged` and `thermal.AveragedSlit`; `reference.die_heat` and `reference.DieHeatResult`; the two-dimensional Newton solver takes element factors and a starting pressure.
- Chapter 7: link to Chapter 8.

## 0.7.0 — 2026-12-08

- Chapter 7, *How much does shear heating change the flow?*: viscous dissipation and the exact adiabatic rise Δp/(ρc_p); the temperature shift of the viscosity at fixed stress; Brinkman temperature, Nahme number and the fully developed profile; first-order change of the pressure gradient weighted by the flow of each layer; flow and temperature solved together in layers that each carry a fixed share of the flow (von Mises), at fixed throughput; the land and the centre slit from 30 to 1200 kg/h with isothermal and adiabatic walls; the redistribution that heating causes in the β = 0.5 coat-hanger die. Checked against the exact adiabatic energy balance, Brinkman's fully developed profile and by convergence. Executed solutions to the four exercises.
- Package: `thermal.march_coupled` and `thermal.CoupledSlit`.
- Chapter 6: link to Chapter 7.

## 0.6.0 — 2026-12-08

Part II begun.

- Chapter 6, *How fast does a die heat or cool the melt?*: energy balance across the gap and the Graetz coordinate; Lévêque's entrance limit set by the wall shear rate; Graetz eigenvalues and the fully developed Nusselt number (3.770 Newtonian, π²/2 plug flow, 4.064 for the polypropylene melt); finite-volume march with exact flow weights and variable-step BDF2. Checked against the classical Newtonian value, an independent eigenfunction solution and Lévêque's limit. Executed solutions to the four exercises.
- Package: `thermal` (`MeltThermal`, `gap_grid`, `march_gap`, `slit_profile`, `nusselt`, `thomas`), `reference.graetz_series`.
- Chapter 5: link to Chapter 6.

## 0.5.0 — 2026-12-08

Part I complete.

- Chapter 5, *Why does the land smooth the flow?*: linearised disturbance equation $p'_{xx} + n\,p'_{yy} = 0$, transfer factors of a slit for flux and pressure disturbances, closed-form transfer through a preland and a land, the land as a resistance length $(c_p/c_l)L_l$; uniformity indices, the floor of the exit-face velocity index and its quadratic response. Checked against two-dimensional nonlinear solutions of slabs with a stepped gap and against quadrature. Executed solutions to the four exercises.
- Package: `reference.hele_shaw_slab` (rectangular slit with stepped gap and prescribed inflow); the two-dimensional solver is split into a mesh builder and a Newton solver shared by `hele_shaw_die` and `hele_shaw_slab` (results unchanged).
- Chapter 4: link to Chapter 5.

## 0.4.0 — 2026-12-08

- Chapter 4, *How uniform is the exit flow really?*: generalized Hele–Shaw flow in the slit coupled to the manifold, linear finite elements with Newton's method and exit flux from nodal reactions; the coat-hanger design as an exact two-dimensional solution; rounding of the centre corner, $\Delta q/q = -(2\ln 2/\pi)\,cL/p_0$; comparison with the one-dimensional models of Chapters 2 and 3. Checked by mesh convergence, exact mass conservation, the exact linear field and the corner correction. Executed solutions to the four exercises.
- Package: `reference.hele_shaw_die` and `reference.HeleShawResult`.
- Chapter 3: link to Chapter 4.

## 0.3.0 — 2026-12-08

- Chapter 3, *How does a coat-hanger manifold even out the flow?*: condition for uniform flow, constant-wall-stress manifold with closed-form slit-length profile, end of the shaped manifold at R = h, designs for the polypropylene die, forward problem for inclined manifolds of varying radius, throughput sensitivity d ln r/d ln k = n_m − n_s; checked against direct quadrature, an independent adaptive solution and the throughput invariance of a power-law design. Executed solutions to the four exercises.
- Package: `coathanger` (`design_constant_stress`, `ConstantStressDesign`), `tdie.solve_manifold_die` (graded Runge–Kutta grid, one pipe table for all radii), `reference.tdie_ivp` extended to coat-hanger geometry.
- Chapter 2: link to Chapter 3.

## 0.2.0 — 2026-12-08

- Chapter 2, *Why does a T-die fail?*: one-dimensional model of a centre-fed T-die (manifold feeding a slit), exact Newtonian solution, scaling of a power-law die, small-non-uniformity estimate, shooting solution for the polypropylene melt, manifold sizing and throughput dependence; checked against the exact Newtonian solution, an independent adaptive solution without tables and the small-non-uniformity estimate. Executed solutions to the four exercises.
- Package: `channel.FluxTable` (tabulated slit and pipe flow laws), `tdie` (`solve_tdie`, `tdie_newtonian`), `reference.tdie_ivp`; `reference.DuctResult.q_centre`.
- Chapter 1: link to Chapter 2.

## 0.1.0 — 2026-12-08

First release, Part I begun.

- Chapter 1, *How much pressure does it take to push a sheet?*: slit and pipe flow of a shear-thinning melt (Rabinowitsch form, power law in closed form, Carreau–Yasuda by quadrature), land pressure drop of a polypropylene sheet die, limits of a fitted power law, side-wall correction checked against a finite-volume duct solution and the exact Newtonian series. Executed solutions to the four exercises.
- Package `sheetdie` 0.1.0: `rheology` (power law, Carreau–Yasuda with temperature shift), `channel` (slit and pipe flow for any melt model), `plotting`, `reference.duct_flow`.
- Tests, continuous integration and the Jupyter Book configuration.
