<div align="center">

# Coat-Hanger Sheet Dies — Learning by Computing

**Compute how a flat sheet die spreads, heats and shapes a polymer melt, one question per chapter, with every model checked against an independent solution.**

[![tests](https://github.com/ktwyw/sheet-die-design/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/sheet-die-design/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/sheet-die-design/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/sheet-die-design)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![notebooks](https://img.shields.io/badge/executed%20notebooks-20-orange)](notebooks)
[![code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)

<img src="docs/images/coathanger_morph.gif" width="820" alt="2D Hele-Shaw pressure field and exit flow uniformity as a flat T-die morphs into a constant-wall-stress coat-hanger die">

*Part I in motion (Chapters 2–4): morphing a 1 m polypropylene T-die into a constant-wall-stress coat-hanger die at 300 kg/h (2D nonlinear Hele–Shaw finite elements). As the manifold tapers and arches upstream, the isobars straighten horizontally and the maximum exit-flow error drops from 104 % to 0.2 % (`scripts/make_animations.py`).*

</div>

A coat-hanger die turns the round melt stream from an extruder into a sheet a metre wide and a millimetre thick. Whether the sheet comes out even depends on how the die spreads a shear-thinning melt across its width, how the melt heats itself by shearing, and how the channels are shaped. This book answers those questions by computing them in executed Jupyter notebooks, on top of a small Python package, `sheetdie`, whose core needs only NumPy.

## Start in 60 seconds

```bash
git clone https://github.com/ktwyw/sheet-die-design.git
cd sheet-die-design
pip install -e ".[book]"
jupyter lab notebooks/part1_distribution/01_pressure.ipynb
```

Or read the executed notebooks on the [book site](https://ktwyw.github.io/sheet-die-design).

## Status

All ten chapters are complete and checked, with executed solutions to all forty exercises (release 1.0.0).

## Why this book?

Die design is usually taught from finished formulas. The formulas hide what they assume: a power law fitted at one shear rate, an infinitely wide slot, a single temperature across the gap. Here every chapter derives its model in full, computes it for one running example (a polypropylene sheet, 1 m wide, 300 kg/h) and then checks it against a calculation that keeps what the model leaves out. The checks show where a model holds, by how much it errs and where it fails.

## What the checks show

<img src="docs/images/checks_ch01.png" width="720" alt="Side-wall correction and convergence checks of Chapter 1">

| Check | Model | Reference | Agreement |
|---|---|---|---|
| Ch. 1: slit flow rate | Simpson quadrature of the Rabinowitsch integral | closed-form power-law result | $7\times10^{-10}$ with 161 points; fourth order |
| Ch. 1: duct solver | finite-volume solution with side walls | exact Newtonian series | $8.1\times10^{-5}$ at 80 cells across the half gap; second order |
| Ch. 1: side walls | infinite slit | finite-volume duct, power-law melt | flow deficit $1.30\,h/W$; 0.19 % for the die slot |
| Ch. 1: fitted power law | tangent at the wall shear rate | Carreau–Yasuda by quadrature | 0.5 % at 300 kg/h; 9.6 % at 30 kg/h |
| Ch. 2: T-die integration | Runge–Kutta shooting | exact Newtonian solution | $3.5\times10^{-11}$ at 100 steps; fourth order |
| Ch. 2: T-die, polypropylene | shooting with tabulated flow laws | adaptive DOP853 solution without tables | $5.2\times10^{-6}$ at 2000 table points; second order in the table spacing |
| Ch. 2: small non-uniformity | $\Delta p_m/(n_s\Delta p_s)$, Eq. (2.10) | full T-die solution | 16 % at a 20 % deficit; 0.12 % at 0.17 % |
| Ch. 3: coat-hanger profile | closed form, Eq. (3.8) | adaptive quadrature of the slope | $10^{-15}$ to $10^{-14}$ |
| Ch. 3: coat-hanger forward problem | graded Runge–Kutta shooting with tables | adaptive DOP853 solution without tables | $4.4\times10^{-5}$ at 400 steps; second order (kink at $y_c$) |
| Ch. 3: power-law design | prediction $d\ln r/d\ln k = 0$ | same die at 30, 300 and 1200 kg/h | identical to $1.2\times10^{-14}$ |
| Ch. 4: two-dimensional slit flow | linear finite elements, Newton | mesh refinement | second order; mass conserved to $10^{-15}$ |
| Ch. 4: coat-hanger at its design point | finite elements | exact solution $p = G_s x$, Eq. (4.8) | $8.6\times10^{-6}$ of the centre pressure |
| Ch. 4: Newtonian T-dies, 2D vs 1D | finite elements | corner correction, Eq. (4.11) | 2.3 % at $\kappa L = 0.046$; 0.6 % at 0.023 |
| Ch. 5: transfer through a land | linear theory, Eq. (5.4) | 2D nonlinear finite elements | $2.6\times10^{-3}$ relative, $T_q$ from 0.96 to 0.04 |
| Ch. 5: transfer through preland and land | closed form, Eq. (5.6) | 2D nonlinear finite elements | $1.3\times10^{-2}$ relative, down to $T_q = 3\times10^{-5}$ |
| Ch. 5: velocity-index floor | closed form, Eq. (5.10) | quadrature | $10^{-11}$ |
| Ch. 6: fully developed Nusselt number | finite-volume march, BDF2 | classical Newtonian value 3.7704 | 3.77035; second order in cells and steps |
| Ch. 6: Graetz problem | finite-volume march | eigenfunction series by shooting | $3\times10^{-6}$ for $0.01 \le \zeta \le 1$ |
| Ch. 6: entrance region | finite-volume march | Lévêque's similarity solution | within 1 % for $\zeta \le 3\times10^{-4}$ |
| Ch. 7: energy balance | coupled march in equal-flux layers | exact adiabatic rise $\Delta p/\rho c_p$, Eq. (7.3) | $10^{-5}$ of the rise |
| Ch. 7: viscous heating | coupled march, $\alpha = 0$ | Brinkman's fully developed profile, Eq. (7.6) | $7\times10^{-5}$ with 160 layers; second order |
| Ch. 7: coupling | first-order estimate, Eq. (7.7) | coupled march | 0.1–1.2 % of the pressure correction in the land |
| Ch. 8: 2D temperature march | semi-Lagrangian march along streamlines | 1D marches on straight streamlines | 0.006 K (averaged), 0.014 K (resolved) with 41 rows; first order |
| Ch. 8: whole-die energy balance | coupled 2D flow and temperature | adiabatic rise $p_{\rm in}/\rho c_p$ | $1.2\times10^{-4}$ (averaged), $5.2\times10^{-4}$ (resolved) |
| Ch. 8: die run hard | `reference.die_heat` | separate research code (unpublished study) | $\phi_q$ within 0.0008 |
| Ch. 9: throughput response | linear theory, Eq. (9.2) | full 1D solution | $5\times10^{-4}$ between 150 and 1200 kg/h; second order in $\ln k$ |
| Ch. 9: robust design | 1D die model | 2D Hele–Shaw solution | $\sigma_q$ 0.021/0.023 against 0.020/0.020 |
| Ch. 10: land in series | 2D die with a land of its own gap | 1D slit laws | $4\times10^{-5}$ |
| Ch. 10: laboratory die | reconstructed die, one fitted land gap | measured pressures, temperatures and strip weights (Arpin et al. 1994) | pressure rms 2.4–3.7 %; $U$ 0.86 against 0.89 (HDPE), 0.965 against 0.966 (LLDPE) at low flow |

## Physics in motion

<p align="center">
<img src="docs/images/shear_heating.gif" width="820" alt="Coupled 2D shear heating across the slit gap showing twin hot near-wall layers compared with a gap-averaged temperature">
</p>

*Part II (Chapters 6–8): coupled von Mises shear-heating march along the 81 mm centre slit at 1200 kg/h (steel walls, Bi = 5.2, inlet 230 °C). Twin hot layers ignite near both walls (peaking at 238.6 °C) while the core stays at 230 °C — structure a gap-averaged temperature misses (`scripts/make_animations.py`).*

<p align="center">
<img src="docs/images/die_thermal_control.gif" width="820" alt="Whole-die 2D coupled temperature field and exit flow balance tilting from edge-heavy to centre-heavy as die wall temperature sweeps from 205 to 250 °C">
</p>

*Part III (Chapters 8–9): whole-die 2D coupled flow and gap-resolved temperature at 600 kg/h (Bi = 5.2) as the die wall temperature sweeps from 205 °C to 250 °C. Cooling the walls below the 230 °C melt inlet cancels shear heating in the longer centre path, tilting the exit flow from edge-heavy through balanced to centre-heavy (`scripts/make_animations.py`).*

## Gallery

| | |
|---|---|
| <img src="docs/images/ch01_flow_curve.png" width="400" alt="Chapter 1: flow curve and velocity profiles"> | <img src="docs/images/ch02_tdie_distribution.png" width="400" alt="Chapter 2: flow from T-dies with 10, 20 and 40 mm manifolds"> |
| Ch. 1: flow curve and velocity profiles | Ch. 2: flow from T-dies with 10, 20 and 40 mm manifolds |
| <img src="docs/images/ch02_manifold_size.png" width="400" alt="Chapter 2: how large the manifold must be"> | <img src="docs/images/ch03_coathanger_designs.png" width="400" alt="Chapter 3: coat-hanger dies with constant manifold wall stress"> |
| Ch. 2: how large the manifold must be | Ch. 3: coat-hanger dies with constant manifold wall stress |
| <img src="docs/images/ch03_robustness.png" width="400" alt="Chapter 3: a design point is not an operating range"> | <img src="docs/images/checks_ch03.png" width="400" alt="Chapter 3: verification checks"> |
| Ch. 3: a design point is not an operating range | Ch. 3: checks |
| <img src="docs/images/ch04_pressure_fields.png" width="400" alt="Chapter 4: pressure and flow direction in the slit"> | <img src="docs/images/ch04_2d_vs_1d.png" width="400" alt="Chapter 4: two-dimensional against one-dimensional exit flow"> |
| Ch. 4: pressure and flow direction in the slit | Ch. 4: two-dimensional against one-dimensional exit flow |
| <img src="docs/images/ch05_transfer.png" width="400" alt="Chapter 5: how a land and a preland filter disturbances"> | <img src="docs/images/ch05_indices.png" width="400" alt="Chapter 5: four ways to measure uniformity"> |
| Ch. 5: how a land and a preland filter disturbances | Ch. 5: four ways to measure uniformity |
| <img src="docs/images/ch06_temperature.png" width="400" alt="Chapter 6: how slowly a die cools its melt"> | <img src="docs/images/ch06_nusselt.png" width="400" alt="Chapter 6: Nusselt numbers of a shear-thinning melt"> |
| Ch. 6: how slowly a die cools its melt | Ch. 6: Nusselt numbers of a shear-thinning melt |
| <img src="docs/images/ch07_land_heating.png" width="400" alt="Chapter 7: shear heating in the land"> | <img src="docs/images/ch07_redistribution.png" width="400" alt="Chapter 7: heating with throughput and flow redistribution"> |
| Ch. 7: shear heating in the land | Ch. 7: heating with throughput, and the flow it moves to the centre |
| <img src="docs/images/ch08_single_slit.png" width="400" alt="Chapter 8: where the averaged temperature goes wrong"> | <img src="docs/images/ch08_whole_die.png" width="400" alt="Chapter 8: averaged against resolved temperature in the whole die"> |
| Ch. 8: where the averaged temperature goes wrong | Ch. 8: averaged against resolved temperature in the whole die |
| <img src="docs/images/ch09_drift.png" width="400" alt="Chapter 9: how the distribution drifts with throughput"> | <img src="docs/images/ch09_design_and_control.png" width="400" alt="Chapter 9: choosing the design and die temperature control"> |
| Ch. 9: how the distribution drifts with throughput | Ch. 9: choosing the design, and the die temperature as a control |
| <img src="docs/images/ch10_pressure_and_temperature.png" width="400" alt="Chapter 10: inferring a missing dimension of a laboratory die"> | <img src="docs/images/ch10_distribution.png" width="400" alt="Chapter 10: predicted against measured flow distribution"> |
| Ch. 10: inferring a missing dimension of a laboratory die | Ch. 10: predicted against measured distribution |

## Installation

Python 3.10 or later.

```bash
pip install -e .            # the package alone (NumPy)
pip install -e ".[book]"    # plus SciPy, Matplotlib and Jupyter for the notebooks
pip install -e ".[test]"    # plus pytest for the tests
pytest -q
```

## Quick start

```python
from sheetdie import CarreauYasuda, slit_gradient

pp = CarreauYasuda(eta0=3000.0, lam=0.5, n=0.35, a=0.7)   # assumed polypropylene at 230 °C
q = 300 / 3600 / 750                                      # 300 kg/h on a 1 m sheet, melt 750 kg/m3
G = slit_gradient(q, h=1.5e-3, fluid=pp)                  # pressure gradient in the land [Pa/m]
print(f"land pressure drop over 30 mm: {G * 0.030 / 1e5:.2f} bar")   # 15.81 bar
```

## What's inside

**Part I — Distributing the flow**

| Chapter | Topics | Checked against |
|---|---|---|
| [1. How much pressure does it take to push a sheet?](notebooks/part1_distribution/01_pressure.ipynb) | Rabinowitsch integral for slit and pipe; power law in closed form; Carreau–Yasuda melt; local power law; land pressure drop; side walls | closed-form quadrature; finite-volume duct solver; exact Newtonian series |
| [2. Why does a T-die fail?](notebooks/part1_distribution/02_tdie.ipynb) | manifold and slit model; exact Newtonian solution; power-law scaling; small-non-uniformity estimate; shooting; manifold sizing; throughput dependence | exact Newtonian solution; independent adaptive solution; small-non-uniformity limit |
| [3. How does a coat-hanger manifold even out the flow?](notebooks/part1_distribution/03_coathanger.ipynb) | condition for uniform flow; constant-wall-stress manifold; closed-form slit profile; end of the shaped manifold; forward problem; sensitivity to throughput, melt and temperature | direct quadrature; independent adaptive solution; power-law invariance |
| [4. How uniform is the exit flow really?](notebooks/part1_distribution/04_hele_shaw.ipynb) | generalized Hele–Shaw flow; finite elements and Newton's method; exit flux from reactions; exact design solution; corner rounding at the inlet; 2D against 1D | mesh refinement; exact mass balance; exact linear field; corner correction |
| [5. Why does the land smooth the flow?](notebooks/part1_distribution/05_land.ipynb) | linearised disturbances; transfer factors of a slit; preland and land; uniformity indices; floor of the velocity index | 2D nonlinear slabs with a stepped gap; quadrature |

**Part II — Heat**

| Chapter | Topics | Checked against |
|---|---|---|
| [6. How fast does a die heat or cool the melt?](notebooks/part2_heat/06_graetz.ipynb) | energy balance across the gap; Graetz coordinate; Lévêque entrance limit; Graetz eigenvalues; Nusselt numbers of shear-thinning melts; finite volumes with BDF2 | classical Nusselt number; eigenfunction series; Lévêque limit |
| [7. How much does shear heating change the flow?](notebooks/part2_heat/07_shear_heating.ipynb) | viscous dissipation; adiabatic temperature rise; temperature shift of the viscosity; Brinkman temperature and Nahme number; layers that follow the flow (von Mises); flow and temperature solved together; redistribution in a coat-hanger die | exact adiabatic energy balance; Brinkman's fully developed profile; convergence |
| [8. Is a gap-averaged temperature enough?](notebooks/part2_heat/08_averaged.ipynb) | gap-averaged and gap-resolved temperature; wall weighting of the flow; whole die in 2D with flow and temperature coupled; die temperature as a control; a die run hard (unpublished comparison) | 1D marches on straight streamlines; energy balance of the whole die; mesh and layer convergence; separate research code |

**Part III — Design**

| Chapter | Topics | Checked against |
|---|---|---|
| [9. Can one die serve several throughputs?](notebooks/part3_design/09_throughputs.ipynb) | mismatch of manifold and slit indices; linear theory of the throughput error; manifold self-correction; design throughput and wall-stress ratio for a range; die temperature as a control | full 1D solution; 2D Hele–Shaw solution; mesh refinement |
| [10. Project: testing a laboratory die](notebooks/part3_design/10_lab_die.ipynb) | reconstructing a die from a drawing; inferring a missing dimension from pressure data; Carreau melts with two Arrhenius shifts; predicting strip weights and the McKelvey–Ito index; testing lips that open under pressure | published measurements (Arpin et al. 1994); 1D slit laws; mesh refinement |

Solutions: [Chapter 1](solutions/part1_distribution/01_solutions.ipynb) · [Chapter 2](solutions/part1_distribution/02_solutions.ipynb) · [Chapter 3](solutions/part1_distribution/03_solutions.ipynb) · [Chapter 4](solutions/part1_distribution/04_solutions.ipynb) · [Chapter 5](solutions/part1_distribution/05_solutions.ipynb) · [Chapter 6](solutions/part2_heat/06_solutions.ipynb) · [Chapter 7](solutions/part2_heat/07_solutions.ipynb) · [Chapter 8](solutions/part2_heat/08_solutions.ipynb) · [Chapter 9](solutions/part3_design/09_solutions.ipynb) · [Chapter 10](solutions/part3_design/10_solutions.ipynb).

## The package

| Module | Purpose |
|---|---|
| `sheetdie.rheology` | power-law and Carreau–Yasuda melts with a temperature shift; Carreau melts with two Arrhenius shifts (`CarreauArrhenius`); inverse flow curve by Newton's method |
| `sheetdie.channel` | flow rate, pressure gradient and velocity in a slit and a pipe, for any melt model; tabulated flow laws (`FluxTable`) |
| `sheetdie.tdie` | flow distribution of a centre-fed T-die by shooting; exact Newtonian solution; general manifold die with varying radius and slit length |
| `sheetdie.coathanger` | coat-hanger design with constant manifold wall stress, closed-form slit profile; linear theory of the response to throughput (`throughput_response`) |
| `sheetdie.thermal` | temperature across the gap marched along the flow (finite volumes, BDF2); Nusselt numbers; flow and temperature solved together with viscous heating, in layers that follow the flow (`march_coupled`); gap-averaged temperature (`march_averaged`) |
| `sheetdie.reference` | more complete solutions (SciPy): finite-volume flow in a rectangular duct; adaptive T-die and coat-hanger solution without tables; two-dimensional slit flow coupled to the manifold, and through slabs with a stepped gap (finite elements); flow and temperature of the whole die, gap-averaged or gap-resolved, with an optional land of its own gap (`die_heat`); Graetz eigenfunction series |
| `sheetdie.plotting` | figure style: boxed axes, inward ticks, panel labels, and a 14-stop diverging colormap adapted from Josey et al., *Nature* 636, 635–639 (2024) |

## Repository layout

```
sheetdie/                    the Python package
notebooks/part1_distribution/, part2_heat/, part3_design/  executed chapter notebooks
solutions/part1_distribution/, part2_heat/, part3_design/  executed solutions
tests/                       pytest tests
docs/                        introduction, notation, references, images
scripts/                     README gallery and physics animations
.github/workflows/           tests and book deployment
myst.yml                     Jupyter Book 2 configuration
```

## Suggested references

- R. B. Bird, R. C. Armstrong and O. Hassager, *Dynamics of Polymeric Liquids, Vol. 1: Fluid Mechanics*, 2nd edn (Wiley, 1987).
- Z. Tadmor and C. G. Gogos, *Principles of Polymer Processing*, 2nd edn (Wiley, 2006).

The original papers are listed in each chapter and in [docs/references.md](docs/references.md).

## Companion books

Other *Learning by Computing* books by the same author are on [github.com/ktwyw](https://github.com/ktwyw), among them [Dynamics of Polymeric Liquids](https://github.com/ktwyw/dpl), [Engineering Transport](https://github.com/ktwyw/engtransport) and [Onsager Variational Methods](https://github.com/ktwyw/onsager-variational-methods).

## Scope and limitations

- **Chapter 1.** Steady, fully developed, inelastic flow with no slip at the wall; the melt parameters are assumed, not fitted to a resin. Entrance losses, wall slip and extrudate swell are left out.
- **Chapter 2.** One-dimensional lubrication model: sideways flow in the slit is neglected and the manifold is treated as a pipe in fully developed flow, which fails within a few radii of the inlet and the closed ends; isothermal melt.
- **Chapter 3.** Same lubrication model with a round manifold; sideways flow in a slit of varying length is neglected (tested in Chapter 4); the uncompensated edge strip is modelled crudely; isothermal melt.
- **Chapter 4.** Lubrication (Hele–Shaw) flow in a slit of constant gap, fully developed everywhere; fails within a few gap heights of the manifold, exit, side wall and abrupt changes; manifold still one-dimensional; inelastic, isothermal melt.
- **Chapter 5.** Linear theory about a straight, uniform base flow (tested to ±20 % disturbances); abrupt step between preland and land; uniformity indices are definitions.
- **Chapter 6.** Flow taken as given and properties independent of temperature; no viscous heating; axial conduction neglected (Pe ≈ 500); isothermal or Robin wall; assumed thermal properties.
- **Chapter 7.** Single slits with a uniform inlet temperature; viscosity shifted by an assumed constant temperature coefficient; pressure dependence of the viscosity and temperature dependence of the thermal properties neglected; isothermal, Robin and adiabatic walls bracket a real die.
- **Chapter 8.** Lubrication flow in the slit; one mixing-cup temperature in the manifold with an assumed Nusselt number; melt of uniform temperature entering every slit path; one wall temperature for the whole die; first-order march along streamlines; the die run hard uses assumed conditions from an unpublished study.
- **Chapter 9.** Linear theory for constant-stress dies; design scan with the 1D model (pessimistic at the edge strip); temperature control with walls held exactly at the set temperature, no thermal transients of the die body; one melt.
- **Chapter 10.** Data read from printed figures; screw-speed mapping and melt thermal properties assumed; geometry from a schematic, with the land gap inferred; inlet port, side corners and the land–preland junction not resolved; the fall of uniformity with throughput is left unexplained.

## Roadmap

All three parts (ten chapters and forty worked exercises) are complete. Planned additions:

- Residence time and stagnation in the manifold.
- Elastic deflection of the die body coupled to the flow.
- Comparison with measurements of the lip gap and the wall temperature of a laboratory die, which
  Chapter 10 shows are needed.

Corrections and suggestions are welcome through the
[issue tracker](https://github.com/ktwyw/sheet-die-design/issues).

## Author

**Yanwei Wang**, Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev
University, Astana, Kazakhstan · yanwei.wang@nu.edu.kz ·
[GitHub @ktwyw](https://github.com/ktwyw) ·
[ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

## Citing

To cite this book or the `sheetdie` package, use the **Cite this repository** button on this page
(from [`CITATION.cff`](CITATION.cff)), or:

```bibtex
@software{Wang2026sheetdie,
  author  = {Wang, Yanwei},
  title   = {{Coat-Hanger Sheet Dies} --- Learning by Computing},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/ktwyw/sheet-die-design}
}
```

## License

- Code (`sheetdie/`, `tests/`, `scripts/` and the code cells of the notebooks): [MIT](LICENSE).
- Text, figures and notebook outputs: [CC BY 4.0](DATA_LICENSE.md). The measurements used in
  Chapter 10 come from Arpin, Lafleur and Sanschagrin (1994) and remain theirs; see
  [DATA_LICENSE.md](DATA_LICENSE.md).
