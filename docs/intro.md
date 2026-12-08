# Coat-Hanger Sheet Dies — Learning by Computing

Plastic sheet and film are made by pushing a polymer melt through a flat die: a slot about a metre wide and a millimetre or two high, fed by a channel that spreads the melt across the width. The die must deliver the same flow at every point of the slot, at the right temperature and with as little pressure as possible. This book shows how to compute what a die does and how to design one, one question per chapter.

Every chapter is an executed Jupyter notebook. It sets one engineering question, builds one model that answers it, derives the model in full and checks it against something independent: an exact solution, a converged series or a more complete numerical solution. The numbers in the text are the numbers the notebook prints. A small Python package, `sheetdie`, holds the functions that the chapters build, so that later chapters can reuse them.

## How to read the book

The chapters build on one another and reuse the same example: a polypropylene sheet 1 m wide produced at 300 kg/h through a land with a 1.5 mm gap. The melt parameters are **assumed**, typical of an extrusion grade, and are stated where they are used.

- **Part I, Distributing the flow:** slit and pipe flow of a shear-thinning melt, why a simple T-die fails, how a coat-hanger manifold evens out the flow, and how uniform the exit flow really is.
- **Part II, Heat:** heat transfer in a thin gap, heating of the melt by its own shearing, and when a gap-averaged temperature is enough.
- **Part III, Design:** designing for more than one operating point, and a closing project on a laboratory die.

Each chapter ends with four exercises. The solutions are executed notebooks too.

## Chapters

1. [How much pressure does it take to push a sheet?](../notebooks/part1_distribution/01_pressure.ipynb)
2. [Why does a T-die fail?](../notebooks/part1_distribution/02_tdie.ipynb)
3. [How does a coat-hanger manifold even out the flow?](../notebooks/part1_distribution/03_coathanger.ipynb)
4. [How uniform is the exit flow really?](../notebooks/part1_distribution/04_hele_shaw.ipynb)
5. [Why does the land smooth the flow?](../notebooks/part1_distribution/05_land.ipynb)
6. [How fast does a die heat or cool the melt?](../notebooks/part2_heat/06_graetz.ipynb)
7. [How much does shear heating change the flow?](../notebooks/part2_heat/07_shear_heating.ipynb)
8. [Is a gap-averaged temperature enough?](../notebooks/part2_heat/08_averaged.ipynb)
9. [Can one die serve several throughputs?](../notebooks/part3_design/09_throughputs.ipynb)
10. [Project: testing a laboratory die](../notebooks/part3_design/10_lab_die.ipynb)

See also the [notation](notation.md) and the [references](references.md).
