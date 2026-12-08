"""Copy one figure per chapter out of the executed notebooks into docs/images/ for the README.

The images are taken from the notebook outputs as they are; nothing is redrawn.
Run from the repository root:  python scripts/make_gallery.py
"""
import base64
import pathlib

import nbformat

ROOT = pathlib.Path(__file__).resolve().parents[1]
# (notebook, index of the figure within the notebook counted from 1, output name)
GALLERY = [
    ("notebooks/part1_distribution/01_pressure.ipynb", 1, "ch01_flow_curve.png"),
    ("notebooks/part1_distribution/01_pressure.ipynb", 3, "checks_ch01.png"),
    ("notebooks/part1_distribution/02_tdie.ipynb", 1, "ch02_tdie_distribution.png"),
    ("notebooks/part1_distribution/02_tdie.ipynb", 2, "ch02_manifold_size.png"),
    ("notebooks/part1_distribution/03_coathanger.ipynb", 1, "ch03_coathanger_designs.png"),
    ("notebooks/part1_distribution/03_coathanger.ipynb", 2, "ch03_robustness.png"),
    ("notebooks/part1_distribution/03_coathanger.ipynb", 3, "checks_ch03.png"),
    ("notebooks/part1_distribution/04_hele_shaw.ipynb", 1, "ch04_pressure_fields.png"),
    ("notebooks/part1_distribution/04_hele_shaw.ipynb", 2, "ch04_2d_vs_1d.png"),
    ("notebooks/part1_distribution/05_land.ipynb", 1, "ch05_transfer.png"),
    ("notebooks/part1_distribution/05_land.ipynb", 2, "ch05_indices.png"),
    ("notebooks/part2_heat/06_graetz.ipynb", 1, "ch06_temperature.png"),
    ("notebooks/part2_heat/06_graetz.ipynb", 2, "ch06_nusselt.png"),
    ("notebooks/part2_heat/07_shear_heating.ipynb", 1, "ch07_land_heating.png"),
    ("notebooks/part2_heat/07_shear_heating.ipynb", 2, "ch07_redistribution.png"),
    ("notebooks/part2_heat/08_averaged.ipynb", 1, "ch08_single_slit.png"),
    ("notebooks/part2_heat/08_averaged.ipynb", 2, "ch08_whole_die.png"),
    ("notebooks/part3_design/09_throughputs.ipynb", 1, "ch09_drift.png"),
    ("notebooks/part3_design/09_throughputs.ipynb", 2, "ch09_design_and_control.png"),
    ("notebooks/part3_design/10_lab_die.ipynb", 1, "ch10_pressure_and_temperature.png"),
    ("notebooks/part3_design/10_lab_die.ipynb", 2, "ch10_distribution.png"),
]


def figures(path):
    nb = nbformat.read(ROOT / path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if "image/png" in data:
                yield base64.b64decode(data["image/png"])


def main():
    out_dir = ROOT / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    for nb_path, k, name in GALLERY:
        figs = list(figures(nb_path))
        (out_dir / name).write_bytes(figs[k - 1])
        print(f"{name}: figure {k} of {nb_path}")


if __name__ == "__main__":
    main()
