"""Integrity checks on the stored executed notebooks, myst.yml TOC and README gallery."""
import ast
import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(
    list((ROOT / "notebooks").rglob("*.ipynb"))
    + list((ROOT / "solutions").rglob("*.ipynb"))
)


def _cell_source(cell):
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def test_expected_notebook_count():
    assert len(NOTEBOOKS) == 20


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_notebook_executed_clean_and_captioned(nb_path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert code_cells, f"{nb_path.name} has no code cells"

    for idx, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        src = _cell_source(cell)
        assert cell.get("execution_count") is not None, f"{nb_path.name} cell {idx} is unexecuted"
        ast.parse(src, filename=f"{nb_path.name}:cell{idx}")

        has_image = False
        for out in cell.get("outputs", []):
            otype = out.get("output_type")
            assert otype != "error", f"{nb_path.name} cell {idx} has error output: {out.get('ename')}"
            if otype == "stream":
                assert out.get("name") != "stderr", f"{nb_path.name} cell {idx} has stderr output"
            if "image/png" in out.get("data", {}):
                has_image = True

        if has_image:
            assert idx + 1 < len(cells) and cells[idx + 1]["cell_type"] == "markdown", (
                f"{nb_path.name} cell {idx} produces a figure without a following markdown caption"
            )
            caption = _cell_source(cells[idx + 1]).lstrip()
            assert caption.startswith("**Figure"), (
                f"{nb_path.name} cell {idx + 1} does not start with a **Figure ...** caption"
            )


def test_myst_toc_covers_all_notebooks():
    myst_text = (ROOT / "myst.yml").read_text(encoding="utf-8")
    toc_files = set(re.findall(r"file:\s*(\S+)", myst_text))
    nb_rels = {p.relative_to(ROOT).as_posix() for p in NOTEBOOKS}
    assert nb_rels <= toc_files
    for rel in toc_files:
        assert (ROOT / rel).exists(), f"myst.yml TOC entry missing on disk: {rel}"


def test_gallery_script_and_readme_images_in_sync():
    images_dir = {p.name for p in (ROOT / "docs" / "images").glob("*.png")}
    gallery_py = (ROOT / "scripts" / "make_gallery.py").read_text(encoding="utf-8")
    gallery_imgs = set(re.findall(r'"([^"]+\.png)"', gallery_py))
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_imgs = set(re.findall(r'docs/images/([^"\')\s]+\.png)', readme_text))

    assert images_dir == gallery_imgs
    assert images_dir == readme_imgs
    img_tags = re.findall(r"<img\b[^>]*>", readme_text)
    assert img_tags and all("alt=" in tag for tag in img_tags)


def test_readme_and_intro_animations_exist_and_are_valid_gif():
    img_dir = ROOT / "docs" / "images"
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    intro_text = (ROOT / "docs" / "intro.md").read_text(encoding="utf-8")
    expected = ("coathanger_morph.gif", "shear_heating.gif", "die_thermal_control.gif")
    for name in expected:
        p = img_dir / name
        assert p.is_file(), f"missing animation {name}"
        header = p.read_bytes()[:6]
        assert header in (b"GIF87a", b"GIF89a"), f"{name} is not a valid GIF"
        assert p.stat().st_size > 100_000, f"{name} looks unexpectedly tiny ({p.stat().st_size} bytes)"
        assert f"docs/images/{name}" in readme_text
        assert f"images/{name}" in intro_text
