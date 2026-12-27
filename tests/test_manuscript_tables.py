"""The manuscript's tables against the tables the producers write (RC10).

``manuscript_tables/`` holds the tables exactly as the submitted manuscript inputs them. Several were
edited by hand after generation: captions, approximate signs, and, after the window option and the
diagonal-floor scenario were removed (paper rounds 81-82), only the band columns were kept (round 127 added the 7.8-9.3 um column to the robustness table again). The
producers in ``reproduce/`` still write every configuration to ``tables/``.

This test checks, for each table that has a producer, that every number of the manuscript table body
occurs in the generated table body in the same order (the manuscript table is a numeric subsequence of
the generated one). Tokens that are labels rather than results (band edges in row text) are skipped.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ["ace_residual_floors", "altitude_scan", "element_closure", "element_width_scan",
             "mass_density_conversion", "optical_constants_provenance", "radiometric_budget",
             "robust_summary", "sage3_level2_errors"]
LABELS = {"element_closure": {"7.8", "9.3"}, "robust_summary": {"7.8", "9.3"}}
NUM = re.compile(r"(?<![A-Za-z{\\])\d+(?:\.\d+)?(?:\\times10\^\{?-?\d+\}?)?")


def numbers(path):
    lines = [l for l in path.read_text().split("\n") if not l.lstrip().startswith("%")]
    text = "\n".join(lines)
    for macro in ("\\approx", "\\simeq", "\\sim"):
        text = text.replace(macro, " ")
    text = re.sub(r"\\cmidrule\([^)]*\)\{[^}]*\}|\\multicolumn\{\d+\}|\\begin\{tabular\}\{[^}]*\}", " ", text)
    i = text.find("\\toprule")
    return NUM.findall(text[i:] if i >= 0 else text)


@pytest.mark.parametrize("name", GENERATED)
def test_manuscript_table_is_numeric_subsequence(name):
    man = [x for x in numbers(ROOT / "manuscript_tables" / f"{name}.tex") if x not in LABELS.get(name, set())]
    gen = iter(numbers(ROOT / "tables" / f"{name}.tex"))
    missing = [x for x in man if not any(x == y for y in gen)]
    assert not missing, f"{name}: manuscript numbers not found in order in tables/{name}.tex: {missing[:10]}"


def test_manuscript_tables_carry_no_markers():
    for path in (ROOT / "manuscript_tables").glob("*.tex"):
        text = path.read_text()
        assert not re.search(r"\\[A-Za-z]+Text(Out)?\{", text) and "\\Doron" not in text, path.name
