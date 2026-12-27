"""Every test that the theory document cites must exist."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cited_tests_exist():
    defined = set()
    for path in (ROOT / "tests").glob("test_*.py"):
        defined |= set(re.findall(r"def (test_\w+)", path.read_text(encoding="utf-8")))
        defined.add(path.stem)
    text = (ROOT / "docs" / "THEORY.md").read_text(encoding="utf-8")
    missing = set()
    for name, star in re.findall(r"\b(test_\w+)(\*?)", text):
        found = any(d.startswith(name) for d in defined) if star else name in defined
        if not found:
            missing.add(name + star)
    assert not missing, f"docs/THEORY.md cites tests that do not exist: {sorted(missing)}"
