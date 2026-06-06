"""Guardrails for manuscript-adjacent project text."""

from pathlib import Path

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_readme_no_longer_contains_retired_case_study_numbers():
    readme = (PACKAGE_ROOT / "README.md").read_text()
    retired = [
        "23k+ entities",
        "33k+ relationships",
        "953 identified",
        "16 of 19 benchmark OA drugs recovered (84.2%)",
        "Kartogenin ranked top candidate connecting to 31",
        "DHA, abietic acid, and cordycepin",
    ]
    for phrase in retired:
        assert phrase not in readme


def test_cover_letter_no_longer_contains_retired_case_study_numbers():
    cover_letter_path = PROJECT_ROOT / "manuscript" / "cover_letter.tex"
    if not cover_letter_path.exists():
        pytest.skip("manuscript sources are not included in software-only distributions")
    cover_letter = cover_letter_path.read_text()
    retired = [
        "23,041 entities and 33,235 relationships",
        "953 OA-associated genes",
        "84.2\\% recovery rate",
        "ADAMTS14 (aggrecanase family), CD38 (NAD metabolism), and GLIS3",
    ]
    for phrase in retired:
        assert phrase not in cover_letter
