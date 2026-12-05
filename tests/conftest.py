import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "submission", ROOT / "src", ROOT / "tools", ROOT):
    sys.path.insert(0, str(p))

from make_big_album import COLUMNS, make_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def pipeline():
    from solution_pipeline import SolutionPipeline
    return SolutionPipeline()


@pytest.fixture()
def album():
    return make_synthetic(300, seed=11)[COLUMNS]
