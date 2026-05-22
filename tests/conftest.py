from __future__ import annotations

import sys
from pathlib import Path

import pytest

from full_connect_mlp.utils import set_global_seed


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _seed_everything() -> None:
    set_global_seed(42)
