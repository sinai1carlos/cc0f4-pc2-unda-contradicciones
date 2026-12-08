"""Las pruebas validan el software sin descargar modelos (modo de validación de la PC3)."""
import os
import sys
from pathlib import Path

os.environ["CC0F4_RUN_REAL_LLM"] = "0"
os.environ["CC0F4_RUN_REAL_RETRIEVAL"] = "0"
os.environ["CC0F4_RUN_REAL_RERANKER"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pc3" / "src"))
sys.path.insert(0, str(ROOT / "pc4" / "src"))
sys.path.insert(0, str(ROOT / "pc5" / "src"))

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def setup():
    import experiments
    return experiments.Setup()
