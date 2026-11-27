from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# LangSmith: tests are off by default. Every test run would otherwise spend the
# monthly trace quota of the real project. Opt in for one run with
# SELLEROPS_TEST_TRACING=1 pytest; traces then go to their own project so they
# never mix with real agent/eval traces. Load .env first so the opt-in can
# be set there too (a shell value wins: override=False).
TEST_LANGSMITH_PROJECT = "unit-test-sellerops"
load_dotenv(REPO_ROOT / ".env", override=False)
if os.environ.get("SELLEROPS_TEST_TRACING") == "1":
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = TEST_LANGSMITH_PROJECT
else:
    os.environ["LANGSMITH_TRACING"] = "false"
os.environ.pop("LANGCHAIN_PROJECT", None)

# The seller backend opens a SQLite database on first use; never let a test
# create or change the developer's var/seller.sqlite.
import tempfile

_TEST_VAR = Path(tempfile.mkdtemp(prefix="sellerops-test-"))
os.environ["SELLEROPS_SELLER_DB"] = str(_TEST_VAR / "seller.sqlite")
os.environ["SELLEROPS_APPROVALS_DB"] = str(_TEST_VAR / "approvals.sqlite")
os.environ["SELLEROPS_IMAGES_DIR"] = str(_TEST_VAR / "images")


# A seller backend on a fresh SQLite file per test (tests/seller, tests/workflows).
import itertools  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture
def service(tmp_path):
    from sellerops.seller import SellerService
    from sellerops.settings import get_settings

    settings = get_settings()
    ticks = itertools.count()
    return SellerService.open(tmp_path / "seller.sqlite", catalog_path=settings.catalog_path,
                              sim_dir=settings.data_dir / "seller_sim",
                              clock=lambda: f"2026-11-18T00:00:{next(ticks) % 60:02d}+00:00")
