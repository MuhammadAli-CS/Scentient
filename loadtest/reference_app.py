"""The API with the original row-by-row dupe scorer swapped back in, for the before/after load test.

Same image, database and worker count as the real API; only DupeFinder.find_dupes differs.
    uvicorn reference_app:create_app --factory   (with backend/ and src/ importable)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "src")]

from scentient_api.main import create_app as create_real_app  # noqa: E402


def create_app():  # type: ignore[no-untyped-def]
    from dupe_finder import DupeFinder
    from tests.reference_scorer import reference_find_dupes

    def find_dupes(self, query=None, top_n=10, note_weight=0.75, accord_weight=0.25, base_idx=None):  # noqa: ANN001
        return reference_find_dupes(self, base_idx, top_n)

    DupeFinder.find_dupes = find_dupes
    return create_real_app()
