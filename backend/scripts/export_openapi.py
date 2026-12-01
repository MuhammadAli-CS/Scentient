"""Write the API's OpenAPI document to web/openapi.json (no database needed).

    python backend/scripts/export_openapi.py [--check]

--check exits non-zero if the committed file is out of date (used in CI).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scentient_api.config import REPO_ROOT  # noqa: E402
from scentient_api.main import create_app  # noqa: E402

OUT = REPO_ROOT / "web" / "openapi.json"


def main() -> None:
    spec = json.dumps(create_app().openapi(), indent=2, sort_keys=True) + "\n"
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != spec:
            sys.exit("web/openapi.json is stale: run `python backend/scripts/export_openapi.py && npm run gen:api`")
        print("openapi.json is up to date")
        return
    OUT.write_text(spec)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
