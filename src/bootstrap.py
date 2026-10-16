from __future__ import annotations

# -----------------------------------------------------------------------------
# bootstrap.py: import-path setup for the src/ tree.
#
# The modules under src/ are imported flat (e.g. `import metrics`, `from base import
# ...`) rather than as a package. An entry-point script imports this module FIRST so
# every src/ dir is on sys.path before anything else is imported.
#
# The only per-user settings are the LLM endpoint and the vLLM environment. They are
# read from the environment, then from site.env in the repo root (gitignored; copy
# site.env.template).
# -----------------------------------------------------------------------------

import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
SITE_ENV = REPO / "site.env"


def _load_site_env() -> None:
    """Read site.env into os.environ WITHOUT overriding anything already set.

    Plain KEY=VALUE lines and # comments, parsed rather than executed, so a
    config file cannot run code. Empty values are skipped: the template's blank
    entries mean "use the default", not "".
    """
    if not SITE_ENV.is_file():
        return
    for line in SITE_ENV.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.split(" #", 1)[0].strip().strip('"').strip("'")
        if v and not os.environ.get(k):
            os.environ[k] = v


_load_site_env()


# --- src/ subtrees (flat import roots) --------------------------------------
for rel in ("metrics", "utils", "server", "prompts", "qa_evaluation/pipeline"):
    p = SRC / rel
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
