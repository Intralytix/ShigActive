from __future__ import annotations

import sys
from pathlib import Path

from shigactive.config import PROJECT_ROOT

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
