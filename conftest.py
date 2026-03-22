from __future__ import annotations

import sys
from pathlib import Path

# Make the project root's parent directory available so that the project root
# can be imported as a package (mirroring how ComfyUI loads custom nodes).
_project_root = Path(__file__).resolve().parent
_parent = _project_root.parent
if str(_parent) not in sys.path:
    sys.path.insert(0, str(_parent))

# Also keep project root on sys.path for direct module imports (constants, utils, api)
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
