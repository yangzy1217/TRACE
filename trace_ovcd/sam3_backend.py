"""SAM3 backend adapter used by TRACE.

TRACE implements the change-detection logic, while SAM3 provides the frozen
open-vocabulary perception backbone. This module centralizes all imports from
the external SAM3 package so the rest of TRACE does not depend on SAM3's module
layout directly.
"""

from __future__ import annotations

import sys
from pathlib import Path


_TRACE_ROOT = Path(__file__).resolve().parents[1]
_VENDORED_SAM3_ROOT = _TRACE_ROOT / "third_party" / "sam3"
if _VENDORED_SAM3_ROOT.exists() and str(_VENDORED_SAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(_VENDORED_SAM3_ROOT))


_SAM3_INSTALL_MESSAGE = (
    "TRACE requires the official SAM3 source code. Expected it at "
    "`third_party/sam3` or importable as `sam3`. Clone the official source with "
    "`git clone --depth 1 https://github.com/facebookresearch/sam3.git "
    "third_party/sam3`, then pass the checkpoint path with `--sam-ckpt` or "
    "`sam_ckpt` in a config JSON."
)


try:
    from sam3.model_builder import build_sam3_image_model as _build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
except ModuleNotFoundError as exc:  # pragma: no cover - depends on local SAM3 install
    if exc.name == "sam3" or str(exc.name).startswith("sam3."):
        raise ModuleNotFoundError(_SAM3_INSTALL_MESSAGE) from exc
    raise


def build_sam3_image_model(*args, **kwargs):
    """Build the frozen SAM3 image model.

    The signature is intentionally forwarded to SAM3 unchanged because SAM3
    checkpoint and configuration options are owned by the upstream package.
    """
    return _build_sam3_image_model(*args, **kwargs)
