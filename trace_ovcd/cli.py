"""Console entry points for TRACE."""
from __future__ import annotations

from importlib import resources


def _anchor_json() -> str:
    return str(resources.files("trace_ovcd").joinpath("configs", "thing_stuff_anchors.json"))


def main() -> None:
    from . import algorithm

    algorithm.DEFAULT_PROTO_ANCHOR_JSON = _anchor_json()
    algorithm.main()


def validate_selector() -> None:
    from . import algorithm
    from tools import validate_selector as validator

    algorithm.DEFAULT_PROTO_ANCHOR_JSON = _anchor_json()
    validator.main()
