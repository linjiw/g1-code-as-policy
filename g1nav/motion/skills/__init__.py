"""Short parameterized motions used by the online controller."""

import json
from pathlib import Path


def parameters(name):
    """Read fixed coefficients or a short pulse fitted on a virtual obstacle."""
    if name not in {"brake", "jump", "guard1", "guard-1", "side1", "side-1"}:
        raise ValueError("Unknown motion")
    return json.loads(Path(__file__).with_name(name + ".json").read_text())
