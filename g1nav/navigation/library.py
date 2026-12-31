"""Static bindings for the navigation planner and its motion primitives."""

from g1nav.motion import control, motion, recovery
from g1nav.motion import sprint as lanes
from g1nav.motion.stepping import Corridor

# The step and flight variants share one progress estimator.
preview = motion
__all__ = ["Corridor", "control", "lanes", "motion", "preview", "recovery"]
