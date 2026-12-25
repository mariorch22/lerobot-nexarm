"""Reinforcement learning for the NexArm: pawn moves and the Queens Kiss pipeline.

Residual SAC, BC, phase-2 grasp and toss.

Importing the package first runs nexarm_rl.common, which registers the headless plugin shim
(nexarm_sim on a GPU node without LeRobot) before any simulator module is imported.
"""

from nexarm_rl import common as common  # noqa: F401  (headless plugin shim, see common._headless_plugin_shim)
