"""Compatibility import for the single shared ActionDiT implementation.

Keeping training and inference on one source file prevents checkpoint-critical
architecture options (including first-order flow AMF) from drifting apart.
"""

from training.action_dit import *  # noqa: F401,F403

