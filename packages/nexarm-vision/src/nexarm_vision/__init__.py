"""King detection for Queens Kiss.

Board-camera geometry, Multi48 network, training, evaluation and capture tools.
"""

from pathlib import Path

# Board-camera profiles (scene_*.json) shipped as package data; was vision/configs/.
CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
