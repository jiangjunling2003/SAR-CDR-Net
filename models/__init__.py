"""Models package: expose a simple `build_model(cfg_path, nc, in_channels)` helper.
This keeps a clear place for registering new modules (MRFFI etc.) in future.
"""
from pathlib import Path
from typing import Optional

from . import modules


def build_model(cfg_path: Optional[str], nc: int = 1, in_channels: int = 3):
    """Wrapper to build prototype model from YAML config using modules.build_model_from_cfg.
    Keeps registry point: if in future we implement more complex builder, change here.
    """
    if cfg_path is None:
        return modules.build_model_from_cfg(cfg_path, nc=nc, in_channels=in_channels)
    return modules.build_model_from_cfg(cfg_path, nc=nc, in_channels=in_channels)
