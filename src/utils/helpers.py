"""General helper functions for RetinaAI."""

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Union
import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    """Sets random seeds for Python, NumPy, and PyTorch to ensure determinism."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_yaml(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Loads a YAML configuration file safely."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"YAML file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: Dict[str, Any], filepath: Union[str, Path], indent: int = 2) -> None:
    """Saves a dictionary as formatted JSON."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)


def load_json(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Loads a JSON file safely."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
