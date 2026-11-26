"""Wrapper script to execute CNN evaluation for RetinaAI from project root."""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.cnn_experiments.evaluate_cnn import main

if __name__ == "__main__":
    main()
