"""Remote entry point for the DeepXDE comparison; runs `run_deepxde.main` from the repository root.

    DDE_BACKEND=pytorch python remote/run_deepxde.py --seeds 42 0 1 2 3
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_deepxde import main  # noqa: E402

if __name__ == "__main__":
    main()
