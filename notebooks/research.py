"""Shared input paths and figure styling for the presentation notebooks."""
import os
from pathlib import Path

import matplotlib as mpl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("SSD_RESULTS_DIR", ROOT / ".build/results"))
DATA = Path(os.environ.get("SSD_DATA_DIR", ROOT / ".build/data"))

NAVY = "#1c2d42"
BLUE = "#2879a5"
TEAL = "#167e70"
AMBER = "#a65c15"
PURPLE = "#6b54ac"
GRAY = "#6c7889"
GRID = "#dde4ed"


def read_csv(name):
    path = RESULTS / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run the corresponding C++ command in README.md.")
    return pd.read_csv(path)


def setup_style():
    mpl.rcParams.update({
        "figure.dpi": 120,
        "figure.facecolor": "white",
        "figure.constrained_layout.use": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "axes.labelcolor": NAVY,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.labelpad": 7,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "text.color": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "legend.frameon": False,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "lines.linewidth": 2,
    })
