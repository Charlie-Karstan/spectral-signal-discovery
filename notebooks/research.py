import os
from pathlib import Path
from shutil import which
import subprocess

import matplotlib as mpl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("SSD_RESULTS_DIR", ROOT / ".build/results"))
DATA = Path(os.environ.get("SSD_DATA_DIR", ROOT / ".build/data"))


def read_csv(name):
    path = RESULTS / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run the corresponding C++ command in README.md.")
    return pd.read_csv(path)


def _has_latex():
    # Kernels launched by a macOS editor can inherit a shorter PATH.
    mac_tex = Path("/Library/TeX/texbin")
    if not which("latex") and (mac_tex / "latex").is_file():
        os.environ["PATH"] = str(mac_tex) + os.pathsep + os.environ.get("PATH", "")

    kpsewhich = which("kpsewhich")
    if not (which("latex") and kpsewhich):
        return False
    result = subprocess.run(
        [kpsewhich, "type1cm.sty", "type1ec.sty"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def use_computer_modern():
    use_tex = _has_latex()
    mpl.rcParams.update({
        "text.usetex": use_tex,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman" if use_tex else "cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
    })
    return "LaTeX (Computer Modern)" if use_tex else "Computer Modern (Matplotlib fallback)"
