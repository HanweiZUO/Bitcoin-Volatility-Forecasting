"""Run from the repository root with Python 3.13."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


# File Paths
root = Path(__file__).resolve().parent
models = root / "04_models"


def run(script):
    print("Running", script.relative_to(root), flush=True)
    subprocess.run([sys.executable, str(script)], cwd=root, check=True)


# Data Preparation and EDA
def prepare():
    for name in ["prepare_binance.py", "prepare_dvol.py", "hourly_features.py"]:
        run(root / "02_prepare" / name)
    run(root / "03_eda" / "report.py")


# Model Training and Evaluation
def evaluate(retrain):
    # The extended models reuse the baseline validation settings.
    for group in ["HAR", "LSTM", "HAR_extended"]:
        folder = models / group
        if retrain:
            for script in sorted(folder.glob("train_*.py")):
                run(script)
        run(folder / "evaluate.py")
        if group == "HAR":
            run(folder / "compare_kernels.py")


if __name__ == "__main__":
    # Parameter Setting
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "verify", "train"])
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    # Optional local libraries. A normal installation uses requirements.txt.
    libraries = [root / name for name in [".ml_lib", ".torch_lib"]]
    paths = [str(path) for path in libraries if path.is_dir()]
    if paths:
        if os.environ.get("PYTHONPATH"):
            paths.append(os.environ["PYTHONPATH"])
        os.environ["PYTHONPATH"] = os.pathsep.join(paths)

    # Running the Selected Steps
    prepare()
    if args.step != "prepare":
        evaluate(retrain=args.step == "train")
