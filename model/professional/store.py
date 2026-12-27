"""MLflow: every training is saved with its settings, data version, numbers and model."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import mlflow  # noqa: E402
import numpy as np  # noqa: E402

from data import load  # noqa: E402

NAME = "digit-reader"
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(HERE / 'mlflow.db').as_posix()}"))


def shift(x, down, right):
    """Moves all pictures by some pixels. What comes in at the border is white."""
    out = np.zeros_like(x)
    h, w = x.shape[2:]
    out[:, :, max(down, 0):h + min(down, 0), max(right, 0):w + min(right, 0)] = x[:, :, max(-down, 0):h + min(-down, 0), max(-right, 0):w + min(-right, 0)]
    return out


MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def data_version():
    """The same data always has the same number. If one pixel changes, the number changes too."""
    digest = hashlib.sha256()
    for x, y in load().values():
        digest.update(x.tobytes() + y.tobytes())
    return digest.hexdigest()[:12]


def code_version():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def experiment():
    if not mlflow.get_experiment_by_name(NAME):
        mlflow.create_experiment(NAME, artifact_location=(HERE / "models").as_uri())
    mlflow.set_experiment(NAME)


def model_file(alias):
    """The ONNX file behind an alias of the registry, for example champion."""
    version = mlflow.MlflowClient().get_model_version_by_alias(NAME, alias)
    return Path(mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path="digits.onnx")), version
