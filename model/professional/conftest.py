"""Each test run has its own MLflow folder, so tests never touch real models."""
import os
import tempfile
from pathlib import Path

folder = Path(tempfile.mkdtemp())
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(folder / 'mlflow.db').as_posix()}"
import store  # noqa: E402

store.HERE = folder
