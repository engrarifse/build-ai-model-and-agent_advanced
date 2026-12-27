"""Copies the champion into this folder, so that the container does not need MLflow."""
import shutil

from store import HERE, model_file

path, version = model_file("champion")
shutil.copy(path, HERE / "champion.onnx")
(HERE / "champion.txt").write_text(str(version.version))
print(f"champion.onnx is version {version.version}")
