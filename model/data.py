"""Step 2: data. 1797 small pictures of handwritten digits. They come with scikit-learn, so nothing must be downloaded."""
import numpy as np
from sklearn.datasets import load_digits


def load(shuffled=False):
    digits = load_digits()
    x, y = (digits.images / 16).astype(np.float32)[:, None], digits.target.astype(np.int64)   # 0 is white, 1 is black
    order = np.random.default_rng(0).permutation(len(y)) if shuffled else np.arange(len(y))
    x, y = x[order], y[order]
    a, b = int(0.6 * len(y)), int(0.8 * len(y))
    return {"train": (x[:a], y[:a]), "check": (x[a:b], y[a:b]), "test": (x[b:], y[b:])}
