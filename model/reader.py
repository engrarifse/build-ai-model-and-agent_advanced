"""Uses the finished model. Only ONNX Runtime is necessary here, PyTorch is not."""
import numpy as np
import onnxruntime

SURE = 0.90      # below this, a person reads the digit


class Reader:
    def __init__(self, path="digits.onnx"):
        self.session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])

    def read(self, pictures):
        """Returns the digits and how sure the model is, from 0 to 1."""
        score = self.session.run(None, {"picture": np.asarray(pictures, dtype=np.float32)})[0]
        share = np.exp(score - score.max(1, keepdims=True))
        share /= share.sum(1, keepdims=True)
        return share.argmax(1), share.max(1)
