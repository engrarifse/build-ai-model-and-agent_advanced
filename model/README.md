# Digit reader

The example of the guide [How to build an AI model from scratch](../AI_MODEL.md).

| File | Step |
|---|---|
| `data.py` | Loads and splits the data |
| `train.py` | Simple model, neural network, export to ONNX |
| `reader.py` | Uses the finished model |
| `check.py` | Measures the 6 requirements |
| `serve.py` | The service: `uvicorn serve:app` |
| `test_model.py` | Software tests, start `train.py` first |

Data: Optical Recognition of Handwritten Digits, E. Alpaydin and C. Kaynak, in the version of scikit-learn.
