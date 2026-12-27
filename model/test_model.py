"""Run with: python -m pytest"""
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from data import load
from reader import Reader
from serve import app
from train import network, train

web = TestClient(app)


def test_no_picture_is_in_two_parts():
    parts = {name: {p.tobytes() for p in x} for name, (x, _) in load().items()}
    assert not parts["train"] & parts["test"] and not parts["train"] & parts["check"]


def test_the_network_can_learn_five_pictures_by_heart():
    """If it cannot even do this, there is a mistake in the training."""
    torch.manual_seed(0)
    x, y = (torch.from_numpy(a[:5]) for a in load()["train"])
    model = network().train()
    learner = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(100):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        learner.zero_grad()
        loss.backward()
        learner.step()
    assert model.eval()(x).argmax(1).tolist() == y.tolist()


def test_the_exported_model_gives_the_same_answers():
    parts = load()
    model, _ = train(parts, rounds=2)
    torch.onnx.export(model, torch.zeros(1, 1, 8, 8), "small.onnx", input_names=["picture"], dynamic_axes={"picture": {0: "n"}}, dynamo=False)
    x = parts["test"][0]
    with torch.no_grad():
        assert (Reader("small.onnx").read(x)[0] == model(torch.from_numpy(x)).argmax(1).numpy()).all()


def test_service():
    x, y = load()["test"]
    answer = web.post("/read", json={"pixels": x[0][0].tolist()}).json()
    assert answer["digit"] == y[0] and 0 <= answer["sure"] <= 1


@pytest.mark.parametrize("pixels", [[], [[0] * 8] * 7, [[0] * 7] * 8, [[2] * 8] * 8, [["a"] * 8] * 8, None])
def test_wrong_input_is_refused(pixels):
    assert web.post("/read", json={"pixels": pixels}).status_code == 422


def test_an_empty_picture_goes_to_a_person():
    assert web.post("/read", json={"pixels": np.zeros((8, 8)).tolist()}).json()["ask_a_person"]
