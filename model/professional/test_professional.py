"""Run in this folder: python -m pytest"""
import mlflow
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import gate
import service
import tune
from drift import compare, features
from reader import Reader
from store import NAME, data_version, model_file, shift
from data import load

LIMITS = {"right": {"limit": 0.9, "better": "higher"}, "wrong": {"limit": 0.01, "better": "lower"}}


@pytest.fixture(scope="session")
def champion():
    """A small search, and the result is made the champion."""
    study, model = tune.main(trials=2, rounds=6, final_rounds=25)
    version = mlflow.MlflowClient().get_model_version_by_alias(NAME, "candidate")
    mlflow.MlflowClient().set_registered_model_alias(NAME, "champion", version.version)
    return model


@pytest.fixture(scope="session")
def web(champion):
    with TestClient(service.app) as client:
        yield client


def test_the_registry_gives_the_same_model(champion):
    path, version = model_file("champion")
    x = load()["check"][0]
    with torch.no_grad():
        expected = torch.softmax(champion(torch.from_numpy(x)), 1).numpy()
    digit, sure = Reader(str(path)).read(x)
    assert (digit == expected.argmax(1)).all() and np.allclose(sure, expected.max(1), atol=1e-4)
    run = mlflow.get_run(version.run_id)
    assert run.data.tags["data"] == data_version() and run.data.params["best_lr"]


def test_the_search_never_opens_the_test_data(monkeypatch):
    parts = load()
    parts["test"] = None
    monkeypatch.setattr(tune, "load", lambda: parts)
    monkeypatch.setattr(tune, "data_version", lambda: "x")
    tune.main(trials=1, rounds=1, final_rounds=1)


@given(st.lists(st.booleans(), min_size=1, max_size=200))
@settings(max_examples=50, deadline=None)
def test_interval_contains_the_value(ok):
    ok = np.array(ok)
    low, high = gate.interval(ok, draws=300)
    assert 0 <= low <= ok.mean() + 1e-9 and ok.mean() - 1e-9 <= high <= 1


def test_calibration_error():
    assert gate.calibration_error(np.array([True] * 9 + [False]), np.full(10, 0.9)) == pytest.approx(0)
    assert gate.calibration_error(np.array([False] * 10), np.full(10, 0.99)) == pytest.approx(0.99)


def test_a_model_that_is_too_sure_becomes_less_sure():
    """These scores promise 99.9 %, but only 80 % are right."""
    y = torch.zeros(1000, dtype=torch.long)
    x = torch.zeros(1000, 10)
    x[:800, 0], x[800:, 1] = 9, 9
    model = tune.calibrate(torch.nn.Identity(), x, y)
    sure = torch.softmax(model(x), 1).max(1).values
    assert model.heat > 1.5 and sure[0] == pytest.approx(0.8, abs=0.03) and (model(x).argmax(1) == x.argmax(1)).all()


def test_mcnemar_finds_a_real_difference_and_ignores_luck():
    a, b = np.array([True] * 100), np.array([False] * 12 + [True] * 88)
    assert gate.mcnemar(a, b)[2] < 0.001 and gate.mcnemar(a, a)[2] == 1
    assert gate.mcnemar(np.array([True, False] * 5), np.array([False, True] * 5))[2] == 1


def test_one_limit_that_is_not_met_is_enough():
    assert gate.decide({"right": 0.95, "wrong": 0.02}, LIMITS) == {"right": True, "wrong": False}


@pytest.mark.parametrize("found, code, promoted", [(0.995, 0, True), (0.5, 1, False)])
def test_only_a_good_candidate_becomes_the_champion(champion, monkeypatch, found, code, promoted):
    client = mlflow.MlflowClient()
    old = client.get_model_version_by_alias(NAME, "champion").version
    new = client.create_model_version(NAME, source=mlflow.get_run(client.get_model_version(NAME, old).run_id).info.artifact_uri, run_id=client.get_model_version(NAME, old).run_id).version
    client.set_registered_model_alias(NAME, "candidate", new)
    good = {k: (found if r["better"] == "higher" else 1 - found if k != "p99_ms" else 1) for k, r in gate.yaml.safe_load((gate.Path(gate.__file__).parent / "limits.yaml").read_text(encoding="utf-8")).items()}
    monkeypatch.setattr(gate, "measure", lambda *a: (np.array([True] * 10), {"right": found, "right_high": 1.0, **good}))
    assert gate.main(promote=True) == code
    assert (client.get_model_version_by_alias(NAME, "champion").version == new) == promoted
    client.set_registered_model_alias(NAME, "champion", old)


def test_shift_does_not_bring_pixels_back_on_the_other_side():
    x = np.zeros((1, 1, 8, 8), dtype=np.float32)
    x[0, 0, 0, 0] = 1
    assert shift(x, -1, 0).sum() == 0 and shift(x, 1, 0)[0, 0, 1, 0] == 1


def test_drift_is_found_and_the_same_data_is_quiet(champion):
    reader, parts = Reader(str(model_file("champion")[0])), load()
    reference = features(reader, parts["train"][0])
    assert "ink" in compare(reference, features(reader, np.clip(parts["check"][0] * 1.6 + 0.05, 0, 1).astype(np.float32)))
    assert "ink" not in compare(reference, features(reader, parts["check"][0]))


@given(arrays(np.float64, (3, 8, 8), elements=st.floats(0, 1)))
@settings(max_examples=40, deadline=None)
def test_every_valid_picture_gets_an_answer(web, pictures):
    answer = web.post("/v1/read", json={"pictures": pictures.tolist()}).json()
    assert len(answer["digits"]) == 3 and all(0 <= d["digit"] <= 9 and (d["ask_a_person"] or d["sure"] >= 0.8999) for d in answer["digits"])


@pytest.mark.parametrize("body", [{}, {"pictures": []}, {"pictures": [[[0] * 8] * 7]}, {"pictures": [[[2] * 8] * 8]}, {"pictures": [[["x"] * 8] * 8]}, {"pictures": [[[0] * 8] * 8], "more": 1}, {"pictures": [[[0] * 8] * 8] * 257}])
def test_wrong_requests_are_refused(web, body):
    assert web.post("/v1/read", json=body).status_code == 422


@pytest.mark.parametrize("value", [0, 0.05, 0.5, 1])
def test_a_picture_without_a_digit_goes_to_a_person(web, value):
    assert web.post("/v1/read", json={"pictures": [[[value] * 8] * 8]}).json()["digits"][0]["ask_a_person"]


def test_numbers_for_prometheus(web):
    web.post("/v1/read", json={"pictures": load()["check"][0][:1, 0].tolist()})
    text = web.get("/metrics").text
    assert "digit_reads_total{" in text and "digit_ink_sum" in text and web.get("/ready").json()["version"]
