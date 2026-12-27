"""Optuna looks for good settings, MLflow remembers all of them. The best one becomes the candidate in the model registry.

Only training and check data are used here. The test data stays closed.
"""
import argparse
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import optuna
import torch
from torch import nn

from store import MOVES, NAME, code_version, data_version, experiment, shift
from data import load      # store.py makes the folder above known


def network(wide, drop):
    return nn.Sequential(nn.Conv2d(1, wide, 3, padding=1), nn.BatchNorm2d(wide), nn.ReLU(), nn.Conv2d(wide, 2 * wide, 3, padding=1), nn.BatchNorm2d(2 * wide), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Dropout(drop), nn.Linear(2 * wide * 16, 64), nn.ReLU(), nn.Linear(64, 10))


def changed(x, turn, noise, far):
    """Random small turns, moves, sizes and noise: the changes that also happen on real forms."""
    n, angle = len(x), (torch.rand(len(x)) * 2 - 1) * turn * torch.pi / 180
    size, move = 1 + (torch.rand(n) * 2 - 1) * 0.12, (torch.rand(n, 2) * 2 - 1) * far / 4      # the picture is 8 pixels wide, so 1/4 is one pixel
    place = torch.stack([torch.stack([size * angle.cos(), -size * angle.sin(), move[:, 0]], 1), torch.stack([size * angle.sin(), size * angle.cos(), move[:, 1]], 1)], 1)
    out = nn.functional.grid_sample(x, nn.functional.affine_grid(place, x.shape, align_corners=False), align_corners=False)
    return (out + torch.randn_like(out) * noise).clamp(0, 1)


def train(settings, parts, rounds, seed=1, with_moved=False, tell=lambda number, loss: None):
    torch.manual_seed(seed)
    x, y = (torch.from_numpy(a) for a in parts["train"])
    clean, cy = (torch.from_numpy(a) for a in parts["check"])
    moved = torch.from_numpy(np.concatenate([shift(parts["check"][0], *m) for m in MOVES]))
    model = network(settings["wide"], settings["drop"])
    learner = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["decay"])
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(learner, rounds)
    best, saved = float("inf"), None
    for number in range(rounds):
        model.train()
        for part in torch.randperm(len(x)).split(64):
            loss = nn.functional.cross_entropy(model(changed(x[part], settings["turn"], settings["noise"], settings["far"])), y[part], label_smoothing=settings["smooth"])
            learner.zero_grad()
            loss.backward()
            learner.step()
        plan.step()
        model.eval()
        with torch.no_grad():
            error = float(nn.functional.cross_entropy(model(clean), cy))
            if with_moved:      # half of the error comes from moved pictures
                error = (error + float(nn.functional.cross_entropy(model(moved), cy.repeat(len(MOVES))))) / 2
        if error < best:
            best, saved = error, {k: v.clone() for k, v in model.state_dict().items()}
        tell(number, error)
    model.load_state_dict(saved)
    return model.eval(), best


class Calibrated(nn.Module):
    """Divides the scores by one number, so that 90 % sure really means right in about 90 of 100 cases."""

    def __init__(self, model, heat):
        super().__init__()
        self.model, self.heat = model, heat

    def forward(self, x):
        return self.model(x) / self.heat


def calibrate(model, x, y):
    heat = torch.ones(1, requires_grad=True)
    with torch.no_grad():
        scores = model(x)
    learner = torch.optim.LBFGS([heat], lr=0.1, max_iter=100)

    def step():
        learner.zero_grad()
        loss = nn.functional.cross_entropy(scores / heat.clamp(min=0.05), y)
        loss.backward()
        return loss
    learner.step(step)
    return Calibrated(model, float(heat.detach().clamp(min=0.05))).eval()


def export(model, path):
    torch.onnx.export(model, torch.zeros(1, 1, 8, 8), str(path), input_names=["picture"], output_names=["score"], dynamic_axes={"picture": {0: "n"}, "score": {0: "n"}}, dynamo=False)


def main(trials=25, rounds=30, final_rounds=60, with_moved=False):
    parts = load()
    experiment()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with mlflow.start_run(run_name="search") as search:
        mlflow.set_tags({"data": data_version(), "code": code_version(), "goal": "clean and moved" if with_moved else "clean"})

        def attempt(trial):
            settings = {"lr": trial.suggest_float("lr", 3e-4, 1e-2, log=True), "wide": trial.suggest_categorical("wide", [16, 32, 48]), "drop": trial.suggest_float("drop", 0, 0.5),
                        "decay": trial.suggest_float("decay", 1e-5, 1e-1, log=True), "smooth": trial.suggest_float("smooth", 0, 0.1), "turn": trial.suggest_float("turn", 0, 20), "noise": trial.suggest_float("noise", 0, 0.2), "far": trial.suggest_float("far", 0, 1.5) if with_moved else 1.0}

            def tell(number, error):
                trial.report(error, number)
                if trial.should_prune():
                    raise optuna.TrialPruned
            with mlflow.start_run(nested=True, run_name=f"trial {trial.number}"):
                mlflow.log_params(settings)
                _, error = train(settings, parts, rounds, with_moved=with_moved, tell=tell)
                mlflow.log_metric("check_loss", error)
            return error
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=1), pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=8))
        study.optimize(attempt, n_trials=trials)
        stopped = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)

        cx, cy = (torch.from_numpy(a) for a in parts["check"])
        model, error = train({"far": 1.0, **study.best_params}, parts, final_rounds, with_moved=with_moved)
        model = calibrate(model, cx, cy)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metrics({"check_loss": error, "heat": model.heat, "trials_stopped_early": stopped})
        with tempfile.TemporaryDirectory() as folder:
            export(model, Path(folder) / "digits.onnx")
            mlflow.log_artifact(Path(folder) / "digits.onnx")
    client = mlflow.MlflowClient()
    if not [m for m in client.search_registered_models() if m.name == NAME]:
        client.create_registered_model(NAME)
    version = client.create_model_version(NAME, source=search.info.artifact_uri, run_id=search.info.run_id, tags={"data": data_version()})
    client.set_registered_model_alias(NAME, "candidate", version.version)
    print(f"{trials} trials, {stopped} stopped early. Best check loss {study.best_value:.4f}, settings {({k: round(v, 4) if isinstance(v, float) else v for k, v in study.best_params.items()})}")
    print(f"Version {version.version} is the candidate now. Next: python gate.py")
    return study, model


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--trials", type=int, default=25)
    options.add_argument("--rounds", type=int, default=30)
    options.add_argument("--moved", action="store_true", help="look for settings that are also good for moved pictures")
    o = options.parse_args()
    main(o.trials, o.rounds, 2 * o.rounds, o.moved)
