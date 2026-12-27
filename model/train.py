"""Steps 3 and 4: a simple model first, then a small neural network, then the export."""
import json

import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from data import load


def network():
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 4 * 4, 64), nn.ReLU(), nn.Linear(64, 10))


def moved(x):
    """Moves each picture by up to one pixel, so the network learns the form and not the place."""
    return torch.stack([torch.roll(p, tuple(torch.randint(-1, 2, (2,)).tolist()), (1, 2)) for p in x])


def right(model, x, y):
    model.eval()
    with torch.no_grad():
        out = model(x)
    return float((out.argmax(1) == y).float().mean()), float(nn.functional.cross_entropy(out, y))


def train(parts, rounds=40, seed=1):
    torch.manual_seed(seed)
    x, y = (torch.from_numpy(a) for a in parts["train"])
    cx, cy = (torch.from_numpy(a) for a in parts["check"])
    model, history, best, saved = network(), [], 1e9, None
    learner = torch.optim.AdamW(model.parameters(), lr=0.002)
    for number in range(1, rounds + 1):
        model.train()
        for part in torch.randperm(len(x)).split(64):
            loss = nn.functional.cross_entropy(model(moved(x[part])), y[part])
            learner.zero_grad()
            loss.backward()
            learner.step()
        share, loss = right(model, cx, cy)
        history.append({"round": number, "train_loss": right(model, x, y)[1], "check_loss": loss, "check_right": share})
        if loss < best:                      # keep the best round, not the last one
            best, saved = loss, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(saved)
    return model.eval(), history


if __name__ == "__main__":
    parts = load()
    simple = LogisticRegression(max_iter=2000).fit(parts["train"][0].reshape(len(parts["train"][0]), -1), parts["train"][1])
    print(f"simple model:   {simple.score(parts['check'][0].reshape(len(parts['check'][0]), -1), parts['check'][1]):.1%} right on the check data")
    model, history = train(parts)
    best = min(history, key=lambda h: h["check_loss"])
    print(f"neural network: {best['check_right']:.1%} right on the check data, best round {best['round']}")
    torch.onnx.export(model, torch.zeros(1, 1, 8, 8), "digits.onnx", input_names=["picture"], output_names=["score"], dynamic_axes={"picture": {0: "n"}, "score": {0: "n"}}, dynamo=False)
    json.dump(history, open("history.json", "w"))
    print("saved: digits.onnx")
