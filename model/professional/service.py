"""The champion as a service, with numbers for Prometheus. Start: uvicorn service:app"""
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

try:
    from reader import SURE, Reader        # in the container both files are in one folder
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from reader import SURE, Reader

DIGITS = Counter("digit_reads_total", "Digits read", ["digit", "to_person"])
SURENESS = Histogram("digit_sure", "How sure the model is", buckets=[0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1])
INK = Histogram("digit_ink", "Average darkness of the picture", buckets=[0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 1])
TIME = Histogram("digit_seconds", "Time for one request", buckets=[0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 1])
NORMAL_INK = (0.20, 0.45)      # average darkness: the training pictures are between 0.23 and 0.42
loaded = {}


def load_champion():
    if path := os.environ.get("MODEL_FILE"):       # in the container the file is already inside
        return Reader(path), os.environ.get("MODEL_VERSION", "file")
    from store import model_file           # needs MLflow, and the container does not have it
    path, version = model_file("champion")
    return Reader(str(path)), str(version.version)


@asynccontextmanager
async def life(app):
    loaded["reader"], loaded["version"] = load_champion()
    yield
    loaded.clear()


app = FastAPI(title="Digit reader", lifespan=life)
Pixel = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Row = Annotated[list[Pixel], Field(min_length=8, max_length=8)]
Picture = Annotated[list[Row], Field(min_length=8, max_length=8)]


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pictures: Annotated[list[Picture], Field(min_length=1, max_length=256)]


class Digit(BaseModel):
    digit: int
    sure: float
    ask_a_person: bool


class Answer(BaseModel):
    version: str
    digits: list[Digit]


@app.post("/v1/read")
def read(batch: Batch) -> Answer:
    start = time.perf_counter()
    digits, sure = loaded["reader"].read([[p] for p in batch.pictures])
    ink = [sum(map(sum, p)) / 64 for p in batch.pictures]
    # a network is often very sure about something that it has never seen, for example an empty picture
    out = [Digit(digit=int(d), sure=round(float(s), 4), ask_a_person=bool(s < SURE) or not NORMAL_INK[0] <= dark <= NORMAL_INK[1]) for d, s, dark in zip(digits, sure, ink)]
    for dark, d in zip(ink, out):
        DIGITS.labels(str(d.digit), str(d.ask_a_person).lower()).inc()
        SURENESS.observe(d.sure)
        INK.observe(dark)
    TIME.observe(time.perf_counter() - start)
    return Answer(version=loaded["version"], digits=out)


@app.get("/ready")
def ready():
    if "reader" not in loaded:
        raise HTTPException(503, "The model is not loaded")
    return {"version": loaded["version"]}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
