"""Step 7: the model as a service. Start: uvicorn serve:app"""
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, Field

from reader import SURE, Reader

app, reader = FastAPI(title="Digit reader"), Reader()
Row = Annotated[list[Annotated[float, Field(ge=0, le=1)]], Field(min_length=8, max_length=8)]


class Picture(BaseModel):
    pixels: Annotated[list[Row], Field(min_length=8, max_length=8)]


@app.post("/read")
def read(picture: Picture):
    digit, sure = reader.read([[picture.pixels]])
    return {"digit": int(digit[0]), "sure": round(float(sure[0]), 3), "ask_a_person": bool(sure[0] < SURE), "version": "1.0"}
