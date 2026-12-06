import os
import pickle
import pandas as pd

from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, FiniteFloat

class AirbnbInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    latitude: FiniteFloat
    longitude: FiniteFloat
    accommodates: int
    bathrooms: FiniteFloat | None
    bedrooms: int | None
    beds: int | None
    minimum_nights: int | None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


MODEL_DIR = os.getenv("MODEL_DIR", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")


@asynccontextmanager
async def lifespan(app):
    with open(MODEL_PATH, "rb") as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title="Airbnb Price API", lifespan=lifespan)

@app.post("/predict")
def predict(data: AirbnbInput):
    row = pd.DataFrame([data.model_dump()])
    prediction = app.state.model.predict(row)[0]

    return {"prediction": float(prediction)}