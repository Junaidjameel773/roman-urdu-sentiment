"""FastAPI app. Run: uv run --extra api uvicorn roman_urdu_sentiment.api:app"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import model
from .cli import MODEL_DIR, train

DATASET = "uci20k"
MODEL_PATH = MODEL_DIR / f"{DATASET}.joblib"
MAX_CHARS = 2000


class Request(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)


class Prediction(BaseModel):
    label: str
    probabilities: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        train(DATASET)  # ~1 minute on a laptop CPU, writes MODEL_PATH
    app.state.clf = model.load(MODEL_PATH)
    yield


app = FastAPI(title="Roman Urdu Sentiment", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(req: Request) -> Prediction:
    probs = model.predict(app.state.clf, req.text)
    return Prediction(label=next(iter(probs)), probabilities=probs)
