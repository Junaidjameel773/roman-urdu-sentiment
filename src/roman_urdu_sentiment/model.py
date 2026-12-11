"""TF-IDF (char + word n-grams) with logistic regression."""

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline, make_pipeline, make_union


def build() -> Pipeline:
    # Char n-grams absorb the many spellings of one Roman Urdu word ("nahi", "nhi", "nahin").
    features = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(max_iter=2000))


def evaluate(model: Pipeline, texts: list[str], labels: list[str]) -> dict:
    pred = model.predict(texts)
    classes = list(model.classes_)
    return {
        "accuracy": accuracy_score(labels, pred),
        "macro_f1": f1_score(labels, pred, average="macro"),
        "report": classification_report(labels, pred, digits=3),
        "classes": classes,
        "confusion": confusion_matrix(labels, pred, labels=classes).tolist(),
    }


def predict(model: Pipeline, text: str) -> dict[str, float]:
    """Class probabilities for one text, highest first."""
    from .data import normalize

    probs = model.predict_proba([normalize(text)])[0]
    pairs = zip(map(str, model.classes_), probs.tolist(), strict=True)
    return dict(sorted(pairs, key=lambda kv: -kv[1]))


def save(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: Path) -> Pipeline:
    # joblib runs pickle: only load model files you trained yourself.
    return joblib.load(path)
