"""TF-IDF (char + word n-grams) with logistic regression."""

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.model_selection import cross_validate as sk_cross_validate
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


def cross_validate(texts: list[str], labels: list[str], folds: int = 5) -> dict:
    """Stratified k-fold CV of a fresh model -> mean and std of accuracy and macro F1."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = sk_cross_validate(build(), texts, labels, cv=cv, scoring=["accuracy", "f1_macro"])
    acc, f1 = scores["test_accuracy"], scores["test_f1_macro"]
    return {
        "folds": folds,
        "accuracy_mean": float(acc.mean()),
        "accuracy_std": float(acc.std()),
        "macro_f1_mean": float(f1.mean()),
        "macro_f1_std": float(f1.std()),
    }


# Search space for `tune`. The current `build` defaults are C=1, char (2, 5), word (1, 2).
GRID = {
    "logisticregression__C": [0.5, 1, 2, 4],
    "featureunion__tfidfvectorizer-1__ngram_range": [(2, 4), (2, 5), (2, 6)],  # char_wb
    "featureunion__tfidfvectorizer-2__ngram_range": [(1, 1), (1, 2)],  # word
}


def tune(texts: list[str], labels: list[str], grid: dict = GRID, n_jobs: int = 4) -> GridSearchCV:
    """3-fold stratified grid search over `grid`, scored by macro F1. Pass training data only."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    # ponytail: n_jobs=4 runs on a 7 GB RAM laptop; raise it on machines with more memory.
    search = GridSearchCV(build(), grid, scoring="f1_macro", cv=cv, n_jobs=n_jobs, refit=False)
    return search.fit(texts, labels)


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
