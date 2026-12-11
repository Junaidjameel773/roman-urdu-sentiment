"""Frozen multilingual sentence embeddings + logistic regression, on the same split as `rus train`.

Run (CPU, about 20 minutes for both models and both datasets):
    uv run --with sentence-transformers python scripts/embeddings_baseline.py
"""

import time

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from roman_urdu_sentiment import data

MODELS = {
    "intfloat/multilingual-e5-small": "query: ",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": "",
}


for model_id, prefix in MODELS.items():
    encoder = SentenceTransformer(model_id, device="cpu")

    def encode(texts, encoder=encoder, prefix=prefix):
        texts = [prefix + t for t in texts]
        return encoder.encode(texts, batch_size=64, normalize_embeddings=True)

    for name in sorted(data.DATASETS, reverse=True):
        x_train, x_test, y_train, y_test = data.split(data.load(name))
        start = time.perf_counter()
        clf = LogisticRegression(max_iter=3000).fit(encode(x_train), y_train)
        pred = clf.predict(encode(x_test))
        acc, f1 = accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")
        secs = time.perf_counter() - start
        print(f"{model_id} {name}: accuracy={acc:.3f} macro_f1={f1:.3f} ({secs:.0f}s)", flush=True)
