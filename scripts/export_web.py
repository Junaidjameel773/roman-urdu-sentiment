"""Export a trained model to gzipped JSON for the browser demo, plus test cases to check it.

uv run rus train
uv run python scripts/export_web.py          # writes web/model.json.gz and web/check.json
node scripts/check_web.mjs                   # JS predictions must match Python
"""

import gzip
import json
import sys
from pathlib import Path

from roman_urdu_sentiment import data, model

dataset = sys.argv[1] if len(sys.argv) > 1 else "uci20k"
clf = model.load(Path("models") / f"{dataset}.joblib")
union, lr = clf.steps[0][1], clf.steps[-1][1]
assert len(lr.classes_) > 2, "browser demo supports the multiclass (softmax) model only"


def r(x: float) -> float:
    return float(f"{x:.7g}")


out = {"classes": [str(c) for c in lr.classes_], "intercept": [r(b) for b in lr.intercept_]}
start = 0
for _, vec in union.transformer_list:
    terms = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
    n = len(terms)
    out[vec.analyzer] = {
        "ngram_range": list(vec.ngram_range),
        "terms": terms,
        "idf": [r(x) for x in vec.idf_],
        "coef": [[r(x) for x in row[start : start + n]] for row in lr.coef_],
    }
    start += n
assert start == lr.coef_.shape[1]

Path("web").mkdir(exist_ok=True)
with gzip.open("web/model.json.gz", "wt", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, separators=(",", ":"))

_, x_test, _, _ = data.split(data.load(dataset))
# Raw texts check that the JS normalize matches data.normalize (test texts are already clean).
raw = [
    "Bohat ACHA laga @Ali_123 dekho https://t.co/xyz?a=1",
    "bakwas www.example.com/page  @زید  hai",
    "@only_a_mention   theek hai﻿",
]
probs = clf.predict_proba(x_test + [data.normalize(t) for t in raw])
cases = [{"text": t, "probs": p.tolist()} for t, p in zip(x_test + raw, probs, strict=True)]
Path("web/check.json").write_text(json.dumps(cases, ensure_ascii=False))
print(f"exported {start} features, {len(cases)} check cases")
