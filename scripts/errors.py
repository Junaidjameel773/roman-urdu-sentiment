"""List the most confident wrong predictions on the `rus train` test split.

Trains a fresh model on the training split (same data, split and settings as `rus train`),
then prints the top 10 errors per (true, predicted) pair, most confident first.

Run (CPU, under a minute):
    uv run python scripts/errors.py
    uv run python scripts/errors.py --dataset rusad
"""

import argparse
from collections import Counter

from roman_urdu_sentiment import data, model

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--dataset", choices=sorted(data.DATASETS), default="uci20k")
parser.add_argument("-n", type=int, default=10, help="examples per pair (default: 10)")
args = parser.parse_args()

x_train, x_test, y_train, y_test = data.split(data.load(args.dataset))
clf = model.build().fit(x_train, y_train)
counts = Counter(zip(y_test, clf.predict(x_test), strict=True))
for (true, pred), errs in model.errors(clf, x_test, y_test, args.n).items():
    print(f"\n== true {true}, predicted {pred} ({counts[true, pred]} errors) ==")
    for conf, text in errs:
        print(f"{conf:.3f}  {text}")
