"""Measure spelling normalization rules one at a time on the fixed `rus train` test split.

Each rule is applied on top of `data.normalize` to both train and test texts after the
split, so every row is scored on the same test examples. 5-fold CV on the full cleaned
dataset is reported too, as a check that a test-split gain is not noise.

Run (CPU, about 15 minutes):
    uv run python scripts/normalization_experiment.py
"""

import re

from roman_urdu_sentiment import data, model


def squeeze(t):
    return re.sub(r"(.)\1{2,}", r"\1\1", t)


def urls(t):
    return re.sub(r"https?://\S+|www\.\S+", " ", t)


def mentions(t):
    return re.sub(r"@\w+", " ", t)


def digits(t):
    return re.sub(r"\d", "0", t)


RULES = {
    "baseline": lambda t: t,
    "squeeze 3+ repeats to 2": squeeze,
    "strip URLs": urls,
    "strip @mentions": mentions,
    "map digits to 0": digits,
    "strip URLs + @mentions": lambda t: mentions(urls(t)),
}

for name in sorted(data.DATASETS, reverse=True):
    pairs = data.load(name)
    texts, labels = zip(*pairs, strict=True)
    x_train, x_test, y_train, y_test = data.split(pairs)
    for rule, fn in RULES.items():
        tr, te = [fn(t) for t in x_train], [fn(t) for t in x_test]
        changed = sum(a != b for a, b in zip(x_train + x_test, tr + te, strict=True))
        r = model.evaluate(model.build().fit(tr, y_train), te, y_test)
        cv = model.cross_validate([fn(t) for t in texts], list(labels), 5)
        print(
            f"{name} | {rule} | texts changed={changed} | "
            f"test accuracy={r['accuracy']:.4f} macro_f1={r['macro_f1']:.4f} | "
            f"5-fold macro_f1={cv['macro_f1_mean']:.4f} ± {cv['macro_f1_std']:.4f}",
            flush=True,
        )
