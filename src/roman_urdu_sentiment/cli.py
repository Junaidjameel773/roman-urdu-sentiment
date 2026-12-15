"""Command line: rus train | rus predict | rus explain | rus cross."""

import argparse
import json
import time
from pathlib import Path

from . import data, model

MODEL_DIR = Path("models")


def train(dataset: str, out_dir: Path = MODEL_DIR) -> dict:
    x_train, x_test, y_train, y_test = data.split(data.load(dataset))
    start = time.perf_counter()
    clf = model.build().fit(x_train, y_train)
    seconds = time.perf_counter() - start
    result = model.evaluate(clf, x_test, y_test)
    result |= {"dataset": dataset, "train_size": len(x_train), "test_size": len(x_test)}
    result["train_seconds"] = round(seconds, 1)
    path = out_dir / f"{dataset}.joblib"
    model.save(clf, path)
    (out_dir / f"{dataset}.metrics.json").write_text(json.dumps(result, indent=2))
    return result


def cross() -> list[dict]:
    """Train on one dataset, test on the other, both ways. Positive / negative only."""
    sets = {name: [p for p in data.load(name) if p[1] != "neutral"] for name in ("uci20k", "rusad")}
    results = []
    for src, dst in (("uci20k", "rusad"), ("rusad", "uci20k")):
        x_train, y_train = zip(*sets[src], strict=True)
        seen = set(x_train)
        # Texts present in both datasets would leak into the test set.
        x_test, y_test = zip(*[p for p in sets[dst] if p[0] not in seen], strict=True)
        clf = model.build().fit(list(x_train), list(y_train))
        r = model.evaluate(clf, list(x_test), list(y_test))
        r |= {"train": src, "test": dst, "train_size": len(x_train), "test_size": len(x_test)}
        results.append(r)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rus", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="download data, train, evaluate on a held-out 20%% split")
    t.add_argument("--dataset", choices=sorted(data.DATASETS), default="uci20k")
    t.add_argument(
        "--cv", type=int, default=0, metavar="N", help="also run stratified N-fold CV (N >= 2)"
    )
    p = sub.add_parser("predict", help="classify text with a trained model")
    p.add_argument("text")
    p.add_argument("--dataset", choices=sorted(data.DATASETS), default="uci20k")
    e = sub.add_parser("explain", help="show the n-grams that pushed the prediction")
    e.add_argument("text")
    e.add_argument("--dataset", choices=sorted(data.DATASETS), default="uci20k")
    sub.add_parser("cross", help="train on one dataset, test on the other (positive / negative)")
    args = parser.parse_args(argv)

    if args.cmd == "train":
        if args.cv == 1 or args.cv < 0:
            parser.error("--cv needs at least 2 folds")
        r = train(args.dataset)
        print(r["report"])
        print(f"accuracy={r['accuracy']:.3f} macro_f1={r['macro_f1']:.3f} ")
        print(f"train={r['train_size']} test={r['test_size']} fit={r['train_seconds']}s")
        if args.cv:
            texts, labels = zip(*data.load(args.dataset), strict=True)
            cv = model.cross_validate(list(texts), list(labels), args.cv)
            print(
                f"{args.cv}-fold CV on {len(texts)} texts: "
                f"accuracy={cv['accuracy_mean']:.3f} ± {cv['accuracy_std']:.3f} "
                f"macro_f1={cv['macro_f1_mean']:.3f} ± {cv['macro_f1_std']:.3f}"
            )
    elif args.cmd == "cross":
        for r in cross():
            print(
                f"train={r['train']} ({r['train_size']}) test={r['test']} ({r['test_size']}): "
                f"accuracy={r['accuracy']:.3f} macro_f1={r['macro_f1']:.3f}"
            )
    elif args.cmd == "explain":
        clf = model.load(MODEL_DIR / f"{args.dataset}.joblib")
        label, prob = next(iter(model.predict(clf, args.text).items()))
        print(f"{label} {prob:.3f}, top features:")
        for feature, weight in model.explain(clf, args.text):
            print(f"  {weight:+.3f}  {feature!r}")
    else:
        clf = model.load(MODEL_DIR / f"{args.dataset}.joblib")
        for label, prob in model.predict(clf, args.text).items():
            print(f"{label:9s} {prob:.3f}")
