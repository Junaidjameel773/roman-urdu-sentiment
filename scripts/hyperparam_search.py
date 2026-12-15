"""Grid search (`model.GRID`, 3-fold CV) on the `rus train` training split only.

The best params are then fit on the full training split and scored once on the untouched
test split, next to the current `model.build` defaults.

Run (CPU):
    uv run python scripts/hyperparam_search.py
"""

import time

from roman_urdu_sentiment import data, model

for name in sorted(data.DATASETS, reverse=True):
    x_train, x_test, y_train, y_test = data.split(data.load(name))
    start = time.perf_counter()
    search = model.tune(x_train, y_train)
    minutes = (time.perf_counter() - start) / 60
    res = search.cv_results_
    ranked = sorted(range(len(res["params"])), key=lambda i: res["rank_test_score"][i])
    print(f"{name}: {len(ranked)} configs x 3 folds in {minutes:.1f} min", flush=True)
    for i in ranked[:5]:
        print(f"  cv macro_f1={res['mean_test_score'][i]:.4f}  {res['params'][i]}")
    for label, params in (("default", {}), ("best", search.best_params_)):
        clf = model.build().set_params(**params).fit(x_train, y_train)
        r = model.evaluate(clf, x_test, y_test)
        print(f"  {label}: test accuracy={r['accuracy']:.4f} macro_f1={r['macro_f1']:.4f}")
