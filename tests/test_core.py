import csv
import tomllib
from pathlib import Path

import pytest

import roman_urdu_sentiment
from roman_urdu_sentiment import cli, data, model


def test_normalize():
    assert data.normalize("  Bohat   ACHA\n hai ") == "bohat acha hai"


def test_normalize_strips_urls():
    assert data.normalize("dekho HTTPS://T.co/Ab?x=1 zabardast") == "dekho zabardast"
    assert data.normalize("www.example.com/page bakwas") == "bakwas"
    assert data.normalize("http://a.b/c,acha") == ""  # punctuation after a URL goes with it


def test_normalize_strips_mentions():
    assert data.normalize("@Ali_123 bohat acha @زید") == "bohat acha"
    assert data.normalize("email me at ali@example") == "email me at ali"


def test_normalize_keeps_rules_that_did_not_help():
    # Repeated letters and digits were measured and left alone.
    assert data.normalize("bohtttt acha 100") == "bohtttt acha 100"


def test_parse_drops_texts_that_are_only_a_mention():
    assert data.parse("uci20k", "@someone,Positive,\nacha @someone,Positive,\n") == [
        ("acha", "positive")
    ]


def test_parse_uci20k_fixes_typo_and_drops_conflicts():
    raw = (
        "Wah je wah,Positive,\n"
        "bakwas,Neative,\n"
        "theek,Positive,\n"
        "theek,Negative,\n"  # same text, conflicting label -> dropped
        "WAH JE WAH,Positive,\n"  # duplicate after normalize
        "khali,,\n"
    )
    assert sorted(data.parse("uci20k", raw)) == [("bakwas", "negative"), ("wah je wah", "positive")]


def test_parse_rusad_bom_and_column_order():
    raw = "﻿neg\t bekaar end\npos\tzabardast\n"
    expected = [("bekaar end", "negative"), ("zabardast", "positive")]
    assert sorted(data.parse("rusad", raw)) == expected


def test_model_learns_toy_data():
    pos = ["bohat acha", "zabardast kaam", "acha laga", "bohat khoob", "kamaal hai"] * 4
    neg = ["bakwas", "bohat bura", "bekaar kaam", "ganda hai", "bura laga"] * 4
    clf = model.build().fit(pos + neg, ["positive"] * 20 + ["negative"] * 20)
    probs = model.predict(clf, "Bohat ACHA")
    assert next(iter(probs)) == "positive"
    assert abs(sum(probs.values()) - 1) < 1e-6


def test_cross_validate_toy_data():
    pos = ["bohat acha", "zabardast kaam", "acha laga", "bohat khoob", "kamaal hai"] * 4
    neg = ["bakwas", "bohat bura", "bekaar kaam", "ganda hai", "bura laga"] * 4
    cv = model.cross_validate(pos + neg, ["positive"] * 20 + ["negative"] * 20, folds=5)
    assert cv["folds"] == 5
    assert cv["accuracy_mean"] > 0.9
    assert 0 <= cv["macro_f1_std"] < 0.2


def test_grid_names_real_build_params():
    params = model.build().get_params()
    assert set(model.GRID) <= set(params)
    # Current n-gram defaults are part of the search (C reads "deprecated" on sklearn >= 1.10).
    for key in ("featureunion__tfidfvectorizer-1", "featureunion__tfidfvectorizer-2"):
        assert params[key + "__ngram_range"] in model.GRID[key + "__ngram_range"]


def test_tune_toy_data():
    pos = ["bohat acha", "zabardast kaam", "acha laga", "bohat khoob", "kamaal hai"] * 3
    neg = ["bakwas", "bohat bura", "bekaar kaam", "ganda hai", "bura laga"] * 3
    grid = {"logisticregression__C": [0.5, 2]}
    search = model.tune(pos + neg, ["positive"] * 15 + ["negative"] * 15, grid, n_jobs=1)
    assert search.best_params_["logisticregression__C"] in (0.5, 2)
    assert len(search.cv_results_["params"]) == 2


def test_explain_binary_toy_data():
    pos = ["bohat acha", "zabardast kaam", "acha laga", "bohat khoob", "kamaal hai"] * 4
    neg = ["bakwas", "bohat bura", "bekaar kaam", "ganda hai", "bura laga"] * 4
    clf = model.build().fit(pos + neg, ["positive"] * 20 + ["negative"] * 20)
    # classes_ is [negative, positive]: the negative side uses the negated coefficients.
    for text, word in (("Bohat ACHA", "word:acha"), ("bakwas", "word:bakwas")):
        top = model.explain(clf, text)
        assert 0 < len(top) <= 5
        assert word in dict(top)
        weights = [w for _, w in top]
        assert weights == sorted(weights, reverse=True) and weights[0] > 0


def test_explain_multiclass_toy_data():
    texts = ["acha laga", "zabardast", "bakwas", "bura laga", "theek hai", "normal hai"] * 4
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"] * 4
    clf = model.build().fit(texts, labels)
    top = model.explain(clf, "bakwas", n=3)
    assert len(top) == 3
    assert top[0][0].startswith(("char:", "word:"))
    assert "word:bakwas" in dict(top)


def toy_model():
    pos = ["bohat acha", "zabardast kaam", "acha laga", "bohat khoob", "kamaal hai"] * 4
    neg = ["bakwas", "bohat bura", "bekaar kaam", "ganda hai", "bura laga"] * 4
    return model.build().fit(pos + neg, ["positive"] * 20 + ["negative"] * 20)


def test_predict_csv_appends_label_and_confidence(tmp_path):
    src, out = tmp_path / "in.csv", tmp_path / "out.csv"
    src.write_text('﻿id,comment\n1,Bohat ACHA\n2,"bakwas, bohat bura"\n3,\n', encoding="utf-8")
    assert cli.predict_csv(toy_model(), src, "comment", out) == 3
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert list(rows[0]) == ["id", "comment", "label", "confidence"]
    assert [r["label"] for r in rows[:2]] == ["positive", "negative"]
    assert rows[1]["comment"] == "bakwas, bohat bura"  # original text kept, quoting intact
    assert all(0.5 <= float(r["confidence"]) <= 1 for r in rows)


def test_predict_csv_missing_column(tmp_path):
    src = tmp_path / "in.csv"
    src.write_text("id,comment\n1,acha\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'text' not in .*columns are: id, comment"):
        cli.predict_csv(toy_model(), src, "text", tmp_path / "out.csv")
    assert not (tmp_path / "out.csv").exists()


def test_cross_drops_neutral_and_shared_texts(monkeypatch):
    pos = ["bohat acha", "zabardast kaam", "acha laga", "bohat khoob", "kamaal hai"]
    neg = ["bakwas", "bohat bura", "bekaar kaam", "ganda hai", "bura laga"]
    toy = {
        "uci20k": [(t, "positive") for t in pos]
        + [(t, "negative") for t in neg]
        + [("theek hai", "neutral")],
        "rusad": [("acha laga yaar", "positive"), ("bura laga yaar", "negative")]
        + [("bohat acha", "positive")],  # also in uci20k -> not tested on
    }
    monkeypatch.setattr(data, "load", toy.__getitem__)
    there, back = cli.cross()
    assert (there["train"], there["test"]) == ("uci20k", "rusad")
    assert (there["train_size"], there["test_size"]) == (10, 2)
    assert set(there["classes"]) == {"positive", "negative"}
    assert (back["train_size"], back["test_size"]) == (3, 9)


def test_errors_groups_confident_mistakes_by_pair():
    texts = ["bohat acha", "zabardast kaam", "bakwas", "bohat bura", "bura laga"]
    labels = ["negative", "negative", "positive", "negative", "negative"]
    errs = model.errors(toy_model(), texts, labels, n=1)
    # Two positive-looking texts labeled negative, one negative-looking text labeled positive.
    assert list(errs) == [("negative", "positive"), ("positive", "negative")]
    assert len(errs["negative", "positive"]) == 1  # capped at n
    conf, text = errs["positive", "negative"][0]
    assert text == "bakwas" and 0.5 < conf <= 1


def test_errors_empty_when_all_correct():
    assert model.errors(toy_model(), ["bohat acha", "bakwas"], ["positive", "negative"]) == {}


PYPROJECT = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text("utf-8"))


def test_version_matches_pyproject():
    assert roman_urdu_sentiment.__version__ == PYPROJECT["project"]["version"]


def test_changelog_has_entry_for_current_version():
    changelog = (Path(__file__).parents[1] / "CHANGELOG.md").read_text("utf-8")
    assert f"\n## {roman_urdu_sentiment.__version__} (" in changelog


def test_finetune_deps_stay_out_of_core_install():
    meta = PYPROJECT["project"]
    finetune = " ".join(meta["optional-dependencies"]["finetune"])
    assert "torch" in finetune and "transformers" in finetune
    assert not any(d.startswith(("torch", "transformers")) for d in meta["dependencies"])
