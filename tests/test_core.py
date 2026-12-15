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
