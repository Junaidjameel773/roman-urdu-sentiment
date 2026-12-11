from roman_urdu_sentiment import data, model


def test_normalize():
    assert data.normalize("  Bohat   ACHA\n hai ") == "bohat acha hai"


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
