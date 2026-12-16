from fastapi.testclient import TestClient

from roman_urdu_sentiment import api, model


def toy_model():
    pos = ["bohat acha", "zabardast kaam", "acha laga", "bohat khoob", "kamaal hai"] * 4
    neg = ["bakwas", "bohat bura", "bekaar kaam", "ganda hai", "bura laga"] * 4
    return model.build().fit(pos + neg, ["positive"] * 20 + ["negative"] * 20)


def client(tmp_path, monkeypatch):
    path = tmp_path / "uci20k.joblib"
    monkeypatch.setattr(api, "MODEL_PATH", path)
    monkeypatch.setattr(api, "train", lambda dataset: model.save(toy_model(), path))
    return TestClient(api.app)


def test_health(tmp_path, monkeypatch):
    with client(tmp_path, monkeypatch) as c:
        assert c.get("/health").json() == {"status": "ok"}


def test_predict_trains_missing_model_then_predicts(tmp_path, monkeypatch):
    with client(tmp_path, monkeypatch) as c:
        assert (tmp_path / "uci20k.joblib").exists()
        r = c.post("/predict", json={"text": "Bohat ACHA"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "positive"
    assert list(body["probabilities"]) == ["positive", "negative"]
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6


def test_predict_rejects_empty_and_too_long_text(tmp_path, monkeypatch):
    with client(tmp_path, monkeypatch) as c:
        assert c.post("/predict", json={"text": ""}).status_code == 422
        assert c.post("/predict", json={"text": "a" * (api.MAX_CHARS + 1)}).status_code == 422
        assert c.post("/predict", json={"text": "a" * api.MAX_CHARS}).status_code == 200
        assert c.post("/predict", json={}).status_code == 422
