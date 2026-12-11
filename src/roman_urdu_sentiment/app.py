"""Gradio demo. Run: uv run --extra demo python -m roman_urdu_sentiment.app"""

import gradio as gr

from . import model
from .cli import MODEL_DIR, train

DATASET = "uci20k"
path = MODEL_DIR / f"{DATASET}.joblib"
if not path.exists():
    train(DATASET)  # ~1 minute on a laptop CPU
clf = model.load(path)

demo = gr.Interface(
    fn=lambda text: model.predict(clf, text),
    inputs=gr.Textbox(label="Roman Urdu text", placeholder="yeh drama bohat acha tha"),
    outputs=gr.Label(label="Sentiment"),
    title="Roman Urdu Sentiment",
    examples=["yeh drama bohat acha tha", "bilkul bakwas service hai", "kal meeting 3 bajay hai"],
)

if __name__ == "__main__":
    demo.launch()
