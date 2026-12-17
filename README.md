<div align="center">

# roman-urdu-sentiment

**A 4 MB sentiment classifier for Roman Urdu that trains in under a minute on a laptop CPU.**

[![CI](https://github.com/Junaidjameel773/roman-urdu-sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/Junaidjameel773/roman-urdu-sentiment/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Release](https://img.shields.io/github/v/release/Junaidjameel773/roman-urdu-sentiment)](https://github.com/Junaidjameel773/roman-urdu-sentiment/releases/latest)
![Status](https://img.shields.io/badge/status-stable-brightgreen)


**[Live demo](https://huggingface.co/spaces/JJ-773/roman-urdu-sentiment)** (runs in your browser) · **[Model on Hugging Face](https://huggingface.co/JJ-773/roman-urdu-sentiment)**

</div>

Roman Urdu is Urdu written in Latin letters, the way most Pakistanis type on WhatsApp, YouTube and Facebook. It has no standard spelling ("nahi", "nhi" and "nahin" are the same word), so word-level models and English-first tools struggle with it.

This project trains a small, fast classifier on two public Roman Urdu datasets and reports reproducible numbers on a held-out test split.

## Results

Held-out 20% stratified test split, `random_state=42`, after removing duplicate texts and texts with conflicting labels. Reproduce with `uv run rus train --dataset <name>`.

| Dataset | Classes | Train / test | Model | Accuracy | Macro F1 |
|---|---|---|---|---|---|
| UCI Roman Urdu (20k) | positive / neutral / negative | 15,591 / 3,898 | TF-IDF char + word n-grams, logistic regression | **0.683** | **0.673** |
| RUSAD (11k) | positive / negative | 8,767 / 2,192 | TF-IDF char + word n-grams, logistic regression | **0.821** | **0.821** |

### TF-IDF vs transformer embeddings

Same cleaned data and test split. The frozen rows encode each text with a pretrained multilingual sentence model and train logistic regression on the embeddings. Reproduce with `uv run --with sentence-transformers python scripts/embeddings_baseline.py`.

The fine-tuned row trains multilingual-e5-small end to end with a classification head: 1 epoch on the laptop CPU below, batch size 16, texts cut to 64 tokens, token embedding matrix frozen so 21.6M of the 118M weights are trained (13.2 min on RUSAD, 21.6 min on UCI 20k). Reproduce with `uv run --extra finetune python scripts/finetune.py --dataset <name> --epochs 1 --batch-size 16 --max-length 64 --freeze-embeddings`. A full fine-tune for 3 epochs needs a GPU; the script docstring has the Colab commands.

| Model | Size | UCI 20k macro F1 | RUSAD macro F1 |
|---|---|---|---|
| TF-IDF char + word n-grams, logistic regression | about 4 MB | **0.673** | **0.821** |
| multilingual-e5-small, fine-tuned 1 epoch on CPU (embeddings frozen) | 118M params | 0.597 | 0.784 |
| multilingual-e5-small (frozen), logistic regression | 118M params | 0.563 | 0.749 |
| paraphrase-multilingual-MiniLM-L12-v2 (frozen), logistic regression | 118M params | 0.532 | 0.703 |

### Cross-validation

Stratified 5-fold cross-validation on the full cleaned dataset (`StratifiedKFold`, `random_state=42`), mean ± std over folds. Reproduce with `uv run rus train --dataset <name> --cv 5`.

| Dataset | Texts | Model | Accuracy | Macro F1 |
|---|---|---|---|---|
| UCI Roman Urdu (20k) | 19,489 | TF-IDF char + word n-grams, logistic regression | 0.673 ± 0.008 | 0.662 ± 0.009 |
| RUSAD (11k) | 10,959 | TF-IDF char + word n-grams, logistic regression | 0.831 ± 0.007 | 0.831 ± 0.007 |

The single-split numbers above differ from the CV means by at most 0.011.

### Spelling normalization

Each rule applied on its own on top of lowercasing, to train and test texts, on the same test split. Reproduce with `uv run python scripts/normalization_experiment.py`.

| Rule | UCI 20k texts changed | UCI 20k test macro F1 | RUSAD texts changed | RUSAD test macro F1 |
|---|---|---|---|---|
| none (baseline) | 0 | 0.6732 | 0 | 0.8212 |
| squeeze 3+ repeated letters to 2 | 2,156 | 0.6725 | 2,738 | 0.8193 |
| strip URLs | 2 | 0.6746 | 0 | 0.8212 |
| strip @mentions | 12 | 0.6740 | 0 | 0.8212 |
| map digits to 0 | 2,796 | 0.6735 | 1,493 | 0.8198 |
| strip URLs + @mentions | 14 | 0.6755 | 0 | 0.8212 |

Only URL and @mention stripping improve macro F1 without hurting either dataset, so only they are in `data.normalize`. The gain is small: 14 texts change, and 5-fold CV macro F1 on UCI 20k moves from 0.6631 to 0.6635, well inside one standard deviation (0.004). Squeezing repeats lowers test macro F1 on both datasets and mapping digits lowers it on RUSAD; character n-grams already cover those variants.

One UCI 20k text is only an @mention, so it is now empty and dropped. That leaves 19,489 texts and shifts the split, so the shipped UCI 20k model scores 0.6735 test macro F1 (tables above), not 0.6755.

### Hyperparameter search

3-fold stratified grid search on the training split only (test split untouched), scored by macro F1, over C in {0.5, 1, 2, 4}, char n-gram max in {4, 5, 6} and word n-grams (1, 1) or (1, 2): 24 configs per dataset. The best config is then fit on the full training split and scored once on the test split. Reproduce with `uv run python scripts/hyperparam_search.py` (5.7 min for both datasets on the laptop CPU below).

| Dataset | Best config (CV) | CV macro F1 | Test macro F1, best | Test macro F1, current defaults |
|---|---|---|---|---|
| UCI 20k | C=1, char 2-5, word 1-2 (current defaults) | 0.6472 | 0.6735 | 0.6735 |
| RUSAD | C=1, char 2-6, word 1-2 | 0.8274 | 0.8207 | 0.8212 |

The defaults stay as they are: they win the search on UCI 20k, and on RUSAD the CV winner scores lower on the test split. The top 5 configs on each dataset are within 0.0011 CV macro F1 of each other, so the model is not sensitive to these settings.

### Cross-dataset

Train the TF-IDF model on all of one dataset, test on all of the other. Neutral rows are dropped from UCI 20k, and test texts that also appear in the training set are removed. Reproduce with `uv run rus cross`.

| Train on | Test on | Train / test | Accuracy | Macro F1 |
|---|---|---|---|---|
| UCI 20k (positive / negative) | RUSAD | 11,044 / 10,948 | 0.762 | 0.761 |
| RUSAD | UCI 20k (positive / negative) | 10,959 / 11,033 | 0.683 | 0.682 |

A UCI-trained model scores 0.762 on RUSAD against 0.821 for a model trained on RUSAD itself, so the model transfers across sources but loses about 6 points of accuracy.

The TF-IDF model is about 4 MB, trains in 22 s (20k) or 4 s (11k), and predicts in about 5 ms per text on a laptop CPU (Intel Core i5-8350U, no GPU).

**Takeaway:** on Roman Urdu, character n-grams beat frozen multilingual transformer embeddings by 7 to 14 macro F1 points on both datasets. The pretrained model has seen little romanized Urdu, while char n-grams absorb spelling variation directly. One epoch of CPU fine-tuning closes part of the gap (+3.4 macro F1 on UCI 20k, +3.5 on RUSAD over frozen embeddings) but still trails TF-IDF by 7.6 and 3.7 points. A full GPU fine-tune has not been run yet.

Confusion matrix (UCI 20k, rows are true labels, columns are predictions):

| | negative | neutral | positive |
|---|---|---|---|
| **negative** | 612 | 316 | 119 |
| **neutral** | 180 | 1300 | 209 |
| **positive** | 107 | 303 | 752 |

Most errors are between neutral and a polar class, not between positive and negative.

### Error analysis

The most confident wrong predictions on the UCI 20k test split, grouped by (true, predicted) pair. Reproduce with `uv run python scripts/errors.py` (top 10 per pair, add `--dataset rusad` for RUSAD).

| Text | True | Predicted | Confidence |
|---|---|---|---|
| well done hahaha | negative | neutral | 0.966 |
| 😁😁👍 | positive | neutral | 0.918 |
| beshak waalaikumassalam app sab ko bhi jumma mubarak inshaallah zaror dua main yad rakhe gy | neutral | positive | 0.994 |
| maza ah gya | negative | positive | 0.782 |
| pia ka maah e ramzan k doraan andron e mulk parwazon k kirayon me 20 feesad kami ka elaan | positive | negative | 0.760 |

What they show:

- **Short texts with no sentiment words go neutral.** Laughter, emoji, tags and questions ("well done hahaha", "😁😁👍", "uncle ko tag kron.?") make up most of the top negative→neutral and positive→neutral errors. Sarcasm ("well done") needs context the model does not have.
- **Prayers and greetings are learned as positive.** 192 of the 247 UCI 20k texts containing the word "dua" (prayer) are labeled positive, so neutral-labeled greetings like the jumma mubarak reply above are predicted positive with high confidence.
- **Some confident errors are label noise.** "maza ah gya" (that was fun) is labeled negative. Errors like this cap what any model can score on this dataset.
- **News headlines carry little signal.** The PIA headline (a 20% fare cut for domestic flights in Ramadan) is labeled positive, but it is reported in neutral news language, so the model has no sentiment words to go on.

## Features

| Feature | Status |
|---|---|
| Dataset download, cleaning, de-duplication, conflict removal | Done |
| Spelling normalization experiment (URL and @mention stripping kept) | Done |
| Hyperparameter search on the training split (`model.tune`, defaults kept) | Done |
| TF-IDF char + word n-gram model with probabilities | Done |
| `rus` CLI: train + evaluate, predict | Done |
| Explain predictions: top n-grams per class (`rus explain`, `model.explain`) | Done |
| Batch prediction from CSV (`rus predict --file`) | Done |
| Stratified k-fold cross-validation (`--cv N`) | Done |
| Cross-dataset evaluation (`rus cross`) | Done |
| Error analysis: most confident wrong predictions per confusion pair (`scripts/errors.py`) | Done |
| Gradio web demo | Done |
| Docker image for the Gradio demo (built in CI) | Done |
| Fine-tuned transformer comparison (`scripts/finetune.py`, 1-epoch CPU run; full GPU run pending) | Done |
| Browser demo on Hugging Face Spaces (no server, model runs in JavaScript) | Done |
| Models and model card on Hugging Face Hub | Done |
| Model card in the repo ([MODEL_CARD.md](MODEL_CARD.md): intended use, data, metrics, limitations) | Done |
| FastAPI endpoint (`POST /predict`, `GET /health`) | Done |
| v1.0.0 release with trained models and metrics attached ([CHANGELOG.md](CHANGELOG.md)) | Done |

## How it works

```mermaid
flowchart LR
    A[UCI zip files] --> B[parse + normalize: lowercase, strip URLs and @mentions]
    B --> C[dedupe, drop conflicting labels]
    C --> D[stratified 80/20 split]
    D --> E[TF-IDF: char 2-5 grams + word 1-2 grams]
    E --> F[logistic regression]
    F --> G[model.joblib + metrics.json]
    G --> H[CLI / Gradio demo]
```

## Quick start

```bash
git clone https://github.com/Junaidjameel773/roman-urdu-sentiment
cd roman-urdu-sentiment
uv sync
uv run rus train                       # downloads UCI 20k, trains, prints the report
uv run rus predict "yeh drama bohat acha tha"
```

```
positive  0.949
neutral   0.028
negative  0.023
```

Web demo:

```bash
uv run --extra demo python -m roman_urdu_sentiment.app
```

Or with Docker (trains the UCI 20k model during the build, then serves the demo):

```bash
docker build -t roman-urdu-sentiment .
docker run -p 7860:7860 roman-urdu-sentiment   # open http://localhost:7860
```

## Browser demo

`web/` is a static page that runs the model in JavaScript, so it can be hosted for free (Hugging Face static Space, GitHub Pages). `web/sentiment.js` re-implements the scikit-learn TF-IDF + logistic regression pipeline. On all 3,898 test texts it gives the same label as Python, with probabilities within 2e-7.

```bash
uv run rus train
uv run python scripts/export_web.py   # writes web/model.json.gz (1.6 MB) and web/check.json
node scripts/check_web.mjs            # fails if JS and Python disagree
cd web && python -m http.server       # open http://localhost:8000
```

Link to a prefilled demo with `?q=`, for example `?q=yeh+drama+bohat+acha+tha`.

## Usage

| Command | What it does |
|---|---|
| `rus train --dataset uci20k` | 3-class model (positive / neutral / negative) |
| `rus train --dataset rusad` | 2-class model (positive / negative) |
| `rus train --cv 5` | also run stratified 5-fold CV, print mean ± std |
| `rus cross` | train on one dataset, test on the other, both directions |
| `rus predict "<text>" --dataset uci20k` | class probabilities, highest first |
| `rus predict --file in.csv --column text --out out.csv` | copy a CSV, adding `label` and `confidence` columns |
| `rus explain "<text>" --dataset uci20k` | predicted class and the 5 n-grams that pushed it there |

Data is cached in `data/`, models and metrics in `models/`. Both are git-ignored.

From Python:

```python
from pathlib import Path
from roman_urdu_sentiment import model

clf = model.load(Path("models/uci20k.joblib"))
model.predict(clf, "bilkul bakwas service hai")
model.explain(clf, "bilkul bakwas service hai")  # [(feature, weight), ...], top 5
```

`rus explain` multiplies each n-gram's TF-IDF value by its logistic regression coefficient for the predicted class and prints the largest:

```
$ uv run rus explain "yeh drama bohat acha tha"
positive 0.949, top features:
  +0.342  'word:acha'
  +0.272  'char: ach'
  +0.196  'char: ac'
  +0.159  'word:bohat acha'
  +0.151  'char: acha'
```

### HTTP API

```bash
uv run --extra api uvicorn roman_urdu_sentiment.api:app   # trains models/uci20k.joblib first if missing
```

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | | `{"status": "ok"}` |
| `POST /predict` | `{"text": "yeh drama bohat acha tha"}` | `{"label": "positive", "probabilities": {"positive": 0.949, "neutral": 0.028, "negative": 0.023}}` |

`text` must be 1 to 2,000 characters, otherwise the response is 422. Probabilities are ordered highest first (shown rounded here). Interactive docs at `/docs`.

## Limitations

- Mixed sentences are hard: "khana theek tha magar delivery bohat late thi" (the food was fine but delivery was very late) comes out positive at 0.525.
- Both datasets are mostly social media comments, so scores on formal text or product reviews may differ.
- Only load model files you trained yourself: joblib uses pickle.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Roadmap

- **v0.1 Core:** data pipeline, TF-IDF model, CLI, Gradio demo, benchmark (done)
- **v0.2 Better models:** cross-validation, cross-dataset tests, spelling normalization, hyperparameter search, explanations (done)
- **v0.3 Serving:** FastAPI endpoint, Docker image, batch prediction, Hugging Face demo (done)
- **v0.4 Polish:** error analysis, model card, v1.0.0 release (done)
- **v1.1 GPU experiments:** fine-tuned transformer comparison (script and 1-epoch CPU numbers done, full GPU run pending)

Release notes are in [CHANGELOG.md](CHANGELOG.md). The [v1.0.0 release](https://github.com/Junaidjameel773/roman-urdu-sentiment/releases/tag/v1.0.0) has the trained `uci20k` and `rusad` models and their `metrics.json` attached.

## Data and credits

- [Roman Urdu Data Set](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set), Zareen Sharf, UCI Machine Learning Repository, CC BY 4.0.
- [Roman Urdu Sentiment Analysis Dataset (RUSAD)](https://archive.ics.uci.edu/dataset/854/roman+urdu+sentiment+analysis+dataset+rusad), Khawar Mehmood, Daryl Essam, Muhammad Kamran Malik, UCI Machine Learning Repository, CC BY 4.0. Paper: Mehmood, Essam and Shafi, "Sentiment Analysis System for Roman Urdu", Advances in Intelligent Systems and Computing, 2018.

The datasets contain unfiltered social media text, including offensive language.

## License

MIT
