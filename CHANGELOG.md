# Changelog

## 1.1.0 (2026-12-17)

- `scripts/finetune.py` fine-tunes a multilingual transformer on the `rus train` split, with an optional `finetune` extra (torch, transformers). 1 epoch on CPU with multilingual-e5-small: macro F1 0.597 on UCI 20k, 0.784 on RUSAD (#27).

## 1.0.0 (2026-12-17)

First stable release. Test-split numbers for the shipped models: UCI 20k accuracy 0.683, macro F1 0.673; RUSAD accuracy 0.821, macro F1 0.821 (`uv run rus train --dataset <name>`).

### Core (v0.1)

- Download, clean, de-duplicate and split the UCI Roman Urdu (20k) and RUSAD (11k) datasets; texts with conflicting labels are dropped.
- TF-IDF char 2-5 + word 1-2 n-grams with logistic regression.
- `rus train` and `rus predict` CLI, Gradio demo.

### Better models (v0.2)

- `rus train --cv N`: stratified k-fold cross-validation, mean ± std (#14).
- `rus cross`: train on one dataset, test on the other (#15).
- Frozen transformer embeddings baseline, `scripts/embeddings_baseline.py` (#16).
- Spelling normalization experiment; URL and @mention stripping kept in `data.normalize` (#18).
- Hyperparameter search on the training split, `model.tune` and `scripts/hyperparam_search.py`; defaults kept (#19).
- `rus explain` and `model.explain`: top n-grams behind a prediction (#20).

### Serving (v0.3)

- Browser demo in `web/` (model runs in JavaScript) and Hugging Face links (#17).
- `rus predict --file`: batch prediction from CSV (#21).
- FastAPI app with `POST /predict` and `GET /health` (#22).
- Dockerfile for the Gradio demo, built and smoke-tested in CI (#23).

### Polish (v0.4)

- Model card, `MODEL_CARD.md` (#24).
- Error analysis: `scripts/errors.py` and `model.errors` list the most confident wrong predictions per confusion pair (#25).
