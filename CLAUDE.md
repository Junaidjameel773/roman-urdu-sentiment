# roman-urdu-sentiment

Rules for work in this repo:
- Only work on public repos owned by Junaidjameel773; never touch private repos.
- One issue per PR, with "Closes #N" in the body.
- `uv run ruff check .`, `uv run ruff format --check .` and `uv run pytest` must pass before merging.
- Every number in the README must come from a real run of `rus train` (or a script in the repo). Never invent or round up metrics.
- Datasets are downloaded at runtime from UCI (CC BY 4.0). Never commit data/ or models/.
- Update the README Features table when a feature ships.
- No AI attribution in commits, PRs or code.
- Keep code simple: stdlib and scikit-learn first, new dependencies only when clearly needed.
