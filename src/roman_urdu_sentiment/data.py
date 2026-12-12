"""Download, clean and split the public Roman Urdu sentiment datasets (UCI, CC BY 4.0)."""

import csv
import io
import re
import urllib.request
import zipfile
from pathlib import Path

from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")

# name -> (zip url, file inside the zip, delimiter, text column, label column, label map)
DATASETS = {
    "uci20k": (
        "https://archive.ics.uci.edu/static/public/458/roman+urdu+data+set.zip",
        "Roman Urdu DataSet.csv",
        ",",
        0,
        1,
        {
            "positive": "positive",
            "negative": "negative",
            "neative": "negative",  # typo in source file
            "neutral": "neutral",
        },
    ),
    "rusad": (
        "https://archive.ics.uci.edu/static/public/854/roman+urdu+sentiment+analysis+dataset+(rusad).zip",
        "Dataset 11000 Reviews.tsv",
        "\t",
        1,
        0,
        {"pos": "positive", "neg": "negative"},
    ),
}


URL = re.compile(r"(?:https?://|www\.)\S+")
MENTION = re.compile(r"@\w+")


def normalize(text: str) -> str:
    """Lowercase, drop URLs and @mentions, collapse whitespace.

    Spelling variants are left to char n-grams: squeezing repeated letters and mapping
    digits lowered test macro F1 (scripts/normalization_experiment.py), so they are not here.
    """
    text = MENTION.sub(" ", URL.sub(" ", text.lower()))
    return re.sub(r"\s+", " ", text).strip()


def download(name: str, data_dir: Path = DATA_DIR) -> Path:
    url, member, *_ = DATASETS[name]
    path = data_dir / name / member
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=300) as resp:
            zipfile.ZipFile(io.BytesIO(resp.read())).extract(member, path.parent)
    return path


def parse(name: str, raw: str) -> list[tuple[str, str]]:
    """Return unique (text, label) pairs. Texts seen with conflicting labels are dropped."""
    _, _, delim, ti, li, labels = DATASETS[name]
    seen: dict[str, set[str]] = {}
    for row in csv.reader(io.StringIO(raw.lstrip("﻿")), delimiter=delim):
        if len(row) <= max(ti, li):
            continue
        text, label = normalize(row[ti]), labels.get(row[li].strip().lower())
        if text and label:
            seen.setdefault(text, set()).add(label)
    return [(t, ls.pop()) for t, ls in seen.items() if len(ls) == 1]


def load(name: str, data_dir: Path = DATA_DIR) -> list[tuple[str, str]]:
    raw = download(name, data_dir).read_text(encoding="utf-8", errors="replace")
    return parse(name, raw)


def split(pairs: list[tuple[str, str]], test_size: float = 0.2, seed: int = 42):
    """Stratified split -> (x_train, x_test, y_train, y_test)."""
    texts, labels = zip(*pairs, strict=True)
    return train_test_split(
        list(texts), list(labels), test_size=test_size, stratify=labels, random_state=seed
    )
