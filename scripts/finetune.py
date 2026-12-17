"""Fine-tune a small multilingual transformer on the same cleaned data and split as `rus train`.

Prints accuracy and macro F1 on the same test split, in the same form as the README tables.

Colab (Runtime > Change runtime type > GPU), full fine-tune:
    !git clone https://github.com/Junaidjameel773/roman-urdu-sentiment
    %cd roman-urdu-sentiment
    !pip install -q -e ".[finetune]"
    !python scripts/finetune.py --dataset uci20k --epochs 3
    !python scripts/finetune.py --dataset rusad --epochs 3

CPU (slow; freezing the 250k-token embedding matrix keeps AdamW state small):
    uv run --extra finetune python scripts/finetune.py --dataset rusad --epochs 1 \\
        --batch-size 16 --max-length 64 --freeze-embeddings
"""

import argparse
import time

import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from roman_urdu_sentiment import data


def batches(texts, labels, size, tokenizer, max_length, device):
    for i in range(0, len(texts), size):
        enc = tokenizer(
            texts[i : i + size],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        yield enc, torch.tensor(labels[i : i + size], device=device)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dataset", choices=sorted(data.DATASETS), default="uci20k")
    p.add_argument("--model", default="intfloat/multilingual-e5-small")
    p.add_argument("--prefix", default="query: ", help="text prefix the model expects")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--freeze-embeddings", action="store_true", help="train less, use less memory")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_train, x_test, y_train, y_test = data.split(data.load(args.dataset))
    classes = sorted(set(y_train))
    x_train, x_test = [args.prefix + t for t in x_train], [args.prefix + t for t in x_test]
    y_train_ids = [classes.index(y) for y in y_train]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # A checkpoint that already has a classifier head for another label count gets a new one.
    net = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(classes), ignore_mismatched_sizes=True
    )
    if args.freeze_embeddings:
        # multilingual-e5-small: 96M of its 118M weights are the token embedding matrix.
        net.get_input_embeddings().weight.requires_grad = False
    net.to(device)
    opt = torch.optim.AdamW([w for w in net.parameters() if w.requires_grad], lr=args.lr)
    steps = args.epochs * -(-len(x_train) // args.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    start = time.perf_counter()
    gen = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        net.train()
        order = torch.randperm(len(x_train), generator=gen).tolist()
        texts, labels = [x_train[i] for i in order], [y_train_ids[i] for i in order]
        for step, (enc, y) in enumerate(
            batches(texts, labels, args.batch_size, tokenizer, args.max_length, device)
        ):
            loss = net(**enc, labels=y).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            if step % 50 == 0:
                mins = (time.perf_counter() - start) / 60
                print(f"epoch {epoch + 1} step {step} loss={loss.item():.4f} ({mins:.1f} min)")

    net.eval()
    pred = []
    with torch.no_grad():
        for enc, _ in batches(x_test, [0] * len(x_test), 64, tokenizer, args.max_length, device):
            pred += [classes[i] for i in net(**enc).logits.argmax(-1).tolist()]
    acc, f1 = accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")
    mins = (time.perf_counter() - start) / 60
    print(
        f"{args.model} {args.dataset} epochs={args.epochs} train={len(x_train)} "
        f"test={len(x_test)}: accuracy={acc:.3f} macro_f1={f1:.3f} ({mins:.1f} min, {device})"
    )


if __name__ == "__main__":
    main()
