"""Targeted sentiment with RoBERTa: sentiment toward ONE player in a comment.

The target player is marked in the input text, so the same comment can get
different labels for different players:
    "<t> LeBron </t> carried, but Westbrook was awful"   -> positive
    "LeBron carried, but <t> Westbrook </t> was awful"   -> negative
Every mention of that player in the comment is marked, since the label is the
commenter's attitude toward the player across the whole comment.

Training data: Gemini's labels (a labeled JSONL such as pilot_mentions.jsonl).
The comments behind hand_label_sample.csv are ALWAYS excluded from training,
so the score on your hand labels is a fair test. Evaluation is against your
hand labels, never Gemini's.

Usage (from reddit/; a GPU in Colab is much faster, a Mac works too):
    python3 -m src.models.train_roberta_sentiment train --train pilot_mentions.jsonl
        -> saves the model to roberta_targeted_sentiment/, then labels the
           test-set comments into testset_roberta.jsonl and scores them
    python3 -m src.models.train_roberta_sentiment predict --inp some_mentions.jsonl --out out.jsonl
        -> fills in `sentiment` for every mention in a labeled-format JSONL
           (form etc. are kept from the input), e.g. for the full r/nba run
"""
import argparse
import csv
import json
import os
import random
import re
import sqlite3
from collections import Counter, defaultdict

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import cohen_kappa_score, f1_score
from torch import nn
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

RANDOM_SEED = 42
BASE_MODEL = "roberta-base"
try:
    from src import paths
    DB_PATH, MODEL_DIR = str(paths.DB), str(paths.MODELS / "roberta_targeted_sentiment")
    HAND_FILES, DEFAULT_TRAIN = (paths.HAND_ROUND1, paths.HAND_ROUND2), str(paths.PILOT)
    TEST_OUT = str(paths.OLD_TESTSETS / "testset_roberta.jsonl")
except ImportError:  # a flat copy of this file, as in the Colab bundles
    DB_PATH, MODEL_DIR = "reddit_sports_corpus.db", "roberta_targeted_sentiment"
    HAND_FILES, DEFAULT_TRAIN = ("hand_label_sample.csv", "hand_label_round2.csv"), "pilot_mentions.jsonl"
    TEST_OUT = "testset_roberta.jsonl"
MARK_OPEN, MARK_CLOSE = "<t>", "</t>"
LABELS = [-1, 0, 1]  # negative, neutral, positive
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
MAX_LEN = 512


# ---------------------------------------------------------
# Building marked examples
# ---------------------------------------------------------
def mark_player(body, surfaces):
    """Wrap every occurrence of the player's surface strings in <t> ... </t>."""
    alts = sorted({s for s in surfaces if s}, key=len, reverse=True)  # longest first
    if not alts:
        return None
    pattern = r"(?<!\w)(" + "|".join(re.escape(s) for s in alts) + r")(?!\w)"
    marked, n = re.subn(pattern, rf"{MARK_OPEN} \1 {MARK_CLOSE}", body)
    return marked if n else None


def load_labeled(path):
    """Labeled JSONL -> list of comment records."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def player_examples(records, with_labels=True):
    """One example per (comment, player). Label = most common Gemini sentiment."""
    examples = []
    for rec in records:
        by_player = defaultdict(list)
        for m in rec["mentions"]:
            by_player[m["player"]].append(m)
        for player, ms in by_player.items():
            text = mark_player(rec["body"], [m["surface"] for m in ms])
            if text is None:
                continue
            ex = {"comment_id": rec["comment_id"], "player": player, "text": text}
            if with_labels:
                ex["label"] = LABEL2ID[Counter(m["sentiment"] for m in ms).most_common(1)[0][0]]
            examples.append(ex)
    return examples


def test_set_comment_ids():
    ids = set()
    for path in HAND_FILES:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                ids |= {r["comment_id"] for r in csv.DictReader(f)}
    return ids


# ---------------------------------------------------------
# Model
# ---------------------------------------------------------
def load_tokenizer(path):
    tok = AutoTokenizer.from_pretrained(path)
    if MARK_OPEN not in tok.get_vocab():
        tok.add_tokens([MARK_OPEN, MARK_CLOSE], special_tokens=True)
    return tok


class WeightedTrainer(Trainer):
    """Cross-entropy with class weights: neutral dominates the data."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits").to(torch.float32)
        weights = self.class_weights.to(logits.device)
        loss = nn.CrossEntropyLoss(weight=weights)(logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return {"macro_f1": f1_score(p.label_ids, preds, average="macro"),
            "accuracy": float((preds == p.label_ids).mean())}


def train(args):
    set_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)

    held_out = test_set_comment_ids()
    # Later files win when a comment appears in more than one (e.g. a re-label)
    by_id = {}
    for path in args.train:
        for r in load_labeled(path):
            if r["comment_id"] not in held_out:
                by_id[r["comment_id"]] = r
    records = list(by_id.values())
    # Validation split by comment, so no comment appears in both
    ids = sorted({r["comment_id"] for r in records})
    random.Random(RANDOM_SEED).shuffle(ids)
    val_ids = set(ids[: max(1, int(len(ids) * 0.1))])
    train_ex = player_examples([r for r in records if r["comment_id"] not in val_ids])
    val_ex = player_examples([r for r in records if r["comment_id"] in val_ids])
    counts = Counter(e["label"] for e in train_ex)
    print(f"Training examples: {len(train_ex)} | validation: {len(val_ex)} | "
          f"test-set comments held out: {len(held_out)}")
    print("Train label counts (neg/neu/pos):", [counts.get(i, 0) for i in range(3)])

    tok = load_tokenizer(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=3,
        id2label={i: str(l) for i, l in enumerate(LABELS)},
        label2id={str(l): i for i, l in enumerate(LABELS)})
    model.resize_token_embeddings(len(tok))
    if args.freeze_layers:
        # Keep the lower layers as pretrained. Embeddings stay trainable so the
        # <t> </t> markers can be learned.
        for layer in model.roberta.encoder.layer[: args.freeze_layers]:
            for param in layer.parameters():
                param.requires_grad = False

    def encode(batch):
        return tok(batch["text"], truncation=True, max_length=args.max_len)

    train_ds = Dataset.from_list(train_ex).map(encode, batched=True)
    val_ds = Dataset.from_list(val_ex).map(encode, batched=True)
    keep = ["input_ids", "attention_mask", "label"]
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in keep])

    # Softened inverse-frequency class weights
    total = sum(counts.values())
    weights = torch.tensor([(total / (3 * max(counts.get(i, 1), 1))) ** 0.5 for i in range(3)],
                           dtype=torch.float32)

    training_args = TrainingArguments(
        output_dir=f"{args.model_dir}_checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=32,
        num_train_epochs=args.epochs,
        # Warm up over the first ~10% of steps (transformers 5 dropped warmup_ratio)
        warmup_steps=max(1, int(0.1 * args.epochs * -(-len(train_ex) // args.batch_size))),
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,
        save_only_model=True,
        report_to="none",
        seed=RANDOM_SEED,
    )
    trainer = WeightedTrainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tok, data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics, class_weights=weights,
    )
    trainer.train()
    print("Validation (vs. Gemini labels):", trainer.evaluate())
    trainer.save_model(args.model_dir)
    tok.save_pretrained(args.model_dir)
    print(f"Saved model to {args.model_dir}/")

    # Label the held-out test-set comments, using the mention spans from the training file
    test_records = [r for path in args.train for r in load_labeled(path) if r["comment_id"] in held_out]
    predict_records(test_records, args.test_out, args.model_dir, args.max_len)
    print("\nScore against your hand labels with:\n"
          f"  python3 -m src.validation.compare_to_hand_labels {args.test_out}")


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
def predict_records(records, out_path, model_dir, max_len=MAX_LEN):
    tok = load_tokenizer(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device).eval()

    examples = player_examples(records, with_labels=False)
    preds = {}
    for start in range(0, len(examples), 32):
        batch = examples[start:start + 32]
        enc = tok([e["text"] for e in batch], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            labels = model(**enc).logits.argmax(dim=-1).tolist()
        for e, l in zip(batch, labels):
            preds[(e["comment_id"], e["player"])] = LABELS[l]

    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            mentions = []
            for m in rec["mentions"]:
                m = dict(m)
                m["sentiment"] = preds.get((rec["comment_id"], m["player"]), 0)
                mentions.append(m)
            f.write(json.dumps({**rec, "model": "roberta-targeted", "mentions": mentions}) + "\n")
    print(f"Wrote {len(records)} comments ({len(preds)} player predictions) to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", nargs="+", default=[DEFAULT_TRAIN],
                   help="Gemini-labeled JSONL file(s) to train on")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--base-model", default=BASE_MODEL,
                   help="e.g. distilroberta-base: faster, fits an 8 GB Mac")
    t.add_argument("--max-len", type=int, default=MAX_LEN,
                   help="max tokens per comment (256 covers nearly all comments here)")
    t.add_argument("--batch-size", type=int, default=16, help="lower it if training stalls on a Mac")
    t.add_argument("--freeze-layers", type=int, default=0, help="freeze this many lower layers")
    t.add_argument("--model-dir", default=MODEL_DIR)
    t.add_argument("--test-out", default=TEST_OUT)
    p = sub.add_parser("predict")
    p.add_argument("--inp", required=True, help="labeled-format JSONL with mentions")
    p.add_argument("--out", required=True)
    p.add_argument("--model-dir", default=MODEL_DIR)
    p.add_argument("--max-len", type=int, default=MAX_LEN)
    args = parser.parse_args()

    if args.cmd == "train":
        train(args)
    else:
        predict_records(load_labeled(args.inp), args.out, args.model_dir, args.max_len)


if __name__ == "__main__":
    main()
