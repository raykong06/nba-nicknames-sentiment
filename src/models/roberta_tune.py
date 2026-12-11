"""Tune the targeted-sentiment RoBERTa, then cross-fit it over the whole labeled set. Runs on a GPU (Colab).

    python roberta_tune.py tune      --out OUT   # train each config in CONFIGS, pick the best by validation macro-F1
    python roberta_tune.py crossfit  --out OUT   # 5-fold out-of-fold labels for every comment, with the winner

All choices are made on VALIDATION agreement with Gemini's labels. The hand-labeled test comments are never
used for training or for choosing; the winner is scored on them once, afterwards, on the Mac.

Outputs in OUT (point it at Google Drive so a disconnect loses nothing; finished steps are skipped on rerun):
  tuning_results.json        validation scores of every config, and the winner
  testset_roberta_tuned.jsonl   the winner's labels for the hand-labeled test comments
  model_best/                the winner, trained on all non-test comments (for scaling up later)
  crossfit_labels.jsonl      every comment in the labeled set, sentiment from a model that never saw it
"""
import argparse
import json
import os
import random
import shutil
from collections import Counter

import numpy as np
import torch
from datasets import Dataset
from sklearn.model_selection import KFold
from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding, TrainingArguments,
                          set_seed)

try:
    from src.models import train_roberta_sentiment as T
    from src import paths
    LABELED = str(paths.MENTIONS_FINAL)
except ImportError:  # flat copy in Colab
    import train_roberta_sentiment as T
    LABELED = "mentions_final.jsonl"

SEED = T.RANDOM_SEED
MAX_LEN = 384
TWEET_BASE = "cardiffnlp/twitter-roberta-base-sentiment-latest"
# Fixed before any run. "A" repeats the current official model (validation macro-F1 0.690 on 2026-11-30).
CONFIGS = {
    "A_tweet_base_lr2e-5_ep4": dict(base=TWEET_BASE, lr=2e-5, epochs=4, batch=16, accum=1),
    "B_tweet_base_lr1e-5_ep6": dict(base=TWEET_BASE, lr=1e-5, epochs=6, batch=16, accum=1),
    "C_tweet_base_lr3e-5_ep3": dict(base=TWEET_BASE, lr=3e-5, epochs=3, batch=16, accum=1),
    "D_siebert_large_lr1e-5_ep4": dict(base="siebert/sentiment-roberta-large-english", lr=1e-5, epochs=4, batch=8, accum=2),
    "E_tweet_large_lr1e-5_ep4": dict(base="cardiffnlp/twitter-roberta-large-2022-154m", lr=1e-5, epochs=4, batch=8, accum=2),
}


def split_records():
    """Non-test records, and the same 90/10 validation split by comment as train_roberta_sentiment.py."""
    held_out = T.test_set_comment_ids()
    records = [r for r in T.load_labeled(LABELED) if r["comment_id"] not in held_out]
    ids = sorted({r["comment_id"] for r in records})
    random.Random(SEED).shuffle(ids)
    val_ids = set(ids[: max(1, int(len(ids) * 0.1))])
    return records, val_ids, held_out


def encode_dataset(examples, tok):
    ds = Dataset.from_list(examples).map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN), batched=True)
    return ds.remove_columns([c for c in ds.column_names if c not in ("input_ids", "attention_mask", "label")])


def train_one(cfg, train_recs, val_recs, workdir):
    """Train one config; keep the epoch with the best validation macro-F1. Returns (trainer, tokenizer, metrics)."""
    set_seed(SEED)
    train_ex, val_ex = T.player_examples(train_recs), T.player_examples(val_recs)
    tok = T.load_tokenizer(cfg["base"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["base"], num_labels=3, ignore_mismatched_sizes=True,
        id2label={i: str(l) for i, l in enumerate(T.LABELS)}, label2id={str(l): i for i, l in enumerate(T.LABELS)})
    model.resize_token_embeddings(len(tok))
    counts = Counter(e["label"] for e in train_ex)
    total = sum(counts.values())
    weights = torch.tensor([(total / (3 * max(counts.get(i, 1), 1))) ** 0.5 for i in range(3)], dtype=torch.float32)
    steps = -(-len(train_ex) // (cfg["batch"] * cfg["accum"])) * cfg["epochs"]
    args = TrainingArguments(
        output_dir=workdir, eval_strategy="epoch", save_strategy="epoch", learning_rate=cfg["lr"],
        per_device_train_batch_size=cfg["batch"], gradient_accumulation_steps=cfg["accum"],
        per_device_eval_batch_size=32, num_train_epochs=cfg["epochs"], warmup_steps=max(1, int(0.1 * steps)),
        weight_decay=0.01, fp16=torch.cuda.is_available(), load_best_model_at_end=True,
        metric_for_best_model="macro_f1", save_total_limit=1, save_only_model=True, report_to="none", seed=SEED)
    trainer = T.WeightedTrainer(model=model, args=args, train_dataset=encode_dataset(train_ex, tok),
                                eval_dataset=encode_dataset(val_ex, tok), processing_class=tok,
                                data_collator=DataCollatorWithPadding(tok), compute_metrics=T.compute_metrics,
                                class_weights=weights)
    trainer.train()
    metrics = trainer.evaluate()
    shutil.rmtree(workdir, ignore_errors=True)   # checkpoints; the best model stays in memory
    return trainer, tok, {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}


def predict(model, tok, records):
    """(comment_id, player) -> label in {-1, 0, 1}."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    ex = T.player_examples(records, with_labels=False)
    out = {}
    for i in range(0, len(ex), 64):
        batch = ex[i:i + 64]
        enc = tok([e["text"] for e in batch], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            pred = model(**enc).logits.argmax(-1).tolist()
        out.update({(e["comment_id"], e["player"]): T.LABELS[p] for e, p in zip(batch, pred)})
    return out


def write_labels(records, preds, path, tag):
    """Same format as the labeled JSONL, with sentiment replaced; pairs the marker can't place stay neutral."""
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            ms = [{**m, "sentiment": preds.get((r["comment_id"], m["player"]), 0)} for m in r["mentions"]]
            f.write(json.dumps({**r, "model": tag, "mentions": ms}) + "\n")


def tune(out):
    results_path = os.path.join(out, "tuning_results.json")
    results = json.load(open(results_path)) if os.path.exists(results_path) else {}
    records, val_ids, held_out = split_records()
    tr = [r for r in records if r["comment_id"] not in val_ids]
    va = [r for r in records if r["comment_id"] in val_ids]
    for name, cfg in CONFIGS.items():
        if name in results:
            print(f"{name}: done already, validation macro-F1 {results[name]['eval_macro_f1']:.4f}")
            continue
        print(f"\n===== {name} =====", flush=True)
        _, _, m = train_one(cfg, tr, va, "/tmp/tune_run")
        results[name] = m
        json.dump(results, open(results_path, "w"), indent=1)
        print(f"{name}: validation macro-F1 {m['eval_macro_f1']:.4f}, accuracy {m['eval_accuracy']:.4f}", flush=True)
        torch.cuda.empty_cache()
    best = max(CONFIGS, key=lambda n: results[n]["eval_macro_f1"])
    results["winner"] = best
    json.dump(results, open(results_path, "w"), indent=1)
    print(f"\nWinner (chosen on validation only): {best}")

    # Retrain the winner on the same split, label the test comments once, and save it for scaling up
    trainer, tok, _ = train_one(CONFIGS[best], tr, va, "/tmp/best_run")
    test_recs = [r for r in T.load_labeled(LABELED) if r["comment_id"] in held_out]
    write_labels(test_recs, predict(trainer.model, tok, test_recs), os.path.join(out, "testset_roberta_tuned.jsonl"),
                 f"roberta-tuned:{best}")
    trainer.save_model(os.path.join(out, "model_best"))
    tok.save_pretrained(os.path.join(out, "model_best"))
    print("Saved the test-set labels and model_best/")


def crossfit(out, folds=5):
    """Every non-test comment gets its label from a model trained on the other folds (inner 10% for epoch choice)."""
    results = json.load(open(os.path.join(out, "tuning_results.json")))
    cfg = CONFIGS[results["winner"]]
    records, _, _ = split_records()
    ids = np.array(sorted({r["comment_id"] for r in records}))
    by_id = {r["comment_id"]: r for r in records}
    for k, (tr_idx, te_idx) in enumerate(KFold(folds, shuffle=True, random_state=SEED).split(ids)):
        part = os.path.join(out, f"crossfit_fold{k}.jsonl")
        if os.path.exists(part):
            print(f"fold {k}: done already")
            continue
        pool = list(ids[tr_idx])
        random.Random(SEED + k).shuffle(pool)
        inner_val = set(pool[: len(pool) // 10])
        tr = [by_id[i] for i in pool if i not in inner_val]
        va = [by_id[i] for i in inner_val]
        te = [by_id[i] for i in ids[te_idx]]
        print(f"\n===== fold {k + 1}/{folds}: train {len(tr)}, choose epoch on {len(va)}, label {len(te)} comments =====", flush=True)
        trainer, tok, m = train_one(cfg, tr, va, f"/tmp/cf{k}")
        write_labels(te, predict(trainer.model, tok, te), part, f"roberta-crossfit:{results['winner']}")
        print(f"fold {k + 1}: inner validation macro-F1 {m['eval_macro_f1']:.4f}", flush=True)
        del trainer
        torch.cuda.empty_cache()
    with open(os.path.join(out, "crossfit_labels.jsonl"), "w", encoding="utf-8") as f:
        for k in range(folds):
            f.write(open(os.path.join(out, f"crossfit_fold{k}.jsonl"), encoding="utf-8").read())
    print("Wrote crossfit_labels.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "crossfit"])
    ap.add_argument("--out", default="roberta_tuning")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"tune": tune, "crossfit": crossfit}[a.cmd](a.out)
