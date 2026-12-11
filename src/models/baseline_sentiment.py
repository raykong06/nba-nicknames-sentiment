"""Off-the-shelf sentiment baseline vs. Gemini's targeted sentiment labels.

A standard pretrained sentiment model scores the WHOLE comment. Gemini labels
sentiment toward EACH player. This script gives every mention its comment's
score from the off-the-shelf model and measures agreement with Gemini, overall
and split by comments that mention one player vs. several. If agreement drops
for multi-player comments, comment-level sentiment isn't enough and the task
needs a target-aware model.

Gemini's labels are not ground truth, so this reports agreement (accuracy and
Cohen's kappa), not accuracy against gold labels.

Usage (from reddit/):
    python3 -m src.models.baseline_sentiment                       # uses pilot_mentions.jsonl
    python3 -m src.models.baseline_sentiment --inp snapshot_mentions.jsonl
"""
import argparse
import json

import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from transformers import pipeline
from src import paths

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
LABEL_TO_INT = {"negative": -1, "neutral": 0, "positive": 1}


def load(path):
    comments, mentions = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if not rec["mentions"]:
                continue
            n_players = len({m["player"] for m in rec["mentions"]})
            comments.append({"comment_id": rec["comment_id"], "body": rec["body"],
                             "n_players": n_players})
            for m in rec["mentions"]:
                mentions.append({"comment_id": rec["comment_id"], "player": m["player"],
                                 "gemini": m["sentiment"], "n_players": n_players})
    return pd.DataFrame(comments), pd.DataFrame(mentions)


def report(name, sub):
    if len(sub) == 0:
        print(f"{name}: no mentions")
        return None
    acc = (sub["gemini"] == sub["baseline"]).mean()
    kappa = cohen_kappa_score(sub["gemini"], sub["baseline"])
    print(f"{name:<38} mentions={len(sub):>4}  agreement={acc:.3f}  kappa={kappa:.3f}")
    return acc, kappa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", default=str(paths.PILOT))
    parser.add_argument("--out", default=str(paths.RESULTS / "baseline_sentiment_results.csv"))
    parser.add_argument("--jsonl-out", default=None,
                        help="also write a labeled-format JSONL (for compare_to_hand_labels.py)")
    args = parser.parse_args()

    comments, mentions = load(args.inp)
    print(f"{len(comments)} comments with player mentions, {len(mentions)} mentions")

    device = "mps" if torch.backends.mps.is_available() else (0 if torch.cuda.is_available() else -1)
    clf = pipeline("sentiment-analysis", model=MODEL, device=device,
                   truncation=True, max_length=512)
    preds = clf(comments["body"].tolist(), batch_size=32)
    comments["baseline"] = [LABEL_TO_INT[p["label"].lower()] for p in preds]

    df = mentions.merge(comments[["comment_id", "baseline"]], on="comment_id")
    df.to_csv(args.out, index=False)

    if args.jsonl_out:
        # Same labeled-JSONL format, with every mention given its comment's score,
        # so compare_to_hand_labels.py can score this model against the hand labels
        by_comment = dict(zip(comments["comment_id"], comments["baseline"]))
        with open(args.inp, encoding="utf-8") as f, open(args.jsonl_out, "w", encoding="utf-8") as out:
            for line in f:
                rec = json.loads(line)
                if rec["comment_id"] not in by_comment:
                    continue
                rec["mentions"] = [{**m, "sentiment": int(by_comment[rec["comment_id"]])}
                                   for m in rec["mentions"]]
                rec["model"] = MODEL
                out.write(json.dumps(rec) + "\n")
        print(f"Wrote {args.jsonl_out}")

    print("\nAgreement between the off-the-shelf model (whole comment) and Gemini (per player):")
    report("All mentions", df)
    report("Comments naming 1 player", df[df["n_players"] == 1])
    report("Comments naming 2+ players", df[df["n_players"] >= 2])

    # How often Gemini gives different players in one comment different sentiment,
    # which a comment-level model can't express at all
    multi = df[df["n_players"] >= 2].groupby("comment_id")["gemini"].nunique()
    if len(multi):
        print(f"\nMulti-player comments where Gemini gives players different sentiment: "
              f"{(multi > 1).sum()} of {len(multi)} ({(multi > 1).mean():.0%})")

    print("\nConfusion matrix (rows = Gemini, columns = off-the-shelf; order −1, 0, +1):")
    print(confusion_matrix(df["gemini"], df["baseline"], labels=[-1, 0, 1]))
    print(f"\nPer-mention results written to {args.out}")


if __name__ == "__main__":
    main()
