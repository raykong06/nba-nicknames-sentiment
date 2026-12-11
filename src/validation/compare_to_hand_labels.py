"""Score any labeling run against your blind hand labels.

Works for the original Gemini labels and for re-labels (Gemini with new
instructions, Claude models): give it one or more labeled JSONL files and it
matches each hand-labeled mention to the same mention in that file (same
comment, same surface text, same occurrence), then reports agreement and
Cohen's kappa for form, nickname type and sentiment, plus how many
hand-labeled mentions the run missed.

Usage (from reddit/):
    python3 -m src.validation.compare_to_hand_labels pilot_mentions.jsonl testset_gemini_v2.jsonl
"""
import json
import sys
from collections import defaultdict

import pandas as pd
from sklearn.metrics import cohen_kappa_score
from src import paths

FORM = {"full": "FULL_NAME", "last": "LAST_NAME", "first": "FIRST_NAME",
        "nick": "NICKNAME", "x": "NOT_A_PLAYER"}
KIND = {"n": "NEUTRAL", "p": "PRAISING", "m": "MOCKING"}
SENT = {"pos": 1, "neu": 0, "neg": -1}


def load_hand(path=paths.HAND_ROUND1):
    h = pd.read_csv(path, dtype=str).fillna("")
    h["mention_id"] = h["mention_id"].astype(int)
    h["my_form"] = h["my_form"].str.strip().str.lower().map(FORM)
    h["my_nickname_kind"] = h["my_nickname_kind"].str.strip().str.lower().map(KIND).fillna("NA")
    h["my_sentiment"] = h["my_sentiment"].str.strip().str.lower().map(SENT)
    # Occurrence of this surface within its comment (mention_id order = original order)
    h = h.sort_values("mention_id")
    h["occ"] = h.groupby(["comment_id", "surface"]).cumcount()
    return h


def load_run(path):
    """comment_id -> {surface: [mention, ...] in output order}"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            by_surface = defaultdict(list)
            for m in rec["mentions"]:
                by_surface[m["surface"]].append(m)
            out[rec["comment_id"]] = by_surface
    return out


def kappa(a, b):
    return cohen_kappa_score(a, b) if len(set(a) | set(b)) > 1 else float("nan")


def score(path, hand):
    run = load_run(path)
    rows = []
    for _, r in hand.iterrows():
        comment = run.get(r["comment_id"])
        if comment is None:
            rows.append({**r, "status": "comment_not_labeled"})
            continue
        cands = comment.get(r["surface"]) or next(
            (v for k, v in comment.items() if k.lower() == r["surface"].lower()), [])
        if len(cands) > r["occ"]:
            m = cands[r["occ"]]
        elif cands:
            m = cands[-1]
        else:
            rows.append({**r, "status": "missed"})
            continue
        rows.append({**r, "status": "matched", "form": m["form"],
                     "nickname_kind": m.get("nickname_kind", "NA"), "sentiment": m["sentiment"]})
    d = pd.DataFrame(rows)

    real = d[d["my_form"] != "NOT_A_PLAYER"]
    matched = real[real["status"] == "matched"]
    print(f"\n=== {path} ===")
    print(f"Hand-labeled player mentions: {len(real)} | matched: {len(matched)} | "
          f"missed: {(real['status'] == 'missed').sum()} | comment not labeled: "
          f"{(real['status'] == 'comment_not_labeled').sum()}")
    if matched.empty:
        return
    f_ok = matched["my_form"] == matched["form"]
    print(f"Form:          agreement={f_ok.mean():.3f}  kappa={kappa(matched['my_form'], matched['form']):.3f}")
    nick = matched[(matched["my_form"] == "NICKNAME") & (matched["form"] == "NICKNAME")]
    if len(nick):
        k_ok = nick["my_nickname_kind"] == nick["nickname_kind"]
        print(f"Nickname type: agreement={k_ok.mean():.3f}  kappa="
              f"{kappa(nick['my_nickname_kind'], nick['nickname_kind']):.3f}  (n={len(nick)})")
    s = matched.dropna(subset=["my_sentiment"])
    s_ok = s["my_sentiment"].astype(int) == s["sentiment"].astype(int)
    print(f"Sentiment:     agreement={s_ok.mean():.3f}  kappa="
          f"{kappa(s['my_sentiment'].astype(int), s['sentiment'].astype(int)):.3f}")
    print("Sentiment table (rows = you, columns = model):")
    print(pd.crosstab(s["my_sentiment"].astype(int), s["sentiment"].astype(int)).to_string())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="labeled JSONL file(s) to score")
    parser.add_argument("--hand", default=str(paths.HAND_ROUND1),
                        help="hand labels to score against (e.g. hand_label_sample_rechecked.csv)")
    args = parser.parse_args()
    hand = load_hand(args.hand)
    print(f"Hand labels: {args.hand}")
    for path in args.runs:
        score(path, hand)
