"""Official accuracy scores: every labeler on the locked hand labels, on the same mentions.

    /usr/local/bin/python3 -m src.validation.final_scores     # writes data/final/accuracy.md
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from src.validation import compare_to_hand_labels as C
from src import paths

HAND = str(paths.HAND_LABELS_LOCKED)
RUNS = {"Always neutral": None,
        "Off-the-shelf (whole comment)": str(paths.FINAL / "testset_offshelf.jsonl"),
        "TF-IDF (classical, best on validation)": str(paths.FINAL / "testset_tfidf.jsonl"),
        "RoBERTa, from roberta-base": str(paths.FINAL / "testset_roberta_base.jsonl"),
        "RoBERTa, from tweet-sentiment model": str(paths.FINAL / "testset_tweet_roberta.jsonl"),
        "Gemini 3.5 flash-lite (dataset labels)": str(paths.FINAL / "testset_gemini.jsonl")}


def match(run, r):
    c = run.get(r.comment_id, {})
    v = c.get(r.surface) or next((v for k, v in c.items() if k.lower() == r.surface.lower()), [])
    return v[min(r.occ, len(v) - 1)] if v else None


def ci(d, col, n=2000):
    """95% bootstrap interval for kappa, resampling whole comments."""
    groups = [g[["you", col]].to_numpy() for _, g in d.groupby("comment_id")]
    rng, out = np.random.default_rng(42), []
    for _ in range(n):
        x = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        out.append(cohen_kappa_score(x[:, 0], x[:, 1]))
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    hand = C.load_hand(HAND)
    hand = hand[hand.my_form.notna()]
    skip = set(pd.read_csv(paths.HAND_DISCUSSED, dtype=str).mention_id.astype(int))
    gem = C.load_run(RUNS["Gemini 3.5 flash-lite (dataset labels)"])
    runs = {k: C.load_run(p) for k, p in RUNS.items() if p}
    R = ["# Accuracy on the hand labels\n"]
    sets = [("MAIN: without the rows that shaped the rules", hand[~hand.mention_id.isin(skip)]),
            ("All labeled rows", hand), ("Only the 50 new rows", hand[hand.mention_id >= 200000]),
            ("Original rows only, without the rows that shaped the rules",
             hand[(hand.mention_id < 200000) & ~hand.mention_id.isin(skip)])]
    for title, h in sets:
        x = (h.my_form == "NOT_A_PLAYER").sum()
        p = h[h.my_form != "NOT_A_PLAYER"].copy()
        p["g"] = [match(gem, r) for r in p.itertuples()]
        lost = p.g.isna().sum()
        p = p[p.g.notna()].copy()
        p["you"] = p.my_sentiment.astype(int)
        for k, run in runs.items():
            p[k] = [m["sentiment"] if (m := match(run, r)) else 0 for r in p.itertuples()]
        p["Always neutral"] = 0
        R.append(f"## {title}\n")
        R.append(f"{len(h)} rows: {x} marked not-a-player ({x / len(h):.1%}); {lost} not found in the final labels; "
                 f"**{len(p)} compared**. Your sentiment: neg {(p.you == -1).mean():.0%}, neu {(p.you == 0).mean():.0%}, "
                 f"pos {(p.you == 1).mean():.0%}.\n")
        R += ["| Sentiment labeler | agreement | kappa (95% CI) | macro-F1 |", "|---|---|---|---|"]
        for k in RUNS:
            kap = cohen_kappa_score(p.you, p[k])
            lo, hi = ci(p, k) if k != "Always neutral" else (0, 0)
            R.append(f"| {k} | {(p.you == p[k]).mean():.1%} | {kap:.2f} ({lo:.2f} to {hi:.2f}) | "
                     f"{f1_score(p.you, p[k], average='macro', zero_division=0):.2f} |")
        G = "Gemini 3.5 flash-lite (dataset labels)"
        form = [m["form"] for m in p.g]
        nk = p[(p.my_form == "NICKNAME") & np.array([f == "NICKNAME" for f in form])]
        R.append(f"\nGemini name form: agreement {(p.my_form == form).mean():.1%}, kappa {cohen_kappa_score(p.my_form, form):.2f}. "
                 f"Nickname type: {(nk.my_nickname_kind == [m['nickname_kind'] for m in nk.g]).mean():.1%} of {len(nk)}.")
        op = p[(p.you != 0) & (p[G] != 0)]
        R.append(f"Direction when both see an opinion: {(op.you == op[G]).mean():.1%} (n = {len(op)}). "
                 f"Weighted (linear) kappa: {cohen_kappa_score(p.you, p[G], weights='linear'):.2f}.\n")
        R.append("Gemini sentiment (rows = you, columns = Gemini)\n\n```\n" + pd.crosstab(p.you, p[G]).to_string() + "\n```")
        R.append("Form (rows = you, columns = Gemini)\n\n```\n" + pd.crosstab(p.my_form, pd.Series(form, index=p.index)).to_string() + "\n```\n")
    open(paths.FINAL / "accuracy.md", "w", encoding="utf-8").write("\n".join(R))
    print("\n".join(R))


if __name__ == "__main__":
    main()
