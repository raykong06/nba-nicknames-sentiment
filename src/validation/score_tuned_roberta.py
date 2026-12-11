"""Score the tuned RoBERTa (roberta_tune.py winner) once on the locked hand labels, next to the existing labelers.

Same mentions and matching as final_scores.py (MAIN set: without the rows that shaped the rules).
    /usr/local/bin/python3 -m src.validation.score_tuned_roberta   # writes data/final/accuracy_tuned_roberta.md
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from src import paths
from src.validation import compare_to_hand_labels as C
from src.validation import final_scores as F

TUNED = str(paths.ROOT / "data" / "labels" / "roberta_tuning" / "testset_roberta_tuned.jsonl")
TUNING = paths.ROOT / "data" / "labels" / "roberta_tuning" / "tuning_results.json"
G, OLD, NEW = "Gemini 3.5 flash-lite (dataset labels)", "RoBERTa, from tweet-sentiment model", "RoBERTa, tuned"


def paired_diff(p, a, b, n=2000):
    """95% bootstrap interval for kappa(a) - kappa(b), resampling whole comments."""
    groups = [g[["you", a, b]].to_numpy() for _, g in p.groupby("comment_id")]
    rng, out = np.random.default_rng(42), []
    for _ in range(n):
        x = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        out.append(cohen_kappa_score(x[:, 0], x[:, 1]) - cohen_kappa_score(x[:, 0], x[:, 2]))
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    hand = C.load_hand(F.HAND)
    hand = hand[hand.my_form.notna()]
    skip = set(pd.read_csv(paths.HAND_DISCUSSED, dtype=str).mention_id.astype(int))
    h = hand[~hand.mention_id.isin(skip)]
    p = h[h.my_form != "NOT_A_PLAYER"].copy()
    gem = C.load_run(F.RUNS[G])
    p["g"] = [F.match(gem, r) for r in p.itertuples()]
    p = p[p.g.notna()].copy()
    p["you"] = p.my_sentiment.astype(int)
    runs = {k: C.load_run(v) for k, v in F.RUNS.items() if v}
    runs[NEW] = C.load_run(TUNED)
    missing = sum(F.match(runs[NEW], r) is None for r in p.itertuples())
    for k, run in runs.items():
        p[k] = [m["sentiment"] if (m := F.match(run, r)) else 0 for r in p.itertuples()]
    p["Always neutral"] = 0

    t = json.load(open(TUNING))
    R = ["# Tuned RoBERTa on the hand labels\n",
         "Settings were chosen only by validation macro-F1 against Gemini's labels (835 validation examples); "
         "the hand labels were used once, afterward.\n",
         "| Setting | validation macro-F1 | validation accuracy |", "|---|---|---|"]
    R += [f"| {k}{' (winner)' if k == t['winner'] else ''} | {v['eval_macro_f1']:.3f} | {v['eval_accuracy']:.3f} |"
          for k, v in t.items() if k != "winner"]
    R += [f"\n## MAIN set: {len(p)} mentions compared ({missing} not found in the tuned file, counted as neutral)\n",
          "| Labeler | agreement | kappa (95% CI) | macro-F1 | neg found | pos found | neg precision | pos precision | direction flips |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k in ["Always neutral", *[k for k in F.RUNS if k != "Always neutral"], NEW]:
        y, z = p.you, p[k]
        lo, hi = F.ci(p, k) if k != "Always neutral" else (0, 0)
        rec = lambda s: ((y == s) & (z == s)).sum() / max((y == s).sum(), 1)
        prec = lambda s: ((y == s) & (z == s)).sum() / max((z == s).sum(), 1)
        flips = ((y * z) == -1).sum()
        R.append(f"| {k} | {(y == z).mean():.1%} | {cohen_kappa_score(y, z):.2f} ({lo:.2f} to {hi:.2f}) | "
                 f"{f1_score(y, z, average='macro', zero_division=0):.2f} | {rec(-1):.0%} | {rec(1):.0%} | "
                 f"{prec(-1):.0%} | {prec(1):.0%} | {flips} |")
    for a, b in [(NEW, OLD), (G, NEW)]:
        lo, hi = paired_diff(p, a, b)
        d = cohen_kappa_score(p.you, p[a]) - cohen_kappa_score(p.you, p[b])
        R.append(f"\nKappa difference, {a} minus {b}: {d:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}).")
    R.append(f"\nTuned RoBERTa agrees with Gemini on {(p[NEW] == p[G]).mean():.1%} of these mentions.")
    R.append("\nTuned RoBERTa sentiment (rows = you, columns = tuned RoBERTa)\n\n```\n"
             + pd.crosstab(p.you, p[NEW]).to_string() + "\n```\n")
    open(paths.FINAL / "accuracy_tuned_roberta.md", "w", encoding="utf-8").write("\n".join(R))
    print("\n".join(R))


if __name__ == "__main__":
    main()
