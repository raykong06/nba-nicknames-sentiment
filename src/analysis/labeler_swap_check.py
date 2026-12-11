"""Do the conclusions change if RoBERTa labels the sentiment instead of Gemini?

Uses the cross-fitted RoBERTa labels from src/models/roberta_tune.py (every comment labeled by a model that never
saw it; hand-label comments by the model trained on all other comments) and reruns the main tests on the same
mentions, with only the sentiment labels swapped.

    /usr/local/bin/python3 -m src.analysis.labeler_swap_check [--dir data/labels/roberta_tuning]
    # writes data/final/labeler_swap_check.md
"""
import argparse
import json
import os
import tempfile

from src import paths
from src.analysis.percentage_points import AFF, FORM, FOUR_FORMS, compare
from src.analysis.summarize_results import add_affiliation, load

TESTS = [  # (label, outcome, formula, term, rows)
    ("Nickname vs. last name: positive", "pos", "{y} ~ " + FORM + " + " + AFF.format("neutral"), "NICKNAME_NEUTRAL", "four"),
    ("Nickname vs. last name: negative", "neg", "{y} ~ " + FORM + " + " + AFF.format("neutral"), "NICKNAME_NEUTRAL", "four"),
    ("Own-team vs. no team: negative", "neg", "{y} ~ " + AFF.format("neutral") + " + " + FORM, "T.own_fan]", "four"),
    ("Own-team vs. no team: positive", "pos", "{y} ~ " + AFF.format("neutral") + " + " + FORM, "T.own_fan]", "four"),
    ("Own-team vs. other-team: negative", "neg", "{y} ~ " + AFF.format("other_team_fan") + " + " + FORM, "T.own_fan]", "four"),
    ("Own-team vs. other-team: positive", "pos", "{y} ~ " + AFF.format("other_team_fan") + " + " + FORM, "T.own_fan]", "four"),
]


def merged_roberta_file(folder):
    """crossfit labels + test-comment labels -> one JSONL covering every comment in mentions_final."""
    recs = {}
    for name in ("crossfit_labels.jsonl", "testset_roberta_tuned.jsonl"):
        for line in open(os.path.join(folder, name), encoding="utf-8"):
            r = json.loads(line)
            recs[r["comment_id"]] = r
    final = [json.loads(line) for line in open(paths.MENTIONS_FINAL, encoding="utf-8")]
    missing = [r["comment_id"] for r in final if r["comment_id"] not in recs]
    assert not missing, f"{len(missing)} comments have no RoBERTa label"
    out = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    for r in final:  # keep Gemini's mentions and forms; take only the sentiment from RoBERTa
        rob = recs[r["comment_id"]]["mentions"]   # same mentions, same order (roberta_tune.write_labels)
        assert [(m["player"], m["surface"]) for m in rob] == [(m["player"], m["surface"]) for m in r["mentions"]]
        ms = [{**m, "sentiment": rm["sentiment"]} for m, rm in zip(r["mentions"], rob)]
        out.write(json.dumps({**r, "mentions": ms}) + "\n")
    out.close()
    return out.name


def frame(path):
    d = add_affiliation(load(path))
    src = {}
    for line in open(paths.MENTIONS_FINAL, encoding="utf-8"):
        r = json.loads(line)
        src[r["comment_id"]] = r["source"]
    d["sample"] = d.comment_id.map(src)
    d["neg"] = (d.sentiment == -1).astype(int)
    d["pos"] = (d.sentiment == 1).astype(int)
    d["form4"] = d.form_detail
    return d


def fmt(est):
    pts, lo, hi, p, odds = est
    return f"{pts:+.1f} ({lo:+.1f} to {hi:+.1f}), OR {odds:.2f}, p {'<0.001' if p < 0.001 else f'= {p:.3f}'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(paths.LABELS / "roberta_tuning"))
    a = ap.parse_args()
    gem = frame(paths.MENTIONS_FINAL)
    rob = frame(merged_roberta_file(a.dir))
    agree = (gem.sentiment.values == rob.sentiment.values).mean()
    R = ["# Labeler swap check: Gemini vs. cross-fitted RoBERTa sentiment\n",
         f"Same mentions and name forms; only sentiment differs. RoBERTa agrees with Gemini on {agree:.1%} of the "
         f"{len(gem):,} mentions. Percentage points (95% CI), odds ratio and p, standard errors clustered by player.\n"]
    for name, keep in (("Random sample (main)", lambda d: d[d["sample"] == "random"]), ("All 12,890 comments", lambda d: d)):
        R += [f"## {name}\n", "| Test | Gemini labels | RoBERTa labels |", "|---|---|---|"]
        for label, y, formula, term, rows in TESTS:
            cells = []
            for d in (gem, rob):
                x = keep(d)
                x = x[(x.affiliation != "no_team") & x.form4.isin(FOUR_FORMS)]
                cells.append(fmt(compare(x, formula.format(y=y), term)))
            R.append(f"| {label} | {cells[0]} | {cells[1]} |")
        shares = {lab: keep(d).groupby("form4")[["neg", "pos"]].mean().loc[["NICKNAME_NEUTRAL", "LAST_NAME"]] * 100
                  for lab, d in (("Gemini", gem), ("RoBERTa", rob))}
        R.append("\nShares (neg % / pos %): " + "; ".join(
            f"{lab}: nickname {s.loc['NICKNAME_NEUTRAL', 'neg']:.1f}/{s.loc['NICKNAME_NEUTRAL', 'pos']:.1f}, "
            f"last name {s.loc['LAST_NAME', 'neg']:.1f}/{s.loc['LAST_NAME', 'pos']:.1f}" for lab, s in shares.items()) + "\n")
    out = paths.FINAL / "labeler_swap_check.md"
    out.write_text("\n".join(R), encoding="utf-8")
    print("\n".join(R))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
