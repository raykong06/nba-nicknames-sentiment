"""Percentage-point versions of the main comparisons, plus the sampling frame size.

The odds ratios in data/final/final_results.md are the main tests. This script reports the same
comparisons as differences in percentage points (linear probability models, standard errors
clustered by player), which is how the talk presented them. Random sample only.

    /usr/local/bin/python3 -m src.analysis.percentage_points   # writes data/final/percentage_points.md
"""
import json
import sqlite3

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src import paths
from src.analysis.summarize_results import add_affiliation, load, md_table

FOUR_FORMS = ["FULL_NAME", "LAST_NAME", "FIRST_NAME", "NICKNAME_NEUTRAL"]
AFF = "C(affiliation, Treatment('{}'))"
FORM = "C(form4, Treatment('LAST_NAME'))"
REF_NAME = {"neutral": "commenters with no team", "other_team_fan": "other-team fans"}


def eligible_comments():
    """Size of the sampling frame: the same rule as src/labeling/label_all_nba.py."""
    con = sqlite3.connect(paths.DB)
    n = con.execute("SELECT COUNT(*) FROM comments WHERE subreddit='nba' AND body NOT IN ('[deleted]','[removed]') "
                    "AND length(body) BETWEEN 30 AND 1000").fetchone()[0]
    con.close()
    return n


def compare(data, formula, term):
    """Difference in percentage points (95% CI, p) from OLS, and the logit odds ratio, both clustered by player."""
    groups = pd.factorize(data.player)[0]
    ols = smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": groups})
    k = next(i for i in ols.params.index if term in i)
    lo, hi = ols.conf_int().loc[k]
    logit = smf.logit(formula, data).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
    return 100 * ols.params[k], 100 * lo, 100 * hi, ols.pvalues[k], np.exp(logit.params[k])


def main():
    d = add_affiliation(load(paths.MENTIONS_FINAL))
    source = {}
    for line in open(paths.MENTIONS_FINAL, encoding="utf-8"):
        r = json.loads(line)
        source[r["comment_id"]] = r["source"]
    d = d[d.comment_id.map(source) == "random"].copy()
    d["neg"] = (d.sentiment == -1).astype(int)
    d["pos"] = (d.sentiment == 1).astype(int)
    d["nick"] = d.is_nickname.astype(int)
    d["form4"] = d.form_detail
    known = d[d.affiliation != "no_team"]          # players on a 2018-19 roster
    four = known[known.form4.isin(FOUR_FORMS)]      # the four main name forms

    rows = []

    def add(label, data, formula, term, adjusted):
        pts, lo, hi, p, odds = compare(data, formula, term)
        rows.append(f"| {label} | {adjusted} | {len(data):,} | {pts:+.1f} ({lo:+.1f} to {hi:+.1f}) | {"<0.001" if p < 0.001 else f"{p:.3f}"} | {odds:.2f} |")

    for y, word in (("pos", "positive"), ("neg", "negative")):
        add(f"Nickname vs. last name: {word}", four, f"{y} ~ {FORM} + {AFF.format('neutral')}", "NICKNAME_NEUTRAL",
            "who is commenting")
    for ref in ("neutral", "other_team_fan"):
        for y, word in (("neg", "negative"), ("pos", "positive")):
            add(f"Own-team fans vs. {REF_NAME[ref]}: {word}", four, f"{y} ~ {AFF.format(ref)} + {FORM}", "T.own_fan]",
                "how the player is named")
        add(f"Own-team fans vs. {REF_NAME[ref]}: uses a nickname", known, f"nick ~ {AFF.format(ref)}", "T.own_fan]", "none")

    shares = (100 * known.groupby("affiliation")[["neg", "pos", "nick"]].mean()).round(1)
    shares = shares.rename(columns={"neg": "negative %", "pos": "positive %", "nick": "nickname %"})
    shares.insert(0, "mentions", known.affiliation.value_counts())

    R = ["# Percentage-point differences and sampling frame\n",
         f"Sampling frame: **{eligible_comments():,}** eligible r/nba comments in April 2019 (not deleted or removed, "
         "30 to 1,000 characters); the random sample was drawn from these.\n",
         f"Random sample: {d.comment_id.nunique():,} comments with a player mention, {len(d):,} mentions. "
         f"Mentions of players on a 2018-19 roster: {len(known):,}; of those, in the four main name forms: {len(four):,}.\n",
         "Differences are percentage points from linear probability models with standard errors clustered by player; "
         "the odds ratio is the matching logistic regression (the main test in final_results.md). "
         "\"Commenters with no team\" (affiliation `neutral`) show no NBA team in their flair, including no flair at all.\n",
         "| Comparison | Adjusted for | n | Points (95% CI) | p | Odds ratio |", "|---|---|---|---|---|---|", *rows,
         "\n## Shares by commenter group (unadjusted)\n", md_table(shares, "commenter group"), ""]
    out = paths.FINAL / "percentage_points.md"
    out.write_text("\n".join(R), encoding="utf-8")
    print("\n".join(R))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
