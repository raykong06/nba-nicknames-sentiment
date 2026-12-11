"""Player fixed-effects check: compare name forms and commenter groups WITHIN each player.

Adds every player as their own category (linear probability models, standard errors clustered by
player), so stars who are both nicknamed more and discussed differently can't drive the results.
Only players with mentions in both groups being compared contribute to each estimate.
Shown next to the same comparisons without fixed effects, on the same rows.

    /usr/local/bin/python3 -m src.analysis.player_fixed_effects   # writes data/final/player_fixed_effects.md
"""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src import paths
from src.analysis.summarize_results import add_affiliation, load

FOUR_FORMS = ["FULL_NAME", "LAST_NAME", "FIRST_NAME", "NICKNAME_NEUTRAL"]
AFF = "C(affiliation, Treatment('neutral'))"
FORM = "C(form4, Treatment('LAST_NAME'))"


def fit(data, formula, term):
    groups = pd.factorize(data.player)[0]
    r = smf.ols(formula, data).fit(cov_type="cluster", cov_kwds={"groups": groups})
    k = next(i for i in r.params.index if term in i)
    lo, hi = r.conf_int().loc[k]
    return 100 * r.params[k], 100 * lo, 100 * hi, r.pvalues[k]


def fmt(est):
    pts, lo, hi, p = est
    return f"{pts:+.1f} ({lo:+.1f} to {hi:+.1f}), p {'<0.001' if p < 0.001 else f'= {p:.3f}'}"


def main():
    d = add_affiliation(load(paths.MENTIONS_FINAL))
    source = {}
    for line in open(paths.MENTIONS_FINAL, encoding="utf-8"):
        r = json.loads(line)
        source[r["comment_id"]] = r["source"]
    d["sample"] = d.comment_id.map(source)
    d["neg"] = (d.sentiment == -1).astype(int)
    d["pos"] = (d.sentiment == 1).astype(int)
    d["nick"] = d.is_nickname.astype(int)
    d["form4"] = d.form_detail

    R = ["# Player fixed-effects check\n",
         "Percentage points (95% CI) from linear probability models with standard errors clustered by player. "
         "\"Without\" adjusts as in percentage_points.md; \"with player fixed effects\" also compares within each player. "
         "Both use the same rows. \"Players informative\" counts players mentioned in both groups being compared.\n"]

    for name, sample in (("Random sample (main)", d[d["sample"] == "random"]), ("All 12,890 comments (check)", d)):
        known = sample[sample.affiliation != "no_team"]
        four = known[known.form4.isin(FOUR_FORMS)]
        R += [f"## {name}\n", "| Comparison | n | Players informative | Without | With player fixed effects |",
              "|---|---|---|---|---|"]

        # 1. Nickname vs. last name (rows with one of the two forms of interest drive the contrast)
        both = four.groupby("player").form4.agg(lambda f: {"NICKNAME_NEUTRAL", "LAST_NAME"} <= set(f)).sum()
        for y, word in (("pos", "positive"), ("neg", "negative")):
            base = fit(four, f"{y} ~ {FORM} + {AFF}", "NICKNAME_NEUTRAL")
            fe = fit(four, f"{y} ~ {FORM} + {AFF} + C(player)", "NICKNAME_NEUTRAL")
            R.append(f"| Nickname vs. last name: {word} | {len(four):,} | {both} | {fmt(base)} | {fmt(fe)} |")

        # 2. Own-team fans vs. commenters with no team, talking about the same player
        both = four.groupby("player").affiliation.agg(lambda a: {"own_fan", "neutral"} <= set(a)).sum()
        for y, word in (("neg", "negative"), ("pos", "positive")):
            base = fit(four, f"{y} ~ {AFF} + {FORM}", "T.own_fan]")
            fe = fit(four, f"{y} ~ {AFF} + {FORM} + C(player)", "T.own_fan]")
            R.append(f"| Own-team fans vs. no team: {word} | {len(four):,} | {both} | {fmt(base)} | {fmt(fe)} |")
        both = known.groupby("player").affiliation.agg(lambda a: {"own_fan", "neutral"} <= set(a)).sum()
        base = fit(known, f"nick ~ {AFF}", "T.own_fan]")
        fe = fit(known, f"nick ~ {AFF} + C(player)", "T.own_fan]")
        R.append(f"| Own-team fans vs. no team: uses a nickname | {len(known):,} | {both} | {fmt(base)} | {fmt(fe)} |")
        R.append("")

    out = paths.FINAL / "player_fixed_effects.md"
    out.write_text("\n".join(R), encoding="utf-8")
    print("\n".join(R))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
