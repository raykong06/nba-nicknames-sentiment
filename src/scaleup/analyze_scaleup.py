"""RQ1-3 on every eligible r/nba comment: name finder mentions + tuned-RoBERTa sentiment (labeled on Adroit).

The 12,890 comments Gemini labeled are left out: they built the name dictionary and trained the model, so the
analysis uses only comments neither has seen. Same tests as percentage_points.py / player_fixed_effects.py.

    /usr/local/bin/python3 -m src.scaleup.analyze_scaleup            # writes data/final/scaleup_results.md
    /usr/local/bin/python3 -m src.scaleup.analyze_scaleup --blind    # name-blind labels -> scaleup_results_blind.md

Name-blind labels: every target name was replaced by the player's last name before RoBERTa labeled it, so the
label can only come from the rest of the comment. With --blind the report also shows how far each form's labels
moved between the two versions (the part of the sentiment that came from the name itself).
"""
import argparse
import gzip
import json
import sqlite3

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import paths
from src.analysis.percentage_points import AFF, FORM, FOUR_FORMS, REF_NAME, compare
from src.analysis.summarize_results import md_table
from src.data.fan_affiliation import flair_to_team, load_roster

LABELS = paths.SCALEUP / "scaleup_labels.jsonl.gz"
LABELS_BLIND = paths.SCALEUP / "scaleup_labels_blind.jsonl.gz"


def read_labels(path):
    sent = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            sent[r["id"]] = r["sentiment"]
    return sent


def load(labels=None):
    rows = []
    with gzip.open(paths.SCALEUP / "found_mentions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows += [{"comment_id": r["comment_id"], **m} for m in r["mentions"]]
    d = pd.DataFrame(rows)
    d["sentiment"] = (d.comment_id + "|" + d.player).map(read_labels(labels or LABELS))
    missing = d.sentiment.isna().sum()
    d = d[d.sentiment.notna()].copy()
    labeled = {json.loads(l)["comment_id"] for l in open(paths.MENTIONS_FINAL, encoding="utf-8")}
    n_all = len(d)
    d = d[~d.comment_id.isin(labeled)].copy()

    con = sqlite3.connect(paths.DB)
    meta = pd.read_sql_query("SELECT c.id AS comment_id, m.author, m.author_flair_css_class AS css FROM comments c "
                             "JOIN comment_meta m ON c.id = m.id WHERE c.subreddit = 'nba'", con)
    con.close()
    d = d.merge(meta, on="comment_id", how="left")
    roster = load_roster()
    d["player_team"] = d.player.map(roster)
    d["commenter_team"] = d.css.map(flair_to_team)
    d["affiliation"] = np.select(
        [d.player_team.isna(), d.commenter_team.isna(), d.commenter_team == d.player_team],
        ["no_team", "neutral", "own_fan"], "other_team_fan")
    d["form4"] = d.form.where(d.form != "NICKNAME", "NICKNAME_" + d.nickname_kind)
    d["neg"], d["pos"] = (d.sentiment == -1).astype(int), (d.sentiment == 1).astype(int)
    d["nick"] = (d.form == "NICKNAME").astype(int)
    return d, missing, n_all


def fe_fit(data, y, terms, cluster="player"):
    """Linear probability model with player fixed effects (within-player demeaning), clustered SEs."""
    X = pd.get_dummies(data[list(terms)], drop_first=False).astype(float)
    keep = [c for c in X.columns if any(c == f"{t}_{lvl}" for t, lvls in terms.items() for lvl in lvls)]
    X = X[keep]
    Z = pd.concat([data[[y]].astype(float), X], axis=1)
    Z = Z - Z.groupby(data.player.values).transform("mean")
    fit = sm.OLS(Z[y], Z[keep]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(data[cluster])[0]})
    return fit


def fmt(fit, col):
    lo, hi = fit.conf_int().loc[col]
    p = fit.pvalues[col]
    return f"{100 * fit.params[col]:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}), p {'<0.001' if p < 0.001 else f'= {p:.3f}'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", action="store_true")
    blind = ap.parse_args().blind
    d, missing, n_all = load(LABELS_BLIND if blind else LABELS)
    known = d[d.affiliation != "no_team"]
    four = known[known.form4.isin(FOUR_FORMS)].copy()
    R = [f"# Scale-up: all eligible r/nba comments (name finder + tuned RoBERTa{', NAME-BLIND labels' if blind else ''})\n",
         f"{n_all:,} mentions with a RoBERTa label ({missing:,} without one); after leaving out the 12,890 comments "
         f"Gemini labeled: **{len(d):,} mentions** in {d.comment_id.nunique():,} comments, {d.player.nunique():,} players. "
         f"On a 2018-19 roster: {len(known):,}; in the four main forms: {len(four):,}.\n"]

    # RQ1: forms
    share = (100 * d.form4.value_counts(normalize=True)).round(1)
    R += ["## RQ1: name forms (all mentions)\n", md_table(pd.DataFrame({"mentions": d.form4.value_counts(),
                                                                         "%": share}), "form"), ""]
    sent = (100 * d.groupby("form4")[["neg", "pos"]].mean()).round(1)
    sent.insert(0, "mentions", d.form4.value_counts())
    R += ["## Sentiment by form (%)\n", md_table(sent.rename(columns={"neg": "negative %", "pos": "positive %"}), "form"), ""]

    # Main tests (clustered by player), same as percentage_points.py
    rows = []

    def add(label, data, formula, term):
        pts, lo, hi, p, odds = compare(data, formula, term)
        rows.append(f"| {label} | {len(data):,} | {pts:+.1f} ({lo:+.1f} to {hi:+.1f}) | "
                    f"{'<0.001' if p < 0.001 else f'{p:.3f}'} | {odds:.2f} |")

    for y, w in (("pos", "positive"), ("neg", "negative")):
        add(f"Nickname vs. last name: {w}", four, f"{y} ~ {FORM} + {AFF.format('neutral')}", "NICKNAME_NEUTRAL")
    for ref in ("neutral", "other_team_fan"):
        for y, w in (("neg", "negative"), ("pos", "positive")):
            add(f"Own-team fans vs. {REF_NAME[ref]}: {w}", four, f"{y} ~ {AFF.format(ref)} + {FORM}", "T.own_fan]")
        add(f"Own-team fans vs. {REF_NAME[ref]}: uses a nickname", known, f"nick ~ {AFF.format(ref)}", "T.own_fan]")
    R += ["## Main tests (standard errors clustered by player)\n",
          "| Comparison | n | Points (95% CI) | p | Odds ratio |", "|---|---|---|---|---|", *rows, ""]

    # Player fixed effects, clustered by player and by commenter
    four["is_nick"] = (four.form4 == "NICKNAME_NEUTRAL")
    R += ["## Within player (player fixed effects)\n",
          "| Comparison | clustered by player | clustered by commenter |", "|---|---|---|"]
    for y, w in (("pos", "positive"), ("neg", "negative")):
        terms = {"form4": ["FULL_NAME", "FIRST_NAME", "NICKNAME_NEUTRAL"], "affiliation": ["own_fan", "other_team_fan"]}
        a, b = fe_fit(four, y, terms), fe_fit(four, y, terms, "author")
        R.append(f"| Nickname vs. last name: {w} | {fmt(a, 'form4_NICKNAME_NEUTRAL')} | {fmt(b, 'form4_NICKNAME_NEUTRAL')} |")
    for y, w in (("neg", "negative"), ("pos", "positive")):
        terms = {"affiliation": ["own_fan", "other_team_fan"], "form4": ["FULL_NAME", "FIRST_NAME", "NICKNAME_NEUTRAL"]}
        a, b = fe_fit(four, y, terms), fe_fit(four, y, terms, "author")
        R.append(f"| Own-team fans vs. no team: {w} | {fmt(a, 'affiliation_own_fan')} | {fmt(b, 'affiliation_own_fan')} |")
    terms = {"affiliation": ["own_fan", "other_team_fan"]}
    a, b = fe_fit(known, "nick", terms), fe_fit(known, "nick", terms, "author")
    R += [f"| Own-team fans vs. no team: uses a nickname | {fmt(a, 'affiliation_own_fan')} | {fmt(b, 'affiliation_own_fan')} |", ""]

    # Praising and mocking nicknames
    pm = d[d.form4.isin(["NICKNAME_PRAISING", "NICKNAME_MOCKING"])]
    top = (pm.assign(s=pm.surface.str.lower()).groupby(["form4", "s", "player"])
           .agg(mentions=("neg", "size"), neg=("neg", "mean"), pos=("pos", "mean"))
           .sort_values("mentions", ascending=False).head(20))
    top[["neg", "pos"]] = (100 * top[["neg", "pos"]]).round(0)
    top = top.reset_index()
    R += ["## Praising and mocking nicknames\n",
          f"{(d.form4 == 'NICKNAME_PRAISING').sum():,} praising and {(d.form4 == 'NICKNAME_MOCKING').sum():,} mocking mentions, "
          f"of {pm.player.nunique()} players.\n",
          md_table(top.set_index("s").rename(columns={"neg": "negative %", "pos": "positive %"}), "nickname"), ""]
    pmp = d[d.player.isin(pm.player.unique()) & d.form4.isin(["LAST_NAME", "FIRST_NAME", "FULL_NAME",
                                                               "NICKNAME_NEUTRAL", "NICKNAME_PRAISING", "NICKNAME_MOCKING"])]
    terms = {"form4": ["FULL_NAME", "FIRST_NAME", "NICKNAME_NEUTRAL", "NICKNAME_PRAISING", "NICKNAME_MOCKING"]}
    # Few players have such nicknames, so clustering by player would give unreliable p-values: cluster by commenter
    R += [f"Within player ({pmp.player.nunique()} players who have a praising or mocking nickname; vs. their last name; "
          "player fixed effects; standard errors clustered by commenter, because too few players have such nicknames "
          "to cluster by player):\n", "| Form | positive | negative |", "|---|---|---|"]
    fp, fn = fe_fit(pmp, "pos", terms, "author"), fe_fit(pmp, "neg", terms, "author")
    for f in ("NICKNAME_PRAISING", "NICKNAME_MOCKING", "NICKNAME_NEUTRAL"):
        R.append(f"| {f} | {fmt(fp, 'form4_' + f)} | {fmt(fn, 'form4_' + f)} |")
    R.append("")

    shares = (100 * known.groupby("affiliation")[["neg", "pos", "nick"]].mean()).round(1)
    shares.insert(0, "mentions", known.affiliation.value_counts())
    R += ["## Shares by commenter group (unadjusted)\n",
          md_table(shares.rename(columns={"neg": "negative %", "pos": "positive %", "nick": "nickname %"}), "group"), ""]
    if blind:
        aware = (d.comment_id + "|" + d.player).map(read_labels(LABELS))
        d["pos_aware"], d["neg_aware"] = (aware == 1).astype(int), (aware == -1).astype(int)
        g = d.groupby("form4")
        move = pd.DataFrame({"mentions": g.size(),
                             "label changed %": (100 * g.apply(lambda x: (x.sentiment != aware[x.index]).mean())).round(1),
                             "positive %, name seen": (100 * g.pos_aware.mean()).round(1),
                             "positive %, name-blind": (100 * g.pos.mean()).round(1),
                             "negative %, name seen": (100 * g.neg_aware.mean()).round(1),
                             "negative %, name-blind": (100 * g.neg.mean()).round(1)})
        R += ["## How much of the label came from the name itself\n",
              "Same mentions labeled twice: with the name as written, and with it replaced by the player's last name.\n",
              md_table(move, "form"), ""]
    out = paths.FINAL / ("scaleup_results_blind.md" if blind else "scaleup_results.md")
    out.write_text("\n".join(R), encoding="utf-8")
    print("\n".join(R))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
