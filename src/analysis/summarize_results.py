"""Summary of sub-questions 1-3 on a labeled JSONL, written as a Markdown report.

  SQ1  How often each name form is used, overall and by commenter affiliation.
  SQ2  Sentiment by name form, including logistic regressions with standard
       errors clustered by player (mentions of the same player aren't
       independent; LeBron alone has dozens), and the within-player comparison.
  SQ3  Own-team fan / other-team fan / neutral commenter vs. form and sentiment.

Writes summary_report.md plus figures in figures/<tag>/.

Usage (from reddit/):
    python3 -m src.analysis.summarize_results --inp data/labels/snapshot_v2.jsonl --tag v2
"""
import argparse
import json
import os
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency, wilcoxon

from src.data.fan_affiliation import DB_PATH, TEAM_SUBREDDIT, flair_to_team, load_roster, norm_name
from src.analysis.plot_sentiment import plot_sentiment_by_form, plot_within_player
from src import paths

FORM_LABEL = {"FULL_NAME": "Full name", "LAST_NAME": "Last name", "FIRST_NAME": "First name",
              "NICKNAME_NEUTRAL": "Neutral nickname", "NICKNAME_PRAISING": "Praising nickname",
              "NICKNAME_MOCKING": "Mocking nickname", "NICKNAME_NA": "Nickname (type missing)"}
AFF_LABEL = {"own_fan": "Own-team fan", "other_team_fan": "Other-team fan",
             "neutral": "Neutral (no team)", "no_team": "Player not on a 2018-19 roster"}


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for m in rec["mentions"]:
                rows.append({"comment_id": rec["comment_id"], "created_utc": rec["created_utc"], **m})
    df = pd.DataFrame(rows)
    df["form_detail"] = df["form"].where(df["form"] != "NICKNAME", "NICKNAME_" + df["nickname_kind"])
    df["is_nickname"] = df["form"] == "NICKNAME"
    return df


def add_affiliation(df):
    con = sqlite3.connect(DB_PATH)
    ids = df["comment_id"].unique().tolist()
    meta = pd.read_sql_query(
        f"SELECT c.id AS comment_id, c.subreddit, m.author_flair_css_class FROM comments c "
        f"JOIN comment_meta m ON c.id = m.id WHERE c.id IN ({','.join('?' * len(ids))})", con, params=ids)
    con.close()
    df = df.merge(meta, on="comment_id", how="left")
    roster = load_roster()
    df["commenter_team"] = [TEAM_SUBREDDIT.get(s) or flair_to_team(c)
                            for s, c in zip(df["subreddit"], df["author_flair_css_class"])]
    df["player_team"] = df["player"].map(lambda p: roster.get(norm_name(p)))

    def aff(r):
        if pd.isna(r["player_team"]):
            return "no_team"
        if pd.isna(r["commenter_team"]):
            return "neutral"
        return "own_fan" if r["commenter_team"] == r["player_team"] else "other_team_fan"

    df["affiliation"] = df.apply(aff, axis=1)
    return df


def pct_table(ct):
    return (ct.div(ct.sum(axis=1), axis=0) * 100).round(1)


def md_table(df, index_label=""):
    cols = [index_label] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    def fmt(v):
        if isinstance(v, (float, np.floating)) and float(v).is_integer() and abs(v) >= 1:
            return f"{int(v):,}"
        return str(v)

    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row.values]) + " |")
    return "\n".join(lines)


def clustered_logit(formula, data, groups):
    fit = smf.logit(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": groups}, disp=0)
    ci = fit.conf_int()
    out = pd.DataFrame({
        "odds ratio": np.exp(fit.params).round(2),
        "95% CI": [f"{np.exp(lo):.2f}–{np.exp(hi):.2f}" for lo, hi in ci.values],
        "p": fit.pvalues.map(lambda p: f"{p:.3f}" if p >= 0.001 else "<0.001"),
    })
    return out.drop(index="Intercept")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", default=str(paths.LABELS / "snapshot_v2.jsonl"))
    parser.add_argument("--tag", default="v2")
    parser.add_argument("--out", default=str(paths.RESULTS / "summary_report.md"))
    args = parser.parse_args()

    df = add_affiliation(load(args.inp))
    n_comments = sum(1 for _ in open(args.inp, encoding="utf-8"))
    dates = pd.to_datetime(df["created_utc"], unit="s", utc=True)
    figdir = os.path.join(paths.FIGURES, args.tag)
    os.makedirs(figdir, exist_ok=True)

    R = []
    R.append(f"# Results summary ({args.inp})\n")
    R.append(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Labels by Gemini; "
             f"accuracy against the hand labels: run hand_round2.py score.\n")
    R.append("## Data\n")
    R.append(f"- Comments labeled: **{n_comments:,}** (r/nba, {dates.min():%b %d}–{dates.max():%b %d, %Y})")
    R.append(f"- Comments mentioning a player: **{df['comment_id'].nunique():,}**")
    R.append(f"- Player mentions: **{len(df):,}** of **{df['player'].nunique():,}** players")
    R.append(f"- Commenter has a team (flair or team subreddit): "
             f"{df['commenter_team'].notna().mean():.0%} of mentions; player on a 2018-19 roster: "
             f"{df['player_team'].notna().mean():.0%}\n")

    # ---- SQ1 ----
    R.append("## SQ1: How fans name players\n")
    counts = df["form_detail"].value_counts()
    t = pd.DataFrame({"mentions": counts, "share (%)": (counts / len(df) * 100).round(1)})
    t.index = [FORM_LABEL.get(i, i) for i in t.index]
    R.append(md_table(t, "Form") + "\n")
    top = (df[df["is_nickname"]].groupby(["surface", "player"]).size()
           .sort_values(ascending=False).head(10).reset_index(name="mentions"))
    R.append("Most common nicknames: " + ", ".join(
        f"“{r.surface}” ({r.player}, {r.mentions})" for r in top.itertuples()) + "\n")

    # ---- SQ2 ----
    R.append("## SQ2: Sentiment by name form\n")
    ct = pd.crosstab(df["form_detail"], df["sentiment"]).reindex(columns=[-1, 0, 1], fill_value=0)
    t = pct_table(ct)
    t.columns = ["negative %", "neutral %", "positive %"]
    t["mentions"] = ct.sum(axis=1)
    t["mean sentiment"] = df.groupby("form_detail")["sentiment"].mean().round(2)
    t.index = [FORM_LABEL.get(i, i) for i in t.index]
    R.append(md_table(t, "Form") + "\n")
    core = df[df["form_detail"].isin(["FULL_NAME", "LAST_NAME", "FIRST_NAME", "NICKNAME_NEUTRAL"])].copy()
    chi2, p, dof, _ = chi2_contingency(pd.crosstab(core["form_detail"], core["sentiment"]))
    R.append(f"Chi-square, four main forms × sentiment: χ² = {chi2:.1f}, df = {dof}, p = {p:.3g} "
             f"(treats mentions as independent; see the regressions below).\n")

    core["positive"] = (core["sentiment"] == 1).astype(int)
    core["negative"] = (core["sentiment"] == -1).astype(int)
    core["neutral_s"] = (core["sentiment"] == 0).astype(int)
    core["form4"] = core["form_detail"].map(FORM_LABEL)
    core["aff"] = core["affiliation"].map(AFF_LABEL)
    groups = pd.factorize(core["player"])[0]
    f = "C(form4, Treatment('Last name')) + C(aff, Treatment('Neutral (no team)'))"
    R.append("### Logistic regressions (standard errors clustered by player)\n")
    R.append("Reference levels: last name; neutral commenter. Odds ratio > 1 means more likely than the reference.\n")
    for outcome, title in [("positive", "Positive mention"), ("negative", "Negative mention"),
                           ("neutral_s", "Neutral mention")]:
        try:
            tab = clustered_logit(f"{outcome} ~ {f}", core, groups)
            tab.index = [i.replace("C(form4, Treatment('Last name'))[T.", "Form: ")
                          .replace("C(aff, Treatment('Neutral (no team)'))[T.", "Commenter: ")
                          .rstrip("]") for i in tab.index]
            R.append(f"**{title}**\n\n" + md_table(tab, "Predictor") + "\n")
        except Exception as e:  # e.g. too few observations
            R.append(f"**{title}**: could not fit ({e})\n")

    # Within-player
    g = core.groupby(["player", "is_nickname"])["sentiment"].agg(["mean", "count"]).unstack().dropna()
    g = g[(g[("count", False)] >= 3) & (g[("count", True)] >= 3)]
    if len(g) >= 6:
        diff = g[("mean", True)] - g[("mean", False)]
        w, wp = wilcoxon(g[("mean", True)], g[("mean", False)])
        R.append(f"### Same player, different name\n\nPlayers with ≥3 name and ≥3 neutral-nickname mentions: "
                 f"**{len(g)}**. More positive under the nickname: **{(diff > 0).sum()} of {len(g)}**; "
                 f"mean difference {diff.mean():+.2f} (Wilcoxon p = {wp:.3g}).\n")

    # ---- SQ3 ----
    R.append("## SQ3: Own-team fans vs. other-team fans vs. neutral commenters\n")
    a = df[df["affiliation"] != "no_team"]
    ct = pd.crosstab(a["affiliation"], a["sentiment"]).reindex(columns=[-1, 0, 1], fill_value=0)
    t = pct_table(ct)
    t.columns = ["negative %", "neutral %", "positive %"]
    t["mentions"] = ct.sum(axis=1)
    t["mean sentiment"] = a.groupby("affiliation")["sentiment"].mean().round(2)
    t.index = [AFF_LABEL[i] for i in t.index]
    R.append(md_table(t, "Commenter") + "\n")
    chi2, p, dof, _ = chi2_contingency(ct)
    R.append(f"Chi-square, affiliation × sentiment: χ² = {chi2:.1f}, df = {dof}, p = {p:.3g}\n")
    ft = (pd.crosstab(a["form_detail"], a["affiliation"], normalize="columns") * 100).round(1)
    ft.index = [FORM_LABEL.get(i, i) for i in ft.index]
    ft.columns = [AFF_LABEL[c] for c in ft.columns]
    R.append("Name form by commenter (column %):\n\n" + md_table(ft, "Form") + "\n")
    a2 = a.copy()
    a2["nick"] = a2["is_nickname"].astype(int)
    a2["aff"] = a2["affiliation"].map(AFF_LABEL)
    try:
        tab = clustered_logit("nick ~ C(aff, Treatment('Neutral (no team)'))", a2,
                              pd.factorize(a2["player"])[0])
        tab.index = [i.replace("C(aff, Treatment('Neutral (no team)'))[T.", "Commenter: ").rstrip("]")
                     for i in tab.index]
        R.append("**Uses a nickname** (clustered by player):\n\n" + md_table(tab, "Predictor") + "\n")
    except Exception as e:
        R.append(f"Nickname regression could not fit ({e})\n")

    # ---- Figures ----
    p1, p2 = os.path.join(figdir, "sentiment_by_form.png"), os.path.join(figdir, "within_player.png")
    plot_sentiment_by_form(df, p1)
    plot_within_player(df, p2, 3)
    R.append(f"## Figures\n\n- `{p1}`\n- `{p2}`\n")
    R.append("## Caveats\n\n- Labels are Gemini's (moderate sentiment agreement with hand labels); random label noise "
             "shrinks differences toward zero.\n- Full names may be more neutral partly because they appear "
             "in news-like comments (trades, injuries, stats); comment type is not yet controlled for.\n"
             "- r/nba only; one month (April 2019).\n")

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(R))
    print(f"Wrote {args.out} and figures in {figdir}/")


if __name__ == "__main__":
    main()
