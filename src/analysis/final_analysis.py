"""Final tests on the frozen dataset (data/final/mentions_final.jsonl). Writes data/final/final_results.md.

Samples
  all          every labeled comment
  random       source == "random": a random sample of the eligible r/nba comments not labeled earlier.
               None were in the earlier analysis, so it can test patterns noticed there

    /usr/local/bin/python3 -m src.analysis.final_analysis
"""
import json
import sqlite3

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon

from src.data.fan_affiliation import DB_PATH
from src.analysis.summarize_results import add_affiliation, load, md_table
from src import paths

DATA = str(paths.MENTIONS_FINAL)
PLAYOFF_TEAMS = set("MIL DET TOR ORL PHI BRK BOS IND GSW LAC DEN SAS POR OKC HOU UTA".split())
NAME = "C(form4, Treatment('LAST_NAME'))"
AFF = "C(affiliation, Treatment('neutral'))"


def ids_sql(con, ids, q):
    out = []
    ids = list(ids)
    for i in range(0, len(ids), 900):
        part = ids[i:i + 900]
        out += con.execute(q.format(",".join("?" * len(part))), part).fetchall()
    return out


def fit(formula, d, term, group="player"):
    f = smf.logit(formula, d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d[group])[0]})
    k = [i for i in f.params.index if term in i]
    assert len(k) == 1, (term, list(f.params.index))
    lo, hi = f.conf_int().loc[k[0]]
    return np.exp(f.params[k[0]]), np.exp(lo), np.exp(hi), f.pvalues[k[0]], len(d)


def cell(r):
    return f"{r[0]:.2f} ({r[1]:.2f}–{r[2]:.2f}), p {'<0.001' if r[3] < .001 else '= %.3f' % r[3]}"


def holm(ps):
    order, out, run = np.argsort(ps), np.empty(len(ps)), 0
    for rank, i in enumerate(order):
        run = max(run, min(1, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def main():
    d = add_affiliation(load(DATA))
    meta = {}
    for line in open(DATA, encoding="utf-8"):
        r = json.loads(line)
        meta[r["comment_id"]] = r["source"]
    earlier = {json.loads(l)["comment_id"] for l in open(paths.MENTIONS_V2, encoding="utf-8")}
    con = sqlite3.connect(DB_PATH)
    author = dict(ids_sql(con, meta, "SELECT id, author FROM comment_meta WHERE id IN ({})"))
    d["source"] = d.comment_id.map(meta)
    d["author"] = [author.get(c) if author.get(c) not in (None, "[deleted]") else c for c in d.comment_id]
    d["neg"], d["pos"] = (d.sentiment == -1).astype(int), (d.sentiment == 1).astype(int)
    d["nick"] = d.is_nickname.astype(int)
    d["form4"] = d.form_detail
    day = pd.to_datetime(d.created_utc, unit="s", utc=True).dt.tz_convert("America/New_York")
    d["playoffs"] = (day >= pd.Timestamp("2019-04-13", tz="America/New_York")).astype(int)

    samples = {"all": d, "random": d[d.source == "random"]}
    assert not samples["random"].comment_id.isin(earlier).any()  # random = new data, not in the earlier analysis
    main4 = ["FULL_NAME", "LAST_NAME", "FIRST_NAME", "NICKNAME_NEUTRAL"]
    R = ["# Final results\n",
         f"Dataset: {len(meta):,} r/nba comments (April 2019), {d.comment_id.nunique():,} mention a player, "
         f"{len(d):,} mentions of {d.player.nunique():,} players. All labels: gemini-3.5-flash-lite.\n",
         "Odds ratios (95% CI) from logistic regressions, standard errors clustered by player.\n"]

    R.append("## Sample sizes\n")
    R.append(md_table(pd.DataFrame({k: {"comments": s.comment_id.nunique(), "mentions": len(s),
                                        "own-team mentions": (s.affiliation == "own_fan").sum()}
                                    for k, s in samples.items()}).T, "sample (comments with a mention)") + "\n")

    R.append("## How players are named, and sentiment\n")
    for k in ("all", "random"):
        s = samples[k]
        t = pd.DataFrame({"mentions": s.form_detail.value_counts()})
        t["share %"] = (100 * t.mentions / len(s)).round(1)
        for nm, v in (("neg %", -1), ("neu %", 0), ("pos %", 1)):
            t[nm] = (100 * s.assign(x=s.sentiment == v).groupby("form_detail").x.mean()).round(1)
        R.append(f"**{k}**\n\n" + md_table(t, "form") + "\n")

    # ---- Main tests ----
    ctl = f" + {NAME}"
    tests = [
        ("Neutral nickname vs. last name: positive", f"pos ~ {NAME} + {AFF}", "NICKNAME_NEUTRAL", True),
        ("Neutral nickname vs. last name: negative", f"neg ~ {NAME} + {AFF}", "NICKNAME_NEUTRAL", True),
        ("Own-team vs. neutral commenter: positive", f"pos ~ {AFF}{ctl}", "T.own_fan]", True),
        ("Own-team vs. neutral commenter: negative", f"neg ~ {AFF}{ctl}", "T.own_fan]", True),
        ("Own-team vs. neutral commenter: uses a nickname", f"nick ~ {AFF}", "T.own_fan]", False),
        ("Own-team vs. other-team: positive", f"pos ~ C(affiliation, Treatment('other_team_fan')){ctl}", "T.own_fan]", True),
        ("Own-team vs. other-team: negative", f"neg ~ C(affiliation, Treatment('other_team_fan')){ctl}", "T.own_fan]", True),
        ("Own-team vs. other-team: uses a nickname", "nick ~ C(affiliation, Treatment('other_team_fan'))", "T.own_fan]", False),
    ]
    rows, pvals = {}, {}
    for k, s in samples.items():
        for name, f, term, core in tests:
            x = s[s.affiliation != "no_team"]
            if core:
                x = x[x.form4.isin(main4)]
            r = fit(f, x, term)
            rows.setdefault(name, {})[k] = cell(r)
            pvals.setdefault(k, []).append(r[3])
    t = pd.DataFrame(rows).T
    t["random: Holm-adjusted p"] = ["<0.001" if p < .001 else f"{p:.3f}" for p in holm(np.array(pvals["random"]))]
    R.append("## Main tests\n\n" + md_table(t, "test") + "\n")
    R.append("Players without a 2018-19 team are excluded here. Holm adjustment is across these eight tests.\n")

    # ---- Playoff interaction ----
    R.append("## Does the own-team effect change in the playoffs (from April 13)?\n")
    R.append("Own-team vs. neutral commenters. `Change` is the interaction: 1 means no change.\n")
    prow = {}
    for k, s in samples.items():
        for lab, x in (("all players", s[s.affiliation != "no_team"]),
                       ("players on the 16 playoff teams", s[s.player_team.isin(PLAYOFF_TEAMS)])):
            x = x[x.form4.isin(main4)]
            for y in ("neg", "pos"):
                prow[f"{k}, {lab}: {y}"] = {
                    "before": cell(fit(f"{y} ~ {AFF}", x[x.playoffs == 0], "T.own_fan]")),
                    "playoffs": cell(fit(f"{y} ~ {AFF}", x[x.playoffs == 1], "T.own_fan]")),
                    "change": cell(fit(f"{y} ~ {AFF} * playoffs", x, "T.own_fan]:playoffs"))}
    R.append(md_table(pd.DataFrame(prow).T, "sample") + "\n")

    # ---- Other checks ----
    R.append("## Checks\n")
    g = d[d.form4.isin(main4)].groupby(["player", "is_nickname"]).sentiment.agg(["mean", "count"]).unstack().dropna()
    g = g[(g[("count", False)] >= 3) & (g[("count", True)] >= 3)]
    diff = g[("mean", True)] - g[("mean", False)]
    R.append(f"- Same player, neutral nickname vs. name: {len(g)} players with 3+ of each; {(diff > 0).sum()} more positive "
             f"under the nickname, {(diff < 0).sum()} more negative; mean difference {diff.mean():+.3f} "
             f"(Wilcoxon p = {wilcoxon(diff).pvalue:.3f}).")
    x = d[(d.affiliation != "no_team") & d.form4.isin(main4)]
    for y in ("neg", "pos"):
        R.append(f"- Own-team vs. neutral, {y}, clustered by commenter instead of player: "
                 + cell(fit(f"{y} ~ {AFF}{ctl}", x, "T.own_fan]", "author")))
    for form in ("FULL_NAME", "FIRST_NAME"):
        for y in ("neg", "pos"):
            R.append(f"- Exploratory, {form} vs. last name, {y}: all {cell(fit(f'{y} ~ {NAME} + {AFF}', x, form))}; "
                     f"random " + cell(fit(f"{y} ~ {NAME} + {AFF}", x[x.comment_id.isin(samples['random'].comment_id)], form)))
    R.append(f"- Share of mentions from the 10 most active commenters: {d.author.value_counts().head(10).sum() / len(d):.1%}")
    for y, nm in (("neu", "neutral"),):
        x = x.assign(neu=(x.sentiment == 0).astype(int))
        for form in ("FULL_NAME", "FIRST_NAME"):
            R.append(f"- Exploratory, {form} vs. last name, {nm}: all {cell(fit(f'neu ~ {NAME} + {AFF}', x, form))}; random "
                     + cell(fit(f"neu ~ {NAME} + {AFF}", x[x.source == "random"], form)))
    open(paths.FINAL / "final_results.md", "w", encoding="utf-8").write("\n".join(R))
    print("\n".join(R))


if __name__ == "__main__":
    main()
