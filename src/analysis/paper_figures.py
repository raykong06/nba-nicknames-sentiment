"""Figures for the paper, drawn from the frozen data and saved result files.

    /usr/local/bin/python3 -m src.analysis.paper_figures   # writes paper/figures/*.pdf

All figures use the random sample, like the main results.
"""
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import paths  # noqa: E402
from src.analysis.summarize_results import add_affiliation, load  # noqa: E402

OUT = paths.ROOT / "paper" / "figures"
NEG, NEU, POS = "#B84A12", "#D3D8DB", "#1F5FA8"   # orange / gray / blue: tell apart by lightness too
INK, MUTED = "#16202E", "#56616F"
FORM_LABEL = {"LAST_NAME": "Last name", "FIRST_NAME": "First name", "NICKNAME_NEUTRAL": "Neutral nickname",
              "FULL_NAME": "Full name", "NICKNAME_PRAISING": "Praising nickname", "NICKNAME_MOCKING": "Mocking nickname"}
AFF_LABEL = {"own_fan": "Own-team fan", "other_team_fan": "Other-team fan", "neutral": "No team"}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def random_sample():
    d = add_affiliation(load(paths.MENTIONS_FINAL))
    src = {}
    for line in open(paths.MENTIONS_FINAL, encoding="utf-8"):
        r = json.loads(line)
        src[r["comment_id"]] = r["source"]
    return d[d.comment_id.map(src) == "random"].copy()


def stacked(ax, table, order, labels):
    """100% stacked horizontal bars: negative / neutral / positive, labeled in place."""
    for i, key in enumerate(order):
        row = table.loc[key]
        left = 0
        for col, color, text_color in ((-1, NEG, "white"), (0, NEU, INK), (1, POS, "white")):
            w = row[col]
            ax.barh(i, w, left=left, color=color, height=0.62, edgecolor="white", linewidth=1)
            if w >= 7:
                ax.text(left + w / 2, i, f"{w:.0f}%", ha="center", va="center", color=text_color, fontsize=10)
            left += w
        ax.text(101.5, i, f"n = {int(row['n']):,}", va="center", color=MUTED, fontsize=9.5)
    ax.set_yticks(range(len(order)), [labels[k] for k in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of mentions (%)")
    for x, name, color in ((8, "Negative", NEG), (50, "Neutral", MUTED), (92, "Positive", POS)):
        ax.text(x, -0.75, name, ha="center", color=color, fontsize=10, fontweight="bold")


def sentiment_table(d, key):
    t = pd.crosstab(d[key], d.sentiment, normalize="index") * 100
    t["n"] = d[key].value_counts()
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = random_sample()

    # Figure: name-form shares
    share = d.form_detail.value_counts(normalize=True) * 100
    order = ["LAST_NAME", "FIRST_NAME", "NICKNAME_NEUTRAL", "FULL_NAME", "NICKNAME_PRAISING", "NICKNAME_MOCKING"]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    vals = [share.get(k, 0) for k in order]
    ax.barh(range(len(order)), vals, color=[POS if "NICKNAME" in k else "#A9B8C9" for k in order], height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.6, i, f"{v:.1f}%", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(order)), [FORM_LABEL[k] for k in order])
    ax.invert_yaxis()
    ax.set_xlabel(f"Share of {len(d):,} player mentions (%)")
    ax.set_xlim(0, 45)
    fig.tight_layout()
    fig.savefig(OUT / "name_forms.pdf")

    # Figure: sentiment by name form (four main forms)
    four = ["NICKNAME_NEUTRAL", "LAST_NAME", "FIRST_NAME", "FULL_NAME"]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    stacked(ax, sentiment_table(d[d.form_detail.isin(four)], "form_detail"), four, FORM_LABEL)
    fig.tight_layout()
    fig.savefig(OUT / "sentiment_by_form.pdf")

    # Figure: sentiment by commenter group
    known = d[d.affiliation.isin(AFF_LABEL)]
    fig, ax = plt.subplots(figsize=(6.2, 2.2))
    stacked(ax, sentiment_table(known, "affiliation"), list(AFF_LABEL), AFF_LABEL)
    fig.tight_layout()
    fig.savefig(OUT / "sentiment_by_group.pdf")

    # Figure: labeler agreement with the hand labels (MAIN set; accuracy_tuned_roberta.md repeats accuracy.md's rows
    # with the same mentions and adds the tuned RoBERTa)
    text = (paths.FINAL / "accuracy_tuned_roberta.md").read_text(encoding="utf-8")
    rows = re.findall(r"\| (.+?) \| [\d.]+% \| ([-\d.]+) \(([-\d.]+) to ([-\d.]+)\) \|", text)
    names = {"Off-the-shelf (whole comment)": "Off-the-shelf model", "TF-IDF (classical, best on validation)": "TF-IDF + linear model",
             "RoBERTa, from roberta-base": "RoBERTa (from roberta-base)", "RoBERTa, from tweet-sentiment model": "RoBERTa (from tweet model)",
             "RoBERTa, tuned": "RoBERTa, tuned (large)",
             "Gemini 3.5 flash-lite (dataset labels)": "Gemini 3.5 Flash-Lite"}
    rows = [(names[n], float(k), float(lo), float(hi)) for n, k, lo, hi in rows if n in names]
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    for i, (n, k, lo, hi) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=MUTED, linewidth=1.5)
        ax.plot(k, i, "o", color=POS if "RoBERTa" in n or "Gemini" in n else "#A9B8C9", markersize=8)
        ax.text(hi + 0.015, i, f"{k:.2f}", va="center", fontsize=10)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_xlim(-0.02, 0.62)
    ax.set_xlabel("Cohen's kappa with the hand labels (95% CI); always-neutral = 0")
    fig.tight_layout()
    fig.savefig(OUT / "labeler_kappa.pdf")

    top = d[d.is_nickname].surface.value_counts().head(5)
    print("Top nicknames (surface forms):", dict(top))
    print("Wrote", sorted(p.name for p in OUT.glob("*.pdf")))


if __name__ == "__main__":
    main()
