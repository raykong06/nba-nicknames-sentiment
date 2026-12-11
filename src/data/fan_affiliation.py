"""Sub-question 3: is the commenter a fan of the mentioned player's team?

For each labeled player mention, compares:
  - the commenter's team: from the team subreddit they posted in, or else their
    r/nba flair code (author_flair_css_class, e.g. "Lakers1" -> LAL)
  - the player's 2018-19 team: data/roster_2018_19.csv (Basketball-Reference;
    traded players get their final team, which is right for April comments)

Affiliation of each mention:
  own_fan     commenter supports the player's team
  other_team_fan  commenter supports a different team (any of the other 29; not a defined rivalry)
  neutral     commenter has no team (no flair, "NBA", countries, deleted author...)
  no_team     player wasn't on a 2018-19 roster (retired legends, injured rookies)

Writes mentions_with_affiliation.csv and prints form / nickname type /
sentiment by affiliation.

Usage (from reddit/):
    python3 -m src.data.fan_affiliation                     # uses pilot_mentions.jsonl
    python3 -m src.data.fan_affiliation --inp other.jsonl
"""
import argparse
import csv
import json
import re
import sqlite3
import unicodedata

import pandas as pd
from scipy.stats import chi2_contingency
from src import paths

DB_PATH = str(paths.DB)
ROSTER_PATH = str(paths.ROSTER)

# r/nba flair base name (after stripping bw/t prefixes, Bandwagon suffix and
# trailing digits) -> Basketball-Reference team code. Old franchise names map to
# today's team. Anything not listed (NBA, East/West, countries, media,
# SuperSonics/Sonics, joke flairs) means no team.
FLAIR_TEAM = {
    "hawks": "ATL", "celtics": "BOS", "nets": "BRK", "hornets": "CHO", "chahornets": "CHO",
    "bobcats": "CHO", "bulls": "CHI", "cavaliers": "CLE", "cavs": "CLE", "mavs": "DAL",
    "mavericks": "DAL", "nuggets": "DEN", "pistons": "DET", "warriors": "GSW",
    "rockets": "HOU", "sandiegorockets": "HOU", "pacers": "IND", "clippers": "LAC",
    "braves": "LAC", "lakers": "LAL", "minnlakers": "LAL", "grizzlies": "MEM",
    "vangrizzlies": "MEM", "heat": "MIA", "bucks": "MIL", "timberwolves": "MIN",
    "wolves": "MIN", "pelicans": "NOP", "okchornets": "NOP", "knicks": "NYK",
    "knickerbockers": "NYK", "thunder": "OKC", "magic": "ORL", "76ers": "PHI",
    "sixers": "PHI", "suns": "PHO", "trailblazers": "POR", "blazers": "POR",
    "kings": "SAC", "spurs": "SAS", "raptors": "TOR", "jazz": "UTA", "wizards": "WAS",
    "bullets": "WAS",
}

TEAM_SUBREDDIT = {
    "atlantahawks": "ATL", "bostonceltics": "BOS", "gonets": "BRK", "charlottehornets": "CHO",
    "chicagobulls": "CHI", "clevelandcavs": "CLE", "mavericks": "DAL", "denvernuggets": "DEN",
    "detroitpistons": "DET", "warriors": "GSW", "rockets": "HOU", "pacers": "IND",
    "laclippers": "LAC", "lakers": "LAL", "memphisgrizzlies": "MEM", "heat": "MIA",
    "mkebucks": "MIL", "timberwolves": "MIN", "nolapelicans": "NOP", "nyknicks": "NYK",
    "thunder": "OKC", "orlandomagic": "ORL", "sixers": "PHI", "suns": "PHO",
    "ripcity": "POR", "kings": "SAC", "nbaspurs": "SAS", "torontoraptors": "TOR",
    "utahjazz": "UTA", "washingtonwizards": "WAS",
}


def flair_to_team(css):
    if not isinstance(css, str) or not css.strip():  # None / NaN / empty
        return None
    base = css.strip()
    base = re.sub(r"\d+$", "", base)
    base = re.sub(r"Bandwagon$", "", base)
    base = re.sub(r"^(bw|t)(?=[A-Z0-9])", "", base)  # bandwagon / tank flairs
    return FLAIR_TEAM.get(base.lower())


def norm_name(name):
    """'Nikola Jokić' / 'nikola jokic' -> 'nikola jokic'; drops Jr./III etc."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[.'’]", "", s.lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


# Players Basketball-Reference lists under a later name: name used in 2019 -> name on the site
NAME_ALIASES = {"enes kanter": "enes freedom"}


def load_roster():
    with open(ROSTER_PATH, encoding="utf-8") as f:
        roster = {norm_name(r["player"]): r["team"] for r in csv.DictReader(f)}
    for old, new in NAME_ALIASES.items():
        if new in roster:
            roster[old] = roster[new]
    return roster


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp", default=str(paths.PILOT))
    parser.add_argument("--out", default=str(paths.RESULTS / "mentions_with_affiliation.csv"))
    args = parser.parse_args()

    roster = load_roster()
    rows = []
    with open(args.inp, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for m in rec["mentions"]:
                rows.append({"comment_id": rec["comment_id"], **m})
    df = pd.DataFrame(rows)

    con = sqlite3.connect(DB_PATH)
    ids = df["comment_id"].unique().tolist()
    meta = pd.read_sql_query(
        f"SELECT c.id AS comment_id, c.subreddit, m.author, m.author_flair_text, "
        f"m.author_flair_css_class FROM comments c JOIN comment_meta m ON c.id = m.id "
        f"WHERE c.id IN ({','.join('?' * len(ids))})", con, params=ids)
    con.close()
    df = df.merge(meta, on="comment_id", how="left")

    df["commenter_team"] = [
        TEAM_SUBREDDIT.get(sub) or flair_to_team(css)
        for sub, css in zip(df["subreddit"], df["author_flair_css_class"])
    ]
    df["player_team"] = df["player"].map(lambda p: roster.get(norm_name(p)))

    def affiliation(r):
        if pd.isna(r["player_team"]):  # missing values arrive as NaN, not None
            return "no_team"
        if pd.isna(r["commenter_team"]):
            return "neutral"
        return "own_fan" if r["commenter_team"] == r["player_team"] else "other_team_fan"

    df["affiliation"] = df.apply(affiliation, axis=1)
    df["form_detail"] = df["form"].where(df["form"] != "NICKNAME", "NICKNAME_" + df["nickname_kind"])
    df.to_csv(args.out, index=False)

    print(f"{len(df)} mentions; {df['player_team'].notna().mean():.0%} of players matched a 2018-19 team; "
          f"{df['commenter_team'].notna().mean():.0%} of mentions have a commenter team")
    print("\nAffiliation counts:")
    print(df["affiliation"].value_counts().to_string())

    core = df[df["affiliation"].isin(["own_fan", "other_team_fan", "neutral"])]
    print("\nForm by affiliation (column %):")
    print((pd.crosstab(core["form_detail"], core["affiliation"], normalize="columns") * 100).round(1))
    print("\nSentiment by affiliation (row %):")
    ct = pd.crosstab(core["affiliation"], core["sentiment"])
    print((pd.crosstab(core["affiliation"], core["sentiment"], normalize="index") * 100).round(1))
    print("\nMean sentiment by affiliation:")
    print(core.groupby("affiliation")["sentiment"].agg(["mean", "count"]).round(3))
    if ct.shape[0] > 1 and ct.shape[1] > 1:
        chi2, p, dof, _ = chi2_contingency(ct)
        print(f"Chi-square (affiliation x sentiment): chi2={chi2:.2f}, dof={dof}, p={p:.4g}")

    unmatched = df[df["player_team"].isna()]["player"].value_counts().head(15)
    print("\nMost-mentioned players with no 2018-19 team (check these aren't name mismatches):")
    print(unmatched.to_string())
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
