"""Pilot labeling for sub-questions 1 and 2.

Samples r/nba comments (stratified by day across April 2019), then has Gemini
find every mention of an NBA player and label, per mention:
  - form:          FULL_NAME | LAST_NAME | FIRST_NAME | NICKNAME
  - nickname_kind: NEUTRAL | PRAISING | MOCKING (only for NICKNAME; judged
                   from the nickname itself, not the comment's tone)
  - sentiment:     -1 | 0 | 1 toward that player in this comment

Form and sentiment are labeled separately so the form-vs-sentiment analysis
isn't circular.

Usage (from reddit/):
    python3 -m src.labeling.label_reference_forms --dry-run            # just show the sample
    python3 -m src.labeling.label_reference_forms --n 2000             # label, append to JSONL
Re-running resumes: comments already in the output file are skipped.
"""
import argparse
import json
import os
import random
import sqlite3
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from src import paths

RANDOM_SEED = 42
DB_PATH = str(paths.DB)
GEMINI_MODEL = "gemini-3.8-flash"
SENTIMENT_TO_INT = {"NEGATIVE": -1, "NEUTRAL": 0, "POSITIVE": 1}


# ---------------------------------------------------------
# 1. Sampling
# ---------------------------------------------------------
def sample_comments(n, min_len=30, max_len=1000):
    """Sample n r/nba comments, spread evenly across the days of the month."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        """
        SELECT id, created_utc FROM comments
        WHERE subreddit = 'nba'
          AND body NOT IN ('[deleted]', '[removed]')
          AND length(body) BETWEEN ? AND ?
        ORDER BY id
        """,
        (min_len, max_len),
    ).fetchall()

    by_day = defaultdict(list)
    for cid, ts in rows:
        day = datetime.fromtimestamp(ts, tz=timezone.utc).date()
        by_day[day].append(cid)

    rng = random.Random(RANDOM_SEED)
    days = sorted(by_day)
    per_day = n // len(days)
    chosen = []
    for day in days:
        ids = by_day[day]
        chosen.extend(rng.sample(ids, min(per_day, len(ids))))

    placeholders = ",".join("?" * len(chosen))
    full = conn.execute(
        f"SELECT id, body, created_utc FROM comments WHERE id IN ({placeholders})",
        chosen,
    ).fetchall()
    conn.close()

    order = {cid: i for i, cid in enumerate(chosen)}
    full.sort(key=lambda r: order[r[0]])
    return [{"id": r[0], "body": r[1], "created_utc": r[2]} for r in full]


# ---------------------------------------------------------
# 2. Gemini schema and prompt
# ---------------------------------------------------------
class Mention(BaseModel):
    surface: str = Field(description="Exact substring from the comment that refers to the player")
    player: str = Field(description="The player's full canonical name, e.g. 'Kevin Durant'")
    form: Literal["FULL_NAME", "LAST_NAME", "FIRST_NAME", "NICKNAME"]
    nickname_kind: Literal["NEUTRAL", "PRAISING", "MOCKING", "NA"] = Field(
        description="NA unless form is NICKNAME"
    )
    # Gemini's schema only supports string enums; mapped to -1/0/1 on save
    sentiment: Literal["NEGATIVE", "NEUTRAL", "POSITIVE"] = Field(
        description="Commenter's attitude toward THIS player in this comment"
    )


class CommentResult(BaseModel):
    comment_id: str
    mentions: list[Mention]


class BatchResult(BaseModel):
    results: list[CommentResult]


GUIDELINES = """
You are annotating Reddit comments from r/nba (April 2019) for a linguistics study
of how fans refer to NBA players.

For EVERY mention of a specific NBA player (current or former), output one entry.
Ignore coaches, executives, media members, teams, and pronouns ("he", "him").
If the same player is mentioned several times, output each mention separately.

form:
- FULL_NAME: first + last name as normally written ("Kevin Durant", "Giannis Antetokounmpo").
- LAST_NAME: surname alone ("Durant", "Antetokounmpo").
- FIRST_NAME: the player's given first name, unmodified ("Giannis", "LeBron", "Kawhi",
  "Kyrie", "Klay", "Dirk"). Unusual or distinctive first names are still FIRST_NAME.
  Capitalization or spelling slips of the first name ("Lebron", "lebron", "Giannnis")
  are still FIRST_NAME. When unsure between FIRST_NAME and NICKNAME, ask: is this
  the name on the player's birth certificate? If yes, FIRST_NAME.
- NICKNAME: anything else that refers to the player: initialisms ("KD", "AD"),
  shortened or altered first names ("Steph", "Bron"), number-based names ("CP3"),
  descriptive nicknames ("The Greek Freak", "The Beard"), and derisive nicknames.

nickname_kind (only when form is NICKNAME; otherwise NA). Judge the nickname
itself, regardless of how this comment uses it (a sarcastic "LeGoat" is still
PRAISING):
- PRAISING: the nickname itself declares the player great or elite
  (e.g. "LeGoat", "King James", "Dame Time").
- MOCKING: the nickname itself is derisive or insulting (e.g. "LeFlop", "Westbrick").
- NEUTRAL: any other nickname: initialisms, shortened names, number names, and
  descriptive nicknames that name a trait without judging quality
  (e.g. "KD", "Steph", "CP3", "The Beard", "The Greek Freak").

sentiment: the commenter's attitude toward THIS player in THIS comment.
- POSITIVE: praise, admiration, defense of the player.
- NEGATIVE: criticism, mockery, blame.
- NEUTRAL: neutral, factual, or unclear.
Judge sentiment from the comment's content, not from which name form is used.
Further sentiment rules:
- Label what the commenter means: sarcasm counts as its intended meaning, and
  profanity used as praise ("he's a f***ing monster") is POSITIVE.
- Any judgment of the player counts, however mild: NEUTRAL is only for no judgment.
  "His first two years weren't anything special" is NEGATIVE.
- A player who appears only as a reference point for someone else (in a list,
  a ranking or "better than X") is NEUTRAL. "Dwight was worse than prime LBJ,
  Kobe, KD and Dirk" is NEUTRAL for LBJ, Kobe, KD and Dirk.
- A player picked or ranked for an honor (MVP, DPOY, All-NBA, "top 5") is POSITIVE.
- Praise for a group ("our idols", "the best defenders in the league") applies to
  every player named as part of that group.
- Citing a bad (or good) performance as luck or an outlier is NEUTRAL; it is
  NEGATIVE only when the comment blames or criticizes the player.
- Sympathy for a player ("feel bad for Kawhi, he got no help") is POSITIVE.
- Label the comment's overall attitude toward the player: a criticism used as a
  setup for praise is POSITIVE. If attitudes are truly balanced, NEUTRAL.

The "surface" must be copied exactly from the comment. Return an entry for every
comment ID given, with an empty mentions list if no players are mentioned.
"""


def build_prompt(batch):
    lines = [f"[{c['id']}] {c['body'].replace(chr(10), ' ')}" for c in batch]
    return GUIDELINES + "\nComments:\n" + "\n".join(lines)


# ---------------------------------------------------------
# 3. Labeling loop
# ---------------------------------------------------------
def label_batch(client, batch, models, max_retries=6):
    """Returns (parsed_result, model_used), or (None, None) on failure.

    On a 503 (model overloaded) it moves to the next model in `models` right
    away; on a 429 (rate limit) it waits and retries.
    """
    from google.genai import types

    delay = 15  # free-tier limits are per minute, so short waits don't help
    m = 0
    for attempt in range(max_retries):
        model = models[m % len(models)]
        try:
            response = client.models.generate_content(
                model=model,
                contents=build_prompt(batch),
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=BatchResult,
                    temperature=0.0,
                ),
            )
            # Google can route a deprecated name to another model, so keep what actually answered
            return response.parsed, (model, getattr(response, "model_version", None))
        except Exception as e:
            msg = str(e)
            if "503" in msg and attempt < max_retries - 1:
                m += 1
                nxt = models[m % len(models)]
                print(f"  {model} overloaded (503); trying {nxt}")
                time.sleep(2 if len(models) > 1 else delay)
            elif "429" in msg and attempt < max_retries - 1:
                print(f"  rate limited (429) on {model}; retrying in {delay}s")
                if attempt == 0:
                    print(f"  details: {msg[:600]}")
                time.sleep(delay)
                delay = min(delay * 2, 120)
            else:
                print(f"  batch failed: {msg[:300]}")
                return None, None
    return None, None


def load_test_set_comments():
    """The comments behind the hand-labeled sample, with full text from the DB."""
    import csv
    with open(paths.HAND_ROUND1, encoding="utf-8") as f:
        ids = sorted({r["comment_id"] for r in csv.DictReader(f)})
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        f"SELECT id, body, created_utc FROM comments WHERE id IN ({','.join('?' * len(ids))})",
        ids).fetchall()
    conn.close()
    return [{"id": r[0], "body": r[1], "created_utc": r[2]} for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000, help="comments to sample")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--out", default=str(paths.PILOT))
    parser.add_argument("--dry-run", action="store_true", help="sample only, no API calls")
    parser.add_argument("--model", default=GEMINI_MODEL,
                        help="Gemini model ID, or several comma-separated to fall back on when one is overloaded")
    parser.add_argument("--sleep", type=float, default=0,
                        help="seconds to wait between batches (to stay under per-minute limits)")
    parser.add_argument("--test-set", action="store_true",
                        help="label only the comments behind hand_label_sample.csv")
    args = parser.parse_args()

    if args.test_set:
        comments = load_test_set_comments()
        print(f"Loaded {len(comments)} test-set comments.")
    else:
        comments = sample_comments(args.n)
        print(f"Sampled {len(comments)} r/nba comments.")

    if args.dry_run:
        for c in comments[:10]:
            print(f"- [{c['id']}] {c['body'][:120]!r}")
        return

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line)["comment_id"])
    todo = [c for c in comments if c["id"] not in done]
    print(f"{len(done)} already labeled; {len(todo)} to go.")

    load_dotenv(paths.ENV)
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not set (expected in reddit/.env).")

    from google import genai
    from google.genai import types
    # Timeout (ms) so a stuck request fails instead of hanging the run
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=120000))

    by_id = {c["id"]: c for c in todo}
    with open(args.out, "a", encoding="utf-8") as out:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start:start + args.batch_size]
            print(f"Batch {start // args.batch_size + 1}: comments {start}-{start + len(batch) - 1}")
            models = [m.strip() for m in args.model.split(",") if m.strip()]
            result, model_used = label_batch(client, batch, models)
            if args.sleep:
                time.sleep(args.sleep)
            if not result:
                continue

            returned = set()
            for res in result.results:
                c = by_id.get(res.comment_id)
                if c is None or res.comment_id in returned:
                    continue
                returned.add(res.comment_id)
                # Drop mentions whose surface string isn't actually in the comment
                mentions = [m.model_dump() for m in res.mentions if m.surface in c["body"]]
                for m in mentions:
                    m["sentiment"] = SENTIMENT_TO_INT[m["sentiment"]]
                    if m["form"] != "NICKNAME":
                        m["nickname_kind"] = "NA"
                out.write(json.dumps({
                    "comment_id": c["id"],
                    "created_utc": c["created_utc"],
                    "body": c["body"],
                    "model": model_used[0],
                    "model_version": model_used[1],
                    "mentions": mentions,
                }) + "\n")
            out.flush()

            missing = len(batch) - len(returned)
            if missing:
                print(f"  {missing} comments missing from response; they'll be retried on the next run")


if __name__ == "__main__":
    main()
