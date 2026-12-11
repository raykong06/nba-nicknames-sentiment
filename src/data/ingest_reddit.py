"""Stream the April 2019 Reddit comments dump (RC_2019-04.zst) into SQLite.

Additive only: nothing already in the database is changed or deleted.
  - comments:     body text etc. (INSERT OR IGNORE, so existing rows are kept)
  - comment_meta: author, score, flair and parent_id for each comment
                  (needed for sub-question 3: fans vs. rivals)

Covers r/nba, r/nfl, r/nhl, r/mlb (already in the DB, so they only gain
comment_meta rows) plus the 30 NBA team subreddits (new comments).

The original version also ingested RS_2019-04.zst (submissions); those are
already in the `submissions` table and the file is deleted.

Usage (from reddit/; takes a while, ~15 GB compressed):
    python3 -m src.data.ingest_reddit
Safe to re-run: rows already present are skipped.
"""
import io
import json
import shutil
import sqlite3
import time

import zstandard as zstd
from src import paths

DB_PATH = str(paths.DB)
COMMENTS_FILE = str(paths.COMMENTS_DUMP)
BATCH_SIZE = 10000
MIN_FREE_BYTES = 500 * 1024**2  # stop if the disk gets this full

LEAGUE_SUBREDDITS = {"nba", "mlb", "nfl", "nhl"}
NBA_TEAM_SUBREDDITS = {
    "atlantahawks", "bostonceltics", "gonets", "charlottehornets", "chicagobulls",
    "clevelandcavs", "mavericks", "denvernuggets", "detroitpistons", "warriors",
    "rockets", "pacers", "laclippers", "lakers", "memphisgrizzlies", "heat",
    "mkebucks", "timberwolves", "nolapelicans", "nyknicks", "thunder",
    "orlandomagic", "sixers", "suns", "ripcity", "kings", "nbaspurs",
    "torontoraptors", "utahjazz", "washingtonwizards",
}
TARGET_SUBREDDITS = LEAGUE_SUBREDDITS | NBA_TEAM_SUBREDDITS


def setup_database():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS comments (
            id TEXT PRIMARY KEY,
            link_id TEXT,
            subreddit TEXT,
            body TEXT,
            created_utc INTEGER,
            FOREIGN KEY(link_id) REFERENCES submissions(id)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS comment_meta (
            id TEXT PRIMARY KEY,
            author TEXT,
            score INTEGER,
            author_flair_text TEXT,
            author_flair_css_class TEXT,
            parent_id TEXT,
            FOREIGN KEY(id) REFERENCES comments(id)
        )
    """)
    conn.commit()
    return conn


def flush(conn, comments, meta):
    cur = conn.cursor()
    cur.executemany(
        "INSERT OR IGNORE INTO comments (id, link_id, subreddit, body, created_utc) VALUES (?, ?, ?, ?, ?)",
        comments,
    )
    cur.executemany(
        "INSERT OR IGNORE INTO comment_meta (id, author, score, author_flair_text, "
        "author_flair_css_class, parent_id) VALUES (?, ?, ?, ?, ?, ?)",
        meta,
    )
    conn.commit()


def ingest_comments(conn):
    comments, meta = [], []
    seen = kept = 0
    start = time.time()
    print(f"Streaming {COMMENTS_FILE} ...")

    with open(COMMENTS_FILE, "rb") as fh:
        reader = zstd.ZstdDecompressor(max_window_size=2**31).stream_reader(fh)
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            seen += 1
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            subreddit = obj.get("subreddit", "").lower()
            if subreddit not in TARGET_SUBREDDITS:
                continue

            kept += 1
            # Pushshift link_ids start with 't3_'; strip it to match submissions.id
            link_id = obj.get("link_id", "").replace("t3_", "")
            # Subreddit stored lowercase ("Thunder" -> "thunder") so queries match exactly
            comments.append((obj["id"], link_id, subreddit, obj.get("body", ""),
                             int(obj.get("created_utc", 0))))
            score = obj.get("score")
            meta.append((obj["id"], obj.get("author"),
                         int(score) if score is not None else None,
                         obj.get("author_flair_text"), obj.get("author_flair_css_class"),
                         obj.get("parent_id")))

            if len(comments) >= BATCH_SIZE:
                flush(conn, comments, meta)
                comments, meta = [], []
                if shutil.disk_usage(".").free < MIN_FREE_BYTES:
                    print("Stopping: less than 500 MB of disk space left. "
                          "Free up space and re-run; finished rows are kept.")
                    return
            if seen % 5_000_000 == 0:
                mins = (time.time() - start) / 60
                print(f"  {seen:,} comments scanned, {kept:,} kept ({mins:.1f} min)")

    if comments:
        flush(conn, comments, meta)
    print(f"Done: scanned {seen:,} comments, kept {kept:,}.")


if __name__ == "__main__":
    conn = setup_database()
    ingest_comments(conn)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_comments_sub ON comments(subreddit);")
    conn.commit()
    conn.close()
    print("Database update complete.")
