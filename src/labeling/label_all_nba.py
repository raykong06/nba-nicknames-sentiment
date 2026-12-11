"""Label all eligible r/nba comments with ONE model: gemini-3.5-flash-lite.

Eligible = r/nba, not deleted/removed, 30-1000 characters (the same definition
as the earlier samples, about 985,000 comments). Same instructions, schema,
temperature and batch size (10) as the validated runs, and no fallback models.

Order of work:
  0. keep existing labels from mentions_gemini_v2.jsonl made by this model
  1. redo comments there that another model labeled
  2. fill in comments in that sample that were never labeled
  3. pilot comments (other models / old instructions) not covered above
  4. everything else in RANDOM order, so wherever the run stops, the comments
     from step 4 are a random sample of April (labeling in date order is what
     made the first results cover only early April)

Safe to stop (Ctrl-C) and re-run: it resumes. Only one copy can run at a time.
Stays under the per-minute limit and, if the daily limit is reached, sleeps
until it resets (midnight Pacific).

    /usr/local/bin/python3 -m src.labeling.label_all_nba          # start or resume
    /usr/local/bin/python3 -m src.labeling.labeling_progress      # see progress
"""
import collections
import datetime as dt
import fcntl
import json
import os
import random
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from src.labeling.label_reference_forms import (BatchResult, DB_PATH, RANDOM_SEED, SENTIMENT_TO_INT,
                                   build_prompt, sample_comments)
from src import paths

MODEL = "gemini-3.5-flash-lite"
OUT = str(paths.MENTIONS_ALL)
SEED_FILE = str(paths.MENTIONS_V2)
PILOT_FILE = str(paths.PILOT)
SKIPPED = str(paths.LABELS / "mentions_flash35lite_skipped.jsonl")
STATUS = str(paths.LABELING_RUN / "labeling_status.json")
LOCK = str(paths.LABELING_RUN / "labeling.lock")
BATCH = 10
WORKERS = 4
SECONDS_BETWEEN_REQUESTS = 60 / 14  # free tier allows 15 requests a minute
MAX_TRIES = 4  # per comment, before it is set aside in SKIPPED


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a half-written last line; that comment is simply redone
    return out


def ensure_newline(path):
    """If a crash left a partial last line, end it so new records start cleanly."""
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "rb+") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")


def plan():
    """Returns (ids in the order to label them, total eligible)."""
    con = sqlite3.connect(DB_PATH)
    eligible = [r[0] for r in con.execute(
        "SELECT id FROM comments WHERE subreddit='nba' AND body NOT IN ('[deleted]','[removed]') "
        "AND length(body) BETWEEN 30 AND 1000 ORDER BY id")]
    con.close()

    seed = read_jsonl(SEED_FILE)
    if not os.path.exists(OUT):
        keep = [r for r in seed if r.get("model") == MODEL]
        with open(OUT + ".tmp", "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps({**r, "source": "v2_sample"}) + "\n")
        os.replace(OUT + ".tmp", OUT)
        print(f"Kept {len(keep):,} existing {MODEL} labels.")
    ensure_newline(OUT)

    done = {r["comment_id"] for r in read_jsonl(OUT)} | {r["comment_id"] for r in read_jsonl(SKIPPED)}
    redo = [r["comment_id"] for r in seed if r.get("model") != MODEL]
    unfinished = [c["id"] for c in sample_comments(5000)]
    pilot = [r["comment_id"] for r in read_jsonl(PILOT_FILE)]
    rest = list(eligible)
    random.Random(RANDOM_SEED).shuffle(rest)

    allowed, todo, seen, source = set(eligible), [], set(done), {}
    for name, ids in [("v2_sample", redo), ("v2_sample", unfinished), ("pilot_redo", pilot), ("random", rest)]:
        n = 0
        for i in ids:
            if i in allowed and i not in seen:
                seen.add(i)
                todo.append(i)
                source[i] = name
                n += 1
        print(f"  queued {n:,} ({name})")
    return todo, source, len(eligible)


class Pacer:
    """Spaces requests out, and pauses everyone when a quota is hit."""

    def __init__(self):
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait_turn(self):
        with self.lock:
            now = time.time()
            at = max(now, self.next_at)
            self.next_at = at + SECONDS_BETWEEN_REQUESTS
        time.sleep(max(0, at - time.time()))

    def pause_until(self, t):
        with self.lock:
            self.next_at = max(self.next_at, t)


def next_pacific_midnight():
    now = dt.datetime.now(ZoneInfo("America/Los_Angeles"))
    tomorrow = (now + dt.timedelta(days=1)).replace(hour=0, minute=2, second=0, microsecond=0)
    return tomorrow.timestamp()


def call(client, types, batch, pacer):
    """Returns ("ok", result, model_version) or (kind, message, None)."""
    pacer.wait_turn()
    try:
        r = client.models.generate_content(
            model=MODEL, contents=build_prompt(batch),
            config=types.GenerateContentConfig(response_mime_type="application/json",
                                               response_schema=BatchResult, temperature=0.0))
        if r.parsed is None:
            return "unparsed", "empty or unparseable response", None
        return "ok", r.parsed, getattr(r, "model_version", None)
    except Exception as e:  # sorted into kinds below
        msg = str(e)
        if "429" in msg:
            if "PerDay" in msg:
                pacer.pause_until(next_pacific_midnight())
                return "daily", msg, None
            m = re.search(r"retry in ([\d.]+)s", msg)
            pacer.pause_until(time.time() + (float(m.group(1)) + 1 if m else 30))
            return "minute", msg, None
        if any(k in msg for k in ("500", "502", "503", "504", "timed out", "Timeout", "disconnect", "nodename")):
            return "server", msg, None
        if "401" in msg or "403" in msg or "API key" in msg:
            return "fatal", msg, None
        return "error", msg, None


def main():
    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Labeling is already running.")

    load_dotenv(paths.ENV, override=True)
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=120000))

    todo, source, total = plan()
    queue = collections.deque(todo)
    tries = collections.Counter()
    counts = collections.Counter()
    recent = collections.deque(maxlen=400)
    pacer = Pacer()
    labeled = len({r["comment_id"] for r in read_jsonl(OUT)})
    started_with = labeled
    con = sqlite3.connect(DB_PATH)
    print(f"{labeled:,} labeled, {len(queue):,} to go.", flush=True)

    def status(state, note=""):
        data = {"state": state, "note": note, "pid": os.getpid(), "updated": time.time(), "model": MODEL,
                "labeled": labeled, "total": total, "this_run": labeled - started_with,
                "recent": list(recent)[-400:], "problems": dict(counts)}
        with open(STATUS + ".tmp", "w") as f:
            json.dump(data, f)
        os.replace(STATUS + ".tmp", STATUS)

    def next_batch():
        ids = [queue.popleft() for _ in range(min(BATCH, len(queue)))]
        rows = con.execute(f"SELECT id, body, created_utc FROM comments WHERE id IN ({','.join('?' * len(ids))})",
                           ids).fetchall()
        by = {r[0]: {"id": r[0], "body": r[1], "created_utc": r[2]} for r in rows}
        return [by[i] for i in ids if i in by]

    def put_back(batch, count_try, skipped):
        for c in batch:
            if count_try:
                tries[c["id"]] += 1
            if tries[c["id"]] >= MAX_TRIES:
                skipped.write(json.dumps({"comment_id": c["id"], "tries": tries[c["id"]]}) + "\n")
                skipped.flush()
                counts["set_aside"] += 1
            elif count_try:
                queue.append(c["id"])      # try again later, with different neighbors
            else:
                queue.appendleft(c["id"])  # quota or server problem: not the comment's fault

    status("running")
    server_streak = 0
    with open(OUT, "a", encoding="utf-8") as out, open(SKIPPED, "a", encoding="utf-8") as skipped, \
            ThreadPoolExecutor(WORKERS) as pool:
        running = {}
        try:
            while queue or running:
                while queue and len(running) < WORKERS:
                    b = next_batch()
                    if b:
                        running[pool.submit(call, client, types, b, pacer)] = b
                finished, _ = wait(running, timeout=20, return_when=FIRST_COMPLETED)
                for fut in finished:
                    batch = running.pop(fut)
                    kind, res, version = fut.result()
                    if kind != "ok":
                        counts[kind] += 1
                        print(f"{dt.datetime.now():%H:%M:%S} {kind}: {str(res)[:200]}", flush=True)
                        if kind == "fatal":
                            put_back(batch, False, skipped)
                            status("stopped", "The API key was rejected.")
                            os._exit(1)
                        put_back(batch, kind in ("unparsed", "error"), skipped)
                        if kind == "server":
                            server_streak += 1
                            pacer.pause_until(time.time() + min(300, 5 * 2 ** min(server_streak, 6)))
                        continue
                    server_streak = 0
                    by_id = {c["id"]: c for c in batch}
                    got = set()
                    for item in res.results:
                        c = by_id.get(item.comment_id)
                        if c is None or c["id"] in got:
                            continue
                        got.add(c["id"])
                        mentions = [m.model_dump() for m in item.mentions if m.surface in c["body"]]
                        for m in mentions:
                            m["sentiment"] = SENTIMENT_TO_INT[m["sentiment"]]
                            if m["form"] != "NICKNAME":
                                m["nickname_kind"] = "NA"
                        out.write(json.dumps({"comment_id": c["id"], "created_utc": c["created_utc"],
                                              "body": c["body"], "model": MODEL, "model_version": version,
                                              "source": source.get(c["id"], "random"), "mentions": mentions}) + "\n")
                        recent.append(time.time())
                    out.flush()
                    labeled += len(got)
                    left = [c for c in batch if c["id"] not in got]
                    if left:
                        counts["missing_from_reply"] += len(left)
                        put_back(left, True, skipped)
                if pacer.next_at > time.time() + 1800:
                    status("waiting", "Daily limit reached; resumes at "
                           + dt.datetime.fromtimestamp(pacer.next_at).strftime("%a %H:%M"))
                elif pacer.next_at > time.time() + 60:
                    status("waiting", "Google's servers are busy; retrying shortly")
                else:
                    status("running")
        except KeyboardInterrupt:
            status("stopped", "Stopped by you; run again to resume.")
            print("\nStopped. Run again to resume.", flush=True)
            os._exit(0)
    status("finished")
    print("All eligible comments labeled.")


if __name__ == "__main__":
    main()
