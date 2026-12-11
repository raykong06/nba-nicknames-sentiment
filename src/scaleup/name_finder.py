"""Find player mentions without Gemini: a dictionary of the names fans use, checked against Gemini's labels.

The dictionary comes from two sources:
  - every name Gemini found in the labeled comments (surface -> player, form, nickname type);
  - the 2018-19 roster: full names, and last names that only one rostered player has.
A name is kept only if, in the labeled comments, that word sequence really refers to that player most of the time
(estimated precision >= MIN_PRECISION against Gemini's mentions), either in any case or only when capitalized.
Names too rare to judge are kept only if they are multi-word or not an ordinary English word, and only capitalized.
Pronouns are never names. Every rule here was fixed before the evaluation below was run.

    python3 -m src.scaleup.name_finder evaluate   # dictionary built WITHOUT the random sample, scored on it vs Gemini
    python3 -m src.scaleup.name_finder export     # dictionary from all labeled comments, run on all eligible comments

evaluate -> data/final/name_finder_eval.md
export   -> data/scaleup/found_mentions.jsonl.gz   (every mention: comment, player, surface, form, nickname type)
            adroit/upload/roberta_inputs.jsonl.gz  (one marked example per comment and player, for RoBERTa)
"""
import argparse
import gzip
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src import paths
from src.data.fan_affiliation import NAME_ALIASES, norm_name

MIN_PRECISION = 0.8     # a name must refer to its player at least this often in the labeled comments
MIN_OCC = 3             # fewer occurrences than this: too rare to estimate precision
MAX_NGRAM = 4
PRONOUNS = {"he", "him", "his", "it", "its", "she", "her", "they", "them", "their", "we", "us", "you", "i", "me",
            "this guy", "that guy", "the guy", "guy", "dude"}
MARK_OPEN, MARK_CLOSE = "<t>", "</t>"
TOKEN = re.compile(r"\w+(?:['’\-.]\w+)*")
POSSESSIVE = re.compile(r"['’]s$", re.I)


def fold(s):
    """Lowercase, strip accents, unify apostrophes: 'Jokić' -> 'jokic'."""
    s = unicodedata.normalize("NFKD", s.replace("’", "'")).encode("ascii", "ignore").decode()
    return s.lower()


def tokens(text):
    """[(folded token, start, end, original)], with a possessive 's removed from the token."""
    out = []
    for m in TOKEN.finditer(text):
        t, end = m.group(), m.end()
        p = POSSESSIVE.search(t)
        if p and len(t) > 2:
            t, end = t[:p.start()], m.start() + p.start()
        out.append((fold(t), m.start(), end, t))
    return out


def key_of(surface):
    return " ".join(t[0] for t in tokens(surface))


def canon(player):
    """One key per player, whatever spelling Gemini used ('Nikola Jokić' = 'Nikola Jokic', Kanter = Freedom)."""
    n = norm_name(player)
    return NAME_ALIASES.get(n, n)


def is_cap(orig_tokens):
    return all(t[:1].isupper() for t in orig_tokens)


def find(text, lex):
    """Longest-first dictionary matches: [(key, start, end, capitalized)]."""
    toks, out, i = tokens(text), [], 0
    while i < len(toks):
        for n in range(min(MAX_NGRAM, len(toks) - i), 0, -1):
            k = " ".join(t[0] for t in toks[i:i + n])
            if k in lex:
                cap = is_cap([t[3] for t in toks[i:i + n]])
                if lex[k]["mode"] == "any" or cap:
                    out.append((k, toks[i][1], toks[i + n - 1][2], cap))
                    i += n
                    break
        else:
            i += 1
    return out


# ---------------------------------------------------------------- building the dictionary
def load_records():
    return [json.loads(l) for l in open(paths.MENTIONS_FINAL, encoding="utf-8")]


def gemini_mentions(rec):
    """[(key, canonical player, form, nickname_kind)] for one comment, pronouns dropped."""
    out = []
    for m in rec["mentions"]:
        k = key_of(m["surface"])
        if k and k not in PRONOUNS and not k.isdigit():
            out.append((k, canon(m["player"]), m["form"], m["nickname_kind"]))
    return out


def candidates(records, roster_names):
    """key -> {player, form, kind, source} from Gemini's names (majority player) and the roster."""
    by_key = defaultdict(Counter)
    detail = defaultdict(Counter)
    for r in records:
        for k, p, f, nk in gemini_mentions(r):
            by_key[k][p] += 1
            detail[(k, p)][(f, nk)] += 1
    cands = {}
    for k, c in by_key.items():
        p = c.most_common(1)[0][0]
        f, nk = detail[(k, p)].most_common(1)[0][0]
        cands[k] = {"player": p, "form": f, "kind": nk, "source": "gemini"}
    last_counts = Counter(key_of(n).split()[-1] for n in roster_names)
    for n in roster_names:
        full = key_of(n)
        p = canon(n)
        cands.setdefault(full, {"player": p, "form": "FULL_NAME", "kind": "NA", "source": "roster"})
        last = full.split()[-1]
        if last_counts[last] == 1 and len(last) > 2:
            cands.setdefault(last, {"player": p, "form": "LAST_NAME", "kind": "NA", "source": "roster"})
    return cands


def precision_table(records, lex):
    """Per key: occurrences in the comments (any case / capitalized) and how many Gemini confirms as that player."""
    stats = defaultdict(lambda: Counter())
    for r in records:
        gem = Counter((k, p) for k, p, _, _ in gemini_mentions(r))
        found = defaultdict(lambda: [0, 0])
        for k, _, _, cap in find(r["body"], lex):
            found[k][0] += 1
            found[k][1] += cap
        for k, (n_any, n_cap) in found.items():
            g = gem[(k, lex[k]["player"])]
            stats[k]["occ_any"] += n_any
            stats[k]["hit_any"] += min(n_any, g)
            stats[k]["occ_cap"] += n_cap
            stats[k]["hit_cap"] += min(n_cap, g)
    return stats


def english_words():
    try:
        return {w.strip() for w in open("/usr/share/dict/words") if w.strip().islower()}
    except OSError:
        return set()


def build_lexicon(records, roster_names):
    cands = candidates(records, roster_names)
    words = english_words()
    lex = {k: {**v, "mode": "any"} for k, v in cands.items()}
    for _ in range(2):   # second pass: dropping a long name can change what the shorter names match
        stats = precision_table(records, lex)
        new = {}
        for k, v in cands.items():
            s = stats.get(k, Counter())
            if s["occ_any"] >= MIN_OCC and s["hit_any"] / s["occ_any"] >= MIN_PRECISION:
                mode = "any"
            elif s["occ_cap"] >= MIN_OCC and s["hit_cap"] / s["occ_cap"] >= MIN_PRECISION:
                mode = "cap"
            elif s["occ_any"] < MIN_OCC and (" " in k or (k not in words and len(k) > 2)) \
                    and (s["hit_any"] > 0 or v["source"] == "roster"):
                mode = "cap"
            else:
                continue
            new[k] = {**v, "mode": mode, "occ": s["occ_any"], "hit": s["hit_any"]}
        lex = new
    return lex


def roster_names():
    return pd.read_csv(paths.ROSTER).player.tolist()


# ---------------------------------------------------------------- evaluation against Gemini
def evaluate():
    records = load_records()
    build = [r for r in records if r["source"] != "random"]
    test = [r for r in records if r["source"] == "random"]
    lex = build_lexicon(build, roster_names())
    pair_g, pair_f, ment = set(), set(), []
    fn, fp, forms = Counter(), Counter(), []
    rec_by_form = defaultdict(lambda: [0, 0])
    for r in test:
        gem = gemini_mentions(r)
        found = [(k, lex[k]["player"], lex[k]["form"]) for k, *_ in find(r["body"], lex)]
        pair_g |= {(r["comment_id"], p) for _, p, _, _ in gem}
        pair_f |= {(r["comment_id"], p) for _, p, _ in found}
        g_left = Counter((k, p) for k, p, _, _ in gem)
        g_form = {(k, p): f for k, p, f, _ in gem}
        f_cnt = Counter((k, p) for k, p, _ in found)
        for (k, p), n in f_cnt.items():
            hit = min(n, g_left[(k, p)])
            ment.append((n, hit))
            if hit:
                forms += [(g_form[(k, p)], lex[k]["form"])] * hit
            if n > hit:
                fp[k] += n - hit
        for (k, p), n in g_left.items():
            hit = min(n, f_cnt[(k, p)])
            rec_by_form[g_form[(k, p)]][0] += n
            rec_by_form[g_form[(k, p)]][1] += hit
            if n > hit:
                fn[k] += n - hit
    both = pair_g & pair_f
    n_found, n_hit = sum(n for n, _ in ment), sum(h for _, h in ment)
    n_gem = sum(v[0] for v in rec_by_form.values())
    gf, ff = zip(*forms)
    modes = Counter(v["mode"] for v in lex.values())
    srcs = Counter(v["source"] for v in lex.values())
    R = ["# Name finder vs. Gemini (no hand labels)\n",
         f"Dictionary built from the {len(build):,} labeled comments outside the random sample plus the 2018-19 roster "
         f"(rules fixed before scoring: precision >= {MIN_PRECISION}, at least {MIN_OCC} occurrences to judge). "
         f"{len(lex):,} names kept ({srcs['gemini']:,} from Gemini's labels, {srcs['roster']:,} from the roster only; "
         f"{modes['any']:,} matched in any case, {modes['cap']:,} only when capitalized).\n",
         f"Scored on the **random sample** ({len(test):,} comments), which the dictionary never saw. "
         f"Reference = Gemini's mentions (pronoun 'mentions' dropped).\n",
         "| Level | Gemini | Name finder | Both | Recall | Precision |", "|---|---|---|---|---|---|",
         f"| Comment-player pairs (what RoBERTa labels) | {len(pair_g):,} | {len(pair_f):,} | {len(both):,} | "
         f"{len(both) / len(pair_g):.1%} | {len(both) / len(pair_f):.1%} |",
         f"| Mentions | {n_gem:,} | {n_found:,} | {n_hit:,} | {n_hit / n_gem:.1%} | {n_hit / n_found:.1%} |",
         "\nRecall by Gemini's name form (mentions):\n", "| Form | Gemini mentions | Found | Recall |", "|---|---|---|---|"]
    R += [f"| {f} | {a:,} | {b:,} | {b / a:.1%} |" for f, (a, b) in sorted(rec_by_form.items())]
    R += [f"\nName form, where both found the mention: agreement {sum(a == b for a, b in forms) / len(forms):.1%}, "
          f"kappa {cohen_kappa_score(gf, ff):.2f} (n = {len(forms):,}).\n",
          "Most common names Gemini found and the name finder missed: "
          + ", ".join(f"{k} ({n})" for k, n in fn.most_common(25)) + "\n",
          "Most common names the name finder found that Gemini did not label as that player: "
          + ", ".join(f"{k} ({n})" for k, n in fp.most_common(25)) + "\n"]
    out = paths.FINAL / "name_finder_eval.md"
    out.write_text("\n".join(R), encoding="utf-8")
    print("\n".join(R))
    print(f"Wrote {out}")


# ---------------------------------------------------------------- running on every eligible comment
def mark(body, spans):
    for s, e in sorted(spans, reverse=True):
        body = f"{body[:s]}{MARK_OPEN} {body[s:e]} {MARK_CLOSE}{body[e:]}"
    return body


def display_last_names(records):
    """canonical player -> last name as usually written ('stephen curry' -> 'Curry'), from the roster or Gemini."""
    spell = Counter()
    for r in records:
        for m in r["mentions"]:
            spell[(canon(m["player"]), m["player"])] += 1
    best = {}
    for (c, name), n in spell.most_common():
        best.setdefault(c, name)
    for name in roster_names():
        best[canon(name)] = name
    out = {}
    for c, name in best.items():
        parts = [w for w in re.sub(r",", " ", name).split() if w.lower().strip(".") not in ("jr", "sr", "ii", "iii", "iv")]
        out[c] = parts[-1] if parts else name
    return out


def mark_blind(body, spans, last):
    """Name-blind version: every mention of the target is replaced by the player's last name."""
    for s, e in sorted(spans, reverse=True):
        body = f"{body[:s]}{MARK_OPEN} {last} {MARK_CLOSE}{body[e:]}"
    return body


def export(blind=False):
    records = load_records()
    lex = build_lexicon(records, roster_names())
    if blind:   # same mentions, same ids; only the marked names change
        last = display_last_names(records)
        con = sqlite3.connect(paths.DB)
        rows = con.execute("SELECT id, body FROM comments WHERE subreddit='nba' "
                           "AND body NOT IN ('[deleted]','[removed]') AND length(body) BETWEEN 30 AND 1000")
        n = 0
        with gzip.open(paths.ADROIT / "upload" / "roberta_inputs_blind.jsonl.gz", "wt", encoding="utf-8") as fi:
            for cid, body in rows:
                spans = defaultdict(list)
                for k, s, e, _ in find(body, lex):
                    spans[lex[k]["player"]].append((s, e))
                for p, sp in spans.items():
                    fi.write(json.dumps({"id": f"{cid}|{p}", "text": mark_blind(body, sp, last[p])}) + "\n")
                    n += 1
        print(f"{n:,} name-blind examples")
        return
    paths.SCALEUP.mkdir(parents=True, exist_ok=True)
    (paths.ADROIT / "upload").mkdir(parents=True, exist_ok=True)
    json.dump(lex, open(paths.SCALEUP / "name_dictionary.json", "w"), indent=0)
    con = sqlite3.connect(paths.DB)
    rows = con.execute("SELECT id, created_utc, body FROM comments WHERE subreddit='nba' "
                       "AND body NOT IN ('[deleted]','[removed]') AND length(body) BETWEEN 30 AND 1000")
    n_com = n_with = n_ment = n_ex = 0
    with gzip.open(paths.SCALEUP / "found_mentions.jsonl.gz", "wt", encoding="utf-8") as fm, \
            gzip.open(paths.ADROIT / "upload" / "roberta_inputs.jsonl.gz", "wt", encoding="utf-8") as fi:
        for cid, ts, body in rows:
            n_com += 1
            hits = find(body, lex)
            if not hits:
                continue
            n_with += 1
            ms, spans = [], defaultdict(list)
            for k, s, e, _ in hits:
                v = lex[k]
                ms.append({"surface": body[s:e], "player": v["player"], "form": v["form"], "nickname_kind": v["kind"]})
                spans[v["player"]].append((s, e))
            n_ment += len(ms)
            fm.write(json.dumps({"comment_id": cid, "created_utc": ts, "mentions": ms}) + "\n")
            for p, sp in spans.items():
                fi.write(json.dumps({"id": f"{cid}|{p}", "text": mark(body, sp)}) + "\n")
                n_ex += 1
            if n_com % 100000 == 0:
                print(f"{n_com:,} comments read, {n_with:,} with a player", flush=True)
    print(f"{n_com:,} eligible comments; {n_with:,} with a player mention; {n_ment:,} mentions; "
          f"{n_ex:,} comment-player examples for RoBERTa; dictionary of {len(lex):,} names")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["evaluate", "export", "export-blind"])
    cmd = ap.parse_args().cmd
    evaluate() if cmd == "evaluate" else export(blind=cmd == "export-blind")
