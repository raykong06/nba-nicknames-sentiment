"""Every file location the project uses, so scripts work from any folder.

Run scripts from the project root as modules, e.g.  python3 -m src.analysis.final_analysis
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"                                   # GEMINI_API_KEY (never commit or upload)

DATA = ROOT / "data"
RAW = DATA / "raw"
DB = RAW / "reddit_sports_corpus.db"                  # April 2019 Reddit comments (SQLite)
ROSTER = RAW / "roster_2018_19.csv"                   # player -> team, Basketball-Reference
COMMENTS_DUMP = RAW / "RC_2019-04.zst"                # Pushshift dump, only needed to re-ingest

NER = DATA / "ner"                                    # phase 1: nickname detection
NER_ANNOTATIONS = NER / "annotations.json"            # Label Studio export
LS_PREANNOTATED = NER / "ls_pre_annotated.json"

FINAL = DATA / "final"                                # frozen dataset and test set: do not edit
MENTIONS_FINAL = FINAL / "mentions_final.jsonl"
HAND_LABELS_LOCKED = FINAL / "hand_labels_235_locked.csv"

HAND = DATA / "hand_labels"                           # hand-labeling sheets and keys
HAND_ROUND1 = HAND / "hand_label_sample.csv"
HAND_ROUND1_KEY = HAND / "hand_label_key.csv"
HAND_ROUND2 = HAND / "hand_label_round2.csv"
HAND_DISCUSSED = HAND / "hand_label_discussed.csv"    # rows that shaped the rules: left out of scores

LABELS = DATA / "labels"                              # Gemini labels from earlier rounds
PILOT = LABELS / "pilot_mentions.jsonl"
MENTIONS_V2 = LABELS / "mentions_gemini_v2.jsonl"
MENTIONS_ALL = LABELS / "mentions_flash35lite.jsonl"  # the labeling run behind mentions_final
LABELING_RUN = LABELS / "labeling_run"                # lock, log and status of that run
OLD_TESTSETS = LABELS / "old_testsets"

SCALEUP = DATA / "scaleup"                            # all-comments run: name finder output, RoBERTa labels
ADROIT = ROOT / "adroit"                              # files to upload to Princeton's Adroit cluster

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"
