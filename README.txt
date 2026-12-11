Nicknames and Fan Sentiment: Forms of Reference in Reddit NBA Comments
Ray Kong, Princeton University, Independent Work, Fall 2026 (adviser: Christiane Fellbaum)

This repository holds the code and labels for a study of whether the name that
r/nba commenters use for a player (full name, last name, first name or nickname)
is related to their sentiment toward that player, and whether a team's own fans
name and judge its players differently from other commenters. Data: Pushshift
Reddit comments from April 2019 (Zenodo, doi:10.5281/zenodo.3608135).

Layout
  src/ner/         nickname detection experiment (spaCy, RoBERTa, Gemini)
  src/data/        ingest the Pushshift dump into SQLite; link commenters and players to teams
  src/labeling/    Gemini labeling of name form, nickname type and per-player sentiment
  src/models/      targeted RoBERTa sentiment model, tuning, and baselines
  src/validation/  scoring of each labeler against the hand labels
  src/scaleup/     dictionary-based name finder and full-month analysis
  src/analysis/    regressions (standard errors clustered by player) and figures
  adroit/upload/   job script used to label the full month on a GPU cluster
  data/            labels (see below), 2018-19 roster, name dictionary

Data notes
  Reddit comment text is not included. Every label file keys comments by their
  Reddit comment ID, so the text can be recovered from the Pushshift dump.
  data/final/mentions_final_labels.jsonl   Gemini labels for 12,890 r/nba comments
  data/final/hand_labels_235_labels.csv    blind hand labels (test set)
  data/final/hand_label_discussed_ids.csv  test rows left out of every score
  data/final/testset_*_labels.jsonl        each model's labels on the test comments
  data/scaleup/*.jsonl.gz                  full-month mentions and RoBERTa labels
  The scripts read the original files with comment text (mentions_final.jsonl,
  hand_labels_235_locked.csv); rebuild those from the dump to rerun them.
  The trained RoBERTa model (about 1.4 GB) is not included.

Running
  Run scripts from the repository root as modules, for example
    python3 -m src.analysis.final_analysis
  Gemini labeling needs GEMINI_API_KEY in a .env file (never commit it).
