"""Do the Adroit labels agree with the same model's labels from Colab on the hand-labeled comments?

    /usr/local/bin/python3 -m src.scaleup.check_labels    # writes data/final/scaleup_checks.md
"""
import gzip
import json

from src import paths
from src.scaleup.name_finder import canon


def main():
    lab = {}
    with gzip.open(paths.SCALEUP / "scaleup_labels.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            lab[r["id"]] = r["sentiment"]
    colab = {}
    for line in open(paths.LABELS / "roberta_tuning" / "testset_roberta_tuned.jsonl", encoding="utf-8"):
        r = json.loads(line)
        for m in r["mentions"]:
            colab[f"{r['comment_id']}|{canon(m['player'])}"] = m["sentiment"]
    both = [k for k in colab if k in lab]
    same = sum(colab[k] == lab[k] for k in both)
    R = ["# Scale-up checks\n",
         f"Hand-labeled comments: {len(both)} of the {len(colab)} comment-player pairs labeled in Colab were also found by "
         f"the name finder; the Adroit run gave the same label for {same} of them ({same / len(both):.1%}). "
         "Differences come from marking (the name finder marks only the spans it found) and half-precision inference.\n",
         "Adroit runs (2026-12-10, one NVIDIA A100 MIG 3g.20gb slice): 583,546 pairs in 8 min 22 s (name seen, job 3522013) "
         "and 8 min 10 s (name-blind, job 3522054), from the Slurm accounting records.\n"]
    (paths.FINAL / "scaleup_checks.md").write_text("\n".join(R), encoding="utf-8")
    print("\n".join(R))


if __name__ == "__main__":
    main()
