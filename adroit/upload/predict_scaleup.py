"""Label the sentiment toward each marked player with the tuned RoBERTa. Standalone: runs on Adroit (or any GPU).

    python predict_scaleup.py --model model_best --inp roberta_inputs.jsonl.gz --out scaleup_labels.jsonl.gz
    python predict_scaleup.py ... --limit 2000 --out test_labels.jsonl.gz      # quick test

Input lines: {"id": "<comment_id>|<player>", "text": "... <t> KD </t> ..."} (made by src/scaleup/name_finder.py).
Output lines: {"id": ..., "sentiment": -1/0/1, "p": [p_neg, p_neu, p_pos]}.
Works in parts of 50,000 examples saved as it goes; if the job stops, rerunning skips finished parts.
"""
import argparse
import gzip
import json
import os
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = [-1, 0, 1]
MAX_LEN = 384          # same as training
PART = 50_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_best")
    ap.add_argument("--inp", default="roberta_inputs.jsonl.gz")
    ap.add_argument("--out", default="scaleup_labels.jsonl.gz")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU (this will be very slow)", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    assert "<t>" in tok.get_vocab(), "the tokenizer in --model has no <t> marker: wrong model folder?"
    model = AutoModelForSequenceClassification.from_pretrained(a.model).to(device).eval()
    if device == "cuda":
        model.half()

    with gzip.open(a.inp, "rt", encoding="utf-8") as f:
        ex = [json.loads(l) for l in f]
    if a.limit:
        ex = ex[:a.limit]
    print(f"{len(ex):,} examples", flush=True)

    parts_dir = a.out.replace(".jsonl.gz", "_parts")
    os.makedirs(parts_dir, exist_ok=True)
    t0 = time.time()
    for k in range(0, len(ex), PART):
        part = os.path.join(parts_dir, f"part_{k // PART:03d}.jsonl.gz")
        if os.path.exists(part):
            print(f"part {k // PART}: done already", flush=True)
            continue
        chunk = ex[k:k + PART]
        order = sorted(range(len(chunk)), key=lambda i: len(chunk[i]["text"]))   # similar lengths batch faster
        res = [None] * len(chunk)
        for b in range(0, len(order), a.batch):
            idx = order[b:b + a.batch]
            enc = tok([chunk[i]["text"] for i in idx], truncation=True, max_length=MAX_LEN, padding=True,
                      return_tensors="pt").to(device)
            with torch.no_grad():
                prob = torch.softmax(model(**enc).logits.float(), -1).cpu().tolist()
            for i, p in zip(idx, prob):
                res[i] = {"id": chunk[i]["id"], "sentiment": LABELS[max(range(3), key=p.__getitem__)],
                          "p": [round(x, 4) for x in p]}
        tmp = part + ".tmp"
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in res)
        os.replace(tmp, part)
        done = min(k + PART, len(ex))
        rate = done / (time.time() - t0)
        print(f"{done:,}/{len(ex):,} labeled ({rate:,.0f}/s, about {(len(ex) - done) / rate / 60:.0f} min left)", flush=True)

    with gzip.open(a.out, "wt", encoding="utf-8") as out:
        for k in range(0, len(ex), PART):
            with gzip.open(os.path.join(parts_dir, f"part_{k // PART:03d}.jsonl.gz"), "rt", encoding="utf-8") as f:
                out.write(f.read())
    print(f"Done: wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
