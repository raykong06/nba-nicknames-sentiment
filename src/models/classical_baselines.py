"""Classical targeted-sentiment baselines: TF-IDF + logistic regression / linear SVM.

Same training data, held-out comments and validation split as train_roberta_sentiment.py.
Settings are chosen on validation (Gemini labels), then the chosen model predicts the test comments once.
    /usr/local/bin/python3 -m src.models.classical_baselines    # writes data/final/testset_tfidf.jsonl
"""
import json
import random
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from src.models import train_roberta_sentiment as T
from src import paths


def view(text, window):
    """Replace the marked player with TARGET; keep the whole comment or the words around the mentions."""
    t = re.sub(r"<t> .*? </t>", " TARGETPLAYER ", text, flags=re.S)
    if window is None:
        return t
    w = t.split()
    keep = {j for i, x in enumerate(w) if "TARGETPLAYER" in x for j in range(i - window, i + window + 1)}
    return " ".join(x for j, x in enumerate(w) if j in keep)


def whole(texts):
    return [view(t, None) for t in texts]


def near(texts):
    return [view(t, 8) for t in texts]


def features(kind):
    def vec(fn, **kw):
        return make_pipeline(FunctionTransformer(fn), TfidfVectorizer(sublinear_tf=True, min_df=2, **kw))
    if kind == "whole comment":
        return vec(whole, ngram_range=(1, 2))
    if kind == "near player":
        return vec(near, ngram_range=(1, 2))
    return make_union(vec(whole, ngram_range=(1, 2)), vec(near, ngram_range=(1, 2)),
                      vec(near, analyzer="char_wb", ngram_range=(3, 5)))


def main():
    held = T.test_set_comment_ids()
    records = [r for r in T.load_labeled(paths.MENTIONS_FINAL)]
    train = [r for r in records if r["comment_id"] not in held]
    ids = sorted({r["comment_id"] for r in train})
    random.Random(T.RANDOM_SEED).shuffle(ids)
    val = set(ids[: max(1, int(len(ids) * 0.1))])
    tr = T.player_examples([r for r in train if r["comment_id"] not in val])
    va = T.player_examples([r for r in train if r["comment_id"] in val])
    xt, yt = [e["text"] for e in tr], [e["label"] for e in tr]
    xv, yv = [e["text"] for e in va], [e["label"] for e in va]
    print(f"train {len(tr)}, validation {len(va)}; always-neutral validation: "
          f"macro-F1 {f1_score(yv, [1] * len(yv), average='macro'):.3f}, accuracy {np.mean(np.array(yv) == 1):.3f}")
    best = None
    for kind in ("whole comment", "near player", "both + characters"):
        for name, clf in [(f"logistic C={c}", LogisticRegression(C=c, class_weight="balanced", max_iter=3000)) for c in (0.3, 1, 3)] + \
                         [(f"SVM C={c}", LinearSVC(C=c, class_weight="balanced")) for c in (0.03, 0.1, 0.3)]:
            m = make_pipeline(features(kind), clf).fit(xt, yt)
            p = m.predict(xv)
            s = (f1_score(yv, p, average="macro"), accuracy_score(yv, p), kind, name, m)
            print(f"  {kind:18s} {name:14s} macro-F1 {s[0]:.3f} accuracy {s[1]:.3f}")
            if best is None or s[0] > best[0]:
                best = s
    print("chosen on validation:", best[2], best[3])
    test = [r for r in records if r["comment_id"] in held]
    ex = T.player_examples(test, with_labels=False)
    pred = {(e["comment_id"], e["player"]): T.LABELS[p] for e, p in zip(ex, best[4].predict([e["text"] for e in ex]))}
    with open(paths.FINAL / "testset_tfidf.jsonl", "w", encoding="utf-8") as f:
        for r in test:
            f.write(json.dumps({**r, "model": "tfidf", "mentions": [
                {**m, "sentiment": int(pred.get((r["comment_id"], m["player"]), 0))} for m in r["mentions"]]}) + "\n")


if __name__ == "__main__":
    main()
