"""Check that the model downloaded from Google Drive is complete and is the tuned model.

It relabels the hand-labeled test comments and compares with the labels the same model wrote in Colab
(data/labels/roberta_tuning/testset_roberta_tuned.jsonl). Expect (nearly) 100% agreement. Runs on the Mac CPU in a minute or two.

    python3 -m src.scaleup.check_model --model models/roberta_tuned_best
"""
import argparse
import json

from transformers import AutoModelForSequenceClassification

from src import paths
from src.models import roberta_tune as RT
from src.models import train_roberta_sentiment as T

COLAB_LABELS = paths.LABELS / "roberta_tuning" / "testset_roberta_tuned.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(paths.MODELS / "roberta_tuned_best"))
    a = ap.parse_args()
    colab = [json.loads(l) for l in open(COLAB_LABELS, encoding="utf-8")]
    tok = T.load_tokenizer(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model)
    preds = RT.predict(model, tok, colab)
    pairs = {(r["comment_id"], m["player"]): m["sentiment"] for r in colab for m in r["mentions"]}
    same = sum(preds.get(k) == v for k, v in pairs.items())
    print(f"{same} of {len(pairs)} comment-player labels match the Colab run ({same / len(pairs):.1%}).")
    print("OK: the model is complete." if same / len(pairs) >= 0.97 else
          "PROBLEM: the labels differ. The download may be incomplete or the wrong folder.")


if __name__ == "__main__":
    main()
