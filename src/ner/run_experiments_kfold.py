import gc
import json
import os
import random
import time

import numpy as np
import spacy
from spacy.training import Example
from sklearn.model_selection import KFold, train_test_split
from datasets import Dataset
import evaluate
import torch
from torch import nn
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)
from src import paths

# Lock in seeds for reproducible folds
RANDOM_SEED = 42
set_seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

LABEL_LIST = ["O", "B-NICKNAME", "I-NICKNAME", "B-PERSON", "I-PERSON", "B-ORG", "I-ORG"]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = {i: l for i, l in enumerate(LABEL_LIST)}

GEMINI_MODEL = "gemini-3.8-flash"


# ---------------------------------------------------------
# 1. Dataset Ingestion & Token-Level BIO Formatting
# ---------------------------------------------------------
def load_data(json_file):
    with open(json_file, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    corpus = []
    nlp = spacy.load("en_core_web_sm", exclude=["tagger", "parser", "ner", "lemmatizer"])

    for task in tasks:
        if not task.get("annotations"):
            continue
        text = task["data"]["text"]
        raw_results = task["annotations"][0].get("result", [])

        entities = []
        for res in raw_results:
            if res.get("type") == "labels":
                val = res["value"]
                lbl = val["labels"][0]
                if lbl == "SHORT_ALIAS":
                    lbl = "NICKNAME"
                entities.append((val["start"], val["end"], lbl))

        doc = nlp(text)
        tags = ["O"] * len(doc)
        for start, end, label in entities:
            span = doc.char_span(start, end, alignment_mode="contract")
            if span is None:
                span = doc.char_span(start, end, alignment_mode="expand")
            if span:
                for i, tok in enumerate(span):
                    prefix = "B-" if i == 0 else "I-"
                    tags[tok.i] = f"{prefix}{label}"

        corpus.append({
            "text": text,
            "tokens": [t.text for t in doc],
            "spans": entities,
            "bio_tags": tags
        })
    return corpus


def print_summary(name, metrics):
    p_mean, p_std = np.mean(metrics["p"]), np.std(metrics["p"])
    r_mean, r_std = np.mean(metrics["r"]), np.std(metrics["r"])
    f_mean, f_std = np.mean(metrics["f1"]), np.std(metrics["f1"])
    print("-" * 60)
    print(f"{name} AVERAGE -> P: {p_mean:.3f} ± {p_std:.3f} | R: {r_mean:.3f} ± {r_std:.3f} | F1: {f_mean:.3f} ± {f_std:.3f}")


def record_fold(metrics, fold, gold_labels, preds):
    p = precision_score(gold_labels, preds, zero_division=0)
    r = recall_score(gold_labels, preds, zero_division=0)
    f1 = f1_score(gold_labels, preds, zero_division=0)
    metrics["p"].append(p)
    metrics["r"].append(r)
    metrics["f1"].append(f1)
    print(f"Fold {fold + 1} -> P: {p:.4f} | R: {r:.4f} | F1: {f1:.4f}")


def print_metrics(title, gold_labels, preds):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f"Precision: {precision_score(gold_labels, preds, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(gold_labels, preds, zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(gold_labels, preds, zero_division=0):.4f}")
    print("=" * 60)


# ---------------------------------------------------------
# 2. Baseline 1: Zero-Shot spaCy Proxy (5-fold)
# ---------------------------------------------------------
def run_baseline1(folds_data):
    b1_metrics = {"p": [], "r": [], "f1": []}
    nlp_base = spacy.load("en_core_web_sm")

    print("=" * 60)
    print("EVALUATING BASELINE 1: ZERO-SHOT SPACY PROXY")
    print("=" * 60)

    for fold, (_, test_data) in enumerate(folds_data):
        gold_labels = [item["bio_tags"] for item in test_data]
        b1_preds = []

        for item in test_data:
            doc = nlp_base(item["text"])
            tags = ["O"] * len(item["tokens"])
            for ent in doc.ents:
                target = "NICKNAME" if ent.label_ == "PERSON" else ent.label_
                if target in {"NICKNAME", "ORG"}:
                    span = doc.char_span(ent.start_char, ent.end_char, alignment_mode="contract")
                    if span:
                        for i, tok in enumerate(span):
                            if tok.i < len(tags):
                                prefix = "B-" if i == 0 else "I-"
                                tags[tok.i] = f"{prefix}{target}"
            b1_preds.append(tags)

        record_fold(b1_metrics, fold, gold_labels, b1_preds)

    print_summary("B1", b1_metrics)
    return b1_metrics


# ---------------------------------------------------------
# 3. Baseline 3: Supervised spaCy NER (5-fold)
# ---------------------------------------------------------
def run_baseline3(folds_data):
    b3_metrics = {"p": [], "r": [], "f1": []}

    print("=" * 60)
    print("TRAINING BASELINE 3: SUPERVISED SPACY")
    print("=" * 60)

    for fold, (train_data, test_data) in enumerate(folds_data):
        gold_labels = [item["bio_tags"] for item in test_data]

        nlp_spacy_train = spacy.blank("en")
        ner = nlp_spacy_train.add_pipe("ner")
        for item in train_data:
            for _, _, l in item["spans"]:
                ner.add_label(l)

        spacy_examples = []
        for item in train_data:
            doc = nlp_spacy_train.make_doc(item["text"])
            valid_spans = []
            for start, end, label in item["spans"]:
                span = doc.char_span(start, end, label=label, alignment_mode="contract")
                if span:
                    valid_spans.append(span)
            spacy_examples.append(Example.from_dict(doc, {"entities": [(s.start_char, s.end_char, s.label_) for s in valid_spans]}))

        optimizer = nlp_spacy_train.initialize()
        for _ in range(12):
            random.shuffle(spacy_examples)
            losses = {}
            for eg in spacy_examples:
                nlp_spacy_train.update([eg], drop=0.2, sgd=optimizer, losses=losses)

        b3_preds = []
        for item in test_data:
            doc = nlp_spacy_train(item["text"])
            pred_tags = ["O"] * len(item["tokens"])
            for ent in doc.ents:
                span = doc.char_span(ent.start_char, ent.end_char, alignment_mode="contract")
                if span:
                    for i, tok in enumerate(span):
                        if tok.i < len(pred_tags):
                            prefix = "B-" if i == 0 else "I-"
                            pred_tags[tok.i] = f"{prefix}{ent.label_}"
            b3_preds.append(pred_tags)

        record_fold(b3_metrics, fold, gold_labels, b3_preds)

    print_summary("B3", b3_metrics)
    return b3_metrics


# ---------------------------------------------------------
# 4. Primary Model: RoBERTa-base (single 80/20 split)
# ---------------------------------------------------------
def tokenize_and_align(examples, tokenizer):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        max_length=256
    )
    labels = []
    for i, label_seq in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        prev_word = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != prev_word:
                label_ids.append(label_seq[word_idx])
            else:
                label_ids.append(-100)
            prev_word = word_idx
        labels.append(label_ids)
    tokenized_inputs["labels"] = labels
    return tokenized_inputs


class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        # Cast to FP32 so the loss is stable under mixed precision
        logits = logits.to(torch.float32)

        # Basic weighting: 'O' is gently discounted, entities get a small boost
        # [O, B-NICKNAME, I-NICKNAME, B-PERSON, I-PERSON, B-ORG, I-ORG]
        weights = torch.tensor(
            [0.2, 2.0, 2.0, 1.5, 1.5, 1.5, 1.5],
            device=model.device,
            dtype=torch.float32
        )

        loss_fct = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))

        return (loss, outputs) if return_outputs else loss


def to_hf_dataset(data):
    return Dataset.from_dict({
        "tokens": [d["tokens"] for d in data],
        "ner_tags": [[LABEL2ID.get(t, 0) for t in d["bio_tags"]] for d in data]
    })


def run_roberta(train_data, test_data):
    print("=" * 60)
    print("TRAINING PRIMARY MODEL: ROBERTA-BASE (SINGLE SPLIT)")
    print("=" * 60)

    model_checkpoint = "roberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, add_prefix_space=True)
    seqeval_metric = evaluate.load("seqeval")

    def compute_metrics(p):
        preds, labels = p
        preds = np.argmax(preds, axis=2)
        true_preds = [[LABEL_LIST[p] for (p, l) in zip(pred, label) if l != -100] for pred, label in zip(preds, labels)]
        true_labels = [[LABEL_LIST[l] for (p, l) in zip(pred, label) if l != -100] for pred, label in zip(preds, labels)]
        res = seqeval_metric.compute(predictions=true_preds, references=true_labels, zero_division=0)
        return {"precision": res["overall_precision"], "recall": res["overall_recall"], "f1": res["overall_f1"]}

    tok_train = to_hf_dataset(train_data).map(lambda x: tokenize_and_align(x, tokenizer), batched=True)
    tok_test = to_hf_dataset(test_data).map(lambda x: tokenize_and_align(x, tokenizer), batched=True)

    model = AutoModelForTokenClassification.from_pretrained(
        model_checkpoint,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )

    training_args = TrainingArguments(
        output_dir=str(paths.MODELS / "roberta_single_run"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=12,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),  # fp16 only works on CUDA (Colab GPU)
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
        save_total_limit=1
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=tok_train,
        eval_dataset=tok_test,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("\nStarting training...")
    trainer.train()

    print("\nEvaluating best model...")
    eval_res = trainer.evaluate()

    print("-" * 60)
    print("SINGLE SPLIT RESULTS:")
    print(f"Precision: {eval_res['eval_precision']:.4f}")
    print(f"Recall:    {eval_res['eval_recall']:.4f}")
    print(f"F1-Score:  {eval_res['eval_f1']:.4f}")
    print("-" * 60)

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return eval_res


# ---------------------------------------------------------
# 5. Gemini Zero-Shot NER (same 80/20 test split)
# ---------------------------------------------------------
def spans_to_bio(text, num_tokens, entities, nlp_align):
    """Map (span_string, label) pairs from the LLM back onto BIO tags."""
    doc = nlp_align(text)
    tags = ["O"] * num_tokens
    for span_str, label in entities:
        start_char = text.find(span_str)
        if start_char == -1:
            continue
        end_char = start_char + len(span_str)
        char_span = doc.char_span(start_char, end_char, alignment_mode="contract")
        if char_span:
            for i, tok in enumerate(char_span):
                if tok.i < len(tags):
                    prefix = "B-" if i == 0 else "I-"
                    tags[tok.i] = f"{prefix}{label}"
    return tags


def run_gemini_batched(client, test_data):
    from google.genai import types
    from pydantic import BaseModel, Field

    class Entity(BaseModel):
        span: str = Field(description="The exact substring from the text")
        label: str = Field(description="Must be 'NICKNAME', 'PERSON', or 'ORG'")

    class SentenceResult(BaseModel):
        sentence_id: int = Field(description="The ID matching the input text")
        entities: list[Entity]

    class BatchExtraction(BaseModel):
        results: list[SentenceResult]

    nlp_align = spacy.blank("en")
    gold_labels = [item["bio_tags"] for item in test_data]
    llm_preds = [["O"] * len(item["tokens"]) for item in test_data]

    batched_text = "\n".join([f"[{i}] {item['text']}" for i, item in enumerate(test_data)])

    prompt = f"""
Analyze the following numbered sports sentences and extract all relevant entities for each.
Focus heavily on identifying informal athlete aliases.

Categories:
- NICKNAME: Informal aliases (e.g., 'KD', 'The Greek Freak')
- PERSON: Actual names
- ORG: Organizations or teams

Sentences:
{batched_text}
"""

    print(f"Sending all {len(test_data)} sentences to Gemini in a single batch request...")

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=BatchExtraction,
            temperature=0.0
        ),
    )

    extracted_batch = response.parsed
    if extracted_batch and extracted_batch.results:
        for res in extracted_batch.results:
            idx = res.sentence_id
            if idx < 0 or idx >= len(test_data):
                continue
            item = test_data[idx]
            llm_preds[idx] = spans_to_bio(
                item["text"], len(item["tokens"]),
                [(e.span, e.label) for e in res.entities], nlp_align
            )

    print_metrics("GEMINI ZERO-SHOT NER RESULTS (BATCHED):", gold_labels, llm_preds)
    return llm_preds


def run_gemini_per_sentence(client, test_data, max_retries=3):
    from google.genai import types
    from pydantic import BaseModel, Field

    class Entity(BaseModel):
        span: str = Field(description="The exact substring from the text")
        label: str = Field(description="Must be 'NICKNAME', 'PERSON', or 'ORG'")

    class ExtractionResult(BaseModel):
        entities: list[Entity]

    nlp_align = spacy.blank("en")
    gold_labels = [item["bio_tags"] for item in test_data]
    llm_preds = []

    print(f"\nEvaluating {GEMINI_MODEL} on {len(test_data)} sentences (with retries)...")

    for i, item in enumerate(test_data):
        text = item["text"]

        prompt = f"""
    Analyze the following sports text and extract all relevant entities.
    Focus heavily on identifying informal athlete aliases.

    Categories:
    - NICKNAME: Informal aliases (e.g., 'KD', 'The Greek Freak', 'King James', 'Steph')
    - PERSON: Actual names (e.g., 'Kevin Durant', 'LeBron James')
    - ORG: Organizations or teams (e.g., 'Lakers', 'NBA', 'Celtics')

    Text: "{text}"
    """

        retry_delay = 2  # seconds; doubles on each retry
        success = False

        for attempt in range(max_retries):
            try:
                print(f"Making Gemini API call for item {i} (Attempt {attempt + 1})...")

                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ExtractionResult,
                        temperature=0.0
                    ),
                )

                extracted = response.parsed
                entities = [(e.span, e.label) for e in extracted.entities] if extracted and extracted.entities else []
                llm_preds.append(spans_to_bio(text, len(item["tokens"]), entities, nlp_align))
                success = True
                break

            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "503" in error_msg:
                    print(f"Server overload/Rate limit on item {i}. Retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                    retry_delay *= 2
                else:
                    print(f"Critical error on item {i}: {e}")
                    break

        if not success:
            print(f"Failed item {i} after {max_retries} attempts. Assigning 'O' tags.")
            llm_preds.append(["O"] * len(item["tokens"]))

    print_metrics("GEMINI ZERO-SHOT NER RESULTS (WITH BACKOFF):", gold_labels, llm_preds)
    return llm_preds


# ---------------------------------------------------------
# 6. Error Analysis
# ---------------------------------------------------------
def extract_entities_from_tags(tokens, tags):
    """Convert BIO tags back into readable (span, label) pairs."""
    entities = []
    current_span = []
    current_label = None

    for token, tag in zip(tokens, tags):
        if tag.startswith("B-"):
            if current_span:
                entities.append((" ".join(current_span), current_label))
            current_span = [token]
            current_label = tag[2:]
        elif tag.startswith("I-") and current_label == tag[2:]:
            current_span.append(token)
        else:
            if current_span:
                entities.append((" ".join(current_span), current_label))
                current_span = []
                current_label = None

    if current_span:
        entities.append((" ".join(current_span), current_label))
    return entities


def error_analysis(test_data, llm_preds):
    print("\n" + "=" * 80)
    print("GEMINI ERROR ANALYSIS: INACCURATE PREDICTIONS")
    print("=" * 80)

    error_count = 0
    for idx, (item, pred) in enumerate(zip(test_data, llm_preds)):
        gold = item["bio_tags"]
        if gold != pred:
            error_count += 1
            print(f"\n--- [Sentence ID: {idx}] ---")
            print(f"Text: {item['text']}")

            true_ents = extract_entities_from_tags(item["tokens"], gold)
            pred_ents = extract_entities_from_tags(item["tokens"], pred)

            print(f"True Annotations : {true_ents if true_ents else 'None'}")
            print(f"Gemini Predicted : {pred_ents if pred_ents else 'None'}")

    print("\n" + "=" * 80)
    print(f"Total Sentences with Discrepancies: {error_count} out of {len(test_data)}")
    print("=" * 80)


if __name__ == "__main__":
    # Load data and pre-compute the 5 folds so all baselines use identical splits
    dataset = load_data(str(paths.NER_ANNOTATIONS))
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    folds_data = [
        ([dataset[i] for i in train_idx], [dataset[i] for i in test_idx])
        for train_idx, test_idx in kf.split(dataset)
    ]
    print(f"Loaded {len(dataset)} annotated sentences and prepared 5 shared folds.")

    run_baseline1(folds_data)
    run_baseline3(folds_data)

    # Single 80/20 split shared by RoBERTa and Gemini
    train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=RANDOM_SEED)
    run_roberta(train_data, test_data)

    # Gemini runs only if an API key is set in the environment or a .env file
    try:
        from dotenv import load_dotenv
        load_dotenv(paths.ENV)
    except ImportError:
        print("python-dotenv not installed; reading GEMINI_API_KEY from the shell only.")
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        from google import genai
        client = genai.Client(api_key=api_key)
        run_gemini_batched(client, test_data)
        llm_preds = run_gemini_per_sentence(client, test_data)
        error_analysis(test_data, llm_preds)
    else:
        print("\nGEMINI_API_KEY not set; skipping Gemini zero-shot evaluation.")
