import sqlite3
import spacy
import json
import re
from src import paths

def get_spacy_pipeline():
    """Loads spaCy and injects the Sentencizer and Heuristic EntityRuler."""
    try:
        nlp = spacy.load("en_core_web_sm", exclude=["tagger", "parser", "lemmatizer", "attribute_ruler"])
    except OSError:
        from spacy.cli import download
        print("Downloading en_core_web_sm...")
        download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm", exclude=["tagger", "parser", "lemmatizer", "attribute_ruler"])
    
    # 1. Sentence Boundary Detection (SBD)
    nlp.add_pipe("sentencizer", before="ner")
    
    # 2. Heuristic Nickname Patterns
    ruler = nlp.add_pipe("entity_ruler", before="ner")
    patterns = [
        {"label": "NICKNAME", "pattern": [{"TEXT": {"REGEX": r"^[A-Z]{2}\d{1,2}$"}}]}, # CP3
        {"label": "NICKNAME", "pattern": [{"LOWER": "the"}, {"IS_TITLE": True}, {"IS_TITLE": True, "OP": "?"}]}, # The Greek Freak
        {"label": "NICKNAME", "pattern": [{"ORTH": '"'}, {"IS_TITLE": True}, {"ORTH": '"'}]}, # "Magic"
        {"label": "SHORT_ALIAS", "pattern": [{"IS_SENT_START": False, "IS_TITLE": True, "LENGTH": 3}]} # Ant
    ]
    ruler.add_patterns(patterns)
    
    return nlp

def build_label_studio_tasks(db_path, output_path, comment_limit=500):
    print("Initializing spaCy pipeline...")
    nlp = get_spacy_pipeline()
    
    print(f"Connecting to {db_path}...")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Pull sample NBA comments
    cursor.execute("SELECT id, body FROM comments WHERE subreddit = 'nba' LIMIT ?", (comment_limit,))
    rows = cursor.fetchall()
    
    label_studio_tasks = []
    
    for row in rows:
        comment_id = row[0]
        text = row[1]
        
        if not text or text == "[deleted]":
            continue
            
        # Strip blockquotes (>) and URLs to prevent noisy training data
        clean_text = "\n".join([line for line in text.split('\n') if not line.startswith(">")])
        clean_text = re.sub(r"http\S+|www\S+|https\S+", '', clean_text, flags=re.MULTILINE)
        clean_text = re.sub(r'\s+', ' ', clean_text).strip()
        
        if len(clean_text) < 15:
            continue
            
        # Parse text to split into sentences
        doc = nlp(clean_text)
        
        for sent in doc.sents:
            sent_text = sent.text.strip()
            if len(sent_text) < 15:
                continue
                
            # Process the isolated sentence to get local character offsets for Label Studio
            sent_doc = nlp(sent_text)
            
            predictions = []
            for ent in sent_doc.ents:
                if ent.label_ in ["PERSON", "ORG", "NICKNAME", "SHORT_ALIAS"]:
                    # Label Studio Prediction Schema
                    predictions.append({
                        "from_name": "label",
                        "to_name": "text",
                        "type": "labels",
                        "value": {
                            "start": ent.start_char,
                            "end": ent.end_char,
                            "text": ent.text,
                            "labels": [ent.label_]
                        }
                    })
            
            # Base task payload containing the raw text
            task = {
                "data": {
                    "text": sent_text,
                    "meta_info": {"source": "reddit", "comment_id": comment_id}
                }
            }
            
            # If the heuristic model found entities, attach them as predictions
            if predictions:
                task["predictions"] = [{
                    "model_version": "spacy_heuristic_baseline",
                    "result": predictions
                }]
                
            label_studio_tasks.append(task)
            
    conn.close()
    
    # Label Studio natively imports standard JSON arrays
    with open(output_path, 'w') as f:
        json.dump(label_studio_tasks, f, indent=2)
        
    print(f"Exported {len(label_studio_tasks)} sentence chunks to {output_path}")

if __name__ == "__main__":
    build_label_studio_tasks(str(paths.DB), str(paths.LS_PREANNOTATED), comment_limit=1000)