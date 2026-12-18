import re
import math
import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

def clean_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"https?://\S+|www\.\S+", "", s)      # web addresses
    s = re.sub(r"@\w+", "", s)                        # user mentions
    s = re.sub(r"#\w+", "", s)                        # hashtags
    s = re.sub(r"order\s*#?ord\d+", "", s)            # order references
    s = re.sub(r"[^a-z\s]", " ", s)                   # punctuation and digits
    tokens = s.split()
    return " ".join(tokens)

def preprocess(s: str) -> str:
    tokens = clean_text(s).split()
    filtered = [stemmer.stem(w) for w in tokens if w not in ENGLISH_STOP_WORDS]
    return " ".join(filtered)

def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    doc_tokens = corpus[doc_index].split()
    if not doc_tokens or term not in doc_tokens:
        return 0.0
    tf = doc_tokens.count(term) / len(doc_tokens)
    df_count = sum(1 for doc in corpus if term in doc.split())
    idf = math.log(len(corpus) / df_count)
    return tf * idf

def classify_ticket(text: str, model_path: str = "models/ticket_tfidf_v1.pkl") -> tuple[str, float]:
    pipe = joblib.load(model_path)
    cleaned = preprocess(text)
    probs = pipe.predict_proba([cleaned])[0]
    idx = int(np.argmax(probs))
    return str(pipe.classes_[idx]), float(probs[idx])
