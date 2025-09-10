import re
from sklearn.feature_extraction.text import TfidfVectorizer

TOKEN_RE = re.compile(r"[A-Za-z_:/.\-]+")

def normalize_msg(s: str) -> str:
    s = re.sub(r"[0-9a-f]{5,}", "<ID>", s)           # ids/hashes
    s = re.sub(r"\b\d+(\.\d+)?\b", "<NUM>", s)       # numbers
    return s

def build_log_matrix(df):
    text = (df["level"].astype(str) + " " + df["message"].astype(str).map(normalize_msg))
    vect = TfidfVectorizer(token_pattern=TOKEN_RE.pattern, max_features=5000, ngram_range=(1,2))
    X = vect.fit_transform(text)
    return X, vect
