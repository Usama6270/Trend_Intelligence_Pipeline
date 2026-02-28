"""
Stage 3: Text Processing & Representation
Cleans and tokenizes product text using only Python standard library.
No NLTK, spaCy, or other NLP libraries — everything implemented from scratch.
"""

import json
import csv
import re
import unicodedata
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RAW_PATH     = "data/raw/products_raw.json"
CLEAN_PATH   = "data/processed/products_clean.csv"

# ─── English Stopwords (built-in, no NLTK needed) ─────────────────────────────
STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","up","about","into","through","during","before","after",
    "above","below","between","out","off","over","under","again","further",
    "then","once","here","there","when","where","why","how","all","both",
    "each","few","more","most","other","some","such","no","nor","not","only",
    "own","same","so","than","too","very","s","t","can","will","just","don",
    "should","now","d","ll","m","o","re","ve","y","ain","aren","couldn",
    "didn","doesn","hadn","hasn","haven","isn","ma","mightn","mustn",
    "needn","shan","shouldn","wasn","weren","won","wouldn","be","is","are",
    "was","were","been","being","have","has","had","having","do","does",
    "did","doing","i","me","my","myself","we","our","ours","ourselves","you",
    "your","yours","yourself","yourselves","he","him","his","himself","she",
    "her","hers","herself","it","its","itself","they","them","their","theirs",
    "themselves","what","which","who","whom","this","that","these","those",
    "am","if","as","because","while","although","since","until","unless",
    "whether","nor","either","neither","yet","both","whether","get","let",
    "make","use","new","one","two","three","also","like","any","many","much"
}

# ─── Minimal Suffix-Based Lemmatizer (rule-based, no external lib) ─────────────
IRREGULAR_LEMMAS = {
    "running": "run", "runs": "run", "ran": "run",
    "using": "use", "uses": "use", "used": "use",
    "building": "build", "builds": "build", "built": "build",
    "managing": "manage", "manages": "manage", "managed": "manage",
    "creating": "create", "creates": "create", "created": "create",
    "making": "make", "makes": "make", "made": "make",
    "getting": "get", "gets": "get", "got": "get",
    "helping": "help", "helps": "help", "helped": "help",
    "enabling": "enable", "enables": "enable", "enabled": "enable",
    "tracking": "track", "tracks": "track", "tracked": "track",
    "allowing": "allow", "allows": "allow", "allowed": "allow",
    "powered": "power", "powers": "power", "powering": "power",
    "automated": "automate", "automating": "automate", "automates": "automate",
    "integrated": "integrate", "integrating": "integrate",
    "generated": "generate", "generating": "generate",
    "supported": "support", "supporting": "support", "supports": "support",
    "developers": "developer", "tools": "tool", "apps": "app",
    "teams": "team", "users": "user", "products": "product",
    "platforms": "platform", "services": "service", "systems": "system",
    "workflows": "workflow", "dashboards": "dashboard", "analytics": "analytic",
    "features": "feature", "solutions": "solution", "models": "model",
    "agents": "agent", "pipelines": "pipeline", "datasets": "dataset",
    "queries": "query", "libraries": "library", "repositories": "repository",
    "tasks": "task", "projects": "project", "processes": "process",
    "companies": "company", "startups": "startup", "businesses": "business",
}

def lemmatize(word: str) -> str:
    """Rule-based lemmatizer using suffix stripping."""
    if word in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[word]
    # Suffix rules (order matters)
    rules = [
        ("ization", "ize"), ("isation", "ize"), ("ational", "ate"),
        ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
        ("izer", "ize"), ("ising", "ise"), ("izing", "ize"),
        ("izing", "ize"), ("edness", ""), ("ingness", ""),
        ("fulness", ""), ("ousness", ""), ("alism", ""),
        ("ation", "ate"), ("ations", "ate"), ("ators", "ate"),
        ("ator", "ate"), ("ness", ""), ("ment", ""), ("ments", ""),
        ("ists", "ist"), ("ings", "ing"), ("ies", "y"), ("ied", "y"),
        ("ves", "f"), ("ves", "ve"),
        ("sses", "ss"), ("ses", "s"),
        ("ies", "ie"), ("ies", "y"),
        ("ing", ""), ("ely", "e"), ("ed", ""),
        ("er", ""), ("ers", ""),
        ("ly", ""), ("ful", ""), ("less", ""),
        ("s", ""),  # last resort plural
    ]
    for suffix, replacement in rules:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            stem = word[:-len(suffix)] + replacement
            return stem
    return word


# ─── Preprocessing Steps ──────────────────────────────────────────────────────
def unicode_normalize(text: str) -> str:
    """Normalize unicode characters to ASCII-compatible form."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def remove_html(text: str) -> str:
    """Remove HTML tags using regex (no BeautifulSoup needed)."""
    text = re.sub(r"<[^>]+>", " ", text)
    # Decode common HTML entities manually
    entities = {
        "&amp;": "&", "&lt;": "<", "&gt;": ">",
        "&nbsp;": " ", "&quot;": '"', "&#39;": "'",
        "&apos;": "'", "&#x27;": "'", "&#x2F;": "/",
    }
    for entity, char in entities.items():
        text = text.replace(entity, char)
    return text


def remove_urls(text: str) -> str:
    """Remove URLs."""
    return re.sub(r"https?://\S+|www\.\S+", " ", text)


def remove_punctuation(text: str) -> str:
    """Remove punctuation, keeping only alphanumeric and spaces."""
    return re.sub(r"[^a-z0-9\s]", " ", text)


def tokenize(text: str) -> list:
    """Simple whitespace tokenizer."""
    return text.split()


def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in STOPWORDS]


def remove_short_tokens(tokens: list, min_len: int = 2) -> list:
    return [t for t in tokens if len(t) >= min_len]


def remove_numeric_only(tokens: list) -> list:
    return [t for t in tokens if not t.isdigit()]


def preprocess_text(raw: str) -> tuple:
    """
    Full preprocessing pipeline.
    Returns (text_clean, tokens)
    """
    if not raw or raw.strip() == "" or raw == "N/A":
        return "", []

    text = unicode_normalize(raw)
    text = remove_html(text)
    text = remove_urls(text)
    text = text.lower()
    text = remove_punctuation(text)

    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = remove_numeric_only(tokens)
    tokens = remove_short_tokens(tokens)
    tokens = [lemmatize(t) for t in tokens]
    tokens = [t for t in tokens if len(t) >= 2]  # re-check after lemmatization

    text_clean = " ".join(tokens)
    return text_clean, tokens


# ─── Main Pipeline ────────────────────────────────────────────────────────────
def run():
    logger.info("Loading raw data...")
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        products = json.load(f)

    logger.info(f"Processing {len(products)} products...")
    os.makedirs(os.path.dirname(CLEAN_PATH), exist_ok=True)

    rows = []
    for p in products:
        name = str(p.get("product_name", "") or "")
        tagline = str(p.get("tagline", "") or "")
        combined_raw = f"{name}. {tagline}".strip()

        text_clean, tokens = preprocess_text(combined_raw)

        rows.append({
            "product_name":    name,
            "tagline":         tagline,
            "tags":            json.dumps(p.get("tags", [])),
            "popularity":      p.get("popularity", 0),
            "product_url":     p.get("product_url", ""),
            "scrape_timestamp":p.get("scrape_timestamp", ""),
            "text_raw":        combined_raw,
            "text_clean":      text_clean,
            "tokens":          json.dumps(tokens),
            "token_count":     len(tokens),
        })

    fieldnames = [
        "product_name", "tagline", "tags", "popularity", "product_url",
        "scrape_timestamp", "text_raw", "text_clean", "tokens", "token_count"
    ]

    with open(CLEAN_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Saved cleaned data to {CLEAN_PATH}")
    avg_tokens = sum(r["token_count"] for r in rows) / max(len(rows), 1)
    logger.info(f"Average token count per product: {avg_tokens:.1f}")
    return rows


if __name__ == "__main__":
    run()