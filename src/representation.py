"""
Stage 4: Data Representation
Manually implements vocabulary extraction, One-Hot Encoding,
Bag-of-Words, Unigram and Bigram frequency distributions.
No scikit-learn or gensim — built entirely from scratch.
"""

import csv
import json
import os
import math
import logging
import struct

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CLEAN_PATH  = "data/processed/products_clean.csv"
VOCAB_PATH  = "data/features/vocab.json"
BOW_PATH    = "data/features/bow_matrix.npy"
BIGRAM_PATH = "data/features/bigrams.json"
UNIGRAM_PATH= "data/features/unigrams.json"


# ─── Load Data ────────────────────────────────────────────────────────────────
def load_tokens() -> list:
    """Load token lists from the cleaned CSV."""
    all_tokens = []
    with open(CLEAN_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                tokens = json.loads(row["tokens"])
                all_tokens.append(tokens)
            except (json.JSONDecodeError, KeyError):
                all_tokens.append([])
    return all_tokens


# ─── 1. Vocabulary Extraction ─────────────────────────────────────────────────
def build_vocabulary(all_tokens: list) -> dict:
    """
    Build vocabulary: word -> index mapping.
    Sorted alphabetically for reproducibility.
    """
    vocab_set = set()
    for tokens in all_tokens:
        vocab_set.update(tokens)
    vocab_sorted = sorted(vocab_set)
    vocab = {word: idx for idx, word in enumerate(vocab_sorted)}
    logger.info(f"Vocabulary size: {len(vocab)}")
    return vocab


# ─── 2. One-Hot Encoding (small subset) ──────────────────────────────────────
def one_hot_encode(tokens: list, vocab: dict) -> list:
    """
    One-hot encode a single document (token list).
    Returns a vector of length |vocab| with 1s at positions of present tokens.
    """
    vec = [0] * len(vocab)
    for token in tokens:
        if token in vocab:
            vec[vocab[token]] = 1
    return vec


def build_one_hot_matrix(all_tokens: list, vocab: dict, subset_size: int = 20) -> list:
    """Build OHE matrix for a small subset of documents."""
    subset = all_tokens[:subset_size]
    matrix = [one_hot_encode(tokens, vocab) for tokens in subset]
    logger.info(f"One-Hot matrix shape: {len(matrix)} x {len(vocab)}")
    return matrix


# ─── 3. Bag-of-Words Matrix ───────────────────────────────────────────────────
def build_bow_matrix(all_tokens: list, vocab: dict) -> list:
    """
    Build BoW matrix: each row is a document vector (term frequency counts).
    Returns list of lists (2D matrix).
    """
    matrix = []
    for tokens in all_tokens:
        vec = [0] * len(vocab)
        for token in tokens:
            if token in vocab:
                vec[vocab[token]] += 1
        matrix.append(vec)
    logger.info(f"BoW matrix shape: {len(matrix)} x {len(vocab)}")
    return matrix


def save_npy(matrix: list, path: str):
    """
    Save a 2D list as a .npy file (NumPy format) without using NumPy.
    Implements the NPY format spec v1.0 manually.
    """
    if not matrix:
        return

    rows = len(matrix)
    cols = len(matrix[0]) if matrix else 0

    # NumPy .npy format:
    # magic: \x93NUMPY
    # version: 1.0
    # header_len (uint16 LE)
    # header (dict string, padded to 64-byte boundary)
    # data (C-order, float64 by default — we use int32 for BoW)

    dtype_str = "<i4"  # little-endian int32
    header_dict = f"{{'descr': '{dtype_str}', 'fortran_order': False, 'shape': ({rows}, {cols}), }}"
    # Pad header to multiple of 64 bytes (total header block must be 64-byte aligned)
    # header block = 6 (magic+ver) + 2 (header_len) + len(header) + 1 (\n)
    MAGIC = b"\x93NUMPY\x01\x00"
    header_bytes = header_dict.encode("latin-1") + b"\n"
    # Pad to 64-byte boundary
    total_prefix = len(MAGIC) + 2 + len(header_bytes)
    pad = (64 - (total_prefix % 64)) % 64
    header_bytes = header_dict.encode("latin-1") + b" " * pad + b"\n"
    header_len = len(header_bytes)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<H", header_len))
        f.write(header_bytes)
        for row in matrix:
            for val in row:
                f.write(struct.pack("<i", int(val)))

    size_kb = os.path.getsize(path) / 1024
    logger.info(f"Saved BoW matrix to {path} ({size_kb:.1f} KB)")


# ─── 4. Unigram Frequency Distribution ───────────────────────────────────────
def build_unigrams(all_tokens: list) -> dict:
    """Count frequency of each token across all documents."""
    freq = {}
    for tokens in all_tokens:
        for token in tokens:
            freq[token] = freq.get(token, 0) + 1
    # Sort by frequency descending
    freq_sorted = dict(sorted(freq.items(), key=lambda x: x[1], reverse=True))
    logger.info(f"Unique unigrams: {len(freq_sorted)}")
    return freq_sorted


# ─── 5. Bigram Frequency Distribution ────────────────────────────────────────
def build_bigrams(all_tokens: list) -> dict:
    """Count frequency of consecutive token pairs."""
    freq = {}
    for tokens in all_tokens:
        for i in range(len(tokens) - 1):
            bigram = f"{tokens[i]} {tokens[i+1]}"
            freq[bigram] = freq.get(bigram, 0) + 1
    freq_sorted = dict(sorted(freq.items(), key=lambda x: x[1], reverse=True))
    logger.info(f"Unique bigrams: {len(freq_sorted)}")
    return freq_sorted


# ─── Main Runner ──────────────────────────────────────────────────────────────
def run():
    logger.info("Loading cleaned token data...")
    all_tokens = load_tokens()

    # 1. Vocabulary
    vocab = build_vocabulary(all_tokens)
    os.makedirs(os.path.dirname(VOCAB_PATH), exist_ok=True)
    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)
    logger.info(f"Vocabulary saved to {VOCAB_PATH}")

    # 2. One-Hot Encoding (subset)
    ohe = build_one_hot_matrix(all_tokens, vocab, subset_size=20)
    ohe_path = "data/features/ohe_subset.json"
    with open(ohe_path, "w") as f:
        json.dump({
            "shape": [len(ohe), len(vocab)],
            "description": "One-Hot Encoding for first 20 documents",
            "matrix": ohe
        }, f)
    logger.info(f"OHE saved to {ohe_path}")

    # 3. Bag-of-Words
    bow = build_bow_matrix(all_tokens, vocab)
    save_npy(bow, BOW_PATH)

    # 4. Unigrams
    unigrams = build_unigrams(all_tokens)
    with open(UNIGRAM_PATH, "w", encoding="utf-8") as f:
        json.dump(unigrams, f, indent=2)
    logger.info(f"Unigrams saved to {UNIGRAM_PATH}")

    # 5. Bigrams
    bigrams = build_bigrams(all_tokens)
    with open(BIGRAM_PATH, "w", encoding="utf-8") as f:
        json.dump(bigrams, f, indent=2)
    logger.info(f"Bigrams saved to {BIGRAM_PATH}")

    return vocab, unigrams, bigrams, bow


if __name__ == "__main__":
    run()