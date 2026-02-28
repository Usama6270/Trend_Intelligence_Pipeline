"""
Stage 5: Basic Linguistic Intelligence
Generates trend_summary.txt with:
- Top 30 unigrams, Top 20 bigrams
- Most common tags
- Vocabulary size, avg description length
- Duplicate detection using Minimum Edit Distance (Levenshtein)
- Unigram probabilities
- Perplexity on 5 held-out descriptions
All implemented from scratch — no external NLP libraries.
"""

import json
import csv
import os
import math
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CLEAN_PATH   = "data/processed/products_clean.csv"
UNIGRAM_PATH = "data/features/unigrams.json"
BIGRAM_PATH  = "data/features/bigrams.json"
VOCAB_PATH   = "data/features/vocab.json"
REPORT_PATH  = "reports/trend_summary.txt"


# ─── Minimum Edit Distance (Levenshtein) ──────────────────────────────────────
def min_edit_distance(s1: str, s2: str) -> int:
    """
    Classic dynamic programming Levenshtein distance.
    Implemented from scratch (no difflib).
    """
    m, n = len(s1), len(s2)
    # dp[i][j] = edit distance between s1[:i] and s2[:j]
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # deletion
                    dp[i][j - 1],      # insertion
                    dp[i - 1][j - 1]   # substitution
                )
    return dp[m][n]


def find_near_duplicates(names: list, threshold: int = 3) -> list:
    """
    Find pairs of product names with edit distance <= threshold.
    O(n^2) — fine for a few hundred products.
    """
    duplicates = []
    n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            s1 = names[i].lower()
            s2 = names[j].lower()
            # Skip pairs that are very different lengths (optimization)
            if abs(len(s1) - len(s2)) > threshold:
                continue
            dist = min_edit_distance(s1, s2)
            if dist <= threshold:
                duplicates.append((names[i], names[j], dist))
    return duplicates


# ─── Unigram Language Model & Perplexity ─────────────────────────────────────
def compute_unigram_probabilities(unigrams: dict) -> dict:
    """
    Compute maximum-likelihood unigram probabilities with Laplace (add-1) smoothing.
    P(w) = (count(w) + 1) / (total_count + vocab_size)
    """
    total = sum(unigrams.values())
    vocab_size = len(unigrams)
    probs = {}
    for word, count in unigrams.items():
        probs[word] = (count + 1) / (total + vocab_size)
    # OOV probability
    probs["<UNK>"] = 1 / (total + vocab_size)
    return probs


def compute_perplexity(token_list: list, probs: dict) -> float:
    """
    Compute perplexity of a token sequence under unigram LM.
    PP = exp(-1/N * sum(log P(w)))
    """
    if not token_list:
        return float("inf")
    N = len(token_list)
    log_prob_sum = 0.0
    for token in token_list:
        p = probs.get(token, probs.get("<UNK>", 1e-10))
        log_prob_sum += math.log(p)
    perplexity = math.exp(-log_prob_sum / N)
    return perplexity


# ─── Load Data ────────────────────────────────────────────────────────────────
def load_data():
    rows = []
    with open(CLEAN_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ─── Tag Analysis ─────────────────────────────────────────────────────────────
def analyze_tags(rows: list) -> dict:
    tag_freq = {}
    for row in rows:
        try:
            tags = json.loads(row.get("tags", "[]"))
            for tag in tags:
                tag_freq[tag] = tag_freq.get(tag, 0) + 1
        except (json.JSONDecodeError, TypeError):
            pass
    return dict(sorted(tag_freq.items(), key=lambda x: x[1], reverse=True))


# ─── Report Generator ─────────────────────────────────────────────────────────
def generate_report():
    logger.info("Loading data for report generation...")
    rows      = load_data()
    unigrams  = load_json(UNIGRAM_PATH)
    bigrams   = load_json(BIGRAM_PATH)
    vocab     = load_json(VOCAB_PATH)

    total_products = len(rows)
    vocab_size     = len(vocab)

    # Average description length (raw text word count)
    raw_lengths = [len(str(r.get("text_raw", "")).split()) for r in rows]
    avg_length  = sum(raw_lengths) / max(len(raw_lengths), 1)

    # Tags
    tag_freq   = analyze_tags(rows)

    # Unigram probabilities
    probs = compute_unigram_probabilities(unigrams)

    # Pick 5 held-out descriptions for perplexity (last 5 rows)
    held_out_rows = rows[-5:] if len(rows) >= 5 else rows
    perplexities = []
    for r in held_out_rows:
        try:
            tokens = json.loads(r.get("tokens", "[]"))
        except json.JSONDecodeError:
            tokens = []
        pp = compute_perplexity(tokens, probs)
        perplexities.append((r.get("product_name", "Unknown"), tokens, pp))

    # Duplicate detection
    names = [r.get("product_name", "") for r in rows if r.get("product_name")]
    logger.info("Computing near-duplicate product names (Levenshtein distance)...")
    # Limit to first 150 for performance (O(n^2))
    duplicates = find_near_duplicates(names[:150], threshold=3)

    # ─── Build Report ─────────────────────────────────────────────────────────
    lines = []
    sep   = "=" * 70

    lines += [
        sep,
        "  TRENDSCOPE ANALYTICS — NLP TREND INTELLIGENCE REPORT",
        sep,
        f"  Total Products Analyzed : {total_products}",
        f"  Vocabulary Size         : {vocab_size}",
        f"  Average Description Len : {avg_length:.1f} words (raw)",
        sep,
        "",
        "━" * 70,
        "  SECTION 1 ▸ TOP 30 UNIGRAMS (by frequency)",
        "━" * 70,
    ]

    top30 = list(unigrams.items())[:30]
    for rank, (word, count) in enumerate(top30, 1):
        prob = probs.get(word, 0)
        bar  = "█" * min(int(count / max(top30[0][1], 1) * 30), 30)
        lines.append(f"  {rank:>3}. {word:<20} {count:>6} occurrences  P={prob:.6f}  {bar}")

    lines += [
        "",
        "━" * 70,
        "  SECTION 2 ▸ TOP 20 BIGRAMS (by frequency)",
        "━" * 70,
    ]

    top20_bigrams = list(bigrams.items())[:20]
    for rank, (bigram, count) in enumerate(top20_bigrams, 1):
        lines.append(f"  {rank:>3}. {bigram:<35} {count:>5} occurrences")

    lines += [
        "",
        "━" * 70,
        "  SECTION 3 ▸ MOST COMMON TAGS / CATEGORIES",
        "━" * 70,
    ]

    for tag, count in list(tag_freq.items())[:20]:
        bar = "█" * min(count, 40)
        lines.append(f"  {tag:<25} {count:>5}  {bar}")

    lines += [
        "",
        "━" * 70,
        "  SECTION 4 ▸ UNIGRAM PROBABILITIES (Top 20 with Laplace Smoothing)",
        "━" * 70,
        "  Formula: P(w) = (count(w) + 1) / (total_tokens + vocab_size)",
        "",
    ]

    for word, count in list(unigrams.items())[:20]:
        p = probs.get(word, 0)
        lines.append(f"  P({word:<20}) = {p:.8f}  (count={count})")

    lines += [
        "",
        "━" * 70,
        "  SECTION 5 ▸ PERPLEXITY ON 5 HELD-OUT DESCRIPTIONS",
        "━" * 70,
        "  Perplexity = exp(-1/N * Σ log P(wᵢ)) — lower is better",
        "  (Unigram LM with Laplace smoothing)",
        "",
    ]

    for name, tokens, pp in perplexities:
        n_tokens = len(tokens)
        preview  = " ".join(tokens[:8]) + ("..." if n_tokens > 8 else "")
        lines.append(f"  Product : {name[:50]}")
        lines.append(f"  Tokens  : [{preview}] ({n_tokens} tokens)")
        if pp == float("inf") or n_tokens == 0:
            lines.append("  PP      : ∞ (empty token sequence)")
        else:
            lines.append(f"  PP      : {pp:.4f}")
        lines.append("")

    lines += [
        "━" * 70,
        "  SECTION 6 ▸ NEAR-DUPLICATE DETECTION (Minimum Edit Distance ≤ 3)",
        "━" * 70,
        "  Algorithm: Levenshtein Distance (Wagner-Fischer DP)",
        f"  Pairs checked: up to {min(len(names), 150)} product names",
        "",
    ]

    if duplicates:
        lines.append(f"  Found {len(duplicates)} near-duplicate pair(s):")
        for s1, s2, dist in duplicates[:30]:
            lines.append(f"  • '{s1}'  ⟷  '{s2}'  (edit distance = {dist})")
    else:
        lines.append("  No near-duplicates found with threshold = 3.")

    lines += [
        "",
        sep,
        "  END OF REPORT — TrendScope Analytics NLP Pipeline v1.0",
        sep,
    ]

    # Save report
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info(f"Report saved to {REPORT_PATH}")
    return REPORT_PATH


def run():
    return generate_report()


if __name__ == "__main__":
    run()