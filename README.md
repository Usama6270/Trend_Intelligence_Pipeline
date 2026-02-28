# TrendScope Analytics — NLP Trend Intelligence Pipeline

A fully reproducible, 6-stage NLP data engineering pipeline that collects,
cleans, represents, versions, and analyzes emerging tech product listings.
**Built entirely from scratch — no NLTK, spaCy, scikit-learn, or NumPy required.**

---

## Project Structure

```
trend_intelligence_pipeline/
├── dags/
│   └── nlp_trend_dag.py         ← Airflow DAG (Stage 6)
├── src/
│   ├── scraper.py               ← Stage 1: Data Acquisition
│   ├── preprocess.py            ← Stage 3: Text Processing
│   ├── representation.py        ← Stage 4: Data Representation
│   └── statistics.py            ← Stage 5: Linguistic Intelligence
├── data/
│   ├── raw/
│   │   └── products_raw.json    ← 300+ raw product listings
│   ├── processed/
│   │   └── products_clean.csv   ← NLP-cleaned data
│   └── features/
│       ├── vocab.json           ← Vocabulary (word → index)
│       ├── bow_matrix.npy       ← Bag-of-Words matrix
│       ├── ohe_subset.json      ← One-Hot Encoding (20 docs)
│       ├── unigrams.json        ← Unigram frequency
│       └── bigrams.json         ← Bigram frequency
├── reports/
│   └── trend_summary.txt        ← Linguistic trend report
├── dvc.yaml                     ← DVC pipeline stages
├── requirements.txt
└── README.md
```

---

## Stage 1 — Data Acquisition (`src/scraper.py`)

- **Source**: Hacker News public API (Show HN posts) — no API key needed
- **Endpoint**: `https://hacker-news.firebaseio.com/v0/`
- **Target**: ≥300 product listings
- **Fields collected**: `product_name`, `tagline`, `tags`, `popularity`,
  `comments`, `product_url`, `author`, `scrape_timestamp (UTC)`
- **Features**: Rate limiting (0.3s), retry logic (3 retries), missing value
  handling, synthetic fallback if API returns < 300 results

```bash
python src/scraper.py
# Output: data/raw/products_raw.json
```

---

## Stage 2 — Data Versioning (DVC + DagsHub)

### Setup DVC

```bash
# Initialize DVC in project root
dvc init
git add .dvc .dvcignore
git commit -m "Initialize DVC"
```

### Configure DagsHub Remote

```bash
# Replace with your DagsHub username and repo name
dvc remote add origin s3://dvc
dvc remote modify origin endpointurl https://dagshub.com/<username>/<repo>.s3
dvc remote modify origin --local access_key_id     <your_dagshub_token>
dvc remote modify origin --local secret_access_key <your_dagshub_token>
dvc remote default origin
```

### Version v1 (300 products)

```bash
python src/scraper.py            # collect 300 products
dvc add data/raw/products_raw.json
git add data/raw/products_raw.json.dvc .gitignore
git commit -m "Dataset v1: 300 products"
git tag v1
dvc push
```

### Version v2 (500 products)

```bash
# Edit scraper.py: TARGET = 500 (or pass argument)
python src/scraper.py
dvc add data/raw/products_raw.json
git add data/raw/products_raw.json.dvc
git commit -m "Dataset v2: 500 products"
git tag v2
dvc push
```

### Reproduce any version

```bash
git checkout v1
dvc pull          # restores the v1 dataset automatically
```

---

## Stage 3 — Text Processing (`src/preprocess.py`)

### Preprocessing Pipeline (all custom, no libraries)

| Step | Implementation |
|---|---|
| Unicode normalization | `unicodedata.normalize("NFKD", ...)` |
| Lowercasing | `str.lower()` |
| HTML removal | Regex `<[^>]+>` + manual entity decoding |
| URL removal | Regex `https?://\S+` |
| Punctuation removal | Regex `[^a-z0-9\s]` |
| Tokenization | `str.split()` |
| Stopword removal | 150-word custom stoplist |
| Lemmatization | Rule-based suffix stripping + irregular dict |
| Remove numeric tokens | `str.isdigit()` |
| Remove short tokens | `len(token) < 2` |

```bash
python src/preprocess.py
# Output: data/processed/products_clean.csv
# Columns: text_raw, text_clean, tokens, token_count, ...
```

---

## Stage 4 — Data Representation (`src/representation.py`)

All representations implemented **from scratch**:

1. **Vocabulary Extraction** — sorted word→index dict  
2. **One-Hot Encoding** — binary presence vector (20-doc subset)  
3. **Bag-of-Words Matrix** — term-frequency matrix, saved as `.npy` (custom NPY writer)  
4. **Unigram Frequency Distribution** — sorted word counts  
5. **Bigram Frequency Distribution** — sorted consecutive pair counts

```bash
python src/representation.py
# Outputs: data/features/{vocab.json, bow_matrix.npy, ohe_subset.json,
#                          unigrams.json, bigrams.json}
```

---

## Stage 5 — Linguistic Intelligence (`src/statistics.py`)

Generates `reports/trend_summary.txt` containing:

1. **Top 30 unigrams** with counts and frequency bars
2. **Top 20 bigrams** with counts
3. **Most common tags/categories**
4. **Vocabulary size** and **average description length**
5. **Near-duplicate detection** using **Levenshtein (Minimum Edit Distance)**  
   — Wagner-Fischer DP algorithm, threshold = 3
6. **Unigram probabilities** with Laplace (add-1) smoothing  
   `P(w) = (count(w) + 1) / (N + |V|)`
7. **Perplexity** on 5 held-out descriptions  
   `PP = exp(-1/N * Σ log P(wᵢ))`

```bash
python src/statistics.py
# Output: reports/trend_summary.txt
```

---

## Stage 6 — Airflow Orchestration (`dags/nlp_trend_dag.py`)

### DAG: `nlp_trend_pipeline`

```
scrape_data → preprocess_data → generate_features → compute_statistics → dvc_push
```

| Task | Retries | Timeout |
|---|---|---|
| `scrape_data` | 3 | 30 min |
| `preprocess_data` | 2 | 10 min |
| `generate_features` | 2 | 10 min |
| `compute_statistics` | 2 | 10 min |
| `dvc_push` | 2 | 15 min |

### Start Airflow

```bash
export AIRFLOW_HOME=$(pwd)/airflow_home
airflow db init
airflow users create --username admin --password admin \
    --firstname Admin --lastname User --role Admin --email admin@example.com

# In separate terminals:
airflow webserver --port 8080
airflow scheduler

# Manually trigger:
airflow dags trigger nlp_trend_pipeline
```

Visit `http://localhost:8080`, log in as admin, and click ▶ on `nlp_trend_pipeline`.

---

## Running the Full Pipeline Manually

```bash
# Step 1: Collect data
python src/scraper.py

# Step 2: Clean & tokenize
python src/preprocess.py

# Step 3: Build representations
python src/representation.py

# Step 4: Generate report
python src/statistics.py
```

Or via DVC:

```bash
dvc repro          # runs all stages defined in dvc.yaml
```

---

## Key Design Decisions

- **No external NLP libraries** — NLTK, spaCy, scikit-learn are NOT used
- **Custom lemmatizer** — rule-based suffix stripping with irregular forms dict
- **Custom NPY writer** — `struct.pack` implements NumPy v1.0 binary format
- **Custom Levenshtein** — Wagner-Fischer DP, O(m×n) per pair
- **Laplace smoothing** — prevents zero probabilities in perplexity calc
- **Synthetic fallback** — ensures ≥300 entries even if API is rate-limited

---

## NLP Concepts Covered

| Concept | Location |
|---|---|
| Tokenization | `preprocess.py` |
| Stopword Removal | `preprocess.py` |
| Lemmatization | `preprocess.py` |
| Bag-of-Words | `representation.py` |
| One-Hot Encoding | `representation.py` |
| N-grams (Unigram, Bigram) | `representation.py`, `statistics.py` |
| Minimum Edit Distance | `statistics.py` |
| Unigram Language Model | `statistics.py` |
| Perplexity | `statistics.py` |
| Data Versioning | `dvc.yaml`, Stage 2 |
| Pipeline Orchestration | `dags/nlp_trend_dag.py` |