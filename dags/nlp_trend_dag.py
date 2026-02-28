"""
Stage 6: Airflow Pipeline Orchestration
DAG: nlp_trend_pipeline
Tasks: scrape_data → preprocess_data → generate_features → compute_statistics → dvc_push
Features: retries, logging, manual trigger support, task dependencies
"""

from datetime import datetime, timedelta
import logging
import os
import sys

# Add project root to path so src modules are importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from airflow import DAG
from airflow.operators.python import PythonOperator

logger = logging.getLogger(__name__)

# ─── Default Arguments ────────────────────────────────────────────────────────
DEFAULT_ARGS = {
    "owner":            "trendscope",
    "depends_on_past":  False,
    "start_date":       datetime(2024, 1, 1),
    "email_on_failure": False,
    "email_on_retry":   False,
    "retries":          2,
    "retry_delay":      timedelta(minutes=3),
}

# ─── Task Functions ───────────────────────────────────────────────────────────
def task_scrape_data(**context):
    """
    Task 1: Scrape product listings from Hacker News Show HN posts.
    Outputs: data/raw/products_raw.json
    """
    logger.info("=" * 60)
    logger.info("TASK: scrape_data — starting data acquisition")
    logger.info("=" * 60)
    try:
        from src.scraper import run as scrape_run
        products = scrape_run(target=300)
        logger.info(f"Scraped {len(products)} products successfully.")
        # Push count to XCom for downstream awareness
        context["ti"].xcom_push(key="product_count", value=len(products))
    except Exception as e:
        logger.error(f"scrape_data FAILED: {e}")
        raise


def task_preprocess_data(**context):
    """
    Task 2: Clean and tokenize raw product data.
    Inputs:  data/raw/products_raw.json
    Outputs: data/processed/products_clean.csv
    """
    logger.info("=" * 60)
    logger.info("TASK: preprocess_data — starting NLP preprocessing")
    logger.info("=" * 60)
    try:
        from src.preprocess import run as preprocess_run
        rows = preprocess_run()
        logger.info(f"Preprocessing complete. {len(rows)} rows written.")
        context["ti"].xcom_push(key="processed_rows", value=len(rows))
    except Exception as e:
        logger.error(f"preprocess_data FAILED: {e}")
        raise


def task_generate_features(**context):
    """
    Task 3: Build vocabulary, BoW matrix, OHE, unigrams, bigrams.
    Inputs:  data/processed/products_clean.csv
    Outputs: data/features/vocab.json, bow_matrix.npy, unigrams.json, bigrams.json
    """
    logger.info("=" * 60)
    logger.info("TASK: generate_features — building text representations")
    logger.info("=" * 60)
    try:
        from src.representation import run as repr_run
        vocab, unigrams, bigrams, bow = repr_run()
        logger.info(f"Features generated. Vocab size: {len(vocab)}, Bigrams: {len(bigrams)}")
        context["ti"].xcom_push(key="vocab_size", value=len(vocab))
    except Exception as e:
        logger.error(f"generate_features FAILED: {e}")
        raise


def task_compute_statistics(**context):
    """
    Task 4: Generate linguistic trend report.
    Outputs: reports/trend_summary.txt
    """
    logger.info("=" * 60)
    logger.info("TASK: compute_statistics — generating trend report")
    logger.info("=" * 60)
    try:
        from src.statistics import run as stats_run
        report_path = stats_run()
        logger.info(f"Report generated: {report_path}")
        context["ti"].xcom_push(key="report_path", value=report_path)
    except Exception as e:
        logger.error(f"compute_statistics FAILED: {e}")
        raise


def task_dvc_push(**context):
    """
    Task 5: Version all datasets with DVC and push to remote storage.
    Tracks: data/raw, data/processed, data/features
    """
    logger.info("=" * 60)
    logger.info("TASK: dvc_push — versioning datasets with DVC")
    logger.info("=" * 60)
    import subprocess

    os.chdir(PROJECT_ROOT)

    def run_cmd(cmd: list, description: str):
        logger.info(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_ROOT)
        if result.returncode != 0:
            logger.warning(f"{description} warning: {result.stderr.strip()}")
        else:
            logger.info(f"{description} succeeded: {result.stdout.strip()}")
        return result.returncode

    # Stage data files with DVC
    run_cmd(["dvc", "add", "data/raw/products_raw.json"],      "DVC add raw data")
    run_cmd(["dvc", "add", "data/processed/products_clean.csv"], "DVC add processed data")
    run_cmd(["dvc", "add", "data/features/vocab.json"],         "DVC add vocab")
    run_cmd(["dvc", "add", "data/features/bow_matrix.npy"],     "DVC add BoW matrix")

    # Git commit the .dvc pointer files
    run_cmd(["git", "add", "data/raw/products_raw.json.dvc",
             "data/processed/products_clean.csv.dvc",
             "data/features/vocab.json.dvc",
             "data/features/bow_matrix.npy.dvc",
             ".gitignore"],
            "Git add DVC pointers")
    run_cmd(["git", "commit", "-m",
             f"[Airflow] Dataset versioned — run {datetime.now().strftime('%Y%m%d_%H%M%S')}"],
            "Git commit")

    # Push data to DagsHub remote
    rc = run_cmd(["dvc", "push"], "DVC push to remote")
    if rc == 0:
        logger.info("DVC push to DagsHub remote: SUCCESS")
    else:
        logger.warning("DVC push failed — remote may not be configured yet.")

    logger.info("dvc_push task complete.")


# ─── DAG Definition ───────────────────────────────────────────────────────────
with DAG(
    dag_id          = "nlp_trend_pipeline",
    default_args    = DEFAULT_ARGS,
    description     = "TrendScope NLP pipeline: scrape → preprocess → features → stats → DVC push",
    schedule_interval = None,     # Manual trigger only (set to "@daily" for automation)
    catchup         = False,
    max_active_runs = 1,
    tags            = ["nlp", "trendscope", "data-pipeline"],
) as dag:

    scrape = PythonOperator(
        task_id         = "scrape_data",
        python_callable = task_scrape_data,
        retries         = 3,
        retry_delay     = timedelta(minutes=2),
        execution_timeout = timedelta(minutes=30),
    )

    preprocess = PythonOperator(
        task_id         = "preprocess_data",
        python_callable = task_preprocess_data,
        retries         = 2,
        retry_delay     = timedelta(minutes=1),
        execution_timeout = timedelta(minutes=10),
    )

    features = PythonOperator(
        task_id         = "generate_features",
        python_callable = task_generate_features,
        retries         = 2,
        retry_delay     = timedelta(minutes=1),
        execution_timeout = timedelta(minutes=10),
    )

    statistics = PythonOperator(
        task_id         = "compute_statistics",
        python_callable = task_compute_statistics,
        retries         = 2,
        retry_delay     = timedelta(minutes=1),
        execution_timeout = timedelta(minutes=10),
    )

    dvc = PythonOperator(
        task_id         = "dvc_push",
        python_callable = task_dvc_push,
        retries         = 2,
        retry_delay     = timedelta(minutes=2),
        execution_timeout = timedelta(minutes=15),
    )

    # ─── Task Dependencies (linear pipeline) ──────────────────────────────────
    scrape >> preprocess >> features >> statistics >> dvc