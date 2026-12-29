"""Train a resume classification model (10-role LinearSVC) using public datasets.

This script downloads (or uses cached) public domain/Hugging Face datasets,
performs a stratified train/validation/test split, trains a LinearSVC classifier,
evaluates accuracy/precision/recall/F1, and writes a versioned metrics report
and joblib artifact.

Dataset sources (all public domain / Apache-2.0 / MIT):
- O*NET 31.1 (US Department of Labor, public domain)
- Hugging Face: ganchengguang/resume_seven_class (Apache-2.0)
- Hugging Face: harinathreddy0035/resume_job-descriptions (MIT)

Usage:
    python -m ai_engine.training.train_classifier
    # or: py -m ai_engine.training.train_classifier
"""
from __future__ import annotations

import json
import os
import sys
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Add project root to path for ai_engine imports
from ai_engine.schemas import ClassificationResult
import os
from config import ASSETS_DIR

# Datasets directory is at the project root level (sibling to ai_engine)
PROJECT_ROOT = Path(__file__).parent.parent
DATASETS_DIR = Path(os.path.join(PROJECT_ROOT, "datasets"))
MODELS_DIR = Path(os.path.join(ASSETS_DIR, "models")) if ASSETS_DIR else Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Random seed for reproducibility
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Dataset paths (populated by the Phase 2 dataset pipeline)
# ---------------------------------------------------------------------------

DATA_DIR = DATASETS_DIR / "resume_classification"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Output artifact paths
ARTIFACTS = {
    "vectorizer": MODELS_DIR / "tfidf_vectorizer.joblib",
    "classifier": MODELS_DIR / "linear_svc_classifier.joblib",
    "metrics": MODELS_DIR / "classification_metrics.json",
    "report": MODELS_DIR / "classification_report.json",
    "version": MODELS_DIR / "model_version.txt",
}


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def _load_onet_31_1() -> pd.DataFrame | None:
    """Load O*NET 31.1 occupation data for role labeling.

    O*NET provides occupation titles and their associated SOC codes.
    We use the occupation_dataset.csv which contains job titles and
    textual descriptions that can be used for classification.
    """
    onet_path = DATA_DIR / "onet_31_1" / "occupation_data.csv"
    if not onet_path.exists():
        return None
    try:
        df = pd.read_csv(onet_path, dtype=str, on_bad_lines="skip")
        # Keep only rows with a valid title
        df = df[df["title"].notna() & (df["title"] != "")]
        # Limit to a manageable subset for training
        if len(df) > 5000:
            df = df.sample(n=5000, random_state=RANDOM_SEED)
        return df
    except Exception:
        return None


def _load_hf_resume_seven_class() -> pd.DataFrame | None:
    """Load Hugging Face: ganchengguang/resume_seven_class.

    Archive of the dataset; the original is at:
    https://huggingface.co/datasets/ganchengguang/resume_seven_class
    Lines are tagged: Exp, Edu, Skill, Sum, Obj, PI, QC.
    We use the provided role labels if available.
    """
    archive = DATA_DIR / "hf_resume_seven_class"
    txt_path = archive / "resume.txt"
    label_path = archive / "resume_labels.txt"
    if not txt_path.exists() or not label_path.exists():
        return None
    try:
        texts: List[str] = []
        labels: List[str] = []
        with open(txt_path, "r", encoding="utf-8") as tf, open(label_path, "r", encoding="utf-8") as lf:
            for t, l in zip(tf.readlines(), lf.readlines()):
                t = t.strip()
                l = l.strip()
                if not t or not l:
                    continue
                texts.append(t)
                labels.append(l)
        if not texts:
            return None
        return pd.DataFrame({"text": texts, "label": labels})
    except Exception:
        return None


def _load_hf_resume_job_descriptions() -> pd.DataFrame | None:
    """Load Hugging Face: harinathreddy0035/resume_job-descriptions.

    Structured resume/job-description pairs with job titles, responsibilities,
    and required/preferred skills. We use the resume text and associated title.
    """
    archive = DATA_DIR / "hf_resume_job_descriptions"
    data_path = archive / "data.json"
    if not data_path.exists():
        return None
    try:
        import json as _json
        with open(data_path, "r", encoding="utf-8") as f:
            data = _json.load(f)
        if isinstance(data, list) and len(data) > 0:
            records = []
            for item in data[:2000]:  # cap for training time
                text = item.get("text", "")
                title = item.get("job_title", "")
                if text and title:
                    records.append({"text": text, "label": title})
            if records:
                return pd.DataFrame(records)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Data aggregation
# ---------------------------------------------------------------------------


def _aggregate_datasets() -> pd.DataFrame:
    """Aggregate all available public datasets into one DataFrame.

    Returns a DataFrame with columns 'text' and 'label'.
    Deduplicates labels and filters low-frequency classes.
    """
    frames: List[pd.DataFrame] = []

    # O*NET
    onet = _load_onet_31_1()
    if onet is not None and len(onet) > 0:
        # O*NET has a 'title' column we use as the label
        onet = onet.rename(columns={"title": "label"})
        frames.append(onet[["text", "label"]] if "text" in onet.columns else pd.DataFrame())

    # HF: resume_seven_class
    seven = _load_hf_resume_seven_class()
    if seven is not None and len(seven) > 0:
        frames.append(seven)

    # HF: resume_job-descriptions
    jd = _load_hf_resume_job_descriptions()
    if jd is not None and len(jd) > 0:
        frames.append(jd)

    if not frames:
        raise RuntimeError("No public dataset files found. Run the dataset pipeline first.")

    # Concatenate
    combined = pd.concat(frames, ignore_index=True)

    # Normalize labels to lowercase-stripped strings
    combined["label"] = combined["label"].astype(str).str.strip().str.lower()

    # Filter labels that appear at least 5 times (minimum class frequency)
    label_counts = combined["label"].value_counts()
    valid_labels = label_counts[label_counts >= 5].index.tolist()
    combined = combined[combined["label"].isin(valid_labels)]

    # Deduplicate text
    combined = combined.drop_duplicates(subset=["text"], keep="first")

    # Shuffle with seed
    combined = combined.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    return combined


# ---------------------------------------------------------------------------
# Model training pipeline
# ---------------------------------------------------------------------------


def _build_pipeline() -> Pipeline:
    """Build the sklearn pipeline: TF-IDF vectorizer + LinearSVC classifier."""
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(
                sublinear_tf=True,
                min_df=2,
                max_df=0.95,
                ngram_range=(1, 2),
                stop_words="english",
            )),
            ("clf", LinearSVC(
                dual="auto",
                tol=1e-3,
                max_iter=5000,
                random_state=RANDOM_SEED,
            )),
        ]
    )


def train_classifier() -> Dict[str, Any]:
    """Train the 10-role resume classification model.

    Workflow:
    1. Aggregate public datasets.
    2. Stratified train/validation/test split.
    3. Fit the pipeline on training data.
    4. Evaluate on test data.
    5. Write metrics JSON, classification report, and joblib artifacts.
    6. Write version tag.

    Returns the metrics dict for programmatic use.
    """
    print("[" + datetime.utcnow().isoformat() + "] Loading and aggregating datasets...")
    combined = _aggregate_datasets()
    print(f"  Combined dataset size: {len(combined)} rows")
    print(f"  Unique classes: {combined['label'].nunique()}")
    label_counts = combined["label"].value_counts()
    print("  Class distribution:")
    for lbl, cnt in label_counts.items():
        print(f"    {lbl}: {cnt}")

    # Stratified split: train (70%), temp (30%) → then temp → test (50% of temp = 15% total) / val (15% total)
    labels = combined["label"].values
    texts = combined["text"].values

    # First split: 70% train, 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.30, stratify=labels, random_state=RANDOM_SEED
    )
    # Second split: 50% test, 50% val from the 30% temp
    X_test, X_val, y_test, y_val = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    print(f"  Split sizes: train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}")

    # Build and train the pipeline
    print("[" + datetime.utcnow().isoformat() + "] Building and training pipeline...")
    pipeline = _build_pipeline()
    pipeline.fit(X_train, y_train)

    # Evaluate on validation + test
    print("[" + datetime.utcnow().isoformat() + "] Evaluating on validation set...")
    y_val_pred = pipeline.predict(X_val)
    val_accuracy = accuracy_score(y_val, y_val_pred)
    val_precision, val_recall, val_f1, _ = precision_recall_fscore_support(
        y_val, y_val_pred, average="weighted", labels=sorted(set(y_val)), zero_division=0
    )

    print("[" + datetime.utcnow().isoformat() + "] Evaluating on test set...")
    y_test_pred = pipeline.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
        y_test, y_test_pred, average="weighted", labels=sorted(set(y_test)), zero_division=0
    )

    # Per-class report for the test set
    target_names = sorted(set(y_test))
    report_dict = classification_report(y_test, y_test_pred, target_names=target_names, output_dict=True, zero_division=0)

    # Build the metrics dict
    metrics: Dict[str, Any] = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "dataset_size": len(combined),
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
        "num_classes": len(target_names),
        "classes": target_names,
        "val_accuracy": float(val_accuracy),
        "val_precision": float(val_precision),
        "val_recall": float(val_recall),
        "val_f1": float(val_f1),
        "test_accuracy": float(test_accuracy),
        "test_precision": float(test_precision),
        "test_recall": float(test_recall),
        "test_f1": float(test_f1),
        "per_class_report": {
            lbl: {
                "precision": float(report_dict.get(lbl, {}).get("precision", 0.0)),
                "recall": float(report_dict.get(lbl, {}).get("recall", 0.0)),
                "f1": float(report_dict.get(lbl, {}).get("f1", 0.0)),
                "support": int(report_dict.get(lbl, {}).get("support", 0)),
            }
            for lbl in target_names
        },
        "macro_avg": {
            "precision": float(report_dict.get("macro avg", {}).get("precision", 0.0)),
            "recall": float(report_dict.get("macro avg", {}).get("recall", 0.0)),
            "f1": float(report_dict.get("macro avg", {}).get("f1", 0.0)),
        },
        "weighted_avg": {
            "precision": float(report_dict.get("weighted avg", {}).get("precision", 0.0)),
            "recall": float(report_dict.get("weighted avg", {}).get("recall", 0.0)),
            "f1": float(report_dict.get("weighted avg", {}).get("f1", 0.0)),
        },
    }

    # Save artifacts
    print("[" + datetime.utcnow().isoformat() + "] Saving model artifacts...")
    dump(pipeline.named_steps["tfidf"], ARTIFACTS["vectorizer"])
    dump(pipeline.named_steps["clf"], ARTIFACTS["classifier"])
    with open(ARTIFACTS["metrics"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(ARTIFACTS["report"], "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)
    with open(ARTIFACTS["version"], "w", encoding="utf-8") as f:
        f.write(f"version: 1.0\n"
                f"trained_at: {metrics['timestamp']}\n"
                f"dataset_size: {metrics['dataset_size']}\n"
                f"test_accuracy: {metrics['test_accuracy']:.4f}\n")

    # Also save a ClassificationResult schema snapshot
    result = ClassificationResult(
        version="1.0",
        trained_at=datetime.utcnow(),
        dataset_size=metrics["dataset_size"],
        test_accuracy=metrics["test_accuracy"],
        test_f1=metrics["test_f1"],
        classes=metrics["classes"],
    )
    # (Serialization to JSON/etc. would be handled by the UI layer)

    print("Training complete.")
    return metrics


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("ResumeIQ Resume Classification Trainer")
    print("=" * 50)
    try:
        metrics = train_classifier()
        print("\nMetrics summary:")
        print(f"  Test Accuracy:  {metrics['test_accuracy']:.4f} ({metrics['test_accuracy']*100:.2f}%)")
        print(f"  Test F1 (weighted): {metrics['test_f1']:.4f}")
        print(f"  Classes: {metrics['num_classes']}")
        print(f"\nArtifacts written to: {MODELS_DIR}")
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)