"""Select a TF-IDF baseline on validation macro F1; never load test data."""
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def main():
    config = json.loads((ROOT / "configs/baseline.json").read_text())
    train = pd.read_parquet(ROOT / "data/processed/ag_news/train.parquet")
    validation = pd.read_parquet(ROOT / "data/processed/ag_news/validation.parquet")
    if set(train.source_id) & set(validation.source_id) or set(train.text) & set(validation.text):
        raise ValueError("Training/validation overlap")
    started = time.perf_counter()
    vectorizer = TfidfVectorizer(max_features=config["max_features"], ngram_range=tuple(config["ngram_range"]), min_df=config["min_df"], sublinear_tf=True, lowercase=True)
    features = vectorizer.fit_transform(train.text)
    valid_features = vectorizer.transform(validation.text)
    print(f"TF-IDF fitted on {features.shape[0]} training rows; {features.shape[1]} features", flush=True)
    experiments = []
    best_score, best_model = -1, None
    for c in config["C_values"]:
        start = time.perf_counter()
        model = LogisticRegression(C=c, max_iter=config["max_iter"], solver="lbfgs", random_state=config["seed"])
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(features, train.label)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        predictions = model.predict(valid_features)
        score = f1_score(validation.label, predictions, average="macro")
        result = {"C": c, "accuracy": accuracy_score(validation.label, predictions), "macro_f1": score, "converged": converged, "iterations": model.n_iter_.tolist(), "seconds": time.perf_counter()-start}
        experiments.append(result)
        print(json.dumps(result), flush=True)
        if converged and score > best_score:
            best_score, best_model = score, model
    if best_model is None:
        raise RuntimeError("No model converged; increase max_iter before selecting a model")
    pipeline = Pipeline([("tfidf", vectorizer), ("classifier", best_model)])
    predictions = pipeline.predict(validation.text)
    model_dir = ROOT / "models/baseline"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    joblib.dump(pipeline, model_path)
    reloaded = joblib.load(model_path)
    if not np.array_equal(predictions, reloaded.predict(validation.text)):
        raise RuntimeError("Reloaded model predictions differ")
    matrix = confusion_matrix(validation.label, predictions, labels=range(4))
    majority = np.full(len(validation), train.label.mode().iloc[0])
    report = {"evaluation_split": "validation", "selection_metric": "macro_f1", "config": config, "training_rows": len(train), "validation_rows": len(validation), "vocabulary_size": len(vectorizer.vocabulary_), "experiments": experiments, "selected_C": best_model.C, "accuracy": accuracy_score(validation.label, predictions), "macro_f1": best_score, "classification_report": classification_report(validation.label, predictions, labels=range(4), target_names=LABELS, output_dict=True, zero_division=0), "confusion_matrix": matrix.tolist(), "label_order": LABELS, "majority_baseline": {"accuracy": accuracy_score(validation.label, majority), "macro_f1": f1_score(validation.label, majority, average="macro")}, "save_reload_verified": True, "total_seconds": time.perf_counter()-started, "test_evaluated": False}
    (ROOT / "reports/baseline_validation.json").write_text(json.dumps(report, indent=2)+"\n")
    (model_dir / "metadata.json").write_text(json.dumps({"labels": LABELS, "selected_C": best_model.C, "input": "Apply preprocessing.clean_text to raw text before prediction", "config": config}, indent=2)+"\n")
    fig, ax = plt.subplots(figsize=(7,6))
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("TF-IDF + Logistic Regression — validation")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/baseline_validation_confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(f"Saved baseline: validation accuracy={report['accuracy']:.4f}, macro F1={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
