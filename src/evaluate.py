# src/evaluate.py
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, log_loss,
    matthews_corrcoef, balanced_accuracy_score,
    confusion_matrix, brier_score_loss,
)
from config import (BOOTSTRAP_ITERATIONS, CI_LOWER_PERCENTILE,
                    CI_UPPER_PERCENTILE, BASELINE_ACCURACY, BASELINE_AUC)


def compute_fold_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy"    : accuracy_score(y_true, y_pred),
        "precision"   : precision_score(y_true, y_pred, zero_division=0),
        "recall"      : recall_score(y_true, y_pred, zero_division=0),
        "f1"          : f1_score(y_true, y_pred, zero_division=0),
        "roc_auc"     : roc_auc_score(y_true, y_prob),
        "pr_auc"      : average_precision_score(y_true, y_prob),
        "log_loss"    : log_loss(y_true, y_prob),
        "mcc"         : matthews_corrcoef(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "brier"       : brier_score_loss(y_true, y_prob),
        "specificity" : tn / (tn + fp) if (tn + fp) > 0 else 0,
        "sensitivity" : tp / (tp + fn) if (tp + fn) > 0 else 0,
    }


def print_final_metrics(metrics):
    print("\n=========== OPTIMIZED FINAL RESULTS ===========\n")
    for k, v in metrics.items():
        print(f"{k.upper():15}: {np.mean(v):.4f}")
    print("\n==============================================\n")


def bootstrap_confidence_interval(all_true, all_preds):
    rng = np.random.default_rng(42)
    scores = []
    for _ in range(BOOTSTRAP_ITERATIONS):
        idx = rng.choice(len(all_true), len(all_true), replace=True)
        scores.append(accuracy_score(all_true[idx], all_preds[idx]))
    lower = np.percentile(scores, CI_LOWER_PERCENTILE)
    upper = np.percentile(scores, CI_UPPER_PERCENTILE)
    print(f"\n95% Confidence Interval for Accuracy: {lower:.4f} – {upper:.4f}")
    return lower, upper


def build_comparison_table(metrics):
    df = pd.DataFrame({
        "Model"   : ["Baseline Paper", "Proposed Model"],
        "Accuracy": [BASELINE_ACCURACY, np.mean(metrics["accuracy"])],
        "ROC_AUC" : [BASELINE_AUC,      np.mean(metrics["roc_auc"])],
    })
    print("\nComparison Table:")
    print(df.to_string(index=False))
    return df
