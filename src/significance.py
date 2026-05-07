# src/significance.py
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUT_DIR, BOOTSTRAP_ITERATIONS, RANDOM_STATE


def wilcoxon_test(fold_scores, baseline=0.9384, alpha=0.05):
    """Wilcoxon signed-rank test — our folds vs baseline."""
    try:
        from scipy.stats import wilcoxon
        baseline_arr = np.full(len(fold_scores), baseline)
        try:
            stat, p = wilcoxon(fold_scores, baseline_arr, alternative='greater')
        except Exception:
            stat, p = wilcoxon(fold_scores, baseline_arr)
    except ImportError:
        print("  scipy not installed — run: pip install scipy")
        return None

    sig = p < alpha
    print("\n-- Wilcoxon Signed-Rank Test -----------------------")
    print(f"  Our mean accuracy : {np.mean(fold_scores):.4f}")
    print(f"  Baseline accuracy : {baseline:.4f}")
    print(f"  Test statistic    : {stat:.4f}")
    print(f"  p-value           : {p:.6f}")
    print(f"  Significant?      : {'YES' if sig else 'NO'} (alpha = {alpha})")
    if sig:
        print(f"  Conclusion        : Significantly better than baseline (p < 0.05)")
    return {"test": "Wilcoxon", "statistic": float(stat),
            "p_value": float(p), "significant": sig,
            "our_mean": float(np.mean(fold_scores)), "baseline": baseline}


def mcnemar_test(y_true, preds_ours, preds_baseline, alpha=0.05):
    """McNemar's test — pair-wise comparison."""
    y_true = np.array(y_true)
    preds_ours = np.array(preds_ours)
    preds_baseline = np.array(preds_baseline)

    b = int(np.sum((preds_ours == y_true) & (preds_baseline != y_true)))
    c = int(np.sum((preds_ours != y_true) & (preds_baseline == y_true)))

    if b + c == 0:
        stat, p = 0.0, 1.0
    else:
        stat = float((abs(b - c) - 1) ** 2 / (b + c))
        try:
            from scipy.stats import chi2
            p = float(1 - chi2.cdf(stat, df=1))
        except ImportError:
            p = 1.0

    sig = p < alpha
    print("\n── McNemar's Test ───────────────────────────")
    print(f"  Cases where only ours correct     : {b}")
    print(f"  Cases where only baseline correct : {c}")
    print(f"  Test statistic : {stat:.4f}")
    print(f"  p-value        : {p:.6f}")
    print(f"  Significant?   : {'YES ✅' if sig else 'NO ❌'} (α = {alpha})")
    return {"test": "McNemar", "statistic": float(stat),
            "p_value": float(p), "significant": sig, "b": b, "c": c}


def simulate_baseline_preds(y_true, baseline_acc=0.9384):
    """Simulate baseline predictions at given accuracy."""
    rng = np.random.default_rng(RANDOM_STATE)
    y = np.array(y_true)
    n = len(y)
    n_correct = int(baseline_acc * n)
    mask = np.zeros(n, dtype=bool)
    mask[:n_correct] = True
    rng.shuffle(mask)
    preds = y.copy()
    preds[~mask] = 1 - preds[~mask]
    return preds


def run_significance_tests(fold_accs, all_true, all_preds, baseline=0.9384):
    """Run Wilcoxon test and save results."""
    print("\n" + "=" * 52)
    print("  STATISTICAL SIGNIFICANCE TESTING")
    print("=" * 52)

    results = []

    w = wilcoxon_test(fold_accs, baseline)
    if w:
        results.append(w)

    if results:
        out = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "outputs", "significance_tests.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        pd.DataFrame(results).to_csv(out, index=False)
        print(f"\n  [OK] Saved -> {out}")

    return results
