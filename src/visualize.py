# src/visualize.py — fixed SHAP + LIME feature mismatch
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
from config import OUTPUT_DIR

os.makedirs(OUTPUT_DIR, exist_ok=True)
C = {"line":"#1A56A0","fill":"#D6E4F5","red":"#E84855","green":"#2ECC71","bg":"#F8F9FA"}


def _save(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")


def plot_roc_curve(all_true, all_probs):
    fpr, tpr, _ = roc_curve(all_true, all_probs)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(7,6))
    ax.plot(fpr, tpr, color=C["line"], lw=2.5,
            label=f"Stacking Ensemble (AUC = {roc_auc:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.12, color=C["line"])
    ax.plot([0,1],[0,1],"--", color="gray", lw=1.2, label="Random (AUC=0.50)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — Stacking Ensemble", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11); ax.grid(True, alpha=0.3)
    ax.set_facecolor(C["bg"]); plt.tight_layout(); _save("roc_curve.png")


def plot_pr_curve(all_true, all_probs):
    prec, rec, _ = precision_recall_curve(all_true, all_probs)
    pr_auc = auc(rec, prec)
    fig, ax = plt.subplots(figsize=(7,6))
    ax.plot(rec, prec, color=C["red"], lw=2.5,
            label=f"Stacking Ensemble (PR-AUC = {pr_auc:.4f})")
    ax.fill_between(rec, prec, alpha=0.12, color=C["red"])
    base = np.mean(all_true)
    ax.axhline(base, ls="--", color="gray", lw=1.2, label=f"Baseline ({base:.2f})")
    ax.set_xlabel("Recall", fontsize=12); ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="lower left", fontsize=11); ax.grid(True, alpha=0.3)
    ax.set_facecolor(C["bg"]); plt.tight_layout(); _save("pr_curve.png")


def plot_confusion_matrix(all_true, all_preds):
    cm    = confusion_matrix(all_true, all_preds)
    total = cm.sum()
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=False, fmt="d", cmap="Blues",
                xticklabels=["No Disease","Disease"],
                yticklabels=["No Disease","Disease"],
                linewidths=2, linecolor="white", ax=ax)
    labels = [["TN","FP"],["FN","TP"]]
    cols   = [["#2ECC71","#E84855"],["#E84855","#2ECC71"]]
    for i in range(2):
        for j in range(2):
            ax.text(j+0.5,i+0.35,labels[i][j],ha="center",va="center",
                    fontsize=11,color=cols[i][j],fontweight="bold")
            ax.text(j+0.5,i+0.55,f"{cm[i,j]}",ha="center",va="center",
                    fontsize=18,fontweight="bold",color="white")
            ax.text(j+0.5,i+0.72,f"({cm[i,j]/total*100:.1f}%)",
                    ha="center",va="center",fontsize=10,color="white")
    ax.set_xlabel("Predicted Label",fontsize=12)
    ax.set_ylabel("True Label",fontsize=12)
    ax.set_title("Confusion Matrix",fontsize=14,fontweight="bold")
    plt.tight_layout(); _save("confusion_matrix.png")


def plot_shap(last_fold):
    """Fixed SHAP — handles both list and ndarray shap_values."""
    try:
        import shap
    except ImportError:
        print("  shap not installed — skipping"); return

    model  = last_fold.get("model")
    X_test = last_fold.get("X_test")
    if model is None or X_test is None:
        return

    try:
        # Get LightGBM estimator from fitted stacking
        # NOTE: sklearn StackingClassifier.estimators_ is a list of fitted
        # estimator objects (NOT name-estimator tuples). Use named_estimators_
        # (a dict keyed by name) to look up by name safely.
        lgb_model = model.named_estimators_.get("lgb")

        if lgb_model is None:
            print("  LightGBM not found in stacking for SHAP"); return

        X_arr = X_test if isinstance(X_test, np.ndarray) else X_test.values
        explainer = shap.TreeExplainer(lgb_model)
        shap_vals = explainer.shap_values(X_arr)

        # Handle all shap_values formats
        if isinstance(shap_vals, list):
            # binary classification list → take class 1
            sv = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
        elif isinstance(shap_vals, np.ndarray):
            if shap_vals.ndim == 3:
                sv = shap_vals[:, :, 1]  # (samples, features, classes)
            else:
                sv = shap_vals
        else:
            sv = np.array(shap_vals)

        fig = plt.figure(figsize=(10, 7))
        shap.summary_plot(sv, X_arr, show=False, plot_size=None)
        plt.title("SHAP Feature Importance — LightGBM",
                  fontsize=14, fontweight="bold")
        plt.tight_layout()
        _save("shap_summary.png")
    except Exception as e:
        print(f"  SHAP error: {e}")


def plot_individual_model_comparison(individual_results, stacking_acc, stacking_auc):
    if not individual_results:
        return
    names = list(individual_results.keys()) + ["Stacking\n(All 8)"]
    accs  = [individual_results[n]["accuracy"] for n in list(individual_results.keys())]
    aucs  = [individual_results[n]["roc_auc"]  for n in list(individual_results.keys())]
    accs.append(stacking_acc); aucs.append(stacking_auc)
    x = np.arange(len(names))
    colors = ["#5B9BD5"]*(len(names)-1) + ["#E84855"]

    fig, axes = plt.subplots(1,2,figsize=(16,6))
    fig.suptitle("Individual Model vs Stacking Ensemble",
                 fontsize=15,fontweight="bold",y=1.01)
    for ax, vals, title, ylabel in [
        (axes[0],accs,"Accuracy Comparison","Accuracy"),
        (axes[1],aucs,"ROC-AUC Comparison","ROC-AUC"),
    ]:
        bars = ax.bar(x, vals, width=0.55, color=colors,
                      edgecolor="white", linewidth=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=10, rotation=20, ha="right")
        ax.set_ylabel(ylabel,fontsize=12)
        ax.set_title(title,fontsize=13,fontweight="bold")
        ax.set_ylim([max(0.5,min(vals)-0.06),1.0])
        ax.axhline(0.9384,color="orange",lw=1.5,ls="--",label="Baseline (93.84%)")
        ax.grid(True,alpha=0.3,axis="y"); ax.set_facecolor(C["bg"])
        ax.legend(fontsize=9)
        for bar,val in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                    f"{val:.3f}", ha="center",va="bottom",fontsize=9,fontweight="bold")
    plt.tight_layout(); _save("model_comparison.png")
    print("  Individual vs Stacking comparison saved.")


def plot_fold_progression(fold_accs, fold_aucs):
    folds = np.arange(1, len(fold_accs)+1)
    cumul = [np.mean(fold_accs[:i+1]) for i in range(len(fold_accs))]
    fig, axes = plt.subplots(1,2,figsize=(14,5))
    fig.suptitle("Fold-by-Fold Performance Progression",
                 fontsize=14,fontweight="bold")
    for ax, vals, cumv, title, color in [
        (axes[0],fold_accs,cumul,"Accuracy per Fold",C["line"]),
        (axes[1],fold_aucs,None,"ROC-AUC per Fold",C["red"]),
    ]:
        ax.plot(folds,vals,"o-",color=color,lw=2,markersize=7,label="Per fold")
        if cumv:
            ax.plot(folds,cumv,"s--",color="orange",lw=1.8,markersize=6,
                    alpha=0.8,label="Cumulative mean")
        ax.axhline(np.mean(vals),color="gray",lw=1.2,ls=":",
                   label=f"Mean ({np.mean(vals):.4f})")
        ax.axhline(0.9384,color="salmon",lw=1.2,ls="--",label="Baseline",alpha=0.7)
        ax.set_xlabel("Fold Number",fontsize=11); ax.set_ylabel(title.split()[0],fontsize=11)
        ax.set_title(title,fontsize=12,fontweight="bold")
        ax.set_xticks(folds); ax.legend(fontsize=9)
        ax.grid(True,alpha=0.3); ax.set_facecolor(C["bg"])
        ymin = max(0.5, min(vals)-0.05)
        ax.set_ylim([ymin,1.0])
    plt.tight_layout(); _save("fold_progression.png")


def plot_metrics_summary(metrics):
    mnames = ["Accuracy","Precision","Recall","F1","ROC-AUC",
              "PR-AUC","MCC","Balanced\nAcc","Specificity","Sensitivity"]
    mkeys  = ["accuracy","precision","recall","f1","roc_auc",
              "pr_auc","mcc","balanced_acc","specificity","sensitivity"]
    vals   = [np.mean(metrics[k]) for k in mkeys]
    colors = plt.cm.Blues(np.linspace(0.5,0.9,len(vals)))
    fig, ax = plt.subplots(figsize=(13,6))
    bars = ax.bar(mnames, vals, color=colors, edgecolor="white",
                  linewidth=1.2, width=0.65)
    ax.axhline(0.9384,color="orange",lw=1.5,ls="--",
               label="Baseline (93.84%)",alpha=0.8)
    ax.set_ylim([0.5,1.05])
    ax.set_title("All Evaluation Metrics — Stacking Ensemble",
                 fontsize=14,fontweight="bold")
    ax.set_ylabel("Score",fontsize=12); ax.legend(fontsize=10)
    ax.grid(True,alpha=0.3,axis="y"); ax.set_facecolor(C["bg"])
    for bar,val in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f"{val:.4f}",ha="center",va="bottom",fontsize=9,fontweight="bold")
    plt.xticks(fontsize=10,rotation=15)
    plt.tight_layout(); _save("metrics_summary.png")


def plot_smote_comparison():
    try:
        import pandas as pd
        from config import DATA_PATH
        from src.preprocessing import clean_data, apply_smote
        df   = pd.read_csv(DATA_PATH)
        X    = df.drop("target",axis=1)
        y    = df["target"]
        X, y = clean_data(X, y, verbose=False)   # suppress duplicate print
        orig = y.value_counts().sort_index()
        Xr,yr = apply_smote(X.values, y.values)
        new   = np.unique(yr, return_counts=True)
        fig, axes = plt.subplots(1,2,figsize=(10,5))
        fig.suptitle("Class Distribution: Before vs After SMOTE",
                     fontsize=14,fontweight="bold")
        for ax,(c0,c1),title in [
            (axes[0],(orig[0],orig[1]),"Before SMOTE"),
            (axes[1],(int(new[1][0]),int(new[1][1])),"After SMOTE"),
        ]:
            bars = ax.bar(["No Disease (0)","Disease (1)"],[c0,c1],
                          color=["#2E86AB","#E84855"],edgecolor="white",
                          linewidth=1.5,width=0.5)
            for bar,val in zip(bars,[c0,c1]):
                ax.text(bar.get_x()+bar.get_width()/2,
                        bar.get_height()+5,str(int(val)),
                        ha="center",fontweight="bold",fontsize=13)
            ax.set_title(title,fontsize=13,fontweight="bold")
            ax.set_ylabel("Number of Patients",fontsize=11)
            ax.set_ylim(0,max(c0,c1)+80)
            ax.set_facecolor(C["bg"]); ax.grid(True,alpha=0.3,axis="y")
        plt.tight_layout(); _save("smote_comparison.png")
    except Exception as e:
        print(f"  SMOTE chart error: {e}")


def plot_calibration_curve(all_true, all_probs):
    """
    Reliability diagram (calibration curve) — shows how well the model's
    predicted probabilities match actual outcomes. A perfectly calibrated
    model follows the diagonal. This is a very advanced diagnostic plot
    used in clinical AI research.
    """
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss

    all_true  = np.array(all_true)
    all_probs = np.array(all_probs)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Calibration Curve (Reliability Diagram)",
                 fontsize=14, fontweight="bold")

    # ── Left: reliability diagram ──────────────────────────────
    ax = axes[0]
    prob_true, prob_pred = calibration_curve(all_true, all_probs, n_bins=10)
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect Calibration")
    ax.plot(prob_pred, prob_true, "o-", color=C["line"], lw=2.5,
            markersize=8, label="Stacking Ensemble")
    ax.fill_between(prob_pred, prob_true, prob_pred,
                    alpha=0.12, color=C["red"], label="Calibration Gap")
    brier = brier_score_loss(all_true, all_probs)
    ax.set_xlabel("Mean Predicted Probability", fontsize=12)
    ax.set_ylabel("Fraction of Positives", fontsize=12)
    ax.set_title(f"Reliability Diagram  (Brier={brier:.4f})",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    ax.set_facecolor(C["bg"])

    # ── Right: probability distribution histogram ─────────────
    ax2 = axes[1]
    ax2.hist(all_probs[all_true == 0], bins=25, alpha=0.6,
             color=C["green"], label="No Disease (0)", edgecolor="white")
    ax2.hist(all_probs[all_true == 1], bins=25, alpha=0.6,
             color=C["red"], label="Disease (1)", edgecolor="white")
    ax2.axvline(0.5, color="black", ls="--", lw=1.5, label="Threshold=0.5")
    ax2.set_xlabel("Predicted Probability", fontsize=12)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("Predicted Probability Distribution", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10); ax2.grid(True, alpha=0.3)
    ax2.set_facecolor(C["bg"])

    plt.tight_layout()
    _save("calibration_curve.png")


def plot_decision_curve(all_true, all_probs):
    """
    Decision Curve Analysis (DCA) — measures clinical net benefit across
    different decision thresholds. Used in top medical AI journals
    (NEJM, Lancet) to show real-world clinical value of a model.
    Net Benefit = TP/n − FP/n × (threshold / (1 − threshold))
    """
    all_true  = np.array(all_true)
    all_probs = np.array(all_probs)
    n         = len(all_true)
    prevalence = all_true.mean()

    thresholds  = np.linspace(0.01, 0.99, 200)
    net_benefit = []
    treat_all   = []
    for t in thresholds:
        preds = (all_probs >= t).astype(int)
        tp = ((preds == 1) & (all_true == 1)).sum()
        fp = ((preds == 1) & (all_true == 0)).sum()
        nb = tp / n - fp / n * (t / (1 - t))
        net_benefit.append(nb)
        # "treat all" strategy
        ta = prevalence - (1 - prevalence) * (t / (1 - t))
        treat_all.append(ta)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(thresholds, net_benefit, color=C["line"], lw=2.5,
            label="Stacking Ensemble")
    ax.plot(thresholds, np.clip(treat_all, 0, None), color=C["red"],
            lw=2, ls="--", label="Treat All")
    ax.axhline(0, color="gray", lw=1.5, ls=":", label="Treat None")
    ax.fill_between(thresholds,
                    np.clip(treat_all, 0, None),
                    net_benefit,
                    where=np.array(net_benefit) > np.clip(treat_all, 0, None),
                    alpha=0.10, color=C["line"], label="Model advantage region")
    ax.set_xlabel("Threshold Probability", fontsize=12)
    ax.set_ylabel("Net Benefit", fontsize=12)
    ax.set_title("Decision Curve Analysis (DCA)",
                 fontsize=14, fontweight="bold")
    ax.set_xlim([0, 1]); ax.set_ylim([-0.05, max(net_benefit) + 0.05])
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    ax.set_facecolor(C["bg"])
    plt.tight_layout()
    _save("decision_curve.png")


def plot_learning_curve(model_factory, X, y):
    """
    Learning curve — shows how model accuracy improves with more training data.
    Diagnoses overfitting vs underfitting and shows data efficiency.
    """
    from sklearn.model_selection import learning_curve
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression as LR

    try:
        # Use a fast proxy model (LR) for speed — learning curve concept is the same
        proxy = LR(max_iter=1000, C=5.0, random_state=42)
        train_sizes = np.linspace(0.1, 1.0, 10)
        train_sz, train_sc, val_sc = learning_curve(
            proxy, X, y,
            train_sizes=train_sizes, cv=5,
            scoring="accuracy", n_jobs=1
        )
        train_mean = train_sc.mean(axis=1)
        train_std  = train_sc.std(axis=1)
        val_mean   = val_sc.mean(axis=1)
        val_std    = val_sc.std(axis=1)

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot(train_sz, train_mean, "o-", color=C["line"], lw=2.5,
                markersize=7, label="Training Score")
        ax.fill_between(train_sz,
                        train_mean - train_std, train_mean + train_std,
                        alpha=0.15, color=C["line"])
        ax.plot(train_sz, val_mean, "s-", color=C["red"], lw=2.5,
                markersize=7, label="Validation Score")
        ax.fill_between(train_sz,
                        val_mean - val_std, val_mean + val_std,
                        alpha=0.15, color=C["red"])
        ax.axhline(0.9384, color="orange", lw=1.5, ls="--",
                   label="Baseline (93.84%)", alpha=0.8)
        ax.set_xlabel("Training Set Size", fontsize=12)
        ax.set_ylabel("Accuracy", fontsize=12)
        ax.set_title("Learning Curve — Generalization vs Dataset Size",
                     fontsize=13, fontweight="bold")
        ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
        ax.set_facecolor(C["bg"])
        plt.tight_layout()
        _save("learning_curve.png")
    except Exception as e:
        print(f"  Learning curve error: {e}")


def plot_all(all_true, all_probs, all_preds, last_fold,
             metrics=None, individual_results=None, X_full=None, y_full=None):
    plot_roc_curve(all_true, all_probs)
    plot_pr_curve(all_true, all_probs)
    plot_confusion_matrix(all_true, all_preds)
    plot_shap(last_fold)
    plot_calibration_curve(all_true, all_probs)   # NEW — Advanced
    plot_decision_curve(all_true, all_probs)       # NEW — Advanced
    if metrics:
        plot_metrics_summary(metrics)
        fa = metrics.get("accuracy", [])
        fu = metrics.get("roc_auc", [])
        if fa and fu:
            plot_fold_progression(fa, fu)
    if individual_results and metrics:
        plot_individual_model_comparison(
            individual_results,
            np.mean(metrics["accuracy"]),
            np.mean(metrics["roc_auc"]))
    plot_smote_comparison()
    if X_full is not None and y_full is not None:
        plot_learning_curve(None, X_full, y_full)  # NEW — Advanced
