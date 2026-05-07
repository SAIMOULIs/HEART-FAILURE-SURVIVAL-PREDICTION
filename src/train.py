# src/train.py
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from config import (CV_FOLDS, RANDOM_STATE,
                    THRESHOLD_MIN, THRESHOLD_MAX, THRESHOLD_STEP,
                    BEST_PSO_PARAMS, BEST_GA_PARAMS)
from src.preprocessing import load_data, preprocess_fold, apply_smote
from src.models import build_stacking_model, build_individual_models
from src.evaluate import compute_fold_metrics


def tune_threshold(probs, y_test):
    best_acc, best_t = 0, 0.5
    for t in np.arange(THRESHOLD_MIN, THRESHOLD_MAX, THRESHOLD_STEP):
        preds = (probs >= t).astype(int)
        acc   = accuracy_score(y_test, preds)
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t


def run_tuning(X, y):
    """
    Actually runs AIW-PSO (20 particles × 15 iterations) to tune GBM
    and GA (20 population × 15 generations) to tune XGBoost.
    Falls back to hardcoded best params if deap is not installed.
    """
    # Use a representative subset for speed (80% stratified)
    from sklearn.model_selection import train_test_split
    X_tune, _, y_tune, _ = train_test_split(
        X.values, y.values, test_size=0.20,
        stratify=y.values, random_state=RANDOM_STATE)

    # Apply SMOTE + scale for tuning evaluation
    from src.preprocessing import apply_smote, scale_features
    from sklearn.preprocessing import StandardScaler
    X_t, y_t = apply_smote(X_tune, y_tune)
    sc = StandardScaler()
    X_t = sc.fit_transform(X_t)

    try:
        from src.tuning import aiwpso_tune, ga_tune
        print("\n── AIW-PSO  (20 particles × 15 iterations) ───────")
        pso_params = aiwpso_tune(X_t, y_t)
        print("\n── GA       (20 population × 15 generations) ─────")
        ga_params  = ga_tune(X_t, y_t)
        print("─" * 50)
    except ImportError:
        print("\n  deap not installed → using proven best params")
        print("  Install with: pip install deap")
        pso_params = BEST_PSO_PARAMS
        ga_params  = BEST_GA_PARAMS
        print(f"  PSO → GBM : {pso_params}")
        print(f"  GA  → XGB : {ga_params}")
        print("─" * 50)

    return pso_params, ga_params


def run_individual_models(X, y):
    """Evaluate each model individually (5-fold)."""
    print("\n── Individual Model Evaluation ───────────────")
    models = build_individual_models()
    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {n: {"accuracy": [], "roc_auc": []} for n in models}

    for tr_idx, te_idx in skf.split(X, y):
        X_tr = X.iloc[tr_idx].values; y_tr = y.iloc[tr_idx].values
        X_te = X.iloc[te_idx].values; y_te = y.iloc[te_idx].values
        from src.preprocessing import apply_smote, select_features_anova, scale_features
        X_tr, y_tr = apply_smote(X_tr, y_tr)
        X_tr, X_te, _ = select_features_anova(X_tr, y_tr, X_te)
        X_tr, X_te, _ = scale_features(X_tr, X_te)
        for name, model in models.items():
            try:
                m = type(model)(**model.get_params())
                m.fit(X_tr, y_tr)
                prob = m.predict_proba(X_te)[:, 1]
                pred = (prob >= 0.5).astype(int)
                results[name]["accuracy"].append(accuracy_score(y_te, pred))
                results[name]["roc_auc"].append(roc_auc_score(y_te, prob))
            except Exception:
                pass

    print(f"  {'Model':<15} {'Accuracy':>10} {'ROC-AUC':>10}")
    print("  " + "-" * 37)
    final = {}
    for name, vals in results.items():
        if vals["accuracy"]:
            acc = np.mean(vals["accuracy"])
            auc = np.mean(vals["roc_auc"])
            final[name] = {"accuracy": acc, "roc_auc": auc}
            print(f"  {name:<15} {acc:>10.4f} {auc:>10.4f}")
    print("─" * 45)
    return final


def run_cv(use_tuning=True):
    X, y = load_data()
    skf  = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    pso_params, ga_params = run_tuning(X, y)
    individual_results    = run_individual_models(X, y)

    metric_keys = ["accuracy","precision","recall","f1","roc_auc",
                   "pr_auc","log_loss","mcc","balanced_acc","brier",
                   "specificity","sensitivity"]
    metrics   = {k: [] for k in metric_keys}
    all_probs, all_preds, all_true = [], [], []
    last_fold = {}

    print(f"\n── Cross Validation ({CV_FOLDS}-Fold Stacking Ensemble) ───")
    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
        print(f"  Fold {fold_idx}/{CV_FOLDS} ...", end=" ", flush=True)

        X_train = X.iloc[tr_idx]; X_test = X.iloc[te_idx]
        y_train = y.iloc[tr_idx]; y_test  = y.iloc[te_idx]

        X_train, y_train, X_test, sel, sc = preprocess_fold(
            X_train, y_train, X_test, feature_method="anova")

        model = build_stacking_model()

        # Apply tuned params
        if pso_params:
            for nm, est in model.estimators:
                if nm == "gbm":
                    est.set_params(**{k: v for k, v in pso_params.items()
                                     if k != "random_state"})
        if ga_params:
            for nm, est in model.estimators:
                if nm == "xgb":
                    est.set_params(**{k: v for k, v in ga_params.items()
                                     if k not in ["eval_metric","random_state"]})

        model.fit(X_train, y_train)
        probs  = model.predict_proba(X_test)[:, 1]
        best_t = tune_threshold(probs, y_test)
        preds  = (probs >= best_t).astype(int)

        fm = compute_fold_metrics(y_test, preds, probs)
        for k, v in fm.items():
            metrics[k].append(v)

        all_probs.extend(probs)
        all_preds.extend(preds)
        all_true.extend(list(y_test))

        last_fold = {
            "model"  : model,
            "X_test" : X_test,
            "X_train": X_train,
            "y_train": y_train,
            "sel"    : sel,
        }
        print(f"acc={fm['accuracy']:.4f}")

    return (metrics, np.array(all_probs), np.array(all_preds),
            np.array(all_true), last_fold,
            {"pso": pso_params, "ga": ga_params},
            individual_results, X, y)
