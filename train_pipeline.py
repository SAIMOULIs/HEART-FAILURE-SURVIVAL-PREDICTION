import os
import json
import pickle
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

from src.pipeline import Cleaner, FeatureEngineer
from src.models import build_stacking_model
from src.preprocessing import apply_smote
from config import DATA_PATH, N_FEATURES_TO_SELECT, RANDOM_STATE, CV_FOLDS, THRESHOLD_MIN, THRESHOLD_MAX, THRESHOLD_STEP

def generate_stats(df):
    """Calculates deep stats for dataset_stats.json."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'target' in numeric_cols: numeric_cols.remove('target')
    
    stats = {
        "means": df[numeric_cols].mean().to_dict(),
        "medians": df[numeric_cols].median().to_dict(),
        "percentiles": {col: df[col].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).tolist() for col in numeric_cols},
        "distributions": {col: df[col].value_counts(bins=10).sort_index().to_dict() for col in numeric_cols if df[col].nunique() > 10},
        "correlations": df[numeric_cols + ['target']].corr()['target'].to_dict()
    }
    # Convert distribution keys to strings for JSON
    for col in stats["distributions"]:
        stats["distributions"][col] = {str(k): v for k, v in stats["distributions"][col].items()}
    return stats

def train_production_pipeline():
    print("\n🚀 Starting Production Pipeline Training...")
    
    # 1. Load Original Data
    if not os.path.exists(DATA_PATH):
        print(f" Error: Dataset not found at {DATA_PATH}")
        return
    
    df = pd.read_csv(DATA_PATH)
    X = df.drop("target", axis=1)
    y = df["target"]
    
    feature_order = X.columns.tolist()
    print(f"✔ Feature Order Locked: {feature_order}")

    # 2. Balance Data (Offline SMOTE)
    print("⚖ Applying SMOTE for training balance...")
    # We must apply feature engineering BEFORE smote if we want SMOTE to see the ratios, 
    # but the instructions say 'SMOTE before pipeline' fit. 
    # To keep it production-grade, we apply logic to the raw features, balance, then pipe.
    Xr, yr = apply_smote(X.values, y)
    X_train = pd.DataFrame(Xr, columns=feature_order)
    y_train = yr

    # 3. Build Full Pipeline
    print("🏗 Building Scikit-Learn Pipeline...")
    pipeline = Pipeline([
        ("cleaner", Cleaner()),
        ("engineer", FeatureEngineer()),
        ("selector", SelectKBest(score_func=f_classif, k=N_FEATURES_TO_SELECT)),
        ("scaler", StandardScaler()),
        ("model", build_stacking_model())
    ])

    # 4. Optimize Decision Threshold via CV
    print(f"🧪 Optimizing Threshold (5-Fold CV)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    all_probs = []
    all_true = []

    
    # We need to compute threshold on the balanced training data
    for tr_idx, te_idx in skf.split(X_train, y_train):
        X_fold_tr, X_fold_te = X_train.iloc[tr_idx], X_train.iloc[te_idx]
        y_fold_tr, y_fold_te = y_train.iloc[tr_idx], y_train.iloc[te_idx]
        
        # Fit a temporary clone on fold
        p_fold = Pipeline(pipeline.steps)
        p_fold.fit(X_fold_tr, y_fold_tr)
        probs = p_fold.predict_proba(X_fold_te)[:, 1]
        all_probs.extend(probs)
        all_true.extend(y_fold_te)

    best_acc, best_t = 0, 0.5
    for t in np.arange(THRESHOLD_MIN, THRESHOLD_MAX, THRESHOLD_STEP):
        preds = (np.array(all_probs) >= t).astype(int)
        acc = accuracy_score(all_true, preds)
        if acc > best_acc:
            best_acc, best_t = acc, t
    
    print(f"🎯 Optimized Threshold: {best_t:.4f} (CV Accuracy: {best_acc:.4f})")

    # 5. Final Fit on Full Balanced Dataset
    print("🏁 Fitting Full Production Pipeline...")
    pipeline.fit(X_train, y_train)

    # 6. Save Artifacts
    print("💾 Saving Clinical AI Artifacts...")
    with open("heart_pipeline.pkl", "wb") as f:
        pickle.dump(pipeline, f)
    
    with open("feature_order.json", "w") as f:
        json.dump(feature_order, f)
    
    with open("best_threshold.json", "w") as f:
        json.dump({"threshold": float(best_t)}, f)
    
    stats = generate_stats(df)
    with open("dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("\n✅ All artifacts saved successfully!")
    print("- heart_pipeline.pkl")
    print("- feature_order.json")
    print("- best_threshold.json")
    print("- dataset_stats.json")

if __name__ == "__main__":
    train_production_pipeline()
