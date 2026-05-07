# src/preprocessing.py
import os
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import SelectKBest, f_classif, chi2
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from config import DATA_PATH, N_FEATURES_TO_SELECT, RANDOM_STATE


def load_data():
    print("\n── Data Loading ──────────────────────────────")
    data = pd.read_csv(DATA_PATH)
    X = data.drop("target", axis=1)
    y = data["target"]
    X, y = clean_data(X, y)
    X    = engineer_features(X)
    print("─" * 45)
    return X, y


def clean_data(X, y, verbose=True):
    df = X.copy()
    df["target"] = y.values
    for col in ["cholesterol", "resting bp s", "max heart rate"]:
        if col in df.columns:
            z = (df[col] == 0).sum()
            df[col] = df[col].replace(0, np.nan)
            df[col] = df[col].fillna(df[col].median())
            if z > 0 and verbose:
                print(f"  {col}: {z} zeros → median filled")
    nulls = df.isnull().sum().sum()
    if nulls > 0:
        df = df.fillna(df.median(numeric_only=True))
    if verbose:
        print(f"  Null values        : {nulls}")
        print(f"  Final rows         : {len(df)}")
    return df.drop("target", axis=1), df["target"]


def engineer_features(X):
    X = X.copy()
    # Binary risk flags
    X["age_risk"]        = (X["age"] > 55).astype(int)
    X["chol_risk"]       = (X["cholesterol"] > 240).astype(int)
    # Ratio features (strong cardiac predictors)
    X["bp_hr_ratio"]     = X["resting bp s"] / (X["max heart rate"] + 1)
    X["age_hr_product"]  = X["age"] * X["max heart rate"]          
    X["chol_age_ratio"]  = X["cholesterol"] / (X["age"] + 1)
    # Interaction / composite features
    X["oldpeak_risk"]    = X["oldpeak"] * (X["ST slope"] + 1)
    X["risk_score"]      = (X["age_risk"] + X["chol_risk"] +
                            X["exercise angina"] + (X["ST slope"] == 2).astype(int))
    return X


def apply_smote(X_train, y_train):
    sm = SMOTE(random_state=RANDOM_STATE)
    return sm.fit_resample(X_train, y_train)


def select_features_anova(X_train, y_train, X_test, k=N_FEATURES_TO_SELECT):
    sel = SelectKBest(score_func=f_classif, k=k)
    Xtr = sel.fit_transform(X_train, y_train)
    Xte = sel.transform(X_test)
    return Xtr, Xte, sel


def select_features_chisquare(X_train, y_train, X_test, k=N_FEATURES_TO_SELECT):
    sc  = MinMaxScaler()
    Xtr = sc.fit_transform(X_train)
    Xte = sc.transform(X_test)
    sel = SelectKBest(score_func=chi2, k=k)
    Xtr = sel.fit_transform(Xtr, y_train)
    Xte = sel.transform(Xte)
    return Xtr, Xte, sel


def scale_features(X_train, X_test):
    sc = StandardScaler()
    return sc.fit_transform(X_train), sc.transform(X_test), sc


def preprocess_fold(X_train, y_train, X_test, feature_method="anova"):
    X_train, y_train = apply_smote(X_train, y_train)
    if feature_method == "chisquare":
        X_train, X_test, sel = select_features_chisquare(X_train, y_train, X_test)
    else:
        X_train, X_test, sel = select_features_anova(X_train, y_train, X_test)
    X_train, X_test, scaler = scale_features(X_train, X_test)
    return X_train, y_train, X_test, sel, scaler


def save_smote_dataset(save_path=None):
    X, y = load_data()
    orig = y.value_counts().sort_index()
    print(f"\n── Before SMOTE ─────────────")
    print(f"  Total: {len(y)}  Class0: {orig[0]}  Class1: {orig[1]}")
    sm = SMOTE(random_state=RANDOM_STATE)
    Xr, yr = sm.fit_resample(X, y)
    new = pd.Series(yr).value_counts().sort_index()
    print(f"── After SMOTE ──────────────")
    print(f"  Total: {len(yr)}  Class0: {new[0]}  Class1: {new[1]}")
    print(f"  Added: {len(yr)-len(y)} synthetic patients")
    if save_path is None:
        save_path = os.path.join(os.path.dirname(DATA_PATH), "dataset_smote.csv")
    df = pd.DataFrame(Xr, columns=X.columns)
    df["target"] = yr
    df.to_csv(save_path, index=False)
    print(f"  Saved → {save_path}")
    return df
