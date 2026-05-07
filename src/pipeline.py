import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class Cleaner(BaseEstimator, TransformerMixin):
    """
    Handles clinical data cleaning:
    - Replaces 0 with column median for cholesterol, resting bp s, and max heart rate.
    - Fills any remaining NaN values with column medians.
    """
    def __init__(self):
        self.medians_ = {}

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        cols_to_fix = ["cholesterol", "resting bp s", "max heart rate"]
        for col in cols_to_fix:
            if col in X.columns:
                # Calculate median from non-zero values
                non_zero = X[col][X[col] != 0]
                self.medians_[col] = non_zero.median() if not non_zero.empty else 0
        
        # General medians for any other nulls
        self.general_medians_ = X.median(numeric_only=True).to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        cols_to_fix = ["cholesterol", "resting bp s", "max heart rate"]
        for col in cols_to_fix:
            if col in X.columns:
                X[col] = X[col].replace(0, self.medians_.get(col, 0))
        
        # Fill any remaining NaNs
        X = X.fillna(self.general_medians_)
        return X

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Automates clinical feature engineering:
    - age_risk, chol_risk
    - bp_hr_ratio, age_hr_product, chol_age_ratio
    - oldpeak_risk, risk_score
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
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
