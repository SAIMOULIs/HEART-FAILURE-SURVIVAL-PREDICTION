# src/models.py
# ============================================================
# All model definitions and stacking ensemble
# ============================================================

import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, StackingClassifier,
    AdaBoostClassifier, GradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin
import xgboost as xgb
import lightgbm as lgb

from config import (
    XGB_PARAMS, LGB_PARAMS, RF_PARAMS,
    SVM_PARAMS, ADA_PARAMS, CAT_PARAMS,
    GBM_PARAMS, LR_PARAMS, ET_PARAMS, RANDOM_STATE
)

# ── Try importing TabNet (optional) ───────────────────────────
try:
    from pytorch_tabnet.tab_model import TabNetClassifier
    from config import TABNET_PARAMS
    TABNET_AVAILABLE = True
except ImportError:
    TABNET_AVAILABLE = False


def build_xgb():
    return xgb.XGBClassifier(**XGB_PARAMS)

def build_lgb():
    return lgb.LGBMClassifier(**LGB_PARAMS)

def build_rf():
    return RandomForestClassifier(**RF_PARAMS)

def build_svm():
    return SVC(**SVM_PARAMS)

def build_adaboost():
    return AdaBoostClassifier(**ADA_PARAMS)

def build_extratrees():
    return ExtraTreesClassifier(**ET_PARAMS)

def build_gbm():
    return GradientBoostingClassifier(**GBM_PARAMS)


# ── CatBoost Wrapper (fixes sklearn 1.6+ / Python 3.13 compatibility) ──
class CatBoostWrapper(BaseEstimator, ClassifierMixin):
    """
    Wraps CatBoostClassifier to be fully compatible
    with scikit-learn 1.6+ (Python 3.13).
    """
    def __init__(self, iterations=500, learning_rate=0.02,
                 depth=6, l2_leaf_reg=3, random_seed=42, verbose=0):
        self.iterations    = iterations
        self.learning_rate = learning_rate
        self.depth         = depth
        self.l2_leaf_reg   = l2_leaf_reg
        self.random_seed   = random_seed
        self.verbose       = verbose

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        self.classes_    = np.unique(y)
        self.model_      = CatBoostClassifier(
            iterations    = self.iterations,
            learning_rate = self.learning_rate,
            depth         = self.depth,
            l2_leaf_reg   = self.l2_leaf_reg,
            random_seed   = self.random_seed,
            verbose       = self.verbose,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def build_catboost():
    return CatBoostWrapper(
        iterations    = CAT_PARAMS["iterations"],
        learning_rate = CAT_PARAMS["learning_rate"],
        depth         = CAT_PARAMS["depth"],
        l2_leaf_reg   = CAT_PARAMS["l2_leaf_reg"],
        random_seed   = CAT_PARAMS["random_seed"],
        verbose       = CAT_PARAMS["verbose"],
    )


# ── TabNet Wrapper ─────────────────────────────────────────────
class TabNetWrapper(BaseEstimator, ClassifierMixin):
    """Wraps TabNet to work inside StackingClassifier."""
    def __init__(self, **kwargs):
        self.kwargs   = kwargs
        self.classes_ = None

    def fit(self, X, y):
        from pytorch_tabnet.tab_model import TabNetClassifier
        self.classes_ = np.unique(y)
        self.model_   = TabNetClassifier(**self.kwargs)
        self.model_.fit(
            X.astype(np.float32), y,
            max_epochs         = 200,
            patience           = 30,
            batch_size         = 512,
            virtual_batch_size = 256,
        )
        return self

    def predict(self, X):
        return self.model_.predict(X.astype(np.float32))

    def predict_proba(self, X):
        return self.model_.predict_proba(X.astype(np.float32))


def build_stacking_model():
    """
    Stacking ensemble:
    Base  : XGB, LGB, RF, SVM, AdaBoost, CatBoost, GBM (+ TabNet if available)
    Meta  : Logistic Regression
    """
    base_estimators = [
        ("xgb", build_xgb()),
        ("lgb", build_lgb()),
        ("rf",  build_rf()),
        ("et",  build_extratrees()),       
        ("svm", build_svm()),
        ("ada", build_adaboost()),
        ("cat", build_catboost()),
        ("gbm", build_gbm()),
    ]

    if TABNET_AVAILABLE:
        from config import TABNET_PARAMS
        base_estimators.append(
            ("tabnet", TabNetWrapper(**TABNET_PARAMS))
        )

    stack = StackingClassifier(
        estimators      = base_estimators,
        final_estimator = LogisticRegression(**LR_PARAMS),
        cv              = 5,
        passthrough     = True,   
        n_jobs          = 1,
    )
    return stack


def build_individual_models():
    """Returns all individual models for ablation study."""
    return {
        "XGBoost"     : build_xgb(),
        "LightGBM"    : build_lgb(),
        "RandomForest": build_rf(),
        "ExtraTrees"  : build_extratrees(),
        "SVM"         : build_svm(),
        "AdaBoost"    : build_adaboost(),
        "CatBoost"    : build_catboost(),
        "GBM"         : build_gbm(),
    }


def build_voting_model():
    """
    Soft voting ensemble — two-level ensemble.
    Used alongside stacking for comparison.
    """
    from sklearn.ensemble import VotingClassifier
    return VotingClassifier(
        estimators=[
            ("xgb", build_xgb()),
            ("lgb", build_lgb()),
            ("rf",  build_rf()),
            ("cat", build_catboost()),
            ("gbm", build_gbm()),
        ],
        voting  = "soft",
        weights = [3, 3, 2, 3, 2], 
        n_jobs  = 1,
    )
