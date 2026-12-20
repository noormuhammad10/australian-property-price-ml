"""Model pipeline definitions, shared by the notebooks and src/train.py."""
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.features import CAT_ENCODED, CAT_ONEHOT, NUMERIC


def _target_encoder():
    # newer scikit-learn takes a cv object; older takes random_state
    if tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 9):
        return TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=42))
    return TargetEncoder(target_type="continuous", random_state=42)


def build_preprocess():
    return ColumnTransformer([
        ("target_enc", _target_encoder(), CAT_ENCODED),
        ("onehot", OneHotEncoder(handle_unknown="ignore"), CAT_ONEHOT),
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                              ("scale", StandardScaler())]), NUMERIC),
    ])


def make_model(regressor):
    """Preprocessing + regressor. Price is modelled on a log scale and
    converted back to dollars, so predictions and scores are in dollars."""
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", build_preprocess()), ("model", regressor)]),
        func=np.log, inverse_func=np.exp)


def deploy_regressor():
    """Forest sized for hosting: min leaf 20 and 60 trees keep the file small."""
    return RandomForestRegressor(n_estimators=60, min_samples_leaf=20, max_features=0.5,
                                 max_depth=25, n_jobs=-1, random_state=42)