"""Model builders (hyperparameter dict -> estimator) and the model-size measure used by the A+ extension."""
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from .config import load_config

MODELS = ("rf", "xgb", "svm")

# Library defaults, used only for tests and cost profiling.
DEFAULT_PARAMS = {
    "rf": {"n_estimators": 100, "max_depth": None, "min_samples_split": 2, "max_features": 1.0},
    "xgb": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0},
    "svm": {"C": 1.0, "gamma": "scale", "kernel": "rbf"},
}


def build_model(name: str, params: dict, seed: int):
    """A fresh, unfitted estimator. n_jobs=1 everywhere so wall-clock times are comparable."""
    if name == "rf":
        return RandomForestRegressor(**params, random_state=seed, n_jobs=1)
    if name == "xgb":
        return XGBRegressor(**params, random_state=seed, n_jobs=1, tree_method="hist", verbosity=0)
    if name == "svm":
        # Inputs and target are scaled inside each fold (no leakage), so epsilon is in target SD units.
        fixed = load_config()["models"]["svm"]
        svr = make_pipeline(StandardScaler(), SVR(**params, **fixed))
        return TransformedTargetRegressor(regressor=svr, transformer=StandardScaler())
    raise ValueError(f"unknown model {name!r}; expected one of {MODELS}")


def model_size(name: str, fitted) -> int:
    """Brief section 7.3 secondary objective: RF total node count, XGBoost total leaf count, SVM support vectors."""
    if name == "rf":
        return int(sum(tree.tree_.node_count for tree in fitted.estimators_))
    if name == "xgb":
        return int(sum(tree.count("leaf=") for tree in fitted.get_booster().get_dump()))
    if name == "svm":
        return int(fitted.regressor_[-1].support_.shape[0])
    raise ValueError(f"unknown model {name!r}")
