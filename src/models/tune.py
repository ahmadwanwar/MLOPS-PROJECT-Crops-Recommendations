"""Hyperparameter tuning (grid search over config search spaces)."""
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.features.preprocessing import build_preprocessor

ALGORITHMS = {
    "random_forest": RandomForestClassifier,
    "logistic_regression": LogisticRegression,
    "gradient_boosting": GradientBoostingClassifier,
    "knn": KNeighborsClassifier,
}


def build_pipeline(name: str, params: dict | None = None, base: dict | None = None) -> Pipeline:
    kw = {**(base or {}), **(params or {})}
    return Pipeline([("prep", build_preprocessor()), ("clf", ALGORITHMS[name](**kw))])


def tune(name: str, model_cfg: dict, X, y, cv: int = 3, seed: int = 42):
    """Return (best_pipeline, best_params, cv_score)."""
    grid = {f"clf__{k}": v for k, v in model_cfg["search_space"].items()}
    gs = GridSearchCV(build_pipeline(name, base=model_cfg["base"]), grid, scoring="f1_macro",
                      cv=StratifiedKFold(cv, shuffle=True, random_state=seed), n_jobs=-1)
    gs.fit(X, y)
    best = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    return gs.best_estimator_, best, float(gs.best_score_)
