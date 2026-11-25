"""Train and evaluate the delay models.

Task A (classification): will a route-hour have a delay?  features_hourly.parquet, `delayed`
Task B (regression): how many minutes will a delay last?  features_incidents.parquet, `min_delay`

Evaluation is split by time, with no shuffling:
  development  fit on 2022 and validate on 2023 to compare models, tune LightGBM, choose the
               imbalance handling, and pick decision thresholds
  final        refit the chosen settings on 2022-2023 and test once on 2024

Feature sets (see build_features.py):
  static       calendar + weather + route
  deployable   static + 28-day base rates (needs monthly data refreshes); used by the API
  live         deployable + recent-delay lags (needs a live incident feed, which the TTC
               does not publish)

Writes to src/models/saved/: delay_classifier.joblib, delay_minutes.joblib, metrics.json.

Run from the repository root:  python -m src.models.train
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.features.build_features import (BASE_RATES, CALENDAR, FEATURES, PROCESSED, ROUTE,
                                         WEATHER)
from src.models.evaluate import evaluate_classifier, evaluate_regressor, mode_thresholds

SAVED = Path(__file__).resolve().parent / "saved"
SEED = 42

DEV_TRAIN, VALID, FINAL_TRAIN, TEST = [2022], [2023], [2022, 2023], [2024]
FEATURE_SETS = {
    "static": CALENDAR + WEATHER + ROUTE,
    "deployable": CALENDAR + WEATHER + ROUTE + BASE_RATES,
    "live": FEATURES,
}
DEPLOYED = "deployable"
CATEGORICAL = ["mode", "route_key"]
ONE_HOT = CATEGORICAL + ["hour", "day_of_week", "month"]  # linear models get these one-hot
# Discrete columns SMOTE-NC must copy from a neighbour instead of interpolating.
DISCRETE = CATEGORICAL + CALENDAR + ["is_rain", "is_snow", "is_freezing", "is_extreme_cold"]

RF_ROWS_PER_TREE = 500_000  # random forest bootstrap size, to keep training to a few minutes
SMOTE_RATIO = 0.25          # oversample delayed hours to 1 per 4 non-delayed hours
EARLY_STOPPING_ROUNDS = 100

LGBM_COMMON = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                   random_state=SEED, n_jobs=-1, verbose=-1)
# Task A candidates, compared on 2023 validation PR-AUC.
LGBM_CLASSIFIER_GRID = [
    dict(num_leaves=31, min_child_samples=500),
    dict(num_leaves=63, min_child_samples=200),
    dict(num_leaves=127, min_child_samples=1000),
]
# Task B: an L1 loss predicts the median duration, which is what MAE rewards, and is not
# pulled up by the multi-hour diversions in the tail.
LGBM_REGRESSOR = dict(objective="l1", num_leaves=31, min_child_samples=100, learning_rate=0.1)


def log(message, start=time.time()):
    print(f"[{time.time() - start:6.0f}s] {message}", flush=True)


# --- Data ---------------------------------------------------------------------------------

def set_categories(frame, categories):
    """Fix each categorical column's category list, so codes match across tables and in the API."""
    return frame.assign(**{col: pd.Categorical(frame[col], categories=cats)
                           for col, cats in categories.items()})


def load(processed):
    panel = pd.read_parquet(processed / "features_hourly.parquet")
    incidents = pd.read_parquet(processed / "features_incidents.parquet")
    categories = {col: panel[col].cat.categories.tolist() for col in CATEGORICAL}
    return set_categories(panel, categories), set_categories(incidents, categories), categories


def years(frame, which):
    return frame[frame.datetime_local.dt.year.isin(which)]


def time_splits(frame):
    """(development train, validation, final train, test), split by calendar year."""
    return tuple(years(frame, y) for y in (DEV_TRAIN, VALID, FINAL_TRAIN, TEST))


# --- Model definitions --------------------------------------------------------------------

def linear_preprocessor(features):
    one_hot = [f for f in features if f in ONE_HOT]
    numeric = [f for f in features if f not in ONE_HOT]
    return ColumnTransformer([
        ("one_hot", OneHotEncoder(handle_unknown="ignore"), one_hot),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
    ])


def tree_preprocessor(features):
    """Random forests need numbers: mode and route become integer codes; NaNs pass through."""
    return ColumnTransformer(
        [("codes", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                  encoded_missing_value=-1),
          [f for f in features if f in CATEGORICAL])],
        remainder="passthrough")


class BaseRateBaseline(BaseEstimator):
    """No learning: the route's delay rate at this hour of day over the previous 28 days."""

    def fit(self, X, y):
        self.fallback_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = X.route_hour_rate_28d.fillna(X.route_rate_28d).fillna(self.fallback_).to_numpy()
        return np.column_stack([1 - p, p])


class RouteMedianBaseline(BaseEstimator):
    """No features beyond the route: each route's median delay in the training years."""

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.medians_ = y.groupby(X.route_key, observed=True).median()
        self.fallback_ = float(y.median())
        return self

    def predict(self, X):
        return X.route_key.map(self.medians_).astype(float).fillna(self.fallback_).to_numpy()


def classifiers(lgbm_params, scale_pos_weight=1.0):
    """Task A candidates: name -> (feature set, unfitted model)."""
    deploy = FEATURE_SETS[DEPLOYED]
    lgbm = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.05, metric="average_precision",
                              scale_pos_weight=scale_pos_weight, **LGBM_COMMON, **lgbm_params)
    return {
        "base_rate": (deploy, BaseRateBaseline()),
        "logistic": (deploy, make_pipeline(linear_preprocessor(deploy),
                                           LogisticRegression(max_iter=1000))),
        "random_forest": (deploy, make_pipeline(tree_preprocessor(deploy), RandomForestClassifier(
            n_estimators=200, min_samples_leaf=100, max_features="sqrt",
            max_samples=RF_ROWS_PER_TREE, n_jobs=-1, random_state=SEED))),
        **{f"lgbm_{name}": (features, clone(lgbm)) for name, features in FEATURE_SETS.items()},
    }


def regressors():
    """Task B candidates: name -> (feature set, unfitted model).

    Linear regression and the random forest fit log(1 + minutes), so the long tail does not
    dominate their squared-error loss; predictions are converted back to minutes.
    """
    deploy = FEATURE_SETS[DEPLOYED]

    def log_target(model):
        return TransformedTargetRegressor(model, func=np.log1p, inverse_func=np.expm1)

    lgbm = lgb.LGBMRegressor(n_estimators=5000, metric="l1", **LGBM_COMMON, **LGBM_REGRESSOR)
    return {
        "global_median": (deploy, DummyRegressor(strategy="median")),
        "route_median": (deploy, RouteMedianBaseline()),
        "linear_log": (deploy, log_target(make_pipeline(linear_preprocessor(deploy),
                                                        LinearRegression()))),
        "random_forest_log": (deploy, log_target(make_pipeline(
            tree_preprocessor(deploy), RandomForestRegressor(
                n_estimators=200, min_samples_leaf=50, max_features=0.5, n_jobs=-1,
                random_state=SEED)))),
        **{f"lgbm_{name}": (features, clone(lgbm)) for name, features in FEATURE_SETS.items()},
    }


# --- Fitting ------------------------------------------------------------------------------

def fit(model, train, features, target, valid=None):
    """Fit a model. LightGBM stops early on the validation year when one is given."""
    X, y = train[features], train[target]
    if hasattr(model, "steps"):  # pipelines: cap the forest bootstrap for small inputs
        for _, step in model.steps:
            if getattr(step, "max_samples", None):
                step.set_params(max_samples=min(RF_ROWS_PER_TREE, len(train)))
    if isinstance(model, lgb.LGBMModel) and valid is not None:
        model.fit(X, y, eval_X=(valid[features],), eval_y=(valid[target],),
                  callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    else:
        model.fit(X, y)
    return model


def refit(dev_model, train, features, target):
    """Refit on the final training years. LightGBM keeps the validated number of trees."""
    model = clone(dev_model)
    if isinstance(dev_model, lgb.LGBMModel):
        model.set_params(n_estimators=dev_model.best_iteration_)
    return fit(model, train, features, target)


def delay_probability(model, frame, features):
    return model.predict_proba(frame[features])[:, 1]


def smote_resample(train, features):
    """Oversample delayed hours with SMOTE-NC. Returns the feature columns plus `delayed`.

    SMOTE creates synthetic positives between neighbouring positives. It cannot handle
    missing values, so they are filled with training medians first. Discrete columns (route,
    calendar, weather flags) are copied from the neighbours rather than averaged.
    """
    X = train[features].copy()
    numeric = [f for f in features if f not in DISCRETE]
    X[numeric] = X[numeric].fillna(X[numeric].median())
    for col in CATEGORICAL:
        X[col] = X[col].cat.codes
    discrete = [features.index(f) for f in features if f in DISCRETE]
    X_res, y_res = SMOTENC(categorical_features=discrete, sampling_strategy=SMOTE_RATIO,
                           random_state=SEED).fit_resample(X, train.delayed)
    for col in CATEGORICAL:
        X_res[col] = pd.Categorical.from_codes(X_res[col].astype(int),
                                               categories=train[col].cat.categories)
    return X_res.assign(delayed=y_res)


# --- Task A -------------------------------------------------------------------------------

def tune_lgbm(dev, valid, features):
    """Pick LightGBM tree settings by validation PR-AUC."""
    trials = []
    for params in LGBM_CLASSIFIER_GRID:
        _, model = classifiers(params)["lgbm_" + DEPLOYED]
        fit(model, dev, features, "delayed", valid)
        scores = evaluate_classifier(valid["mode"], valid.delayed,
                                     delay_probability(model, valid, features))["all"]
        trials.append({**params, "trees": int(model.best_iteration_),
                       "pr_auc": scores["pr_auc"], "roc_auc": scores["roc_auc"]})
        log(f"  lgbm {params}: {model.best_iteration_} trees, PR-AUC {scores['pr_auc']:.4f}")
    best = max(trials, key=lambda t: t["pr_auc"])
    return {k: best[k] for k in LGBM_CLASSIFIER_GRID[0]}, trials


def compare_imbalance(dev, valid, features, params):
    """No adjustment vs. class weights vs. SMOTE oversampling, on validation."""
    positive_rate = dev.delayed.mean()
    weight = (1 - positive_rate) / positive_rate
    options = {"none": (dev, 1.0), "class_weight": (dev, weight),
               "smote": (smote_resample(dev, FEATURES), 1.0)}
    results = {}
    for name, (train, spw) in options.items():
        _, model = classifiers(params, scale_pos_weight=spw)["lgbm_" + DEPLOYED]
        fit(model, train, features, "delayed", valid)
        score = delay_probability(model, valid, features)
        thresholds = mode_thresholds(valid["mode"], valid.delayed, score)
        results[name] = {"train_rows": len(train), "train_positive_rate": float(train.delayed.mean()),
                         "trees": int(model.best_iteration_), "thresholds": thresholds,
                         "metrics": evaluate_classifier(valid["mode"], valid.delayed, score,
                                                        thresholds)}
        log(f"  {name}: PR-AUC {results[name]['metrics']['all']['pr_auc']:.4f}, "
            f"Brier {results[name]['metrics']['all']['brier']:.4f}")
    return results


def choose_imbalance(results):
    """Highest validation PR-AUC. Ties (within 0.002) go to no adjustment, because weights and
    SMOTE inflate the probabilities that the API reports to riders."""
    pr_auc = {name: r["metrics"]["all"]["pr_auc"] for name, r in results.items()}
    best = max(pr_auc, key=pr_auc.get)
    return "none" if pr_auc[best] - pr_auc["none"] <= 0.002 else best


def run_task_a(panel):
    dev, valid, final, test = time_splits(panel)
    deploy = FEATURE_SETS[DEPLOYED]
    log("Task A: tuning LightGBM")
    params, trials = tune_lgbm(dev, valid, deploy)
    log("Task A: comparing imbalance handling")
    imbalance = compare_imbalance(dev, valid, deploy, params)
    strategy = choose_imbalance(imbalance)
    # The chosen handling applies to the LightGBM models; baselines train on the real rows.
    lgbm_dev, lgbm_final, spw = dev, final, 1.0
    if strategy == "smote":
        lgbm_dev, lgbm_final = smote_resample(dev, FEATURES), smote_resample(final, FEATURES)
    elif strategy == "class_weight":
        spw = (1 - final.delayed.mean()) / final.delayed.mean()

    results, models = {}, {}
    for name, (features, model) in classifiers(params, scale_pos_weight=spw).items():
        is_lgbm = isinstance(model, lgb.LGBMModel)
        dev_model = fit(model, lgbm_dev if is_lgbm else dev, features, "delayed", valid)
        valid_score = delay_probability(dev_model, valid, features)
        thresholds = mode_thresholds(valid["mode"], valid.delayed, valid_score)
        final_model = refit(dev_model, lgbm_final if is_lgbm else final, features, "delayed")
        test_score = delay_probability(final_model, test, features)
        results[name] = {
            "features": features, "thresholds": thresholds,
            "validation": evaluate_classifier(valid["mode"], valid.delayed, valid_score,
                                              thresholds),
            "test": evaluate_classifier(test["mode"], test.delayed, test_score, thresholds),
        }
        models[name] = final_model
        log(f"Task A {name}: test PR-AUC {results[name]['test']['all']['pr_auc']:.4f}, "
            f"ROC-AUC {results[name]['test']['all']['roc_auc']:.4f}")
    summary = {"lgbm_params": params, "lgbm_tuning": trials, "imbalance": imbalance,
               "imbalance_choice": strategy, "models": results}
    return models, summary


# --- Task B -------------------------------------------------------------------------------

def run_task_b(incidents):
    dev, valid, final, test = time_splits(incidents)
    results, models = {}, {}
    for name, (features, model) in regressors().items():
        dev_model = fit(model, dev, features, "min_delay", valid)
        final_model = refit(dev_model, final, features, "min_delay")
        results[name] = {
            "features": features,
            "validation": evaluate_regressor(valid["mode"], valid.min_delay,
                                             dev_model.predict(valid[features])),
            "test": evaluate_regressor(test["mode"], test.min_delay,
                                       final_model.predict(test[features])),
        }
        if isinstance(dev_model, lgb.LGBMModel):
            results[name]["trees"] = int(dev_model.best_iteration_)
        models[name] = final_model
        log(f"Task B {name}: test MAE {results[name]['test']['all']['mae']:.2f} min")
    return models, {"models": results}


# --- Run ----------------------------------------------------------------------------------

def importance(model, features):
    """LightGBM split-gain importance, as shares of the total."""
    gain = model.booster_.feature_importance(importance_type="gain")
    return dict(sorted(zip(features, (gain / gain.sum()).round(4).tolist()),
                       key=lambda kv: -kv[1]))


def run(panel, incidents, categories):
    """Train everything. Returns the deployable model bundles and the metrics."""
    classifier_models, task_a = run_task_a(panel)
    regressor_models, task_b = run_task_b(incidents)
    name = "lgbm_" + DEPLOYED
    features = FEATURE_SETS[DEPLOYED]
    common = {"feature_set": DEPLOYED, "features": features, "categories": categories,
              "train_years": FINAL_TRAIN}
    bundles = {
        "delay_classifier": {**common, "model": classifier_models[name],
                             "thresholds": task_a["models"][name]["thresholds"],
                             "test_metrics": task_a["models"][name]["test"]},
        "delay_minutes": {**common, "model": regressor_models[name],
                          "test_metrics": task_b["models"][name]["test"]},
    }
    metrics = {
        "splits": {"dev_train": DEV_TRAIN, "validation": VALID, "final_train": FINAL_TRAIN,
                   "test": TEST},
        "feature_sets": FEATURE_SETS, "deployed": name,
        "task_a": task_a, "task_b": task_b,
        "importance": {"delay_classifier": importance(classifier_models[name], features),
                       "delay_minutes": importance(regressor_models[name], features)},
    }
    return bundles, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED)
    parser.add_argument("--out-dir", type=Path, default=SAVED)
    args = parser.parse_args()
    panel, incidents, categories = load(args.processed_dir.resolve())
    bundles, metrics = run(panel, incidents, categories)
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name, bundle in bundles.items():
        joblib.dump(bundle, out / f"{name}.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    log(f"Wrote {', '.join(bundles)} and metrics.json to {out}")


if __name__ == "__main__":
    main()
