"""Offline checks for the metrics, the time split, and an end-to-end training run on toy data."""

import unittest

import numpy as np
import pandas as pd
from src.features.build_features import FEATURES
from src.models import train
from src.models.evaluate import (apply_thresholds, best_f1_threshold, classification_metrics,
                                 evaluate_classifier, regression_metrics)

TZ = "America/Toronto"
ROUTES = {"bus:7": "bus", "bus:29": "bus", "streetcar:501": "streetcar", "subway:YU": "subway"}


def toy_panel(seed=0):
    """One row per route per 6 hours for 2022-2024, with a delay risk that depends on the
    route, rush hour, and snow, so a model has something to learn."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2022-01-01", "2024-12-31 18:00", freq="6h", tz=TZ)
    rows = []
    for route_key, mode in ROUTES.items():
        frame = pd.DataFrame({"route_key": route_key, "mode": mode, "datetime_local": times})
        rows.append(frame)
    panel = pd.concat(rows, ignore_index=True)
    n = len(panel)
    hour = panel.datetime_local.dt.hour
    panel = panel.assign(
        hour=hour, day_of_week=panel.datetime_local.dt.day_of_week,
        month=panel.datetime_local.dt.month,
        is_weekend=(panel.datetime_local.dt.day_of_week >= 5).astype(int),
        is_holiday=0, is_rush_hour=hour.isin([6, 18]).astype(int),
        temp_c=rng.normal(8, 10, n), wind_speed_kmh=rng.gamma(2, 8, n),
        visibility_km=rng.uniform(1, 16, n), is_rain=rng.random(n) < 0.1,
        is_snow=rng.random(n) < 0.08, is_freezing=rng.random(n) < 0.02,
        day_rain_mm=rng.gamma(0.5, 2, n), day_snow_cm=rng.gamma(0.3, 2, n),
        prev_day_snow_cm=rng.gamma(0.3, 2, n))
    panel["is_extreme_cold"] = (panel.temp_c <= -15).astype(int)
    for flag in ("is_rain", "is_snow", "is_freezing"):
        panel[flag] = panel[flag].astype(int)
    base = panel["mode"].map({"bus": -3.0, "streetcar": -2.2, "subway": -1.2})
    logit = base + 1.0 * panel.is_rush_hour + 0.8 * panel.is_snow
    panel["delayed"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype("int8")
    panel["route_rate_28d"] = 1 / (1 + np.exp(-base)) + rng.normal(0, 0.01, n)
    panel["route_hour_rate_28d"] = panel.route_rate_28d.where(rng.random(n) > 0.02)
    for col in ("route_delays_prev_1h", "route_delays_prev_3h", "route_delays_prev_24h",
                "mode_delays_prev_1h", "mode_delays_prev_3h"):
        panel[col] = rng.poisson(1, n).astype(float)
    for col in ("mode", "route_key"):
        panel[col] = panel[col].astype("category")
    return panel


def toy_incidents(panel, seed=0):
    rng = np.random.default_rng(seed)
    incidents = panel[panel.delayed == 1][FEATURES + ["datetime_local"]].copy()
    scale = incidents["mode"].map({"bus": 20, "streetcar": 15, "subway": 6}).astype(float)
    incidents["min_delay"] = np.ceil(rng.exponential(scale)).astype(int)
    incidents["route_key"] = incidents.route_key.astype(str)  # stored as text, like the real table
    return incidents


class MetricTests(unittest.TestCase):
    def test_best_f1_threshold(self):
        y = np.array([0, 0, 0, 1, 1])
        score = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
        self.assertEqual(best_f1_threshold(y, score), 0.8)

    def test_per_mode_thresholds(self):
        pred = apply_thresholds(["bus", "subway", "bus"], [0.2, 0.2, 0.05],
                                {"bus": 0.1, "subway": 0.5})
        self.assertEqual(pred.tolist(), [True, False, False])

    def test_classification_metrics(self):
        y = np.array([0, 0, 1, 1])
        m = classification_metrics(y, np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 1, 1, 1]))
        self.assertAlmostEqual(m["roc_auc"], 0.75)
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 1.0)
        self.assertAlmostEqual(m["positive_rate"], 0.5)

    def test_metrics_split_by_mode(self):
        out = evaluate_classifier(["bus", "bus", "subway", "subway"], [0, 1, 0, 1],
                                  [0.2, 0.7, 0.4, 0.3])
        self.assertEqual(out["bus"]["roc_auc"], 1.0)
        self.assertEqual(out["subway"]["roc_auc"], 0.0)
        self.assertNotIn("streetcar", out)

    def test_regression_metrics(self):
        m = regression_metrics([10, 20, 30], [12, 20, 20])
        self.assertAlmostEqual(m["mae"], 4.0)
        self.assertAlmostEqual(m["bias"], -8 / 3)
        self.assertAlmostEqual(m["within_5_min"], 2 / 3)


class SplitTests(unittest.TestCase):
    def test_years_do_not_overlap(self):
        dev, valid, final, test = train.time_splits(toy_panel())
        self.assertEqual(set(dev.datetime_local.dt.year), {2022})
        self.assertEqual(set(valid.datetime_local.dt.year), {2023})
        self.assertEqual(set(final.datetime_local.dt.year), {2022, 2023})
        self.assertEqual(set(test.datetime_local.dt.year), {2024})

    def test_categories_align_across_tables(self):
        panel = toy_panel()
        categories = {c: panel[c].cat.categories.tolist() for c in train.CATEGORICAL}
        incidents = train.set_categories(toy_incidents(panel).head(5), categories)
        self.assertEqual(incidents.route_key.cat.categories.tolist(),
                         categories["route_key"])

    def test_smote_keeps_categories_and_flags_discrete(self):
        dev = train.years(toy_panel(), [2022])
        resampled = train.smote_resample(dev, FEATURES)
        self.assertGreater(len(resampled), len(dev))
        self.assertAlmostEqual(resampled.delayed.mean(),
                               train.SMOTE_RATIO / (1 + train.SMOTE_RATIO), places=2)
        self.assertEqual(resampled.route_key.cat.categories.tolist(),
                         dev.route_key.cat.categories.tolist())
        self.assertTrue(resampled.is_snow.isin([0, 1]).all())
        self.assertFalse(resampled[FEATURES].isna().any().any())


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        panel = toy_panel()
        categories = {c: panel[c].cat.categories.tolist() for c in train.CATEGORICAL}
        incidents = train.set_categories(toy_incidents(panel), categories)
        cls.bundles, cls.metrics = train.run(panel, incidents, categories)

    def test_bundles_hold_deployable_models(self):
        clf = self.bundles["delay_classifier"]
        self.assertEqual(clf["features"], train.FEATURE_SETS["deployable"])
        self.assertEqual(set(clf["thresholds"]), {"bus", "streetcar", "subway"})
        proba = clf["model"].predict_proba(toy_panel(seed=1).head(10)[clf["features"]])[:, 1]
        self.assertTrue(((proba >= 0) & (proba <= 1)).all())

    def test_every_candidate_is_tested_on_2024(self):
        for task in ("task_a", "task_b"):
            for name, result in self.metrics[task]["models"].items():
                with self.subTest(task=task, model=name):
                    self.assertIn("all", result["test"])

    def test_classifier_learns_the_toy_signal(self):
        test = self.metrics["task_a"]["models"]["lgbm_deployable"]["test"]["all"]
        self.assertGreater(test["roc_auc"], 0.7)

    def test_imbalance_options_compared(self):
        self.assertEqual(set(self.metrics["task_a"]["imbalance"]),
                         {"none", "class_weight", "smote"})


if __name__ == "__main__":
    unittest.main()
