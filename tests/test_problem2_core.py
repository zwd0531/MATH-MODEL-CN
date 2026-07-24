from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from problems.problem2.analysis import (
    DATA_PATH,
    GAMMA,
    TABLES_DIR,
    fit_m3_ab_multistart,
    metrics,
    murho_to_ab,
    predict_m3,
)


class Problem2CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        data = pd.read_csv(DATA_PATH)
        cls.dynamic_time = data["time_days"].to_numpy(dtype=float)[1:]
        cls.dynamic_observed = data[
            "recycling_tons_per_day"
        ].to_numpy(dtype=float)[1:]
        cls.fit, cls.multistart = fit_m3_ab_multistart(
            cls.dynamic_time,
            cls.dynamic_observed,
        )
        cls.prediction = predict_m3(
            float(cls.fit.x[0]),
            float(cls.fit.x[1]),
            cls.dynamic_time,
        )

    def test_parameter_round_trip(self) -> None:
        mu = 0.01614566655
        rho = 0.64648522879
        alpha, beta = murho_to_ab(mu, rho)
        self.assertAlmostEqual(GAMMA + alpha - beta, mu, places=10)
        self.assertAlmostEqual((beta - GAMMA) / alpha, rho, places=10)

    def test_prediction_is_finite(self) -> None:
        prediction = predict_m3(
            0.04567183,
            0.05152616,
            np.array([30.0, 180.0, 365.0]),
        )
        self.assertTrue(np.all(np.isfinite(prediction)))
        self.assertTrue(np.all(prediction > 0.0))

    def test_fitted_parameters_regression(self) -> None:
        self.assertAlmostEqual(
            float(self.fit.x[0]),
            0.04567181,
            delta=5e-7,
        )
        self.assertAlmostEqual(
            float(self.fit.x[1]),
            0.05152614,
            delta=5e-7,
        )

    def test_fitted_sse_regression(self) -> None:
        fitted_metrics = metrics(
            self.dynamic_observed,
            self.prediction,
        )
        self.assertAlmostEqual(
            fitted_metrics["sse"],
            4883.461743,
            delta=1e-3,
        )

    def test_multistart_convergence(self) -> None:
        self.assertEqual(len(self.multistart), 25)
        self.assertTrue(bool(self.multistart["success"].all()))
        self.assertLess(
            float(np.ptp(self.multistart["fitted_alpha"])),
            2e-6,
        )
        self.assertLess(
            float(np.ptp(self.multistart["fitted_beta"])),
            2e-6,
        )
        self.assertLess(
            float(np.ptp(self.multistart["sse"])),
            1e-3,
        )

    def test_output_table_schema(self) -> None:
        expectations = {
            "model_comparison.csv": (
                {
                    "model_id",
                    "sse",
                    "rmse",
                    "aicc",
                    "delete_one_rmse",
                    "rolling_origin_rmse",
                },
                3,
            ),
            "multistart_fits.csv": (
                {
                    "start_alpha",
                    "start_beta",
                    "success",
                    "fitted_alpha",
                    "fitted_beta",
                    "sse",
                },
                25,
            ),
            "delete_one_results.csv": (
                {
                    "held_out_time_days",
                    "observed",
                    "m3_prediction",
                    "m3_error",
                },
                8,
            ),
            "rolling_origin_results.csv": (
                {
                    "train_through_day",
                    "test_day",
                    "observed",
                    "m3_prediction",
                    "m3_error",
                },
                5,
            ),
        }
        for filename, (required_columns, expected_rows) in expectations.items():
            with self.subTest(filename=filename):
                table = pd.read_csv(TABLES_DIR / filename)
                self.assertTrue(required_columns.issubset(table.columns))
                self.assertEqual(len(table), expected_rows)


if __name__ == "__main__":
    unittest.main()
