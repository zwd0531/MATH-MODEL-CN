from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from problems.problem3.problem3_model import (
    OUTPUT_DIR,
    SHOCK_DAY,
    classify_regime,
    critical_threshold,
    equilibrium_table,
    growth_function,
    net_growth_margin,
    simulate_hybrid_scenario,
)


ALPHA = 0.04567180551755531
BETA = 0.051526142980401056
GAMMA = 0.022
CAPACITY = 8011.0
INITIAL_VALUE = 6314.0


class Problem3Tests(unittest.TestCase):
    def test_fitted_regime_is_bistable(self) -> None:
        self.assertEqual(
            classify_regime(ALPHA, BETA, GAMMA),
            "bistable",
        )

    def test_equilibria_and_derivative_signs(self) -> None:
        equilibria = equilibrium_table(
            ALPHA,
            BETA,
            capacity=CAPACITY,
            gamma=GAMMA,
        )
        values = equilibria["value_tons_per_day"].to_numpy()
        residuals = growth_function(
            values,
            ALPHA,
            BETA,
            capacity=CAPACITY,
            gamma=GAMMA,
        )
        self.assertTrue(np.allclose(residuals, 0.0, atol=1e-10))
        self.assertEqual(
            equilibria["stability"].tolist(),
            ["stable", "unstable", "stable"],
        )
        self.assertEqual(
            np.sign(equilibria["derivative"]).tolist(),
            [-1.0, 1.0, -1.0],
        )

    def test_margin_threshold_identity(self) -> None:
        threshold = critical_threshold(
            ALPHA,
            BETA,
            capacity=CAPACITY,
            gamma=GAMMA,
        )
        margin = float(
            net_growth_margin(
                INITIAL_VALUE,
                ALPHA,
                BETA,
                capacity=CAPACITY,
                gamma=GAMMA,
            )
        )
        self.assertAlmostEqual(
            margin,
            ALPHA * (INITIAL_VALUE - threshold) / CAPACITY,
            places=12,
        )
        self.assertGreater(margin, 0.0)

    def test_nonhyperbolic_boundary_labels(self) -> None:
        global_boundary = equilibrium_table(
            ALPHA,
            GAMMA,
            capacity=CAPACITY,
            gamma=GAMMA,
        )
        high_boundary = equilibrium_table(
            ALPHA,
            GAMMA + ALPHA,
            capacity=CAPACITY,
            gamma=GAMMA,
        )
        self.assertEqual(
            global_boundary.iloc[0]["stability"],
            "nonhyperbolic",
        )
        self.assertEqual(
            global_boundary.iloc[1]["stability"],
            "not_interior",
        )
        self.assertEqual(
            high_boundary.iloc[2]["stability"],
            "nonhyperbolic",
        )
        self.assertEqual(
            high_boundary.iloc[1]["stability"],
            "not_interior",
        )

    def test_hybrid_shock_classification(self) -> None:
        times = np.arange(0.0, 366.0, 1.0)
        low_path, low_summary = simulate_hybrid_scenario(
            0.10,
            times,
            ALPHA,
            BETA,
            initial_value=INITIAL_VALUE,
            capacity=CAPACITY,
            gamma=GAMMA,
        )
        high_path, high_summary = simulate_hybrid_scenario(
            0.30,
            times,
            ALPHA,
            BETA,
            initial_value=INITIAL_VALUE,
            capacity=CAPACITY,
            gamma=GAMMA,
        )
        self.assertEqual(len(low_path), len(times))
        self.assertEqual(len(high_path), len(times))
        self.assertTrue(low_summary["post_shock_above_threshold"])
        self.assertFalse(high_summary["post_shock_above_threshold"])
        self.assertGreater(low_summary["day365_tons_per_day"], 7000.0)
        self.assertLess(high_summary["day365_tons_per_day"], 500.0)

    def test_output_schema(self) -> None:
        result_path = (
            OUTPUT_DIR / "results" / "problem3_results.json"
        )
        results = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(
            results["constant_model"]["regime"],
            "bistable",
        )
        self.assertEqual(
            len(results["hybrid_model"]["scenario_summary"]),
            3,
        )

        expectations = {
            "equilibria.csv": (
                {
                    "equilibrium",
                    "value_tons_per_day",
                    "derivative",
                    "stability",
                    "physical",
                },
                3,
            ),
            "hybrid_scenario_summary.csv": (
                {
                    "scenario",
                    "shock_fraction",
                    "post_shock_above_threshold",
                    "day365_tons_per_day",
                },
                3,
            ),
            "safety_boundaries.csv": (
                {"boundary", "value", "unit"},
                6,
            ),
        }
        for filename, (required_columns, expected_rows) in (
            expectations.items()
        ):
            with self.subTest(filename=filename):
                table = pd.read_csv(
                    OUTPUT_DIR / "tables" / filename
                )
                self.assertTrue(required_columns.issubset(table.columns))
                self.assertEqual(len(table), expected_rows)


if __name__ == "__main__":
    unittest.main()
