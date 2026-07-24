from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from problems.problem4.problem4_model import (
    OUTPUT_DIR,
    build_sensitivity_ranking,
    local_elasticities,
    one_factor_perturbations,
)


PARAMETERS = {
    "gamma": 0.022,
    "alpha": 0.04567180551755531,
    "beta": 0.051526142980401056,
    "K": 8011.0,
}
INITIAL_VALUE = 6314.0


class Problem4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.baseline, cls.perturbations = (
            one_factor_perturbations(
                PARAMETERS,
                initial_value=INITIAL_VALUE,
            )
        )
        cls.elasticities = local_elasticities(
            PARAMETERS,
            cls.baseline,
            initial_value=INITIAL_VALUE,
        )
        cls.ranking = build_sensitivity_ranking(
            cls.elasticities,
            cls.perturbations,
        )

    def test_baseline_regression(self) -> None:
        self.assertAlmostEqual(
            float(
                self.baseline[
                    "critical_threshold_tons_per_day"
                ]
            ),
            5178.992350654367,
            places=8,
        )
        self.assertAlmostEqual(
            float(
                self.baseline[
                    "forecast_day365_tons_per_day"
                ]
            ),
            7994.2302837,
            delta=1e-5,
        )
        self.assertEqual(self.baseline["regime"], "bistable")
        self.assertTrue(self.baseline["current_state_safe"])

    def test_table_c_has_eight_single_factor_cases(self) -> None:
        self.assertEqual(len(self.perturbations), 8)
        counts = self.perturbations.groupby(
            "parameter"
        ).size()
        self.assertTrue((counts == 2).all())
        self.assertEqual(
            set(
                self.perturbations[
                    "perturbation_percent"
                ].tolist()
            ),
            {-10.0, 10.0},
        )

    def test_local_elasticity_formulas(self) -> None:
        pivot = self.elasticities.pivot(
            index="parameter",
            columns="metric",
            values="normalized_sensitivity",
        )
        self.assertAlmostEqual(
            float(
                pivot.loc[
                    "K",
                    "stable_equilibrium_K_tons_per_day",
                ]
            ),
            1.0,
            places=12,
        )
        self.assertAlmostEqual(
            float(
                pivot.loc[
                    "alpha",
                    "critical_threshold_tons_per_day",
                ]
            ),
            -1.0,
            places=12,
        )
        self.assertAlmostEqual(
            float(
                pivot.loc[
                    "beta",
                    "recovery_rate_mu_per_day",
                ]
            ),
            -3.1913303564861195,
            places=10,
        )
        self.assertAlmostEqual(
            float(
                pivot.loc[
                    "beta",
                    "recovery_time_days",
                ]
            ),
            3.1913303564861195,
            places=10,
        )

    def test_safety_order_and_no_boundary_crossing(self) -> None:
        adverse_beta = self.perturbations[
            self.perturbations["case_id"] == "beta_plus_10pct"
        ].iloc[0]
        self.assertAlmostEqual(
            float(
                adverse_beta[
                    "current_quantity_margin_tons_per_day"
                ]
            ),
            231.2204512,
            delta=1e-5,
        )
        self.assertEqual(
            adverse_beta[
                "current_quantity_margin_tons_per_day"
            ],
            self.perturbations[
                "current_quantity_margin_tons_per_day"
            ].min(),
        )
        self.assertFalse(
            bool(
                self.perturbations[
                    [
                        "high_stability_boundary_crossed",
                        "current_safety_boundary_crossed",
                    ]
                ]
                .to_numpy(dtype=bool)
                .any()
            )
        )

    def test_ranking_regression(self) -> None:
        grades = self.ranking.set_index("parameter")[
            "sensitivity_grade"
        ].to_dict()
        self.assertEqual(
            grades,
            {
                "beta": "A",
                "alpha": "A",
                "gamma": "B",
                "K": "B",
            },
        )

    def test_output_schema(self) -> None:
        result_path = (
            OUTPUT_DIR / "results" / "problem4_results.json"
        )
        results = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(
            results["bootstrap_uncertainty"]["replicates"],
            600,
        )
        self.assertEqual(
            len(results["one_factor_perturbations"]),
            8,
        )

        expectations = {
            "one_factor_perturbations.csv": (
                {
                    "parameter",
                    "perturbation_percent",
                    "critical_threshold_tons_per_day",
                    "recovery_time_days",
                    "forecast_day365_tons_per_day",
                    "current_quantity_margin_tons_per_day",
                },
                8,
            ),
            "local_elasticities.csv": (
                {
                    "parameter",
                    "metric",
                    "normalized_sensitivity",
                    "method",
                },
                28,
            ),
            "sensitivity_ranking.csv": (
                {
                    "parameter",
                    "composite_score_max_abs_elasticity",
                    "sensitivity_grade",
                },
                4,
            ),
            "bootstrap_metric_intervals.csv": (
                {
                    "metric",
                    "lower_2_5_percent",
                    "upper_97_5_percent",
                    "method",
                },
                7,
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
