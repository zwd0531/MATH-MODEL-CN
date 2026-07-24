from __future__ import annotations

import unittest

import numpy as np

from problems.problem1.problem1_model import K, X0, logistic_solution


class Problem1Tests(unittest.TestCase):
    def test_initial_condition(self) -> None:
        self.assertAlmostEqual(float(logistic_solution(0.0)), X0, places=8)

    def test_monotone_and_bounded(self) -> None:
        time = np.linspace(0.0, 365.0, 1000)
        prediction = logistic_solution(time)
        self.assertTrue(np.all(np.diff(prediction) > 0.0))
        self.assertTrue(np.all(prediction < K))


if __name__ == "__main__":
    unittest.main()
