from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROBLEM_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "problem_a_timeseries.csv"
OUTPUT_DIR = PROBLEM_DIR / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
RESULTS_DIR = OUTPUT_DIR / "results"

X0 = 6314.0
K = 8011.0
GAMMA = 0.022


def logistic_rhs(
    time: float,
    state: np.ndarray,
    *,
    gamma: float = GAMMA,
    capacity: float = K,
) -> np.ndarray:
    """Problem 1 ODE: dx/dt = gamma*x*(1-x/K)."""
    del time
    x = float(state[0])
    return np.array([gamma * x * (1.0 - x / capacity)])


def logistic_solution(
    time: np.ndarray | float,
    *,
    initial_value: float = X0,
    capacity: float = K,
    gamma: float = GAMMA,
) -> np.ndarray:
    """Analytic solution of the Problem 1 logistic model."""
    time_array = np.asarray(time, dtype=float)
    ratio = (capacity - initial_value) / initial_value
    return capacity / (1.0 + ratio * np.exp(-gamma * time_array))


def growth_function(
    recycling: np.ndarray | float,
    *,
    gamma: float = GAMMA,
    capacity: float = K,
) -> np.ndarray:
    recycling_array = np.asarray(recycling, dtype=float)
    return gamma * recycling_array * (
        1.0 - recycling_array / capacity
    )


def time_to_capacity_fraction(
    fraction: float,
    *,
    initial_value: float = X0,
    capacity: float = K,
    gamma: float = GAMMA,
) -> float:
    """Time required for x(t) to reach fraction*K."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction必须位于(0,1)内。")
    target = fraction * capacity
    if target <= initial_value:
        return 0.0
    initial_ratio = (capacity - initial_value) / initial_value
    target_ratio = capacity / target - 1.0
    return float(-np.log(target_ratio / initial_ratio) / gamma)


def regression_metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    residual = predicted - observed
    sse = float(residual @ residual)
    return {
        "sse": sse,
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "mape_percent": float(
            np.mean(np.abs(residual / observed)) * 100.0
        ),
        "r_squared": float(
            1.0
            - sse
            / np.sum((observed - np.mean(observed)) ** 2)
        ),
    }


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "DengXian",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.dpi": 140,
            "savefig.dpi": 220,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
        }
    )


def save_curve_and_residual_plot(
    time: np.ndarray,
    observed: np.ndarray,
    predicted: np.ndarray,
) -> None:
    dense_time = np.linspace(0.0, 365.0, 800)
    dense_prediction = logistic_solution(dense_time)
    residual = predicted - observed

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9.2, 7.1),
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        constrained_layout=True,
    )

    ax = axes[0]
    ax.plot(
        dense_time,
        dense_prediction,
        color="#3366AA",
        linewidth=2.3,
        label="问题1 Logistic解析解",
    )
    ax.scatter(
        time,
        observed,
        s=43,
        color="#C44E52",
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
        label="实测回收量",
    )
    ax.axhline(
        K,
        color="#228833",
        linewidth=1.3,
        linestyle="--",
        label=r"最大回收量 $K=8011$",
    )
    ax.set_title("问题1：Logistic基准模型与实测数据")
    ax.set_ylabel("日均回收量（吨/天）")
    ax.set_xlim(0, 365)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.axhline(0.0, color="#666666", linewidth=1.0)
    ax.vlines(
        time[1:],
        0.0,
        residual[1:],
        color="#AA3377",
        linewidth=1.8,
    )
    ax.scatter(
        time[1:],
        residual[1:],
        s=32,
        color="#AA3377",
        zorder=3,
    )
    ax.set_xlabel("体系优化后的时间（天）")
    ax.set_ylabel("预测－实测\n（吨/天）")
    ax.set_xlim(0, 365)
    ax.set_title("8个动态观测点残差")

    fig.savefig(
        FIGURES_DIR / "problem1_curve_and_residuals.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def save_phase_line_plot() -> None:
    x_grid = np.linspace(0.0, K, 600)
    dxdt = growth_function(x_grid)

    fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    ax.plot(
        x_grid,
        dxdt,
        color="#3366AA",
        linewidth=2.3,
    )
    ax.axhline(0.0, color="#666666", linewidth=1.0)
    ax.scatter(
        [0.0, K],
        [0.0, 0.0],
        s=55,
        color=["#C44E52", "#228833"],
        zorder=3,
    )
    ax.annotate(
        r"$x=0$：不稳定",
        xy=(0.0, 0.0),
        xytext=(0.13 * K, 0.13 * np.max(dxdt)),
        arrowprops={"arrowstyle": "->", "color": "#C44E52"},
    )
    ax.annotate(
        r"$x=K$：渐近稳定",
        xy=(K, 0.0),
        xytext=(0.65 * K, 0.13 * np.max(dxdt)),
        arrowprops={"arrowstyle": "->", "color": "#228833"},
    )
    arrow_y = 0.035 * np.max(dxdt)
    for fraction in [0.25, 0.45, 0.65, 0.82]:
        start = fraction * K
        ax.annotate(
            "",
            xy=(start + 0.08 * K, arrow_y),
            xytext=(start, arrow_y),
            arrowprops={"arrowstyle": "->", "color": "#555555"},
        )
    ax.set_xlabel("日均回收量 x（吨/天）")
    ax.set_ylabel(r"变化速度 $\mathrm{d}x/\mathrm{d}t$（吨/天$^2$）")
    ax.set_title("问题1 Logistic模型的增长函数与相线方向")
    ax.set_xlim(-0.02 * K, 1.02 * K)
    fig.savefig(
        FIGURES_DIR / "problem1_growth_function_phase_line.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def self_check(
    time: np.ndarray,
    observed: np.ndarray,
    analytic: np.ndarray,
) -> dict[str, float | bool]:
    numerical = solve_ivp(
        logistic_rhs,
        (0.0, float(time[-1])),
        [X0],
        t_eval=time,
        rtol=1e-11,
        atol=1e-9,
    )
    if not numerical.success:
        raise RuntimeError(numerical.message)
    maximum_difference = float(
        np.max(np.abs(numerical.y[0] - analytic))
    )

    dense_time = np.linspace(0.0, 365.0, 3000)
    dense_prediction = logistic_solution(dense_time)
    checks = {
        "analytic_initial_condition_exact": bool(
            np.isclose(analytic[0], X0, rtol=0.0, atol=1e-10)
        ),
        "analytic_numeric_max_abs_difference": maximum_difference,
        "analytic_numeric_match": bool(maximum_difference < 1e-4),
        "trajectory_monotone_increasing": bool(
            np.all(np.diff(dense_prediction) > 0.0)
        ),
        "trajectory_within_0_and_K": bool(
            np.all((dense_prediction > 0.0) & (dense_prediction < K))
        ),
        "all_dynamic_residuals_positive": bool(
            np.all((analytic - observed)[1:] > 0.0)
        ),
    }
    if not all(
        value
        for key, value in checks.items()
        if key != "analytic_numeric_max_abs_difference"
    ):
        raise AssertionError(f"问题1自检失败：{checks}")
    return checks


def main() -> None:
    for directory in [OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, RESULTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    data = pd.read_csv(DATA_PATH)
    time = data["time_days"].to_numpy(dtype=float)
    observed = data["recycling_tons_per_day"].to_numpy(dtype=float)
    predicted = logistic_solution(time)
    residual = predicted - observed

    all_metrics = regression_metrics(observed, predicted)
    dynamic_metrics = regression_metrics(observed[1:], predicted[1:])
    checks = self_check(time, observed, predicted)

    prediction_table = pd.DataFrame(
        {
            "time_days": time,
            "observed_tons_per_day": observed,
            "logistic_prediction_tons_per_day": predicted,
            "residual_prediction_minus_observed": residual,
        }
    )
    prediction_table.to_csv(
        TABLES_DIR / "problem1_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    results = {
        "model": {
            "equation": "dx/dt = gamma*x*(1-x/K)",
            "analytic_solution": (
                "x(t)=K/[1+((K-x0)/x0)*exp(-gamma*t)]"
            ),
            "initial_value_x0_tons_per_day": X0,
            "capacity_K_tons_per_day": K,
            "gamma_per_day": GAMMA,
        },
        "equilibria": {
            "x_equals_0": "unstable",
            "x_equals_K": "asymptotically stable",
        },
        "properties": {
            "inflection_level_K_over_2": K / 2.0,
            "initial_fraction_x0_over_K": X0 / K,
            "initial_growth_tons_per_day2": float(
                growth_function(X0)
            ),
            "time_to_95_percent_K_days": time_to_capacity_fraction(0.95),
            "time_to_99_percent_K_days": time_to_capacity_fraction(0.99),
            "limit_as_t_to_infinity": K,
        },
        "metrics_all_9_points": all_metrics,
        "metrics_dynamic_8_points": dynamic_metrics,
        "self_checks": checks,
    }
    (RESULTS_DIR / "problem1_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_curve_and_residual_plot(time, observed, predicted)
    save_phase_line_plot()

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
