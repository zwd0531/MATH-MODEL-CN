"""问题4：参数灵敏度、联合不确定性与管理决策。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from problems.problem3.problem3_model import classify_regime


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROBLEM_DIR = Path(__file__).resolve().parent
PROBLEM2_OUTPUT = PROJECT_ROOT / "problems" / "problem2" / "output"
PROBLEM3_OUTPUT = PROJECT_ROOT / "problems" / "problem3" / "output"
PROBLEM2_RESULT = (
    PROBLEM2_OUTPUT / "results" / "problem2_results.json"
)
PROBLEM3_RESULT = (
    PROBLEM3_OUTPUT / "results" / "problem3_results.json"
)
BOOTSTRAP_INPUT = (
    PROBLEM2_OUTPUT / "results" / "wild_bootstrap_samples.csv"
)
OUTPUT_DIR = PROBLEM_DIR / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
RESULTS_DIR = OUTPUT_DIR / "results"

PERTURBATION_FACTORS = (0.9, 1.1)
PARAMETERS = ("gamma", "alpha", "beta", "K")
PARAMETER_SYMBOLS = {
    "gamma": "γ",
    "alpha": "α",
    "beta": "β",
    "K": "K",
}
PARAMETER_LABELS = {
    "gamma": "固有增长率 γ",
    "alpha": "促进系数 α",
    "beta": "抑制系数 β",
    "K": "饱和总量 K",
}
METRIC_LABELS = {
    "stable_equilibrium_K_tons_per_day": "稳定平衡量 K",
    "critical_threshold_tons_per_day": "失稳阈值 $x_c$",
    "recovery_rate_mu_per_day": "恢复速率 $\\mu$",
    "recovery_time_days": "恢复时间 $T_r$",
    "forecast_day365_tons_per_day": "第365天预测量",
    "current_net_margin_per_day": "净增长裕度 M",
    "current_quantity_margin_tons_per_day": "数量裕度 D",
    "current_critical_shock_fraction": "当前临界冲击比例",
}
MAIN_RANKING_METRICS = (
    "stable_equilibrium_K_tons_per_day",
    "critical_threshold_tons_per_day",
    "recovery_rate_mu_per_day",
    "recovery_time_days",
    "forecast_day365_tons_per_day",
)


def configure_plot_style() -> None:
    """统一中文字体、网格和图片清晰度。"""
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
            "grid.alpha": 0.20,
        }
    )


def load_frozen_inputs() -> tuple[dict, dict, pd.DataFrame]:
    """读取问题2、问题3冻结结果和联合bootstrap样本。"""
    problem2 = json.loads(PROBLEM2_RESULT.read_text(encoding="utf-8"))
    problem3 = json.loads(PROBLEM3_RESULT.read_text(encoding="utf-8"))
    bootstrap = pd.read_csv(BOOTSTRAP_INPUT)
    return problem2, problem3, bootstrap


def forecast_state(
    initial_value: float,
    horizon_days: float,
    *,
    gamma: float,
    alpha: float,
    beta: float,
    capacity: float,
) -> float:
    """数值求解常参数模型并返回指定时刻的回收量。"""

    def rhs(_: float, state: np.ndarray) -> np.ndarray:
        x = state[0]
        return np.array(
            [
                x
                * (1.0 - x / capacity)
                * (gamma + alpha * x / capacity - beta)
            ]
        )

    solution = solve_ivp(
        rhs,
        (0.0, horizon_days),
        [initial_value],
        t_eval=[horizon_days],
        rtol=2e-10,
        atol=1e-8,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return float(solution.y[0, -1])


def evaluate_metrics(
    parameters: dict[str, float],
    *,
    initial_value: float,
    horizon_days: float = 365.0,
) -> dict[str, float | bool | str]:
    """计算平衡点、恢复能力、预测值和当前安全裕度。"""
    gamma = float(parameters["gamma"])
    alpha = float(parameters["alpha"])
    beta = float(parameters["beta"])
    capacity = float(parameters["K"])
    if min(gamma, alpha, beta, capacity, initial_value) <= 0.0:
        raise ValueError("灵敏度分析中的参数和初值必须为正。")

    threshold = capacity * (beta - gamma) / alpha
    recovery_rate = gamma + alpha - beta
    recovery_time = (
        1.0 / recovery_rate
        if recovery_rate > 0.0
        else float("inf")
    )
    net_margin = (
        gamma + alpha * initial_value / capacity - beta
    )
    quantity_margin = initial_value - threshold
    forecast = forecast_state(
        initial_value,
        horizon_days,
        gamma=gamma,
        alpha=alpha,
        beta=beta,
        capacity=capacity,
    )
    regime = classify_regime(alpha, beta, gamma)
    return {
        "stable_equilibrium_K_tons_per_day": capacity,
        "critical_threshold_tons_per_day": threshold,
        "recovery_rate_mu_per_day": recovery_rate,
        "recovery_time_days": recovery_time,
        "forecast_day365_tons_per_day": forecast,
        "current_net_margin_per_day": net_margin,
        "current_quantity_margin_tons_per_day": quantity_margin,
        "current_critical_shock_fraction": (
            quantity_margin / initial_value
        ),
        "regime": regime,
        "global_robust": bool(beta <= gamma),
        "high_equilibrium_stable": bool(recovery_rate > 0.0),
        "current_state_safe": bool(net_margin > 0.0),
    }


def validate_upstream_consistency(
    baseline: dict[str, float | bool | str],
    problem3: dict,
) -> None:
    """确认问题4基准指标与问题3冻结结果一致。"""
    safety = problem3["safety_boundaries"]
    checks = (
        (
            float(baseline["critical_threshold_tons_per_day"]),
            float(safety["critical_threshold_tons_per_day"]),
        ),
        (
            float(baseline["current_net_margin_per_day"]),
            float(safety["current_net_margin"]),
        ),
        (
            float(baseline["current_quantity_margin_tons_per_day"]),
            float(safety["current_quantity_margin_tons_per_day"]),
        ),
    )
    if any(not np.isclose(left, right) for left, right in checks):
        raise RuntimeError("问题4基准值与问题3冻结结果不一致。")


def one_factor_perturbations(
    parameters: dict[str, float],
    *,
    initial_value: float,
) -> tuple[dict[str, float | bool | str], pd.DataFrame]:
    """按表(c)逐个施加正负10%扰动。"""
    baseline = evaluate_metrics(
        parameters,
        initial_value=initial_value,
    )
    records: list[dict[str, object]] = []
    for parameter in PARAMETERS:
        for factor in PERTURBATION_FACTORS:
            perturbed = parameters.copy()
            perturbed[parameter] *= factor
            metrics = evaluate_metrics(
                perturbed,
                initial_value=initial_value,
            )
            direction = "decrease" if factor < 1.0 else "increase"
            record: dict[str, object] = {
                "case_id": (
                    f"{parameter}_{'minus' if factor < 1.0 else 'plus'}_10pct"
                ),
                "parameter": parameter,
                "parameter_symbol": PARAMETER_SYMBOLS[parameter],
                "direction": direction,
                "perturbation_percent": round(
                    (factor - 1.0) * 100.0,
                    10,
                ),
                "factor": factor,
                "base_parameter_value": parameters[parameter],
                "perturbed_parameter_value": perturbed[parameter],
                **metrics,
                "regime_changed_from_baseline": bool(
                    metrics["regime"] != baseline["regime"]
                ),
                "high_stability_boundary_crossed": bool(
                    metrics["high_equilibrium_stable"]
                    != baseline["high_equilibrium_stable"]
                ),
                "current_safety_boundary_crossed": bool(
                    metrics["current_state_safe"]
                    != baseline["current_state_safe"]
                ),
            }
            for metric in (
                *MAIN_RANKING_METRICS,
                "current_net_margin_per_day",
                "current_quantity_margin_tons_per_day",
            ):
                base_value = float(baseline[metric])
                record[
                    f"relative_change_{metric}_percent"
                ] = (
                    (float(metrics[metric]) / base_value - 1.0)
                    * 100.0
                )
            records.append(record)
    return baseline, pd.DataFrame(records)


def local_elasticities(
    parameters: dict[str, float],
    baseline: dict[str, float | bool | str],
    *,
    initial_value: float,
    relative_step: float = 1e-4,
) -> pd.DataFrame:
    """计算解析局部弹性，并数值计算第365天预测弹性。"""
    gamma = parameters["gamma"]
    alpha = parameters["alpha"]
    beta = parameters["beta"]
    capacity = parameters["K"]
    threshold = float(baseline["critical_threshold_tons_per_day"])
    recovery_rate = float(baseline["recovery_rate_mu_per_day"])
    quantity_margin = float(
        baseline["current_quantity_margin_tons_per_day"]
    )
    net_margin = float(baseline["current_net_margin_per_day"])

    analytic = {
        "stable_equilibrium_K_tons_per_day": {
            "gamma": 0.0,
            "alpha": 0.0,
            "beta": 0.0,
            "K": 1.0,
        },
        "critical_threshold_tons_per_day": {
            "gamma": -gamma / (beta - gamma),
            "alpha": -1.0,
            "beta": beta / (beta - gamma),
            "K": 1.0,
        },
        "recovery_rate_mu_per_day": {
            "gamma": gamma / recovery_rate,
            "alpha": alpha / recovery_rate,
            "beta": -beta / recovery_rate,
            "K": 0.0,
        },
        "recovery_time_days": {
            "gamma": -gamma / recovery_rate,
            "alpha": -alpha / recovery_rate,
            "beta": beta / recovery_rate,
            "K": 0.0,
        },
        "current_net_margin_per_day": {
            "gamma": gamma / net_margin,
            "alpha": (
                alpha * initial_value / capacity / net_margin
            ),
            "beta": -beta / net_margin,
            "K": (
                -alpha * initial_value / capacity / net_margin
            ),
        },
        "current_quantity_margin_tons_per_day": {
            "gamma": (
                gamma * capacity / alpha / quantity_margin
            ),
            "alpha": threshold / quantity_margin,
            "beta": (
                -beta * capacity / alpha / quantity_margin
            ),
            "K": -threshold / quantity_margin,
        },
    }

    forecast_elasticity: dict[str, float] = {}
    baseline_forecast = float(
        baseline["forecast_day365_tons_per_day"]
    )
    for parameter in PARAMETERS:
        lower = parameters.copy()
        upper = parameters.copy()
        lower[parameter] *= 1.0 - relative_step
        upper[parameter] *= 1.0 + relative_step
        lower_forecast = float(
            evaluate_metrics(
                lower,
                initial_value=initial_value,
            )["forecast_day365_tons_per_day"]
        )
        upper_forecast = float(
            evaluate_metrics(
                upper,
                initial_value=initial_value,
            )["forecast_day365_tons_per_day"]
        )
        forecast_elasticity[parameter] = (
            (upper_forecast - lower_forecast)
            / (2.0 * relative_step * baseline_forecast)
        )
    analytic[
        "forecast_day365_tons_per_day"
    ] = forecast_elasticity

    records = []
    for metric, values in analytic.items():
        for parameter, elasticity in values.items():
            records.append(
                {
                    "parameter": parameter,
                    "parameter_symbol": (
                        PARAMETER_SYMBOLS[parameter]
                    ),
                    "metric": metric,
                    "metric_label": METRIC_LABELS[metric],
                    "normalized_sensitivity": elasticity,
                    "absolute_sensitivity": abs(elasticity),
                    "method": (
                        "central_finite_difference"
                        if metric
                        == "forecast_day365_tons_per_day"
                        else "analytic"
                    ),
                }
            )
    return pd.DataFrame(records)


def build_sensitivity_ranking(
    elasticities: pd.DataFrame,
    perturbations: pd.DataFrame,
) -> pd.DataFrame:
    """按多个主指标的最大绝对弹性给出综合敏感等级。"""
    records = []
    for parameter in PARAMETERS:
        subset = elasticities[
            (elasticities["parameter"] == parameter)
            & elasticities["metric"].isin(MAIN_RANKING_METRICS)
        ]
        dominant_index = subset["absolute_sensitivity"].idxmax()
        dominant = subset.loc[dominant_index]
        score = float(dominant["absolute_sensitivity"])
        cases = perturbations[
            perturbations["parameter"] == parameter
        ]
        boundary_crossed = bool(
            cases[
                [
                    "high_stability_boundary_crossed",
                    "current_safety_boundary_crossed",
                ]
            ]
            .to_numpy(dtype=bool)
            .any()
        )
        if score >= 2.0 or boundary_crossed:
            grade = "A"
            grade_label = "高敏感"
        elif score >= 1.0:
            grade = "B"
            grade_label = "中敏感"
        else:
            grade = "C"
            grade_label = "低敏感"

        records.append(
            {
                "parameter": parameter,
                "parameter_symbol": PARAMETER_SYMBOLS[parameter],
                "parameter_label": PARAMETER_LABELS[parameter],
                "composite_score_max_abs_elasticity": score,
                "dominant_metric": dominant["metric"],
                "dominant_metric_label": dominant["metric_label"],
                "sensitivity_grade": grade,
                "grade_label": grade_label,
                "minimum_quantity_margin_under_10pct": float(
                    cases[
                        "current_quantity_margin_tons_per_day"
                    ].min()
                ),
                "minimum_critical_shock_fraction_under_10pct": float(
                    cases["current_critical_shock_fraction"].min()
                ),
                "any_boundary_crossed_under_10pct": boundary_crossed,
            }
        )
    return (
        pd.DataFrame(records)
        .sort_values(
            "composite_score_max_abs_elasticity",
            ascending=False,
        )
        .reset_index(drop=True)
    )


def forecast_bootstrap_ensemble(
    alpha: np.ndarray,
    beta: np.ndarray,
    *,
    initial_value: float,
    capacity: float,
    gamma: float,
    horizon_days: float = 365.0,
) -> np.ndarray:
    """一次积分联合传播全部bootstrap参数样本。"""
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)
    if alpha.shape != beta.shape:
        raise ValueError("alpha与beta样本形状必须一致。")

    def rhs(_: float, state: np.ndarray) -> np.ndarray:
        return (
            state
            * (1.0 - state / capacity)
            * (gamma + alpha * state / capacity - beta)
        )

    solution = solve_ivp(
        rhs,
        (0.0, horizon_days),
        np.full(alpha.shape, initial_value, dtype=float),
        t_eval=[horizon_days],
        rtol=2e-9,
        atol=1e-7,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y[:, -1]


def propagate_bootstrap(
    bootstrap: pd.DataFrame,
    *,
    initial_value: float,
    capacity: float,
    gamma: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """传播问题2联合wild bootstrap样本至问题4指标。"""
    alpha = bootstrap["alpha"].to_numpy(dtype=float)
    beta = bootstrap["beta"].to_numpy(dtype=float)
    recovery_rate = gamma + alpha - beta
    threshold = capacity * (beta - gamma) / alpha
    quantity_margin = initial_value - threshold
    net_margin = (
        gamma + alpha * initial_value / capacity - beta
    )
    forecast = forecast_bootstrap_ensemble(
        alpha,
        beta,
        initial_value=initial_value,
        capacity=capacity,
        gamma=gamma,
    )
    samples = pd.DataFrame(
        {
            "replicate": bootstrap["replicate"].to_numpy(),
            "alpha": alpha,
            "beta": beta,
            "critical_threshold_tons_per_day": threshold,
            "recovery_rate_mu_per_day": recovery_rate,
            "recovery_time_days": np.where(
                recovery_rate > 0.0,
                1.0 / recovery_rate,
                np.nan,
            ),
            "forecast_day365_tons_per_day": forecast,
            "current_net_margin_per_day": net_margin,
            "current_quantity_margin_tons_per_day": quantity_margin,
            "current_critical_shock_fraction": (
                quantity_margin / initial_value
            ),
            "global_robust": beta <= gamma,
            "high_equilibrium_stable": recovery_rate > 0.0,
            "current_state_safe": net_margin > 0.0,
        }
    )

    interval_records = []
    interval_metrics = (
        "critical_threshold_tons_per_day",
        "recovery_rate_mu_per_day",
        "recovery_time_days",
        "forecast_day365_tons_per_day",
        "current_net_margin_per_day",
        "current_quantity_margin_tons_per_day",
        "current_critical_shock_fraction",
    )
    for metric in interval_metrics:
        values = samples[metric].dropna().to_numpy(dtype=float)
        lower, median, upper = np.quantile(
            values,
            [0.025, 0.5, 0.975],
        )
        interval_records.append(
            {
                "metric": metric,
                "metric_label": METRIC_LABELS.get(metric, metric),
                "lower_2_5_percent": lower,
                "median_50_percent": median,
                "upper_97_5_percent": upper,
                "method": (
                    "joint_wild_bootstrap_small_sample_approximate"
                ),
            }
        )
    return samples, pd.DataFrame(interval_records)


def save_elasticity_heatmap(elasticities: pd.DataFrame) -> None:
    """绘制五个主指标的局部归一化灵敏度热图。"""
    subset = elasticities[
        elasticities["metric"].isin(MAIN_RANKING_METRICS)
    ]
    matrix = (
        subset.pivot(
            index="parameter",
            columns="metric",
            values="normalized_sensitivity",
        )
        .reindex(index=PARAMETERS, columns=MAIN_RANKING_METRICS)
        .to_numpy(dtype=float)
    )
    limit = float(np.max(np.abs(matrix)))
    fig, ax = plt.subplots(figsize=(12.0, 5.4))
    image = ax.imshow(
        matrix,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )
    ax.set_xticks(
        range(len(MAIN_RANKING_METRICS)),
        [
            METRIC_LABELS[metric]
            for metric in MAIN_RANKING_METRICS
        ],
        rotation=18,
        ha="right",
    )
    ax.set_yticks(
        range(len(PARAMETERS)),
        [PARAMETER_LABELS[p] for p in PARAMETERS],
    )
    ax.grid(False)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            text_color = (
                "white" if abs(value) > 0.58 * limit else "black"
            )
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
            )
    ax.set_title("局部归一化灵敏度（符号表示影响方向）")
    colorbar = fig.colorbar(image, ax=ax, shrink=0.86)
    colorbar.set_label("归一化灵敏度")
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "local_elasticity_heatmap.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def save_perturbation_plot(
    perturbations: pd.DataFrame,
) -> None:
    """绘制表(c)正负10%扰动后的相对变化。"""
    metrics = (
        "critical_threshold_tons_per_day",
        "recovery_time_days",
        "forecast_day365_tons_per_day",
        "stable_equilibrium_K_tons_per_day",
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13.2, 8.2),
        sharex=True,
    )
    x = np.arange(len(PARAMETERS), dtype=float)
    width = 0.34
    for ax, metric in zip(axes.flat, metrics):
        lower = (
            perturbations[
                perturbations["direction"] == "decrease"
            ]
            .set_index("parameter")
            .reindex(PARAMETERS)[
                f"relative_change_{metric}_percent"
            ]
            .to_numpy(dtype=float)
        )
        upper = (
            perturbations[
                perturbations["direction"] == "increase"
            ]
            .set_index("parameter")
            .reindex(PARAMETERS)[
                f"relative_change_{metric}_percent"
            ]
            .to_numpy(dtype=float)
        )
        ax.bar(
            x - width / 2,
            lower,
            width,
            label="参数 -10%",
            color="#4C78A8",
        )
        ax.bar(
            x + width / 2,
            upper,
            width,
            label="参数 +10%",
            color="#E45756",
        )
        ax.axhline(0.0, color="#333333", linewidth=0.9)
        ax.set_title(METRIC_LABELS[metric])
        ax.set_ylabel("相对基准变化（%）")
        ax.set_xticks(
            x,
            [PARAMETER_SYMBOLS[p] for p in PARAMETERS],
        )
    axes[0, 0].legend(frameon=False)
    fig.suptitle("表(c)单因素正负10%扰动结果", fontsize=15)
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "one_factor_perturbations.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def save_safety_margin_plot(
    perturbations: pd.DataFrame,
    baseline: dict[str, float | bool | str],
) -> None:
    """比较各扰动下的当前数量裕度和净增长裕度。"""
    ordered = perturbations.copy()
    ordered["order"] = (
        ordered["parameter"].map(
            {name: index for index, name in enumerate(PARAMETERS)}
        )
        * 2
        + (ordered["direction"] == "increase").astype(int)
    )
    ordered = ordered.sort_values("order")
    labels = [
        f"{PARAMETER_SYMBOLS[row.parameter]} "
        f"{'-10%' if row.direction == 'decrease' else '+10%'}"
        for row in ordered.itertuples()
    ]
    y = np.arange(len(ordered), dtype=float)
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(13.0, 6.4),
        sharey=True,
    )
    plot_specs = (
        (
            "current_quantity_margin_tons_per_day",
            "数量裕度 D（吨/天）",
        ),
        (
            "current_net_margin_per_day",
            "净增长裕度 M（天$^{-1}$）",
        ),
    )
    for ax, (metric, xlabel) in zip(axes, plot_specs):
        values = ordered[metric].to_numpy(dtype=float)
        colors = np.where(
            values <= 0.0,
            "#D62728",
            np.where(
                values
                < 0.5 * float(baseline[metric]),
                "#F2A541",
                "#2A9D8F",
            ),
        )
        ax.barh(y, values, color=colors)
        ax.axvline(
            float(baseline[metric]),
            color="#4C78A8",
            linestyle="--",
            linewidth=1.5,
            label="基准值",
        )
        ax.axvline(0.0, color="#333333", linewidth=0.9)
        ax.set_xlabel(xlabel)
        ax.legend(frameon=False)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    figure.suptitle("正负10%扰动下的当前运行安全裕度")
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "safety_margin_changes.png",
        bbox_inches="tight",
    )
    plt.close(figure)


def save_bootstrap_uncertainty_plot(
    samples: pd.DataFrame,
    baseline: dict[str, float | bool | str],
) -> None:
    """绘制联合bootstrap传播后的关键指标分布。"""
    specs = (
        (
            "critical_threshold_tons_per_day",
            "临界阈值 $x_c$（吨/天）",
        ),
        (
            "recovery_time_days",
            "局部恢复时间 $T_r$（天）",
        ),
        (
            "forecast_day365_tons_per_day",
            "第365天预测量（吨/天）",
        ),
    )
    figure, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))
    for ax, (metric, xlabel) in zip(axes, specs):
        values = samples[metric].dropna().to_numpy(dtype=float)
        ax.hist(
            values,
            bins=28,
            color="#4C78A8",
            alpha=0.82,
            edgecolor="white",
        )
        lower, upper = np.quantile(values, [0.025, 0.975])
        ax.axvspan(
            lower,
            upper,
            color="#F2CF5B",
            alpha=0.22,
            label="小样本近似95%区间",
        )
        ax.axvline(
            float(baseline[metric]),
            color="#D62728",
            linestyle="--",
            linewidth=1.5,
            label="点估计",
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("频数")
    axes[0].legend(frameon=False, fontsize=9)
    figure.suptitle("问题2联合 wild bootstrap 的指标不确定性传播")
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "bootstrap_metric_uncertainty.png",
        bbox_inches="tight",
    )
    plt.close(figure)


def management_actions_table() -> pd.DataFrame:
    """把参数方向映射为可执行措施和监测量。"""
    return pd.DataFrame(
        [
            {
                "parameter": "beta",
                "preferred_direction": "decrease",
                "management_levers": (
                    "缩短满溢和清运延迟；提高设备在线率；建立故障闭环"
                ),
                "monitoring_indicators": (
                    "满溢时长、平均清运延迟、设备故障率"
                ),
                "caution": (
                    "与alpha高度相关，当前数据不能单独识别因果收益"
                ),
            },
            {
                "parameter": "alpha",
                "preferred_direction": "increase",
                "management_levers": (
                    "优化站点覆盖；改善适老化设计；积分激励与社区宣传"
                ),
                "monitoring_indicators": (
                    "站点覆盖率、活跃参与率、单点投递频次"
                ),
                "caution": (
                    "应结合成本和外部运营指标评估真实可控性"
                ),
            },
            {
                "parameter": "gamma",
                "preferred_direction": "increase",
                "management_levers": (
                    "持续分类教育；制度化运营；稳定例行政策推动"
                ),
                "monitoring_indicators": (
                    "居民留存率、基础参与率、长期自然增长趋势"
                ),
                "caution": "短期内通常难以快速改变",
            },
            {
                "parameter": "K",
                "preferred_direction": "increase_conditionally",
                "management_levers": (
                    "按需求扩充箱体、站点、中转和清运能力"
                ),
                "monitoring_indicators": (
                    "容量利用率、峰值处理能力、中转负荷"
                ),
                "caution": (
                    "扩容会同步提高绝对阈值，必须配合改善alpha和beta"
                ),
            },
        ]
    )


def write_report(results: dict) -> None:
    """生成便于复核的第四问自动报告。"""
    base = results["baseline"]
    intervals = {
        row["metric"]: row
        for row in results["bootstrap_uncertainty"][
            "metric_intervals"
        ]
    }
    ranking_rows = results["sensitivity_ranking"]
    ranking_text = "\n".join(
        (
            f"- {row['parameter_symbol']}："
            f"{row['sensitivity_grade']}级（{row['grade_label']}），"
            f"综合分值 {row['composite_score_max_abs_elasticity']:.3f}；"
        )
        for row in ranking_rows
    )
    threshold_interval = intervals[
        "critical_threshold_tons_per_day"
    ]
    recovery_interval = intervals["recovery_time_days"]
    forecast_interval = intervals[
        "forecast_day365_tons_per_day"
    ]
    report = f"""# A题问题4执行报告：灵敏度与管理决策

## 1. 基准状态

- 稳定高回收平衡量：{base['stable_equilibrium_K_tons_per_day']:.1f} 吨/天；
- 临界阈值：{base['critical_threshold_tons_per_day']:.1f} 吨/天；
- 恢复速率：{base['recovery_rate_mu_per_day']:.6f} 天^{-1}；
- 局部恢复时间：{base['recovery_time_days']:.2f} 天；
- 第365天模型预测：{base['forecast_day365_tons_per_day']:.2f} 吨/天；
- 当前数量裕度：{base['current_quantity_margin_tons_per_day']:.1f} 吨/天。

## 2. 综合敏感等级

综合分值取五个主指标局部绝对弹性的最大值：

{ranking_text}

该等级依赖所考察的输出。若只看最终稳定回收量，K最敏感；
若看恢复速度和阈值，alpha、beta更关键。

## 3. 联合不确定性传播

按问题2的联合 wild bootstrap 样本，得到小样本近似95%区间：

- 临界阈值：[{threshold_interval['lower_2_5_percent']:.1f},
  {threshold_interval['upper_97_5_percent']:.1f}] 吨/天；
- 恢复时间：[{recovery_interval['lower_2_5_percent']:.2f},
  {recovery_interval['upper_97_5_percent']:.2f}] 天；
- 第365天预测：[{forecast_interval['lower_2_5_percent']:.2f},
  {forecast_interval['upper_97_5_percent']:.2f}] 吨/天。

这些结果基于8个有效动态观测点，只能视为小样本近似。

## 4. 决策结论

优先控制beta和alpha：通过缩短满溢与清运延迟、提高设备在线率降低beta，
并通过站点覆盖、适老化和参与激励提高alpha。gamma适合长期制度化改善。
扩容K能提高最终容量，但也会同比抬高绝对临界阈值，不能替代促进机制和运维改善。
由于alpha与beta拟合高度相关，措施优先级还必须结合成本、可控性和独立运营指标。
"""
    (OUTPUT_DIR / "report.md").write_text(
        report,
        encoding="utf-8",
    )


def json_default(value: object) -> object:
    """把numpy标量转换为JSON原生类型。"""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"无法序列化类型：{type(value)!r}")


def main() -> None:
    """运行问题4完整分析并保存结果。"""
    for directory in [OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, RESULTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    problem2, problem3, bootstrap = load_frozen_inputs()
    fixed = problem2["fixed_parameters"]
    estimates = problem2["m3_estimates"]
    initial_value = float(fixed["x0"])
    parameters = {
        "gamma": float(fixed["gamma"]),
        "alpha": float(estimates["alpha"]),
        "beta": float(estimates["beta"]),
        "K": float(fixed["K"]),
    }

    baseline, perturbations = one_factor_perturbations(
        parameters,
        initial_value=initial_value,
    )
    validate_upstream_consistency(baseline, problem3)
    elasticities = local_elasticities(
        parameters,
        baseline,
        initial_value=initial_value,
    )
    ranking = build_sensitivity_ranking(
        elasticities,
        perturbations,
    )
    bootstrap_samples, bootstrap_intervals = propagate_bootstrap(
        bootstrap,
        initial_value=initial_value,
        capacity=parameters["K"],
        gamma=parameters["gamma"],
    )
    actions = management_actions_table()

    perturbations.to_csv(
        TABLES_DIR / "one_factor_perturbations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    elasticities.to_csv(
        TABLES_DIR / "local_elasticities.csv",
        index=False,
        encoding="utf-8-sig",
    )
    ranking.to_csv(
        TABLES_DIR / "sensitivity_ranking.csv",
        index=False,
        encoding="utf-8-sig",
    )
    bootstrap_samples.to_csv(
        TABLES_DIR / "bootstrap_metric_samples.csv",
        index=False,
        encoding="utf-8-sig",
    )
    bootstrap_intervals.to_csv(
        TABLES_DIR / "bootstrap_metric_intervals.csv",
        index=False,
        encoding="utf-8-sig",
    )
    actions.to_csv(
        TABLES_DIR / "management_actions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_elasticity_heatmap(elasticities)
    save_perturbation_plot(perturbations)
    save_safety_margin_plot(perturbations, baseline)
    save_bootstrap_uncertainty_plot(
        bootstrap_samples,
        baseline,
    )

    perturbation_records = perturbations.to_dict(orient="records")
    elasticity_records = elasticities.to_dict(orient="records")
    ranking_records = ranking.to_dict(orient="records")
    interval_records = bootstrap_intervals.to_dict(orient="records")
    results = {
        "source": {
            "problem2": (
                "problems/problem2/output/results/"
                "problem2_results.json"
            ),
            "problem3": (
                "problems/problem3/output/results/"
                "problem3_results.json"
            ),
            "table_c": "each parameter perturbed independently by ±10%",
        },
        "frozen_parameters": {
            "x0": initial_value,
            **parameters,
        },
        "baseline": baseline,
        "one_factor_perturbations": perturbation_records,
        "local_normalized_sensitivities": elasticity_records,
        "sensitivity_ranking": ranking_records,
        "ranking_rule": {
            "score": (
                "maximum absolute local elasticity across K, xc, "
                "mu, Tr and x(365)"
            ),
            "grade_A": (
                "score >= 2 or a stability/current-state "
                "boundary is crossed under ±10% perturbation"
            ),
            "grade_B": "1 <= score < 2",
            "grade_C": "score < 1",
            "caution": (
                "ranking is output-dependent and not a causal "
                "intervention ranking"
            ),
        },
        "bootstrap_uncertainty": {
            "method": (
                "propagation of problem2 joint HC2 wild-bootstrap "
                "samples; small-sample approximate"
            ),
            "replicates": int(len(bootstrap_samples)),
            "metric_intervals": interval_records,
            "fraction_high_equilibrium_stable": float(
                bootstrap_samples[
                    "high_equilibrium_stable"
                ].mean()
            ),
            "fraction_current_state_safe": float(
                bootstrap_samples["current_state_safe"].mean()
            ),
            "fraction_global_robust": float(
                bootstrap_samples["global_robust"].mean()
            ),
        },
        "management_cautions": [
            (
                "alpha and beta are highly correlated in the fitted "
                "sample, so their causal priorities are not identified"
            ),
            (
                "all threshold uncertainty statements are small-sample "
                "approximations and the threshold is extrapolated"
            ),
            (
                "capacity expansion raises both the high equilibrium "
                "and the absolute critical threshold"
            ),
        ],
    }
    (RESULTS_DIR / "problem4_results.json").write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        ),
        encoding="utf-8",
    )
    write_report(results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
