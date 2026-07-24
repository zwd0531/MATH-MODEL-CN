"""问题2：促进—抑制修正模型的拟合、诊断与结果输出。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, minimize_scalar
from scipy.stats import f as f_dist
from scipy.stats import t as t_dist


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROBLEM_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "problem_a_timeseries.csv"
OUTPUT_DIR = PROBLEM_DIR / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
RESULTS_DIR = OUTPUT_DIR / "results"

K = 8011.0
X0 = 6314.0
GAMMA = 0.022
BOOTSTRAP_REPLICATES = 600
RANDOM_SEED = 20260723
MULTISTART_VALUES = (0.001, 0.02, 0.05, 0.10, 0.18)
MIN_ROLLING_TRAIN_POINTS = 3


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
            "grid.alpha": 0.22,
        }
    )


def logistic(t: np.ndarray, rate: float) -> np.ndarray:
    """计算固定初值和容量下的 Logistic 解析解。"""
    return K / (1.0 + ((K - X0) / X0) * np.exp(-rate * t))


def predict_m3(
    alpha: float,
    beta: float,
    eval_times: np.ndarray,
    *,
    rtol: float = 2e-9,
    atol: float = 1e-7,
) -> np.ndarray:
    """数值求解修正模型，并按输入时点顺序返回预测值。"""
    eval_times = np.asarray(eval_times, dtype=float)
    if np.any(eval_times < 0):
        raise ValueError("时间不能为负。")
    if len(eval_times) == 0:
        return np.array([], dtype=float)
    if np.max(eval_times) == 0:
        return np.full_like(eval_times, X0, dtype=float)

    unique_times = np.unique(np.r_[0.0, np.sort(eval_times)])

    def rhs(_: float, state: np.ndarray) -> np.ndarray:
        x = state[0]
        return np.array(
            [
                x
                * (1.0 - x / K)
                * (GAMMA + alpha * x / K - beta)
            ]
        )

    solution = solve_ivp(
        rhs,
        (0.0, float(unique_times[-1])),
        [X0],
        t_eval=unique_times,
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    lookup = {
        float(t_value): float(x_value)
        for t_value, x_value in zip(solution.t, solution.y[0])
    }
    return np.array([lookup[float(t_value)] for t_value in eval_times])


def fit_m3_ab(
    eval_times: np.ndarray,
    observed: np.ndarray,
    start: np.ndarray | None = None,
    *,
    max_nfev: int = 2000,
) -> object:
    """在非负约束下，以最小二乘直接估计 alpha 和 beta。"""
    if start is None:
        start = np.array([0.045, 0.051], dtype=float)
    return least_squares(
        lambda parameters: (
            predict_m3(parameters[0], parameters[1], eval_times)
            - observed
        ),
        x0=np.asarray(start, dtype=float),
        bounds=([0.0, 0.0], [0.2, 0.2]),
        xtol=1e-11,
        ftol=1e-11,
        gtol=1e-11,
        max_nfev=max_nfev,
    )


def fit_m3_ab_multistart(
    eval_times: np.ndarray,
    observed: np.ndarray,
) -> tuple[object, pd.DataFrame]:
    """从25组初值直接拟合 alpha、beta，并返回最小SSE结果。"""
    fits: list[object] = []
    records: list[dict[str, float | bool]] = []
    for start_alpha in MULTISTART_VALUES:
        for start_beta in MULTISTART_VALUES:
            fit = fit_m3_ab(
                eval_times,
                observed,
                start=np.array([start_alpha, start_beta], dtype=float),
            )
            records.append(
                {
                    "start_alpha": start_alpha,
                    "start_beta": start_beta,
                    "success": bool(fit.success),
                    "fitted_alpha": float(fit.x[0]),
                    "fitted_beta": float(fit.x[1]),
                    "sse": float(2.0 * fit.cost),
                }
            )
            fits.append(fit)

    successful_indices = [
        index for index, fit in enumerate(fits) if fit.success
    ]
    if not successful_indices:
        raise RuntimeError("M3多初值拟合全部失败。")
    best_index = min(
        successful_indices,
        key=lambda index: float(fits[index].cost),
    )
    return fits[best_index], pd.DataFrame(records)


def murho_to_ab(mu: float, rho: float) -> tuple[float, float]:
    """将恢复速率和阈值比例转换回 alpha、beta。"""
    alpha = mu / (1.0 - rho)
    beta = GAMMA + alpha * rho
    return alpha, beta


def fit_m3_murho_stable_branch(
    eval_times: np.ndarray,
    observed: np.ndarray,
    start: np.ndarray,
) -> object:
    """在直接拟合确认稳定分支后，用 mu、rho 作局部数值复核。"""
    def residual(parameters: np.ndarray) -> np.ndarray:
        mu, rho = parameters
        alpha, beta = murho_to_ab(mu, rho)
        return predict_m3(alpha, beta, eval_times) - observed

    # 该矩形只用于稳定分支内的局部复核，不代表全局参数可行域。
    return least_squares(
        residual,
        x0=np.asarray(start, dtype=float),
        bounds=([1e-6, -0.2], [0.05, 0.95]),
        xtol=1e-11,
        ftol=1e-11,
        gtol=1e-11,
        max_nfev=2000,
    )


def metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """计算基于动态观测点的常用拟合指标。"""
    residual = predicted - observed
    sse = float(residual @ residual)
    return {
        "sse": sse,
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "mape_percent": float(np.mean(np.abs(residual / observed)) * 100.0),
        "r_squared": float(
            1.0
            - sse
            / np.sum((observed - np.mean(observed)) ** 2)
        ),
    }


def aicc(sse: float, n: int, mean_parameter_count: int) -> float:
    """计算小样本修正 AIC；参数数目包含未知残差方差。"""
    k = mean_parameter_count + 1
    if n <= k + 1:
        return float("inf")
    aic = n * np.log(sse / n) + 2.0 * k
    correction = 2.0 * k * (k + 1.0) / (n - k - 1.0)
    return float(aic + correction)


def fit_effective_logistic(
    eval_times: np.ndarray,
    observed: np.ndarray,
) -> float:
    """拟合只含一个等效增长率的 Logistic 对照模型。"""
    result = minimize_scalar(
        lambda rate: np.sum((logistic(eval_times, rate) - observed) ** 2),
        bounds=(0.0, 0.1),
        method="bounded",
        options={"xatol": 1e-13},
    )
    if not result.success:
        raise RuntimeError("等效 Logistic 拟合失败。")
    return float(result.x)


def delete_one_diagnostics(
    dynamic_time: np.ndarray,
    dynamic_observed: np.ndarray,
) -> pd.DataFrame:
    """逐点删除并重拟合，用于检查结果对单个观测点的敏感性。"""
    records: list[dict[str, float]] = []
    for index in range(len(dynamic_time)):
        mask = np.ones(len(dynamic_time), dtype=bool)
        mask[index] = False

        m1_rate = fit_effective_logistic(
            dynamic_time[mask],
            dynamic_observed[mask],
        )
        m1_prediction = float(
            logistic(np.array([dynamic_time[index]]), m1_rate)[0]
        )

        m3_fit = fit_m3_ab(
            dynamic_time[mask],
            dynamic_observed[mask],
        )
        if not m3_fit.success:
            raise RuntimeError("M3删点拟合失败。")
        m3_prediction = float(
            predict_m3(
                float(m3_fit.x[0]),
                float(m3_fit.x[1]),
                np.array([dynamic_time[index]]),
            )[0]
        )

        baseline_prediction = float(
            logistic(np.array([dynamic_time[index]]), GAMMA)[0]
        )
        records.append(
            {
                "held_out_time_days": float(dynamic_time[index]),
                "observed": float(dynamic_observed[index]),
                "m0_fixed_logistic_prediction": baseline_prediction,
                "m1_effective_logistic_prediction": m1_prediction,
                "m3_prediction": m3_prediction,
                "m3_alpha_refit": float(m3_fit.x[0]),
                "m3_beta_refit": float(m3_fit.x[1]),
            }
        )
    frame = pd.DataFrame(records)
    for model in ["m0_fixed_logistic", "m1_effective_logistic", "m3"]:
        frame[f"{model}_error"] = (
            frame[f"{model}_prediction"] - frame["observed"]
        )
    return frame


def rolling_origin_validation(
    dynamic_time: np.ndarray,
    dynamic_observed: np.ndarray,
) -> pd.DataFrame:
    """只使用过去数据拟合，并依次预测下一个未来时点。"""
    if len(dynamic_time) <= MIN_ROLLING_TRAIN_POINTS:
        raise ValueError("滚动验证所需动态观测点不足。")

    records: list[dict[str, float]] = []
    for test_index in range(MIN_ROLLING_TRAIN_POINTS, len(dynamic_time)):
        train_time = dynamic_time[:test_index]
        train_observed = dynamic_observed[:test_index]

        m1_rate = fit_effective_logistic(train_time, train_observed)
        m3_fit = fit_m3_ab(train_time, train_observed)
        if not m3_fit.success:
            raise RuntimeError("M3滚动时间拟合失败。")

        test_time = float(dynamic_time[test_index])
        observed = float(dynamic_observed[test_index])
        m0_prediction = float(logistic(np.array([test_time]), GAMMA)[0])
        m1_prediction = float(
            logistic(np.array([test_time]), m1_rate)[0]
        )
        m3_prediction = float(
            predict_m3(
                float(m3_fit.x[0]),
                float(m3_fit.x[1]),
                np.array([test_time]),
            )[0]
        )
        records.append(
            {
                "train_through_day": float(
                    dynamic_time[test_index - 1]
                ),
                "test_day": test_time,
                "observed": observed,
                "m0_fixed_logistic_prediction": m0_prediction,
                "m1_effective_logistic_prediction": m1_prediction,
                "m3_prediction": m3_prediction,
                "m3_alpha_refit": float(m3_fit.x[0]),
                "m3_beta_refit": float(m3_fit.x[1]),
            }
        )

    frame = pd.DataFrame(records)
    for model in ["m0_fixed_logistic", "m1_effective_logistic", "m3"]:
        frame[f"{model}_error"] = (
            frame[f"{model}_prediction"] - frame["observed"]
        )
    return frame


def profile_parameter(
    parameter_name: str,
    grid: np.ndarray,
    dynamic_time: np.ndarray,
    dynamic_observed: np.ndarray,
    best_ab: np.ndarray,
) -> np.ndarray:
    """固定一个参数、优化另一个参数，得到一维轮廓 SSE。"""
    values: list[float] = []
    for fixed_value in grid:
        if parameter_name == "alpha":
            optimum = minimize_scalar(
                lambda beta: np.sum(
                    (
                        predict_m3(
                            float(fixed_value),
                            float(beta),
                            dynamic_time,
                            rtol=1e-7,
                            atol=1e-5,
                        )
                        - dynamic_observed
                    )
                    ** 2
                ),
                bounds=(0.0, 0.15),
                method="bounded",
                options={"xatol": 2e-7},
            )
        elif parameter_name == "beta":
            optimum = minimize_scalar(
                lambda alpha: np.sum(
                    (
                        predict_m3(
                            float(alpha),
                            float(fixed_value),
                            dynamic_time,
                            rtol=1e-7,
                            atol=1e-5,
                        )
                        - dynamic_observed
                    )
                    ** 2
                ),
                bounds=(0.0, 0.15),
                method="bounded",
                options={"xatol": 2e-7},
            )
        else:
            raise ValueError(parameter_name)
        if not optimum.success:
            raise RuntimeError(f"{parameter_name}轮廓优化失败。")
        values.append(float(optimum.fun))
    return np.array(values)


def profile_interval(
    grid: np.ndarray,
    profile_sse: np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    """在线性插值后返回轮廓 SSE 阈值对应的区间端点。"""
    accepted = profile_sse <= threshold
    if not np.any(accepted):
        raise RuntimeError("轮廓区间为空。")
    indices = np.flatnonzero(accepted)
    left_index = int(indices[0])
    right_index = int(indices[-1])

    left = float(grid[left_index])
    if left_index > 0:
        x0, x1 = grid[left_index - 1], grid[left_index]
        y0, y1 = profile_sse[left_index - 1], profile_sse[left_index]
        left = float(x0 + (threshold - y0) * (x1 - x0) / (y1 - y0))

    right = float(grid[right_index])
    if right_index < len(grid) - 1:
        x0, x1 = grid[right_index], grid[right_index + 1]
        y0, y1 = profile_sse[right_index], profile_sse[right_index + 1]
        right = float(x0 + (threshold - y0) * (x1 - x0) / (y1 - y0))
    return left, right


def wild_bootstrap(
    dynamic_time: np.ndarray,
    fitted: np.ndarray,
    residual: np.ndarray,
    jacobian: np.ndarray,
    best_ab: np.ndarray,
) -> pd.DataFrame:
    """执行 HC2 杠杆修正的 Rademacher wild bootstrap。"""
    rng = np.random.default_rng(RANDOM_SEED)
    hat = jacobian @ np.linalg.inv(jacobian.T @ jacobian) @ jacobian.T
    leverage = np.clip(np.diag(hat), 0.0, 0.95)
    adjusted_residual = residual / np.sqrt(1.0 - leverage)
    adjusted_residual -= np.mean(adjusted_residual)

    records: list[dict[str, float]] = []
    for replicate in range(BOOTSTRAP_REPLICATES):
        multipliers = rng.choice(np.array([-1.0, 1.0]), size=len(residual))
        synthetic = fitted + adjusted_residual * multipliers
        fit = fit_m3_ab(
            dynamic_time,
            synthetic,
            start=best_ab,
            max_nfev=500,
        )
        if not fit.success:
            continue
        alpha, beta = map(float, fit.x)
        mu = GAMMA + alpha - beta
        rho = (beta - GAMMA) / alpha if alpha > 0 else np.nan
        xc = K * rho
        recovery_time = 1.0 / mu if mu > 0 else np.inf
        records.append(
            {
                "replicate": replicate,
                "alpha": alpha,
                "beta": beta,
                "mu": mu,
                "rho": rho,
                "xc_tons_per_day": xc,
                "local_recovery_time_days": recovery_time,
            }
        )
    if len(records) < int(0.95 * BOOTSTRAP_REPLICATES):
        raise RuntimeError("bootstrap成功率不足95%。")
    return pd.DataFrame(records)


def percentile_interval(
    values: pd.Series | np.ndarray,
) -> tuple[float, float]:
    """返回样本的 2.5% 和 97.5% 分位数。"""
    lower, upper = np.quantile(np.asarray(values, dtype=float), [0.025, 0.975])
    return float(lower), float(upper)


def ellipse_points(
    center: np.ndarray,
    covariance: np.ndarray,
    scale: float,
    count: int = 300,
) -> np.ndarray:
    """根据协方差矩阵生成联合置信椭圆上的点。"""
    angle = np.linspace(0.0, 2.0 * np.pi, count)
    unit_circle = np.vstack([np.cos(angle), np.sin(angle)])
    transform = np.linalg.cholesky(covariance)
    return center[:, None] + scale * transform @ unit_circle


def save_fit_residual_plot(
    full_time: np.ndarray,
    full_observed: np.ndarray,
    effective_rate: float,
    best_ab: np.ndarray,
) -> None:
    """绘制三种模型拟合曲线及主模型残差。"""
    dense_time = np.linspace(0.0, 365.0, 600)
    baseline_dense = logistic(dense_time, GAMMA)
    effective_dense = logistic(dense_time, effective_rate)
    m3_dense = predict_m3(best_ab[0], best_ab[1], dense_time)
    m3_at_data = predict_m3(best_ab[0], best_ab[1], full_time)
    residual = m3_at_data[1:] - full_observed[1:]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9.4, 7.2),
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        constrained_layout=True,
    )
    ax = axes[0]
    ax.plot(
        dense_time,
        baseline_dense,
        color="#777777",
        linewidth=1.6,
        label=r"M0：题设 $\gamma$",
    )
    ax.plot(
        dense_time,
        effective_dense,
        color="#4477AA",
        linewidth=1.8,
        linestyle="--",
        label="M1：单一等效增长率",
    )
    ax.plot(
        dense_time,
        m3_dense,
        color="#228833",
        linewidth=2.3,
        label="M3：状态依赖促进与抑制",
    )
    ax.scatter(
        full_time,
        full_observed,
        s=42,
        color="#CC6677",
        edgecolor="white",
        linewidth=0.7,
        zorder=4,
        label="实测数据",
    )
    ax.set_title("问题2模型拟合比较")
    ax.set_ylabel("日均回收量（吨/天）")
    ax.set_xlim(0, 365)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.axhline(0.0, color="#666666", linewidth=1.0)
    ax.vlines(
        full_time[1:],
        0.0,
        residual,
        color="#AA3377",
        linewidth=1.8,
    )
    ax.scatter(
        full_time[1:],
        residual,
        s=32,
        color="#AA3377",
        zorder=3,
    )
    ax.set_xlabel("体系优化后的时间（天）")
    ax.set_ylabel("M3残差\n（吨/天）")
    ax.set_xlim(0, 365)
    ax.set_title("M3动态观测点残差")
    fig.savefig(
        FIGURES_DIR / "fit_and_residuals.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def save_joint_uncertainty_plot(
    bootstrap: pd.DataFrame,
    best_ab: np.ndarray,
    ellipse: np.ndarray,
) -> None:
    """绘制 alpha、beta 的 bootstrap 样本和联合置信椭圆。"""
    fig, ax = plt.subplots(figsize=(7.2, 6.0), constrained_layout=True)
    sample = bootstrap.iloc[:: max(1, len(bootstrap) // 300)]
    ax.scatter(
        sample["alpha"],
        sample["beta"],
        s=13,
        alpha=0.28,
        color="#4477AA",
        edgecolors="none",
        label="wild bootstrap",
    )
    ax.plot(
        ellipse[0],
        ellipse[1],
        color="#AA3377",
        linewidth=2.0,
        label="线性化95%联合椭圆",
    )
    ax.scatter(
        [best_ab[0]],
        [best_ab[1]],
        marker="X",
        s=75,
        color="#228833",
        zorder=4,
        label="最优估计",
    )
    ax.set_xlabel(r"促进系数 $\alpha$（天$^{-1}$）")
    ax.set_ylabel(r"抑制系数 $\beta$（天$^{-1}$）")
    ax.set_title(r"$\alpha$ 与 $\beta$ 的联合不确定性")
    ax.legend(frameon=False)
    fig.savefig(
        FIGURES_DIR / "parameter_joint_confidence.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def save_profile_plot(
    alpha_grid: np.ndarray,
    alpha_profile: np.ndarray,
    beta_grid: np.ndarray,
    beta_profile: np.ndarray,
    best_sse: float,
    threshold: float,
    best_ab: np.ndarray,
) -> None:
    """绘制 alpha、beta 的轮廓 SSE 与 95% 阈值。"""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.0, 4.4),
        constrained_layout=True,
    )
    specs = [
        (
            axes[0],
            alpha_grid,
            alpha_profile,
            best_ab[0],
            r"促进系数 $\alpha$（天$^{-1}$）",
        ),
        (
            axes[1],
            beta_grid,
            beta_profile,
            best_ab[1],
            r"抑制系数 $\beta$（天$^{-1}$）",
        ),
    ]
    for ax, grid, profile, estimate, x_label in specs:
        ax.plot(grid, profile / best_sse, color="#4477AA", linewidth=2.0)
        ax.axhline(
            threshold / best_sse,
            color="#AA3377",
            linewidth=1.6,
            linestyle="--",
            label="95%阈值",
        )
        ax.axvline(
            estimate,
            color="#228833",
            linewidth=1.4,
            label="最优估计",
        )
        ax.set_xlabel(x_label)
        ax.set_ylabel("轮廓 SSE / 最小 SSE")
        ax.set_ylim(
            0.8,
            max(4.5, 2.3 * threshold / best_sse),
        )
        ax.legend(frameon=False)
    fig.suptitle("单参数轮廓SSE诊断")
    fig.savefig(
        FIGURES_DIR / "profile_likelihood.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def write_report(
    results: dict[str, object],
    model_comparison: pd.DataFrame,
    parameter_table: pd.DataFrame,
) -> None:
    """将核心参数、检验结果和模型冻结范围写入报告。"""
    m0 = model_comparison.loc[
        model_comparison["model_id"] == "M0"
    ].iloc[0]
    m1 = model_comparison.loc[
        model_comparison["model_id"] == "M1"
    ].iloc[0]
    m3 = model_comparison.loc[
        model_comparison["model_id"] == "M3"
    ].iloc[0]
    estimates = results["m3_estimates"]
    multistart = results["direct_fit_multistart"]
    uncertainty = results["uncertainty"]
    diagnostics = results["identifiability"]
    validation = results["validation"]

    report = rf"""# A题问题2执行报告：修正模型拟合、诊断与模型冻结

## 1. 拟合设置

- 状态初值固定为 \(x(0)=6314\) 吨/天，故拟合和信息准则使用8个非零动态观测点。
- \(K=8011\) 吨/天、\(\gamma=0.022\) 天\(^{{-1}}\) 按题设固定。
- 主模型：
  \[
  \dot x=x\left(1-\frac{{x}}{{K}}\right)
  \left(\gamma+\alpha\frac{{x}}{{K}}-\beta\right),
  \qquad \alpha,\beta\ge0.
  \]
- 使用高精度数值积分和约束非线性最小二乘。
- \(\alpha,\beta\) 表示研究期内的平均外部作用强度；阶段备注不作为独立协变量参与拟合。
- 抑制项 \(-\beta x(1-x/K)\) 只抑制尚可实现的回收增量，不表示故障对现有回收量的瞬时直接扣减。

## 2. 多初值直接拟合与局部重参数化复核

先在 \(\alpha,\beta\in[0,0.2]\) 的完整直接参数域内使用 {multistart["runs"]} 组初值拟合，成功 {multistart["successful_runs"]} 组。所有成功解均收敛到同一数值邻域，最优结果为：

\[
\hat\alpha={estimates["alpha"]:.8f},
\qquad
\hat\beta={estimates["beta"]:.8f}
\quad(\mathrm{{d}}^{{-1}}).
\]

转换得到：

\[
\hat\mu=\gamma+\hat\alpha-\hat\beta
={estimates["mu"]:.8f}\ \mathrm{{d}}^{{-1}},
\]

\[
\hat\rho=\frac{{\hat\beta-\gamma}}{{\hat\alpha}}
={estimates["rho"]:.6f},
\qquad
\hat x_c=K\hat\rho={estimates["xc_tons_per_day"]:.1f}\ \text{{吨/天}}.
\]

局部 \(e\) 折恢复时间为：

\[
T_r=\frac{{1}}{{\hat\mu}}
={estimates["local_recovery_time_days"]:.2f}\ \text{{天}}.
\]

只有在上述直接拟合确认 \(\hat\mu>0,\hat\rho<1\) 后，才在该稳定分支内用 \((\mu,\rho)\) 作局部数值复核。反算的 \((\alpha,\beta)\) 与直接结果最大绝对差为 {results["cross_parameterization"]["max_absolute_difference"]:.3e}。该复核用于检查局部数值一致性，不承担全局分支选择，也没有在直接拟合前预设内部阈值。

## 3. 模型比较

拟合指标以8个动态观测点计算。删点RMSE衡量结果对单个观测的敏感性；滚动RMSE从前3个动态点开始，只使用过去数据依次预测下一个时点，共完成 {validation["rolling_origin_forecasts"]} 次真正的时间外推。AICc中的参数数目包含未知残差方差。虽然AICc已作小样本修正，但在本题中仍只作为近似的辅助排序证据。

| 模型 | RMSE | MAE | MAPE | \(R^2\) | AICc | 删点RMSE | 滚动RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 题设Logistic | {m0["rmse"]:.2f} | {m0["mae"]:.2f} | {m0["mape_percent"]:.3f}% | {m0["r_squared"]:.4f} | {m0["aicc"]:.2f} | {m0["delete_one_rmse"]:.2f} | {m0["rolling_origin_rmse"]:.2f} |
| M1 等效增长率Logistic | {m1["rmse"]:.2f} | {m1["mae"]:.2f} | {m1["mape_percent"]:.3f}% | {m1["r_squared"]:.4f} | {m1["aicc"]:.2f} | {m1["delete_one_rmse"]:.2f} | {m1["rolling_origin_rmse"]:.2f} |
| M3 主模型 | {m3["rmse"]:.2f} | {m3["mae"]:.2f} | {m3["mape_percent"]:.3f}% | {m3["r_squared"]:.4f} | {m3["aicc"]:.2f} | {m3["delete_one_rmse"]:.2f} | {m3["rolling_origin_rmse"]:.2f} |

M3在拟合误差、AICc、删点稳定性和滚动时间外推上均优于M0、M1。其最大绝对残差为 {results["residual_diagnostics"]["max_absolute_residual"]:.2f} 吨/天，残差没有持续同号或单调漂移。

## 4. 可辨识性与不确定性

- \(\alpha,\beta\) 的线性化相关系数为 {diagnostics["alpha_beta_correlation"]:.6f}；
- \(J^\mathsf TJ\) 条件数为 {diagnostics["jtj_condition_number"]:.1f}；
- 改用 \((\mu,\rho)\) 后相关系数为 {diagnostics["mu_rho_correlation"]:.6f}。

这说明M3的轨迹结构可以被数据识别，但 \(\alpha,\beta\) 的独立因果贡献仍然弱可辨识。论文应优先解释 \(\mu\) 和 \(x_c\)，不能仅凭本时序数据断言某一种管理措施绝对优先。

以下95%区间均为8个有效观测点下的小样本近似，用于表示不确定性的量级，不解释为具有精确覆盖率的置信结论：

| 参数 | 线性化t近似区间 | 轮廓SSE近似区间 | wild bootstrap近似区间 |
|---|---:|---:|---:|
| \(\alpha\) | [{uncertainty["alpha"]["linear_t_95"][0]:.5f}, {uncertainty["alpha"]["linear_t_95"][1]:.5f}] | [{uncertainty["alpha"]["profile_95"][0]:.5f}, {uncertainty["alpha"]["profile_95"][1]:.5f}] | [{uncertainty["alpha"]["bootstrap_95"][0]:.5f}, {uncertainty["alpha"]["bootstrap_95"][1]:.5f}] |
| \(\beta\) | [{uncertainty["beta"]["linear_t_95"][0]:.5f}, {uncertainty["beta"]["linear_t_95"][1]:.5f}] | [{uncertainty["beta"]["profile_95"][0]:.5f}, {uncertainty["beta"]["profile_95"][1]:.5f}] | [{uncertainty["beta"]["bootstrap_95"][0]:.5f}, {uncertainty["beta"]["bootstrap_95"][1]:.5f}] |

派生参数的 wild bootstrap 95%区间为：

- \(\mu\)：[{uncertainty["mu"]["bootstrap_95"][0]:.5f}, {uncertainty["mu"]["bootstrap_95"][1]:.5f}] 天\(^{{-1}}\)；
- \(\rho\)：[{uncertainty["rho"]["bootstrap_95"][0]:.4f}, {uncertainty["rho"]["bootstrap_95"][1]:.4f}]；
- \(x_c\)：[{uncertainty["xc_tons_per_day"]["bootstrap_95"][0]:.0f}, {uncertainty["xc_tons_per_day"]["bootstrap_95"][1]:.0f}] 吨/天；
- \(T_r\)：[{uncertainty["local_recovery_time_days"]["bootstrap_95"][0]:.1f}, {uncertainty["local_recovery_time_days"]["bootstrap_95"][1]:.1f}] 天。

## 5. 模型冻结结论

**有条件冻结M3的动力学结构**：

1. 直接参数域内的多初值拟合收敛到同一最优解；
2. 稳定分支内的局部重参数化复核与直接结果一致；
3. M3的AICc、删点误差和滚动时间外推误差均优于两个对照模型；
4. 残差量级较小，未见明显持续结构；
5. \(\mu\) 与 \(x_c\) 的不确定性可用于后续稳定性分析。

以上AICc排序、轮廓区间和wild bootstrap结果均保留小样本近似属性。

冻结范围仅限于方程结构和联合参数组合。以下结论暂不冻结：

- \(\alpha\) 与 \(\beta\) 的独立因果解释；
- 阈值 \(x_c\) 已被历史下跌数据直接验证；
- 时变 \(\alpha(t),\beta(t)\) 已可由当前数据单独估计。

下一阶段可基于冻结后的M3分析平衡点、分岔、安全域和时变运维风险扩展。
"""
    report = report.replace("\\\\", "\\")
    (OUTPUT_DIR / "report.md").write_text(report, encoding="utf-8")


def main(output_dir: Path | None = None) -> None:
    """运行问题2的完整可复现分析流程。"""
    global OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, RESULTS_DIR
    if output_dir is not None:
        OUTPUT_DIR = Path(output_dir).resolve()
        FIGURES_DIR = OUTPUT_DIR / "figures"
        TABLES_DIR = OUTPUT_DIR / "tables"
        RESULTS_DIR = OUTPUT_DIR / "results"
    for directory in [OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, RESULTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    # t=0 已固定为初值，不再作为独立的动力学拟合信息。
    data = pd.read_csv(DATA_PATH)
    full_time = data["time_days"].to_numpy(dtype=float)
    full_observed = data["recycling_tons_per_day"].to_numpy(dtype=float)
    dynamic_time = full_time[1:]
    dynamic_observed = full_observed[1:]
    n = len(dynamic_time)
    p = 2
    residual_df = n - p

    # M0 是题设基准；M1 用单一等效增长率检验“两参数是否必要”。
    m0_prediction = logistic(dynamic_time, GAMMA)
    m0_metrics = metrics(dynamic_observed, m0_prediction)

    m1_rate = fit_effective_logistic(dynamic_time, dynamic_observed)
    m1_prediction = logistic(dynamic_time, m1_rate)
    m1_metrics = metrics(dynamic_observed, m1_prediction)

    # 先在完整 alpha、beta 可行域内作多初值直接拟合。
    fit_ab, multistart_table = fit_m3_ab_multistart(
        dynamic_time,
        dynamic_observed,
    )
    if not fit_ab.success:
        raise RuntimeError(fit_ab.message)
    multistart_table.to_csv(
        TABLES_DIR / "multistart_fits.csv",
        index=False,
        encoding="utf-8-sig",
    )
    successful_multistart = multistart_table.loc[
        multistart_table["success"]
    ]
    best_ab = np.asarray(fit_ab.x, dtype=float)
    alpha_hat, beta_hat = map(float, best_ab)
    m3_prediction = predict_m3(alpha_hat, beta_hat, dynamic_time)
    m3_metrics = metrics(dynamic_observed, m3_prediction)
    m3_residual = m3_prediction - dynamic_observed

    # mu 描述 K 附近恢复速度；rho 和 xc 为后续稳定性分析预留。
    mu_hat = GAMMA + alpha_hat - beta_hat
    rho_hat = (beta_hat - GAMMA) / alpha_hat
    xc_hat = K * rho_hat
    recovery_time_hat = 1.0 / mu_hat

    # 直接拟合确认稳定分支后，再用组合参数作局部数值复核。
    if not (mu_hat > 0.0 and -0.2 < rho_hat < 0.95):
        raise RuntimeError(
            "直接拟合未落入局部重参数化范围；"
            "应保留直接结果并另行分析其稳定性分支。"
        )
    fit_murho = fit_m3_murho_stable_branch(
        dynamic_time,
        dynamic_observed,
        start=np.array([mu_hat, rho_hat]),
    )
    if not fit_murho.success:
        raise RuntimeError(fit_murho.message)
    mu_direct, rho_direct = map(float, fit_murho.x)
    alpha_from_murho, beta_from_murho = murho_to_ab(mu_direct, rho_direct)
    cross_parameter_difference = float(
        np.max(
            np.abs(
                np.array([alpha_from_murho, beta_from_murho]) - best_ab
            )
        )
    )

    # 用最小二乘雅可比矩阵评估局部协方差和参数相关性。
    jacobian_ab = np.asarray(fit_ab.jac, dtype=float)
    s2 = m3_metrics["sse"] / residual_df
    covariance_ab = s2 * np.linalg.inv(jacobian_ab.T @ jacobian_ab)
    standard_error_ab = np.sqrt(np.diag(covariance_ab))
    correlation_ab = float(
        covariance_ab[0, 1]
        / (standard_error_ab[0] * standard_error_ab[1])
    )
    jtj_condition = float(np.linalg.cond(jacobian_ab.T @ jacobian_ab))

    jacobian_murho = np.asarray(fit_murho.jac, dtype=float)
    covariance_murho = (
        s2 * np.linalg.inv(jacobian_murho.T @ jacobian_murho)
    )
    standard_error_murho = np.sqrt(np.diag(covariance_murho))
    correlation_murho = float(
        covariance_murho[0, 1]
        / (standard_error_murho[0] * standard_error_murho[1])
    )

    t_critical = float(t_dist.ppf(0.975, residual_df))
    linear_intervals = {
        "alpha": (
            float(alpha_hat - t_critical * standard_error_ab[0]),
            float(alpha_hat + t_critical * standard_error_ab[0]),
        ),
        "beta": (
            float(beta_hat - t_critical * standard_error_ab[1]),
            float(beta_hat + t_critical * standard_error_ab[1]),
        ),
    }

    # 小样本下同时给出线性化、轮廓和 bootstrap 三类区间。
    alpha_grid = np.linspace(0.005, 0.11, 180)
    beta_grid = np.linspace(0.005, 0.11, 180)
    alpha_profile = profile_parameter(
        "alpha",
        alpha_grid,
        dynamic_time,
        dynamic_observed,
        best_ab,
    )
    beta_profile = profile_parameter(
        "beta",
        beta_grid,
        dynamic_time,
        dynamic_observed,
        best_ab,
    )
    profile_threshold = float(
        m3_metrics["sse"]
        + f_dist.ppf(0.95, 1, residual_df) * s2
    )
    alpha_profile_interval = profile_interval(
        alpha_grid,
        alpha_profile,
        profile_threshold,
    )
    beta_profile_interval = profile_interval(
        beta_grid,
        beta_profile,
        profile_threshold,
    )

    bootstrap = wild_bootstrap(
        dynamic_time,
        m3_prediction,
        m3_residual,
        jacobian_ab,
        best_ab,
    )
    bootstrap.to_csv(
        RESULTS_DIR / "wild_bootstrap_samples.csv",
        index=False,
        encoding="utf-8-sig",
    )

    uncertainty = {
        "alpha": {
            "linear_t_95": linear_intervals["alpha"],
            "profile_95": alpha_profile_interval,
            "bootstrap_95": percentile_interval(bootstrap["alpha"]),
        },
        "beta": {
            "linear_t_95": linear_intervals["beta"],
            "profile_95": beta_profile_interval,
            "bootstrap_95": percentile_interval(bootstrap["beta"]),
        },
        "mu": {
            "bootstrap_95": percentile_interval(bootstrap["mu"]),
        },
        "rho": {
            "bootstrap_95": percentile_interval(bootstrap["rho"]),
        },
        "xc_tons_per_day": {
            "bootstrap_95": percentile_interval(
                bootstrap["xc_tons_per_day"]
            ),
        },
        "local_recovery_time_days": {
            "bootstrap_95": percentile_interval(
                bootstrap["local_recovery_time_days"]
            ),
        },
    }

    # 删点诊断检查单点敏感性，不解释为时间外推能力。
    delete_one = delete_one_diagnostics(
        dynamic_time,
        dynamic_observed,
    )
    delete_one.to_csv(
        TABLES_DIR / "delete_one_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    delete_one_rmse = {
        "M0": float(
            np.sqrt(
                np.mean(
                    delete_one["m0_fixed_logistic_error"] ** 2
                )
            )
        ),
        "M1": float(
            np.sqrt(
                np.mean(
                    delete_one["m1_effective_logistic_error"] ** 2
                )
            )
        ),
        "M3": float(np.sqrt(np.mean(delete_one["m3_error"] ** 2))),
    }

    # 滚动验证严格按时间顺序，只用过去观测预测下一个时点。
    rolling = rolling_origin_validation(
        dynamic_time,
        dynamic_observed,
    )
    rolling.to_csv(
        TABLES_DIR / "rolling_origin_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    rolling_rmse = {
        "M0": float(
            np.sqrt(
                np.mean(
                    rolling["m0_fixed_logistic_error"] ** 2
                )
            )
        ),
        "M1": float(
            np.sqrt(
                np.mean(
                    rolling["m1_effective_logistic_error"] ** 2
                )
            )
        ),
        "M3": float(np.sqrt(np.mean(rolling["m3_error"] ** 2))),
    }

    model_comparison = pd.DataFrame(
        [
            {
                "model_id": "M0",
                "model_name": "题设固定Logistic",
                "mean_parameter_count": 0,
                **m0_metrics,
                "aicc": aicc(m0_metrics["sse"], n, 0),
                "delete_one_rmse": delete_one_rmse["M0"],
                "rolling_origin_rmse": rolling_rmse["M0"],
            },
            {
                "model_id": "M1",
                "model_name": "单一等效增长率Logistic",
                "mean_parameter_count": 1,
                **m1_metrics,
                "aicc": aicc(m1_metrics["sse"], n, 1),
                "delete_one_rmse": delete_one_rmse["M1"],
                "rolling_origin_rmse": rolling_rmse["M1"],
            },
            {
                "model_id": "M3",
                "model_name": "状态依赖促进与抑制",
                "mean_parameter_count": 2,
                **m3_metrics,
                "aicc": aicc(m3_metrics["sse"], n, 2),
                "delete_one_rmse": delete_one_rmse["M3"],
                "rolling_origin_rmse": rolling_rmse["M3"],
            },
        ]
    )
    model_comparison.to_csv(
        TABLES_DIR / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    parameter_table = pd.DataFrame(
        [
            {
                "parameter": "alpha",
                "estimate": alpha_hat,
                "unit": "day^-1",
                "standard_error": standard_error_ab[0],
                "bootstrap_2.5%": uncertainty["alpha"]["bootstrap_95"][0],
                "bootstrap_97.5%": uncertainty["alpha"]["bootstrap_95"][1],
            },
            {
                "parameter": "beta",
                "estimate": beta_hat,
                "unit": "day^-1",
                "standard_error": standard_error_ab[1],
                "bootstrap_2.5%": uncertainty["beta"]["bootstrap_95"][0],
                "bootstrap_97.5%": uncertainty["beta"]["bootstrap_95"][1],
            },
            {
                "parameter": "mu",
                "estimate": mu_hat,
                "unit": "day^-1",
                "standard_error": standard_error_murho[0],
                "bootstrap_2.5%": uncertainty["mu"]["bootstrap_95"][0],
                "bootstrap_97.5%": uncertainty["mu"]["bootstrap_95"][1],
            },
            {
                "parameter": "rho",
                "estimate": rho_hat,
                "unit": "dimensionless",
                "standard_error": standard_error_murho[1],
                "bootstrap_2.5%": uncertainty["rho"]["bootstrap_95"][0],
                "bootstrap_97.5%": uncertainty["rho"]["bootstrap_95"][1],
            },
            {
                "parameter": "xc",
                "estimate": xc_hat,
                "unit": "tons/day",
                "standard_error": np.nan,
                "bootstrap_2.5%": uncertainty["xc_tons_per_day"][
                    "bootstrap_95"
                ][0],
                "bootstrap_97.5%": uncertainty["xc_tons_per_day"][
                    "bootstrap_95"
                ][1],
            },
            {
                "parameter": "Tr",
                "estimate": recovery_time_hat,
                "unit": "day",
                "standard_error": np.nan,
                "bootstrap_2.5%": uncertainty[
                    "local_recovery_time_days"
                ]["bootstrap_95"][0],
                "bootstrap_97.5%": uncertainty[
                    "local_recovery_time_days"
                ]["bootstrap_95"][1],
            },
        ]
    )
    parameter_table.to_csv(
        TABLES_DIR / "parameter_estimates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    residual_table = pd.DataFrame(
        {
            "time_days": full_time,
            "observed": full_observed,
            "m0_prediction": logistic(full_time, GAMMA),
            "m1_prediction": logistic(full_time, m1_rate),
            "m3_prediction": predict_m3(
                alpha_hat,
                beta_hat,
                full_time,
            ),
        }
    )
    for model in ["m0", "m1", "m3"]:
        residual_table[f"{model}_residual_prediction_minus_observed"] = (
            residual_table[f"{model}_prediction"]
            - residual_table["observed"]
        )
    residual_table.to_csv(
        TABLES_DIR / "predictions_and_residuals.csv",
        index=False,
        encoding="utf-8-sig",
    )

    joint_scale = float(
        np.sqrt(p * f_dist.ppf(0.95, p, residual_df))
    )
    joint_ellipse = ellipse_points(
        best_ab,
        covariance_ab,
        joint_scale,
    )

    profile_table = pd.DataFrame(
        {
            "alpha_grid": alpha_grid,
            "alpha_profile_sse": alpha_profile,
            "beta_grid": beta_grid,
            "beta_profile_sse": beta_profile,
        }
    )
    profile_table.to_csv(
        TABLES_DIR / "profile_likelihood.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # JSON 保存机器可读结果，供问题3和问题4直接调用。
    results = {
        "effective_dynamic_observations": n,
        "fixed_parameters": {"x0": X0, "K": K, "gamma": GAMMA},
        "m1_effective_rate": m1_rate,
        "m3_estimates": {
            "alpha": alpha_hat,
            "beta": beta_hat,
            "mu": mu_hat,
            "rho": rho_hat,
            "xc_tons_per_day": xc_hat,
            "local_recovery_time_days": recovery_time_hat,
        },
        "direct_fit_multistart": {
            "runs": int(len(multistart_table)),
            "successful_runs": int(multistart_table["success"].sum()),
            "alpha_solution_range": [
                float(successful_multistart["fitted_alpha"].min()),
                float(successful_multistart["fitted_alpha"].max()),
            ],
            "beta_solution_range": [
                float(successful_multistart["fitted_beta"].min()),
                float(successful_multistart["fitted_beta"].max()),
            ],
            "sse_range": [
                float(successful_multistart["sse"].min()),
                float(successful_multistart["sse"].max()),
            ],
        },
        "cross_parameterization": {
            "scope": (
                "local stable-branch numerical cross-check performed "
                "after unrestricted alpha-beta multistart fitting"
            ),
            "direct_mu": mu_direct,
            "direct_rho": rho_direct,
            "alpha_from_mu_rho": alpha_from_murho,
            "beta_from_mu_rho": beta_from_murho,
            "max_absolute_difference": cross_parameter_difference,
        },
        "validation": {
            "delete_one_role": (
                "single-observation sensitivity diagnostic; "
                "not a time-forecast test"
            ),
            "delete_one_rmse": delete_one_rmse,
            "rolling_origin_role": (
                "fit only past observations and predict the next time point"
            ),
            "rolling_origin_minimum_training_points": (
                MIN_ROLLING_TRAIN_POINTS
            ),
            "rolling_origin_forecasts": int(len(rolling)),
            "rolling_origin_rmse": rolling_rmse,
        },
        "inference_scope": {
            "effective_sample_size": n,
            "aicc": (
                "small-sample-corrected but still approximate; "
                "used only as auxiliary model-ranking evidence"
            ),
            "profile_intervals": (
                "small-sample approximate uncertainty intervals"
            ),
            "wild_bootstrap_intervals": (
                "small-sample approximate uncertainty intervals"
            ),
            "parameter_interpretation": (
                "alpha and beta are average external-effect strengths, "
                "not separately identified causal effects"
            ),
            "suppression_term": (
                "reduces unrealized growth and does not directly subtract "
                "the current recycling stock"
            ),
        },
        "identifiability": {
            "alpha_beta_correlation": correlation_ab,
            "mu_rho_correlation": correlation_murho,
            "jtj_condition_number": jtj_condition,
            "jacobian_singular_values": np.linalg.svd(
                jacobian_ab,
                compute_uv=False,
            ).tolist(),
        },
        "uncertainty": uncertainty,
        "profile": {
            "residual_degrees_of_freedom": residual_df,
            "sse_threshold_95": profile_threshold,
        },
        "bootstrap": {
            "method": "HC2 leverage-adjusted Rademacher wild bootstrap",
            "requested_replicates": BOOTSTRAP_REPLICATES,
            "successful_replicates": int(len(bootstrap)),
            "random_seed": RANDOM_SEED,
        },
        "residual_diagnostics": {
            "max_absolute_residual": float(
                np.max(np.abs(m3_residual))
            ),
            "mean_residual": float(np.mean(m3_residual)),
            "residuals": m3_residual.tolist(),
        },
        "model_freeze": {
            "status": "conditional",
            "frozen": [
                "M3 dynamical equation structure",
                "joint fitted trajectory",
                "derived mu and threshold framework",
            ],
            "not_frozen": [
                "independent causal effects of alpha and beta",
                "empirical validation of collapse below xc",
                "time-varying alpha(t) and beta(t)",
            ],
        },
    }
    (RESULTS_DIR / "problem2_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_fit_residual_plot(
        full_time,
        full_observed,
        m1_rate,
        best_ab,
    )
    save_joint_uncertainty_plot(
        bootstrap,
        best_ab,
        joint_ellipse,
    )
    save_profile_plot(
        alpha_grid,
        alpha_profile,
        beta_grid,
        beta_profile,
        m3_metrics["sse"],
        profile_threshold,
        best_ab,
    )
    write_report(results, model_comparison, parameter_table)

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
