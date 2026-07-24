from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STAGE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "problem_a_timeseries.csv"
OUTPUT_DIR = STAGE_DIR / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
RESULTS_DIR = OUTPUT_DIR / "results"

K = 8011.0
X0 = 6314.0
GAMMA = 0.022


def logistic(t: np.ndarray, rate: float) -> np.ndarray:
    """Analytic logistic solution with fixed K and x(0)=X0."""
    return K / (1.0 + ((K - X0) / X0) * np.exp(-rate * t))


def metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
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


def save_baseline_plot(
    time: np.ndarray,
    observed: np.ndarray,
    baseline_at_data: np.ndarray,
) -> None:
    dense_time = np.linspace(0.0, 365.0, 500)
    dense_baseline = logistic(dense_time, GAMMA)
    residual = baseline_at_data - observed

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9.2, 7.0),
        gridspec_kw={"height_ratios": [2.2, 1.0]},
        constrained_layout=True,
    )
    ax = axes[0]
    ax.plot(
        dense_time,
        dense_baseline,
        color="#3366AA",
        linewidth=2.2,
        label="题设 Logistic 基准",
    )
    ax.scatter(
        time,
        observed,
        s=42,
        color="#C44E52",
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
        label="实测数据",
    )
    ax.set_title("问题1：题设 Logistic 曲线与实测数据")
    ax.set_ylabel("日均回收量（吨/天）")
    ax.set_xlim(0, 365)
    ax.legend(frameon=False)

    ax = axes[1]
    ax.axhline(0.0, color="#666666", linewidth=1.0)
    ax.vlines(time[1:], 0.0, residual[1:], color="#AA3377", linewidth=1.8)
    ax.scatter(time[1:], residual[1:], s=30, color="#AA3377", zorder=3)
    ax.set_xlabel("体系优化后的时间（天）")
    ax.set_ylabel("预测值－实测值\n（吨/天）")
    ax.set_xlim(0, 365)
    ax.set_title("动态观测点残差（不把 t=0 计作独立拟合信息）")

    fig.savefig(
        FIGURES_DIR / "stage1_logistic_baseline.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def save_growth_diagnostics_plot(
    midpoint_ratio: np.ndarray,
    effective_rate: np.ndarray,
    alpha_fd: float,
    intercept_fd: float,
) -> None:
    z_grid = np.linspace(
        max(0.0, midpoint_ratio.min() - 0.015),
        min(1.0, midpoint_ratio.max() + 0.015),
        200,
    )
    fitted = intercept_fd + alpha_fd * z_grid

    fig, ax = plt.subplots(figsize=(9.2, 4.8), constrained_layout=True)
    ax.scatter(
        midpoint_ratio,
        effective_rate,
        s=48,
        color="#C44E52",
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
        label="相邻时点有限差分",
    )
    ax.plot(
        z_grid,
        fitted,
        color="#3366AA",
        linewidth=2.0,
        label="线性结构初筛",
    )
    ax.axhline(
        GAMMA,
        color="#228833",
        linewidth=1.5,
        linestyle="--",
        label=r"题设固有增长率 $\gamma=0.022$",
    )
    ax.set_xlabel(r"区间中点归一化回收量 $x_{\rm mid}/K$")
    ax.set_ylabel(r"经验净增长率（天$^{-1}$）")
    ax.set_title("经验净增长率随体系成熟度的变化")
    ax.legend(frameon=False)
    fig.savefig(
        FIGURES_DIR / "stage1_effective_growth_rate.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def write_report(
    audit: dict[str, object],
    baseline_all: dict[str, float],
    baseline_dynamic: dict[str, float],
    effective_logistic_dynamic: dict[str, float],
    effective_rate: float,
    alpha_fd: float,
    beta_fd: float,
) -> None:
    report = rf"""# A题阶段1执行报告：审题、数据与候选模型

## 1. 数据核查

- 数据文件：`data/problem_a_timeseries.csv`
- 时点数：{audit["row_count"]}；其中 \(t=0\) 同时作为固定初值，有效动态观测点为 {audit["dynamic_observation_count"]} 个。
- 时间范围：0—365天；时间严格递增，无重复、无缺失。
- 回收量范围：{audit["min_recycling"]:.0f}—{audit["max_recycling"]:.0f} 吨/天，均位于 \((0,K]\) 内。
- 数据单调递增，但观测间隔不完全等距：前期多为30天，后期为90天和95天。
- \(x(t)\) 是连续状态变量，表中数值是离散时点的日均回收量观测。

## 2. 问题1基准模型

\[
\\frac{{\\mathrm dx}}{{\\mathrm dt}}
=\\gamma x\\left(1-\\frac{{x}}{{K}}\\right),
\\qquad
x(0)=x_0.
\]

\[
x(t)=
\\frac{{K}}
{{1+\\left(\\frac{{K-x_0}}{{x_0}}\\right)e^{{-\\gamma t}}}}.
\]

题设固定参数为 \(x_0=6314\) 吨/天、\(K=8011\) 吨/天、\(\gamma=0.022\) 天\(^{{-1}}\)。

按全部9个时点作描述性评价：

- RMSE：{baseline_all["rmse"]:.2f} 吨/天；
- MAE：{baseline_all["mae"]:.2f} 吨/天；
- MAPE：{baseline_all["mape_percent"]:.3f}%；
- \(R^2\)：{baseline_all["r_squared"]:.4f}。

若只对8个真正提供动力学信息的非零时点评价，RMSE 为 {baseline_dynamic["rmse"]:.2f} 吨/天。基准模型明显高估前中期增长，说明题设 \(\gamma\) 对实际样本过大，必须在问题2引入抑制和随体系成熟度增强的促进机制。

## 3. 经验增长率诊断

对相邻观测点使用有限差分：

\[
q_i=
\\frac{{\\Delta x_i/\\Delta t_i}}
{{x_{{i,\\mathrm{{mid}}}}(1-x_{{i,\\mathrm{{mid}}}}/K)}}.
\]

用 \(q_i=c+\alpha x_{{i,\\mathrm{{mid}}}}/K\) 作结构初筛，得到：

\[
\\alpha_{{\\rm FD}}\\approx {alpha_fd:.4f},
\\qquad
\\beta_{{\\rm FD}}=\\gamma-c\\approx {beta_fd:.4f}
\\quad(\\mathrm{{d}}^{{-1}}).
\]

该结果只用于判断函数形式，不是正式参数估计。它支持“净增长率随 \(x/K\) 上升”的状态依赖结构。

## 4. 问题2候选模型

| 编号 | 候选方程 | 判断 |
|---|---|---|
| M1 | \(\dot x=x(1-x/K)(\gamma+\alpha-\beta)\) | 只能识别组合 \(\alpha-\beta\)，无法分别完成题目要求。拟合得到等效增长率 \(r={effective_rate:.5f}\) 天\(^{{-1}}\)，动态点 RMSE 为 {effective_logistic_dynamic["rmse"]:.2f} 吨/天。 |
| M2 | \(\dot x=\gamma x(1-x/K)+\alpha(K-x)-\beta x\) | 促进与抑制形式不同，但 \(x=K\) 时 \(f(K)=-\beta K\)，\(K\) 不再是平衡点，与“最大回收量”及后续稳定性解释衔接较差。 |
| M3 | \(\dot x=x(1-x/K)(\gamma+\alpha x/K-\beta)\) | 量纲一致、保持 \(0,K\) 为平衡点、能分别形成常数抑制与状态依赖促进，并产生可供问题3分析的内部阈值。作为下一阶段主模型。 |

选择M3不是因为先验强制要求存在阈值，而是因为：

1. M1存在结构不可辨识；
2. M2破坏 \(K\) 的平衡点含义；
3. 有限差分显示经验净增长率随 \(x/K\) 呈总体上升结构；
4. M3仅增加题目要求的两个系数，没有额外自由参数。

## 5. 阶段1结论与下一步

阶段1已经完成数据录入、单位与有效样本量核查、问题1解析解复核、基础残差诊断和候选模型筛选。下一阶段应：

1. 用数值积分和约束非线性最小二乘正式拟合M3；
2. 分别采用 \((\alpha,\beta)\) 与 \((\mu,\rho)\) 参数化；
3. 完成残差、删点诊断、滚动时间验证、AICc、轮廓似然和联合置信域；
4. 在诊断通过后冻结主模型。
"""
    report = report.replace("\\\\", "\\")
    (OUTPUT_DIR / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    for directory in [OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, RESULTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    data = pd.read_csv(DATA_PATH)
    time = data["time_days"].to_numpy(dtype=float)
    observed = data["recycling_tons_per_day"].to_numpy(dtype=float)

    if len(time) != 9:
        raise ValueError("题面应包含9个时点。")
    if time[0] != 0 or observed[0] != X0:
        raise ValueError("t=0 数据必须与固定初值一致。")
    if not np.all(np.diff(time) > 0):
        raise ValueError("时间必须严格递增。")
    if np.any(pd.isna(data)):
        raise ValueError("数据中不应存在缺失值。")
    if not np.all((observed > 0) & (observed <= K)):
        raise ValueError("回收量必须位于 (0,K]。")

    baseline_at_data = logistic(time, GAMMA)
    baseline_all = metrics(observed, baseline_at_data)
    baseline_dynamic = metrics(observed[1:], baseline_at_data[1:])

    effective_fit = minimize_scalar(
        lambda rate: np.sum((logistic(time[1:], rate) - observed[1:]) ** 2),
        bounds=(0.0, 0.1),
        method="bounded",
        options={"xatol": 1e-13},
    )
    if not effective_fit.success:
        raise RuntimeError("等效 Logistic 拟合失败。")
    effective_rate = float(effective_fit.x)
    effective_pred_dynamic = logistic(time[1:], effective_rate)
    effective_logistic_dynamic = metrics(
        observed[1:],
        effective_pred_dynamic,
    )

    delta_t = np.diff(time)
    interval_slope = np.diff(observed) / delta_t
    midpoint_x = (observed[:-1] + observed[1:]) / 2.0
    midpoint_ratio = midpoint_x / K
    effective_growth = interval_slope / (
        midpoint_x * (1.0 - midpoint_x / K)
    )
    alpha_fd, intercept_fd = np.polyfit(
        midpoint_ratio,
        effective_growth,
        deg=1,
    )
    beta_fd = GAMMA - intercept_fd

    audit = {
        "row_count": int(len(data)),
        "dynamic_observation_count": int(len(data) - 1),
        "time_min_days": float(time.min()),
        "time_max_days": float(time.max()),
        "min_recycling": float(observed.min()),
        "max_recycling": float(observed.max()),
        "missing_cells": int(data.isna().sum().sum()),
        "duplicate_times": int(data["time_days"].duplicated().sum()),
        "strictly_increasing_time": bool(np.all(np.diff(time) > 0)),
        "monotone_recycling": bool(np.all(np.diff(observed) >= 0)),
        "all_values_within_capacity": bool(
            np.all((observed > 0) & (observed <= K))
        ),
    }

    candidate_summary = pd.DataFrame(
        [
            {
                "model_id": "M1",
                "model_name": "等效净增长 Logistic",
                "status": "不作为主模型",
                "reason": "alpha 与 beta 仅以差值出现，结构不可辨识",
            },
            {
                "model_id": "M2",
                "model_name": "空余容量促进与存量抑制",
                "status": "不作为主模型",
                "reason": "beta>0 时 K 不再是平衡点",
            },
            {
                "model_id": "M3",
                "model_name": "状态依赖促进与常数抑制",
                "status": "进入阶段2",
                "reason": "量纲一致、保持 K、可形成阈值且无额外参数",
            },
        ]
    )
    candidate_summary.to_csv(
        TABLES_DIR / "candidate_models.csv",
        index=False,
        encoding="utf-8-sig",
    )

    interval_table = pd.DataFrame(
        {
            "interval_start_day": time[:-1],
            "interval_end_day": time[1:],
            "midpoint_x_over_K": midpoint_ratio,
            "observed_slope_tons_per_day2": interval_slope,
            "effective_growth_rate_per_day": effective_growth,
        }
    )
    interval_table.to_csv(
        TABLES_DIR / "interval_growth_diagnostics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    results = {
        "fixed_parameters": {"x0": X0, "K": K, "gamma": GAMMA},
        "data_audit": audit,
        "baseline_metrics_all_9_points": baseline_all,
        "baseline_metrics_dynamic_8_points": baseline_dynamic,
        "effective_logistic": {
            "effective_rate_per_day": effective_rate,
            "metrics_dynamic_8_points": effective_logistic_dynamic,
            "identifiability": "only gamma + alpha - beta is identifiable",
        },
        "finite_difference_structure_screening": {
            "alpha_slope_per_day": float(alpha_fd),
            "intercept_per_day": float(intercept_fd),
            "implied_beta_per_day": float(beta_fd),
            "warning": "screening only; not a formal parameter estimate",
        },
    }
    (RESULTS_DIR / "stage1_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_baseline_plot(time, observed, baseline_at_data)
    save_growth_diagnostics_plot(
        midpoint_ratio,
        effective_growth,
        float(alpha_fd),
        float(intercept_fd),
    )
    write_report(
        audit,
        baseline_all,
        baseline_dynamic,
        effective_logistic_dynamic,
        effective_rate,
        float(alpha_fd),
        float(beta_fd),
    )

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
