"""问题3：平衡点、稳定性、安全边界与混合运维风险模型。"""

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
PROBLEM2_OUTPUT = PROJECT_ROOT / "problems" / "problem2" / "output"
RESULT_INPUT = PROBLEM2_OUTPUT / "results" / "problem2_results.json"
BOOTSTRAP_INPUT = (
    PROBLEM2_OUTPUT / "results" / "wild_bootstrap_samples.csv"
)
OUTPUT_DIR = PROBLEM_DIR / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
RESULTS_DIR = OUTPUT_DIR / "results"

STRESS_CENTER_DAY = 90.0
STRESS_WIDTH_DAYS = 30.0
STRESS_ALPHA_REDUCTION = 0.05
STRESS_BETA_INCREMENT = 0.002
SHOCK_DAY = 90.0
SHOCK_SCENARIOS = (
    ("temporary_stress_only", 0.00),
    ("temporary_stress_plus_10pct_shock", 0.10),
    ("temporary_stress_plus_30pct_shock", 0.30),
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
            "grid.alpha": 0.22,
        }
    )


def load_frozen_inputs() -> tuple[dict[str, object], pd.DataFrame]:
    """读取问题2冻结参数和联合bootstrap样本。"""
    result = json.loads(RESULT_INPUT.read_text(encoding="utf-8"))
    bootstrap = pd.read_csv(BOOTSTRAP_INPUT)
    return result, bootstrap


def growth_function(
    recycling: np.ndarray | float,
    alpha: float,
    beta: float,
    *,
    capacity: float,
    gamma: float,
) -> np.ndarray:
    """计算问题2常参数模型的状态变化速度。"""
    x = np.asarray(recycling, dtype=float)
    return x * (1.0 - x / capacity) * (
        gamma + alpha * x / capacity - beta
    )


def critical_threshold(
    alpha: float,
    beta: float,
    *,
    capacity: float,
    gamma: float,
) -> float:
    """返回内部阈值；alpha为零时返回NaN。"""
    if alpha <= 0.0:
        return float("nan")
    return float(capacity * (beta - gamma) / alpha)


def net_growth_margin(
    recycling: np.ndarray | float,
    alpha: np.ndarray | float,
    beta: np.ndarray | float,
    *,
    capacity: float,
    gamma: float,
) -> np.ndarray:
    """计算当前状态下的净增长裕度M。"""
    return (
        gamma
        + np.asarray(alpha, dtype=float)
        * np.asarray(recycling, dtype=float)
        / capacity
        - np.asarray(beta, dtype=float)
    )


def classify_regime(alpha: float, beta: float, gamma: float) -> str:
    """按常参数模型的平衡点结构划分运行区域。"""
    tolerance = 1e-12
    if alpha <= tolerance:
        if beta < gamma - tolerance:
            return "net_growth_logistic"
        if beta > gamma + tolerance:
            return "net_decline_logistic"
        return "neutral_continuum"
    if beta <= gamma + tolerance:
        return "globally_robust"
    if beta < gamma + alpha - tolerance:
        return "bistable"
    if abs(beta - gamma - alpha) <= tolerance:
        return "high_state_boundary"
    return "structural_decline"


def equilibrium_table(
    alpha: float,
    beta: float,
    *,
    capacity: float,
    gamma: float,
) -> pd.DataFrame:
    """列出当前拟合参数下的平衡点、导数和稳定性。"""
    tolerance = 1e-12
    xc = critical_threshold(
        alpha,
        beta,
        capacity=capacity,
        gamma=gamma,
    )
    derivative_zero = gamma - beta
    derivative_capacity = -(gamma + alpha - beta)
    if abs(derivative_zero) <= tolerance:
        zero_stability = "nonhyperbolic"
    elif derivative_zero < 0.0:
        zero_stability = "stable"
    else:
        zero_stability = "unstable"
    if abs(derivative_capacity) <= tolerance:
        capacity_stability = "nonhyperbolic"
    elif derivative_capacity < 0.0:
        capacity_stability = "stable"
    else:
        capacity_stability = "unstable"
    threshold_is_interior = bool(0.0 < xc < capacity)
    records = [
        {
            "equilibrium": "x=0",
            "value_tons_per_day": 0.0,
            "derivative": derivative_zero,
            "stability": zero_stability,
            "physical": True,
        },
        {
            "equilibrium": "x=xc",
            "value_tons_per_day": xc,
            "derivative": (
                alpha
                * xc
                * (1.0 - xc / capacity)
                / capacity
            ),
            "stability": (
                "unstable"
                if threshold_is_interior
                else "not_interior"
            ),
            "physical": threshold_is_interior,
        },
        {
            "equilibrium": "x=K",
            "value_tons_per_day": capacity,
            "derivative": derivative_capacity,
            "stability": capacity_stability,
            "physical": True,
        },
    ]
    return pd.DataFrame(records)


def simulate_constant(
    initial_value: float,
    times: np.ndarray,
    alpha: float,
    beta: float,
    *,
    capacity: float,
    gamma: float,
) -> np.ndarray:
    """求解常参数模型轨迹。"""
    times = np.asarray(times, dtype=float)

    def rhs(_: float, state: np.ndarray) -> np.ndarray:
        return np.array(
            [
                growth_function(
                    state[0],
                    alpha,
                    beta,
                    capacity=capacity,
                    gamma=gamma,
                )
            ]
        )

    solution = solve_ivp(
        rhs,
        (float(times[0]), float(times[-1])),
        [initial_value],
        t_eval=times,
        rtol=2e-9,
        atol=1e-7,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y[0]


def stress_parameters(
    time: np.ndarray | float,
    alpha: float,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """构造只用于风险演示的平滑临时运维压力。"""
    t = np.asarray(time, dtype=float)
    stress = np.exp(
        -0.5 * ((t - STRESS_CENTER_DAY) / STRESS_WIDTH_DAYS) ** 2
    )
    alpha_t = alpha * (1.0 - STRESS_ALPHA_REDUCTION * stress)
    beta_t = beta + STRESS_BETA_INCREMENT * stress
    return alpha_t, beta_t


def simulate_hybrid_scenario(
    shock_fraction: float,
    times: np.ndarray,
    alpha: float,
    beta: float,
    *,
    initial_value: float,
    capacity: float,
    gamma: float,
) -> tuple[np.ndarray, dict[str, float | bool]]:
    """模拟时变参数过程，并在指定时刻施加一次比例冲击。"""
    times = np.asarray(times, dtype=float)
    if not 0.0 <= shock_fraction < 1.0:
        raise ValueError("冲击比例必须位于[0,1)内。")
    if SHOCK_DAY not in times:
        raise ValueError("时间网格必须包含冲击时刻。")

    def rhs(time: float, state: np.ndarray) -> np.ndarray:
        alpha_t, beta_t = stress_parameters(time, alpha, beta)
        return np.array(
            [
                growth_function(
                    state[0],
                    float(alpha_t),
                    float(beta_t),
                    capacity=capacity,
                    gamma=gamma,
                )
            ]
        )

    pre_times = times[times <= SHOCK_DAY]
    post_times = times[times >= SHOCK_DAY]
    pre_solution = solve_ivp(
        rhs,
        (float(times[0]), SHOCK_DAY),
        [initial_value],
        t_eval=pre_times,
        rtol=2e-9,
        atol=1e-7,
    )
    if not pre_solution.success:
        raise RuntimeError(pre_solution.message)
    pre_shock = float(pre_solution.y[0, -1])
    post_shock = (1.0 - shock_fraction) * pre_shock

    post_solution = solve_ivp(
        rhs,
        (SHOCK_DAY, float(times[-1])),
        [post_shock],
        t_eval=post_times,
        rtol=2e-9,
        atol=1e-7,
    )
    if not post_solution.success:
        raise RuntimeError(post_solution.message)

    trajectory = np.concatenate(
        [pre_solution.y[0, :-1], post_solution.y[0]]
    )
    alpha_shock, beta_shock = stress_parameters(
        SHOCK_DAY,
        alpha,
        beta,
    )
    threshold_shock = critical_threshold(
        float(alpha_shock),
        float(beta_shock),
        capacity=capacity,
        gamma=gamma,
    )
    critical_shock_fraction = 1.0 - threshold_shock / pre_shock
    summary = {
        "shock_fraction": shock_fraction,
        "pre_shock_tons_per_day": pre_shock,
        "post_shock_tons_per_day": post_shock,
        "threshold_at_shock_tons_per_day": threshold_shock,
        "critical_shock_fraction_at_shock": critical_shock_fraction,
        "post_shock_above_threshold": bool(post_shock > threshold_shock),
        "day365_tons_per_day": float(trajectory[-1]),
    }
    return trajectory, summary


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    """返回2.5%和97.5%分位数。"""
    lower, upper = np.quantile(values, [0.025, 0.975])
    return float(lower), float(upper)


def save_phase_and_trajectory_plot(
    alpha: float,
    beta: float,
    *,
    initial_value: float,
    capacity: float,
    gamma: float,
    threshold: float,
) -> None:
    """绘制相线函数和阈值两侧的长期轨迹。"""
    x_grid = np.linspace(0.0, capacity, 800)
    rate = growth_function(
        x_grid,
        alpha,
        beta,
        capacity=capacity,
        gamma=gamma,
    )
    time_grid = np.linspace(0.0, 800.0, 1000)
    initial_values = [
        0.75 * threshold,
        0.95 * threshold,
        1.05 * threshold,
        initial_value,
        0.95 * capacity,
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.0, 5.0),
        constrained_layout=True,
    )
    ax = axes[0]
    ax.plot(x_grid, rate, color="#3366AA", linewidth=2.2)
    ax.axhline(0.0, color="#666666", linewidth=1.0)
    for value, label, color in [
        (0.0, r"$0$（稳定）", "#CC6677"),
        (threshold, r"$x_c$（不稳定）", "#AA3377"),
        (capacity, r"$K$（稳定）", "#228833"),
    ]:
        ax.scatter([value], [0.0], color=color, s=48, zorder=3)
        ax.annotate(label, (value, 0.0), xytext=(4, 8), textcoords="offset points")
    ax.set_xlabel("日均回收量 x（吨/天）")
    ax.set_ylabel(r"$\mathrm{d}x/\mathrm{d}t$（吨/天$^2$）")
    ax.set_title("常参数模型增长函数与三个平衡点")

    ax = axes[1]
    colors = ["#CC6677", "#AA3377", "#44AA99", "#4477AA", "#228833"]
    for x_start, color in zip(initial_values, colors):
        trajectory = simulate_constant(
            x_start,
            time_grid,
            alpha,
            beta,
            capacity=capacity,
            gamma=gamma,
        )
        ax.plot(
            time_grid,
            trajectory,
            color=color,
            linewidth=1.8,
            label=f"x(0)={x_start:.0f}",
        )
    ax.axhline(
        threshold,
        color="#AA3377",
        linestyle="--",
        linewidth=1.4,
        label=fr"$x_c={threshold:.0f}$",
    )
    ax.axhline(
        capacity,
        color="#228833",
        linestyle=":",
        linewidth=1.4,
        label=fr"$K={capacity:.0f}$",
    )
    ax.set_xlabel("时间（天）")
    ax.set_ylabel("日均回收量（吨/天）")
    ax.set_title("临界阈值两侧的长期轨迹")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(
        FIGURES_DIR / "phase_line_and_trajectories.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def save_parameter_safety_map(
    alpha: float,
    beta: float,
    bootstrap: pd.DataFrame,
    *,
    current_recycling: float,
    capacity: float,
    gamma: float,
) -> None:
    """绘制alpha-beta平面中的安全域和当前状态边界。"""
    alpha_grid = np.linspace(0.0, 0.10, 500)
    high_boundary = gamma + alpha_grid
    current_boundary = gamma + alpha_grid * current_recycling / capacity

    fig, ax = plt.subplots(figsize=(8.2, 6.3), constrained_layout=True)
    ax.fill_between(
        alpha_grid,
        0.0,
        gamma,
        color="#BBE3C1",
        alpha=0.85,
        label=r"全局稳健：$\beta\leq\gamma$",
    )
    ax.fill_between(
        alpha_grid,
        gamma,
        np.minimum(high_boundary, 0.10),
        color="#FFE6A3",
        alpha=0.82,
        label=r"双稳态：$\gamma<\beta<\gamma+\alpha$",
    )
    ax.fill_between(
        alpha_grid,
        np.minimum(high_boundary, 0.10),
        0.10,
        color="#F4B6B6",
        alpha=0.72,
        label=r"结构衰退：$\beta\geq\gamma+\alpha$",
    )
    ax.axhline(gamma, color="#228833", linewidth=1.8)
    ax.plot(
        alpha_grid,
        high_boundary,
        color="#AA3377",
        linewidth=1.8,
    )
    ax.plot(
        alpha_grid,
        current_boundary,
        color="#4477AA",
        linewidth=1.8,
        linestyle="--",
        label=fr"当前状态边界 $x={current_recycling:.0f}$",
    )
    sample = bootstrap.iloc[:: max(1, len(bootstrap) // 250)]
    ax.scatter(
        sample["alpha"],
        sample["beta"],
        s=11,
        color="#666666",
        alpha=0.25,
        edgecolors="none",
        label="问题2联合bootstrap样本",
    )
    ax.scatter(
        [alpha],
        [beta],
        marker="X",
        s=90,
        color="#332288",
        zorder=5,
        label="拟合参数",
    )
    ax.set_xlim(0.0, 0.10)
    ax.set_ylim(0.0, 0.10)
    ax.set_xlabel(r"促进系数 $\alpha$（天$^{-1}$）")
    ax.set_ylabel(r"抑制系数 $\beta$（天$^{-1}$）")
    ax.set_title(r"$\alpha$-$\beta$ 参数安全域")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(
        FIGURES_DIR / "alpha_beta_safety_map.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def save_bifurcation_plot(
    alpha: float,
    *,
    capacity: float,
    gamma: float,
) -> None:
    """在固定alpha下绘制平衡点随beta变化的分岔图。"""
    beta_grid = np.linspace(0.0, 0.09, 900)
    threshold = capacity * (beta_grid - gamma) / alpha
    internal = (threshold >= 0.0) & (threshold <= capacity)
    zero_stable = beta_grid > gamma
    capacity_stable = beta_grid < gamma + alpha

    fig, ax = plt.subplots(figsize=(8.6, 5.6), constrained_layout=True)
    ax.plot(
        beta_grid[~zero_stable],
        np.zeros(np.sum(~zero_stable)),
        color="#CC6677",
        linestyle="--",
        linewidth=2.0,
        label="不稳定平衡点",
    )
    ax.plot(
        beta_grid[zero_stable],
        np.zeros(np.sum(zero_stable)),
        color="#228833",
        linewidth=2.2,
        label="稳定平衡点",
    )
    ax.plot(
        beta_grid[capacity_stable],
        np.full(np.sum(capacity_stable), capacity),
        color="#228833",
        linewidth=2.2,
    )
    ax.plot(
        beta_grid[~capacity_stable],
        np.full(np.sum(~capacity_stable), capacity),
        color="#CC6677",
        linestyle="--",
        linewidth=2.0,
    )
    ax.plot(
        beta_grid[internal],
        threshold[internal],
        color="#AA3377",
        linestyle="--",
        linewidth=2.0,
        label=r"内部阈值 $x_c$",
    )
    ax.axvline(gamma, color="#4477AA", linestyle=":", linewidth=1.5)
    ax.axvline(
        gamma + alpha,
        color="#4477AA",
        linestyle=":",
        linewidth=1.5,
    )
    ax.text(gamma, 0.48 * capacity, r"$\beta=\gamma$", rotation=90)
    ax.text(
        gamma + alpha,
        0.38 * capacity,
        r"$\beta=\gamma+\alpha$",
        rotation=90,
    )
    ax.set_xlim(0.0, 0.09)
    ax.set_ylim(-0.03 * capacity, 1.05 * capacity)
    ax.set_xlabel(r"抑制系数 $\beta$（天$^{-1}$）")
    ax.set_ylabel("平衡回收量（吨/天）")
    ax.set_title(
        fr"固定 $\alpha={alpha:.5f}$ 时的平衡点分岔"
    )
    ax.legend(frameon=False)
    fig.savefig(
        FIGURES_DIR / "beta_bifurcation.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def save_hybrid_scenario_plot(
    scenario_table: pd.DataFrame,
    alpha: float,
    beta: float,
    *,
    capacity: float,
    gamma: float,
) -> None:
    """绘制时变压力和离散冲击的示例轨迹。"""
    time = np.sort(scenario_table["time_day"].unique())
    alpha_t, beta_t = stress_parameters(time, alpha, beta)
    threshold_t = capacity * (beta_t - gamma) / alpha_t

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9.5, 7.4),
        gridspec_kw={"height_ratios": [2.1, 1.0]},
        constrained_layout=True,
    )
    ax = axes[0]
    colors = ["#4477AA", "#228833", "#CC6677"]
    labels = ["仅临时压力", "临时压力+10%冲击", "临时压力+30%冲击"]
    for (scenario, group), color, label in zip(
        scenario_table.groupby("scenario", sort=False),
        colors,
        labels,
    ):
        ax.plot(
            group["time_day"],
            group["recycling_tons_per_day"],
            color=color,
            linewidth=2.0,
            label=label,
        )
    ax.plot(
        time,
        threshold_t,
        color="#AA3377",
        linestyle="--",
        linewidth=1.6,
        label=r"瞬时阈值 $x_c(t)$",
    )
    ax.axvline(
        SHOCK_DAY,
        color="#666666",
        linestyle=":",
        linewidth=1.3,
    )
    ax.set_ylabel("日均回收量（吨/天）")
    ax.set_title("时变运维压力与离散故障冲击情景")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    ax.plot(
        time,
        alpha_t,
        color="#228833",
        linewidth=1.8,
        label=r"$\alpha(t)$",
    )
    ax.plot(
        time,
        beta_t,
        color="#CC6677",
        linewidth=1.8,
        label=r"$\beta(t)$",
    )
    ax.axvline(
        SHOCK_DAY,
        color="#666666",
        linestyle=":",
        linewidth=1.3,
        label="冲击时刻",
    )
    ax.set_xlabel("时间（天）")
    ax.set_ylabel(r"参数（天$^{-1}$）")
    ax.legend(frameon=False, ncol=3)
    fig.savefig(
        FIGURES_DIR / "hybrid_risk_scenarios.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def write_report(results: dict[str, object]) -> None:
    """生成问题3计算报告。"""
    estimates = results["frozen_parameters"]
    safety = results["safety_boundaries"]
    robust = results["bootstrap_joint_safety"]
    report = rf"""# A题问题3执行报告：稳定性、安全边界与动态风险

## 1. 常参数模型

问题2冻结模型为：

\[
\dot x=x\left(1-\frac{{x}}{{K}}\right)
\left(\gamma+\alpha\frac{{x}}{{K}}-\beta\right).
\]

拟合参数为 \(\alpha={estimates["alpha"]:.8f}\) 天\(^{{-1}}\)、
\(\beta={estimates["beta"]:.8f}\) 天\(^{{-1}}\)。当前属于双稳态区：

\[
\gamma<\beta<\gamma+\alpha.
\]

三个平衡点为 \(0\)、\(x_c={safety["critical_threshold_tons_per_day"]:.1f}\) 吨/天和
\(K={estimates["K"]:.0f}\) 吨/天，其中 \(0,K\) 稳定，\(x_c\) 不稳定。

## 2. 数值安全边界

- 全局稳健边界：\(\beta\le {safety["global_beta_limit"]:.5f}\)；
- 高回收平衡点稳定边界：\(\beta<{safety["high_state_beta_limit"]:.5f}\)；
- 在 \(x_0={estimates["x0"]:.0f}\) 处不继续下降：\(\beta<{safety["current_state_beta_limit"]:.5f}\)；
- 当前净增长裕度：\(M(x_0)={safety["current_net_margin"]:.6f}\) 天\(^{{-1}}\)；
- 当前数量裕度：\(D(x_0)={safety["current_quantity_margin_tons_per_day"]:.1f}\) 吨/天；
- 当前临界冲击比例：\(\kappa_c={safety["current_critical_shock_fraction"]:.2%}\)。

按问题2的600组联合wild bootstrap样本，当前净增长裕度的小样本近似95%区间为
[{robust["net_margin_95"][0]:.6f}, {robust["net_margin_95"][1]:.6f}]，
数量裕度区间为 [{robust["quantity_margin_95"][0]:.0f}, {robust["quantity_margin_95"][1]:.0f}]
吨/天，临界冲击比例区间为
[{robust["critical_shock_fraction_95"][0]:.2%}, {robust["critical_shock_fraction_95"][1]:.2%}]。
这些区间仍受8个有效观测点的小样本限制。

## 3. 改进的混合风险模型

连续阶段采用时变参数：

\[
\dot x=x\left(1-\frac{{x}}{{K}}\right)
\left[\gamma+\alpha(t)\frac{{x}}{{K}}-\beta(t)\right].
\]

突发故障时采用状态跳变：

\[
x(\tau_j^+)=(1-\kappa_j)x(\tau_j^-).
\]

该改进保留问题2中 \(\alpha,\beta\) 的含义，并用 \(\kappa_j\) 单独表示瞬时掉量。
非自治模型不使用常数意义下的固定平衡点，而使用冻结时间阈值
\(x_c(t)=K[\beta(t)-\gamma]/\alpha(t)\)、净增长裕度
\(M(t)\) 和冲击裕度 \(\kappa_c(t)=1-x_c(t)/x(\tau_j^-)\)。

## 4. 结论

拟合状态虽位于高回收吸引域，但不属于对任意正初值均安全的全局稳健区。
监测时必须同时检查参数是否跨越结构边界、当前状态是否高于瞬时阈值，
以及突发冲击是否超过临界比例。情景参数只用于风险演示，不是由当前8个动态点拟合的新参数。
"""
    report = report.replace("\\\\", "\\")
    (OUTPUT_DIR / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    """运行问题3的完整分析并保存结果。"""
    for directory in [OUTPUT_DIR, FIGURES_DIR, TABLES_DIR, RESULTS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    problem2_result, bootstrap = load_frozen_inputs()
    fixed = problem2_result["fixed_parameters"]
    estimates = problem2_result["m3_estimates"]
    x0 = float(fixed["x0"])
    capacity = float(fixed["K"])
    gamma = float(fixed["gamma"])
    alpha = float(estimates["alpha"])
    beta = float(estimates["beta"])

    regime = classify_regime(alpha, beta, gamma)
    threshold = critical_threshold(
        alpha,
        beta,
        capacity=capacity,
        gamma=gamma,
    )
    equilibria = equilibrium_table(
        alpha,
        beta,
        capacity=capacity,
        gamma=gamma,
    )
    equilibria.to_csv(
        TABLES_DIR / "equilibria.csv",
        index=False,
        encoding="utf-8-sig",
    )

    beta_global = gamma
    beta_high = gamma + alpha
    beta_current = float(
        gamma + alpha * x0 / capacity
    )
    current_margin = float(
        net_growth_margin(
            x0,
            alpha,
            beta,
            capacity=capacity,
            gamma=gamma,
        )
    )
    quantity_margin = x0 - threshold
    critical_shock = 1.0 - threshold / x0

    bootstrap_alpha = bootstrap["alpha"].to_numpy(dtype=float)
    bootstrap_beta = bootstrap["beta"].to_numpy(dtype=float)
    bootstrap_threshold = (
        capacity * (bootstrap_beta - gamma) / bootstrap_alpha
    )
    bootstrap_margin = (
        gamma
        + bootstrap_alpha * x0 / capacity
        - bootstrap_beta
    )
    bootstrap_quantity_margin = x0 - bootstrap_threshold
    bootstrap_critical_shock = 1.0 - bootstrap_threshold / x0
    bootstrap_safety = pd.DataFrame(
        {
            "alpha": bootstrap_alpha,
            "beta": bootstrap_beta,
            "critical_threshold_tons_per_day": bootstrap_threshold,
            "net_margin_at_x0_per_day": bootstrap_margin,
            "quantity_margin_at_x0_tons_per_day": (
                bootstrap_quantity_margin
            ),
            "critical_shock_fraction_at_x0": bootstrap_critical_shock,
        }
    )
    bootstrap_safety.to_csv(
        TABLES_DIR / "bootstrap_safety_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    time_grid = np.linspace(0.0, 365.0, 731)
    scenario_frames: list[pd.DataFrame] = []
    scenario_summaries: list[dict[str, float | bool | str]] = []
    for scenario_name, shock_fraction in SHOCK_SCENARIOS:
        trajectory, summary = simulate_hybrid_scenario(
            shock_fraction,
            time_grid,
            alpha,
            beta,
            initial_value=x0,
            capacity=capacity,
            gamma=gamma,
        )
        scenario_frames.append(
            pd.DataFrame(
                {
                    "scenario": scenario_name,
                    "time_day": time_grid,
                    "recycling_tons_per_day": trajectory,
                }
            )
        )
        scenario_summaries.append(
            {"scenario": scenario_name, **summary}
        )
    scenario_table = pd.concat(scenario_frames, ignore_index=True)
    scenario_table.to_csv(
        TABLES_DIR / "hybrid_scenario_trajectories.csv",
        index=False,
        encoding="utf-8-sig",
    )
    scenario_summary_table = pd.DataFrame(scenario_summaries)
    scenario_summary_table.to_csv(
        TABLES_DIR / "hybrid_scenario_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    safety_table = pd.DataFrame(
        [
            {
                "boundary": "global_robust_beta_limit",
                "value": beta_global,
                "unit": "day^-1",
            },
            {
                "boundary": "high_state_beta_limit",
                "value": beta_high,
                "unit": "day^-1",
            },
            {
                "boundary": "current_state_beta_limit",
                "value": beta_current,
                "unit": "day^-1",
            },
            {
                "boundary": "critical_threshold",
                "value": threshold,
                "unit": "tons/day",
            },
            {
                "boundary": "current_quantity_margin",
                "value": quantity_margin,
                "unit": "tons/day",
            },
            {
                "boundary": "current_critical_shock_fraction",
                "value": critical_shock,
                "unit": "dimensionless",
            },
        ]
    )
    safety_table.to_csv(
        TABLES_DIR / "safety_boundaries.csv",
        index=False,
        encoding="utf-8-sig",
    )

    results = {
        "source": "problems/problem2/output/results/problem2_results.json",
        "frozen_parameters": {
            "x0": x0,
            "K": capacity,
            "gamma": gamma,
            "alpha": alpha,
            "beta": beta,
        },
        "constant_model": {
            "regime": regime,
            "equilibria": equilibria.to_dict(orient="records"),
        },
        "safety_boundaries": {
            "global_beta_limit": beta_global,
            "high_state_beta_limit": beta_high,
            "current_state_beta_limit": beta_current,
            "critical_threshold_tons_per_day": threshold,
            "current_net_margin": current_margin,
            "current_quantity_margin_tons_per_day": quantity_margin,
            "current_critical_shock_fraction": critical_shock,
            "minimum_alpha_for_high_state_at_fitted_beta": (
                beta - gamma
            ),
            "minimum_alpha_for_current_state_at_fitted_beta": (
                (beta - gamma) * capacity / x0
            ),
        },
        "bootstrap_joint_safety": {
            "method": (
                "derived from problem2 joint wild-bootstrap samples; "
                "small-sample approximate"
            ),
            "replicates": int(len(bootstrap_safety)),
            "net_margin_95": percentile_interval(bootstrap_margin),
            "quantity_margin_95": percentile_interval(
                bootstrap_quantity_margin
            ),
            "critical_shock_fraction_95": percentile_interval(
                bootstrap_critical_shock
            ),
            "fraction_with_positive_current_margin": float(
                np.mean(bootstrap_margin > 0.0)
            ),
            "fraction_with_x0_above_threshold": float(
                np.mean(bootstrap_quantity_margin > 0.0)
            ),
        },
        "hybrid_model": {
            "continuous_equation": (
                "dx/dt=x*(1-x/K)*(gamma+alpha(t)*x/K-beta(t))"
            ),
            "shock_rule": "x(tau+)=（1-kappa）*x(tau-)",
            "frozen_threshold": (
                "xc(t)=K*(beta(t)-gamma)/alpha(t)"
            ),
            "critical_shock_fraction": (
                "kappa_c(t)=1-xc(t)/x(tau-)"
            ),
            "scenario_parameters_not_fitted": {
                "stress_center_day": STRESS_CENTER_DAY,
                "stress_width_days": STRESS_WIDTH_DAYS,
                "maximum_alpha_reduction_fraction": (
                    STRESS_ALPHA_REDUCTION
                ),
                "maximum_beta_increment_per_day": (
                    STRESS_BETA_INCREMENT
                ),
                "shock_day": SHOCK_DAY,
            },
            "scenario_summary": scenario_summaries,
        },
        "cautions": [
            "all observations lie above the fitted threshold",
            "the threshold is a model-based extrapolation",
            "bootstrap safety intervals are small-sample approximations",
            "scenario stress and shock parameters are illustrative",
        ],
    }
    (RESULTS_DIR / "problem3_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_phase_and_trajectory_plot(
        alpha,
        beta,
        initial_value=x0,
        capacity=capacity,
        gamma=gamma,
        threshold=threshold,
    )
    save_parameter_safety_map(
        alpha,
        beta,
        bootstrap,
        current_recycling=x0,
        capacity=capacity,
        gamma=gamma,
    )
    save_bifurcation_plot(
        alpha,
        capacity=capacity,
        gamma=gamma,
    )
    save_hybrid_scenario_plot(
        scenario_table,
        alpha,
        beta,
        capacity=capacity,
        gamma=gamma,
    )
    write_report(results)

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
