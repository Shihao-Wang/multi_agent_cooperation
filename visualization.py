"""绘图模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd


def _apply_label_mapping(df: pd.DataFrame, col: str, labels: Dict[str, str], order: List[str]) -> pd.DataFrame:
    out = df.copy()
    out[col] = out[col].map(labels).fillna(out[col])
    ordered_labels = [labels.get(k, k) for k in order if k in labels]
    remaining = [v for v in out[col].unique().tolist() if v not in ordered_labels]
    out[col] = pd.Categorical(out[col], categories=ordered_labels + remaining, ordered=True)
    return out.sort_values(col)


def save_line_plot(df: pd.DataFrame, x: str, y: str, hue: str, title: str, path: Path) -> None:
    plt.figure(figsize=(8, 5))
    for name, group in df.groupby(hue, observed=False):
        group = group.sort_values(x)
        plt.plot(group[x], group[y], label=name)
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_bar_plot(df: pd.DataFrame, x: str, y: str, title: str, path: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.bar(df[x], df[y])
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_agent_trajectories(step_df: pd.DataFrame, algorithm_name: str, run_idx: int, path: Path) -> None:
    data = step_df[(step_df["algorithm"] == algorithm_name) & (step_df["run_idx"] == run_idx)]
    plt.figure(figsize=(7.5, 7))
    for aid, group in data.groupby("agent_id"):
        plt.plot(group["x"], group["y"], linewidth=1.2, label=f"agent_{aid}")
        plt.scatter(group["x"].iloc[0], group["y"].iloc[0], s=18, marker="o")
        plt.scatter(group["x"].iloc[-1], group["y"].iloc[-1], s=20, marker="x")
    plt.title(f"Trajectories - {algorithm_name} run {run_idx}")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend(ncol=3, fontsize=7)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def generate_all_figures(
    step_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    task_time_df: pd.DataFrame,
    output_dir: Path,
    algorithm_labels: Dict[str, str],
    algorithm_order: List[str],
    trajectory_algorithm: str,
) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = []

    step_plot = _apply_label_mapping(step_df, "algorithm", algorithm_labels, algorithm_order)
    metrics_plot = _apply_label_mapping(metrics_df, "algorithm", algorithm_labels, algorithm_order)
    task_time_plot = _apply_label_mapping(task_time_df, "algorithm", algorithm_labels, algorithm_order)

    traj_file = output_dir / "fig_trajectory_proposed.png"
    plot_agent_trajectories(step_df, trajectory_algorithm, 0, traj_file)
    files.append(traj_file)

    task_time_fig = output_dir / "fig_task_completion_time_bar.png"
    save_bar_plot(task_time_plot, "algorithm", "avg_task_completion_time", "Average Task Completion Time", task_time_fig)
    files.append(task_time_fig)

    energy_fig = output_dir / "fig_energy_consumption_bar.png"
    save_bar_plot(metrics_plot, "algorithm", "avg_energy_consumption", "Average Energy Consumption", energy_fig)
    files.append(energy_fig)

    con_err_edge_series = (
        step_plot.groupby(["algorithm", "step"], as_index=False, observed=False)["consensus_error_edge"]
        .mean()
        .sort_values(["algorithm", "step"])
    )
    con_err_edge_fig = output_dir / "fig_consensus_error_edge_curve.png"
    save_line_plot(
        con_err_edge_series,
        "step",
        "consensus_error_edge",
        "algorithm",
        "Edge Consensus Error vs Time",
        con_err_edge_fig,
    )
    files.append(con_err_edge_fig)

    con_err_global_series = (
        step_plot.groupby(["algorithm", "step"], as_index=False, observed=False)["consensus_error_global"]
        .mean()
        .sort_values(["algorithm", "step"])
    )
    con_err_global_fig = output_dir / "fig_consensus_error_global_curve.png"
    save_line_plot(
        con_err_global_series,
        "step",
        "consensus_error_global",
        "algorithm",
        "Global Consensus Error vs Time",
        con_err_global_fig,
    )
    files.append(con_err_global_fig)

    anomaly_series = step_plot.groupby(["algorithm", "step"], as_index=False, observed=False)["anomaly_count"].mean()
    anomaly_fig = output_dir / "fig_anomaly_trigger_recovery.png"
    save_line_plot(anomaly_series, "step", "anomaly_count", "algorithm", "Anomaly Trigger/Recovery Process", anomaly_fig)
    files.append(anomaly_fig)

    score_fig = output_dir / "fig_comprehensive_score_bar.png"
    save_bar_plot(metrics_plot, "algorithm", "comprehensive_score", "Comprehensive Score Comparison", score_fig)
    files.append(score_fig)

    return files
