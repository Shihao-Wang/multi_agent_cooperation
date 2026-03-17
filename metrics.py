"""性能指标计算模块。"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from config import SimulationConfig


def compute_episode_metrics(step_df: pd.DataFrame, task_df: pd.DataFrame, config: SimulationConfig) -> Dict[str, float]:
    total_tasks = len(task_df)
    completed_tasks = int(task_df["completed"].sum())
    completion_rate = completed_tasks / max(1, total_tasks)

    completed_times = task_df.loc[task_df["completed"] == 1, "completion_step"].values
    avg_task_time = float(np.mean(completed_times)) if len(completed_times) > 0 else float(config.max_steps)

    avg_energy = float(step_df.groupby("agent_id")["energy_cost"].sum().mean())
    avg_con_err_global = float(step_df["consensus_error_global"].mean())
    avg_con_err_edge = float(step_df["consensus_error_edge"].mean())
    avg_con_err = avg_con_err_edge

    recovery_records = step_df.loc[step_df["anomaly_recovery_time"] >= 0, "anomaly_recovery_time"].values
    anomaly_triggered = bool((step_df["anomaly_count"] > 0).any())
    if len(recovery_records) > 0:
        avg_recovery = float(np.mean(recovery_records))
    else:
        avg_recovery = float(config.max_steps) if anomaly_triggered else 0.0

    final_load = step_df.groupby("agent_id")["load_ratio"].last().values
    load_std = float(np.std(final_load)) if len(final_load) > 0 else 1.0
    load_balance = 1.0 / (1.0 + load_std)

    return {
        "task_completion_rate": completion_rate,
        "avg_task_completion_time": avg_task_time,
        "avg_energy_consumption": avg_energy,
        "avg_consensus_error": avg_con_err,
        "avg_consensus_error_global": avg_con_err_global,
        "avg_consensus_error_edge": avg_con_err_edge,
        "avg_recovery_time": avg_recovery,
        "load_balance": load_balance,
    }


def aggregate_run_metrics(run_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    if not run_metrics:
        return {}
    keys = run_metrics[0].keys()
    return {k: float(np.mean([m[k] for m in run_metrics])) for k in keys}


def compute_comprehensive_score(metric_table: pd.DataFrame, config: SimulationConfig) -> pd.DataFrame:
    df = metric_table.copy()
    benefit_cols = ["task_completion_rate", "load_balance"]
    cost_cols = ["avg_task_completion_time", "avg_energy_consumption", "avg_consensus_error", "avg_recovery_time"]

    norm = pd.DataFrame(index=df.index)
    for col in benefit_cols:
        mn, mx = df[col].min(), df[col].max()
        norm[col] = (df[col] - mn) / (mx - mn + 1e-9)
    for col in cost_cols:
        mn, mx = df[col].min(), df[col].max()
        norm[col] = (mx - df[col]) / (mx - mn + 1e-9)

    score = np.zeros(len(df), dtype=float)
    for col, w in config.score_weights.items():
        score += w * norm[col].values
    df["comprehensive_score"] = score
    return df
