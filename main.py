"""程序入口：运行多算法多次仿真并输出 CSV 与图像。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from config import SimulationConfig
from metrics import aggregate_run_metrics, compute_comprehensive_score, compute_episode_metrics
from simulator import LunarCooperationSimulator
from visualization import generate_all_figures


def main() -> None:
    config = SimulationConfig()
    np.random.seed(config.random_seed)
    algorithm_labels = config.algorithm_labels()
    algorithm_order = config.algorithm_order()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = config.ensure_output_root() / f"lunar_coop_{ts}"
    output_dir.mkdir(parents=True, exist_ok=True)

    simulator = LunarCooperationSimulator(config)
    algo_table = config.build_algorithm_table()

    all_step_frames: List[pd.DataFrame] = []
    all_task_frames: List[pd.DataFrame] = []
    all_assignment_frames: List[pd.DataFrame] = []
    all_role_frames: List[pd.DataFrame] = []
    metric_rows: List[Dict[str, float]] = []

    for algo_name, flags in algo_table.items():
        run_metrics = []
        for run_idx in range(config.num_runs):
            episode = simulator.run_episode(algo_name, flags, run_idx, output_dir)
            all_step_frames.append(episode.step_df)
            all_task_frames.append(episode.task_df)
            all_assignment_frames.append(episode.assignment_df)
            all_role_frames.append(episode.role_df)
            run_metric = compute_episode_metrics(episode.step_df, episode.task_df, config)
            run_metrics.append(run_metric)
        avg_metric = aggregate_run_metrics(run_metrics)
        avg_metric["algorithm"] = algo_name
        metric_rows.append(avg_metric)

    step_df = pd.concat(all_step_frames, ignore_index=True)
    task_df = pd.concat(all_task_frames, ignore_index=True)
    assignment_df = pd.concat(all_assignment_frames, ignore_index=True)
    role_df = pd.concat(all_role_frames, ignore_index=True)
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df = compute_comprehensive_score(metrics_df, config)
    metrics_df["algorithm_display"] = metrics_df["algorithm"].map(algorithm_labels).fillna(metrics_df["algorithm"])
    metrics_df["algorithm_order"] = metrics_df["algorithm"].apply(
        lambda x: algorithm_order.index(x) if x in algorithm_order else len(algorithm_order)
    )
    metrics_df = metrics_df.sort_values("algorithm_order").drop(columns=["algorithm_order"]).reset_index(drop=True)

    task_time_df = metrics_df[["algorithm", "avg_task_completion_time"]].copy()
    fig_files = generate_all_figures(
        step_df=step_df,
        metrics_df=metrics_df,
        task_time_df=task_time_df,
        output_dir=output_dir,
        algorithm_labels=algorithm_labels,
        algorithm_order=algorithm_order,
        trajectory_algorithm=config.trajectory_algorithm,
    )

    step_df["algorithm_display"] = step_df["algorithm"].map(algorithm_labels).fillna(step_df["algorithm"])
    task_df["algorithm_display"] = task_df["algorithm"].map(algorithm_labels).fillna(task_df["algorithm"])
    assignment_df["algorithm_display"] = assignment_df["algorithm"].map(algorithm_labels).fillna(assignment_df["algorithm"])
    role_df["algorithm_display"] = role_df["algorithm"].map(algorithm_labels).fillna(role_df["algorithm"])

    step_file = output_dir / "step_data.csv"
    task_file = output_dir / "task_data.csv"
    assignment_file = output_dir / "assignment_matrix_records.csv"
    role_file = output_dir / "role_records.csv"
    metrics_file = output_dir / "metrics_summary.csv"
    readme_file = output_dir / "RESULTS_README.txt"

    step_df.to_csv(step_file, index=False, encoding="utf-8-sig")
    task_df.to_csv(task_file, index=False, encoding="utf-8-sig")
    assignment_df.to_csv(assignment_file, index=False, encoding="utf-8-sig")
    role_df.to_csv(role_file, index=False, encoding="utf-8-sig")
    metrics_df.to_csv(metrics_file, index=False, encoding="utf-8-sig")

    readme_text = "\n".join(
        [
            "月面异构多智能体协同仿真输出说明",
            f"输出时间: {datetime.now().isoformat(timespec='seconds')}",
            "",
            "CSV 文件:",
            "1. step_data.csv: 每步每智能体状态、能耗、一致性误差、异常信息（含 algorithm_display）。",
            "2. task_data.csv: 任务进度、完成状态、完成时刻（含 algorithm_display）。",
            "3. assignment_matrix_records.csv: 任务分配记录（任务ID列表，含 algorithm_display）。",
            "4. role_records.csv: 协同角色记录（coordinator/relay/executor等，含 algorithm_display）。",
            "5. metrics_summary.csv: 各算法平均性能指标与综合评分（含 algorithm_display）。",
            "",
            "对比算法:",
            "1. Proposed (4-Module Integrated): 四模块整体方法。",
            "2. Baseline-A: 集中式全局分配（匈牙利）+ 固定拓扑控制。",
            "3. Baseline-B: 拍卖/CBBA 分配 + 局部规则控制。",
            "4. Baseline-C: 最近任务贪心 + 无重组。",
            "",
            "图像文件:",
            "1. fig_trajectory_proposed.png: 指定算法的智能体轨迹图。",
            "2. fig_task_completion_time_bar.png: 平均任务完成时间柱状图（图例联动显示）。",
            "3. fig_energy_consumption_bar.png: 平均能耗对比图（图例联动显示）。",
            "4. fig_consensus_error_edge_curve.png: 边一致性误差随时间曲线（图例联动显示）。",
            "5. fig_consensus_error_global_curve.png: 全局一致性误差随时间曲线（图例联动显示）。",
            "6. fig_anomaly_trigger_recovery.png: 异常触发与恢复过程图（图例联动显示）。",
            "7. fig_comprehensive_score_bar.png: 综合评分对比图（图例联动显示）。",
        ]
    )
    readme_file.write_text(readme_text, encoding="utf-8")

    print("仿真完成。结果目录:", output_dir)
    print("指标汇总:")
    print(metrics_df.to_string(index=False))
    print("图像文件:")
    for f in fig_files:
        print(" -", f.name)


if __name__ == "__main__":
    main()
