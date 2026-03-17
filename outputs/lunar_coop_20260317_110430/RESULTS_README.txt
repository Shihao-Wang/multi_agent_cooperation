月面异构多智能体协同仿真输出说明
输出时间: 2026-03-17T11:04:33

CSV 文件:
1. step_data.csv: 每步每智能体状态、能耗、一致性误差、异常信息（含 algorithm_display）。
2. task_data.csv: 任务进度、完成状态、完成时刻（含 algorithm_display）。
3. assignment_matrix_records.csv: 任务分配记录（任务ID列表，含 algorithm_display）。
4. role_records.csv: 协同角色记录（coordinator/relay/executor等，含 algorithm_display）。
5. metrics_summary.csv: 各算法平均性能指标与综合评分（含 algorithm_display）。

对比算法:
1. Proposed (4-Module Integrated): 四模块整体方法。
2. Baseline-A: 集中式全局分配（匈牙利）+ 固定拓扑控制。
3. Baseline-B: 拍卖/CBBA 分配 + 局部规则控制。
4. Baseline-C: 最近任务贪心 + 无重组。

图像文件:
1. fig_trajectory_proposed.png: 指定算法的智能体轨迹图。
2. fig_task_completion_time_bar.png: 平均任务完成时间柱状图（图例联动显示）。
3. fig_energy_consumption_bar.png: 平均能耗对比图（图例联动显示）。
4. fig_consensus_error_edge_curve.png: 边一致性误差随时间曲线（图例联动显示）。
5. fig_consensus_error_global_curve.png: 全局一致性误差随时间曲线（图例联动显示）。
6. fig_anomaly_trigger_recovery.png: 异常触发与恢复过程图（图例联动显示）。
7. fig_comprehensive_score_bar.png: 综合评分对比图（图例联动显示）。