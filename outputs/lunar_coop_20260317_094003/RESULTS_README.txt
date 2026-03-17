月面异构多智能体协同仿真输出说明
输出时间: 2026-03-17T09:40:06

CSV 文件:
1. step_data.csv: 每步每智能体状态、能耗、一致性误差、异常信息。
2. task_data.csv: 任务进度、完成状态、完成时刻。
3. assignment_matrix_records.csv: 任务分配记录（任务ID列表）。
4. role_records.csv: 协同角色记录（coordinator/relay/executor等）。
5. metrics_summary.csv: 各算法平均性能指标与综合评分。

图像文件:
1. fig_trajectory_proposed.png: 本发明方法下轨迹图。
2. fig_task_completion_time_bar.png: 平均任务完成时间柱状图。
3. fig_energy_consumption_bar.png: 平均能耗对比图。
4. fig_consensus_error_curve.png: 一致性误差随时间曲线。
5. fig_anomaly_trigger_recovery.png: 异常触发与恢复过程图。
6. fig_comprehensive_score_bar.png: 综合评分对比图。

参数替换建议:
修改 config.py 中场景规模、权重参数(alpha/beta/gamma/omega)、阈值和扰动模型，
即可快速映射到专利实施例中的具体作业区域、智能体配置和异常条件。