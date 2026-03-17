"""参数配置模块。"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class AlgorithmFlags:
    """不同算法开关。"""

    assignment_mode: str = "proposed"
    topology_mode: str = "adaptive"
    control_mode: str = "consensus"
    reconfig_mode: str = "local"


@dataclass
class SimulationConfig:
    """仿真主参数。"""

    random_seed: int = 20260316
    num_runs: int = 3
    max_steps: int = 220
    dt: float = 1.0
    space_size: float = 120.0

    # 场景规模
    num_patrol_agents: int = 4
    num_transport_agents: int = 3
    num_worker_agents: int = 3
    num_relay_agents: int = 2
    num_tasks: int = 12
    num_energy_stations: int = 2
    num_comm_stations: int = 2
    num_temp_stations: int = 2

    # 模块1参数
    alpha: List[float] = field(default_factory=lambda: [0.25, 0.25, 0.25, 0.25])
    beta: List[float] = field(default_factory=lambda: [0.45, 0.20, 0.25, 0.10])
    demand_threshold: float = 0.46
    match_threshold: float = 0.18

    # 模块2参数
    gamma: List[float] = field(default_factory=lambda: [0.28, 0.22, 0.20, 0.20, 0.10])
    edge_high_threshold: float = 0.50
    edge_low_threshold: float = 0.35

    # 模块3参数
    k1: float = 0.50
    k2: float = 0.34
    lambda1: float = 0.20
    lambda2: float = 0.08
    max_accel: float = 1.2
    task_reach_radius: float = 6.0
    progress_gain: float = 0.095
    consensus_position_scale: float = 0.012
    consensus_velocity_scale: float = 0.40
    consensus_relaxation: float = 0.82
    assignment_update_interval: int = 6
    topology_update_interval: int = 4
    adaptive_tuning_window: int = 10
    adaptive_k1_min: float = 0.30
    adaptive_k1_max: float = 0.72
    adaptive_k2_min: float = 0.20
    adaptive_k2_max: float = 0.50
    adaptive_progress_min: float = 0.08
    adaptive_progress_max: float = 0.20

    # 模块4参数
    omega: List[float] = field(default_factory=lambda: [0.45, 0.20, 0.20, 0.15])
    comm_threshold: float = 0.32
    energy_threshold: float = 0.18
    anomaly_threshold: float = 0.82
    base_fault_prob: float = 0.008
    base_link_drop_prob: float = 0.012
    reconfig_check_interval: int = 6
    local_reserve_agent_limit: int = 2
    max_reconfig_ratio_per_step: float = 0.35

    # 环境扰动
    terrain_noise: float = 0.35
    comm_noise: float = 0.20
    energy_decay_scale: float = 0.035

    # 输出目录
    output_root: str = "outputs"
    trajectory_algorithm: str = "proposed_method"

    # 评价权重
    score_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "task_completion_rate": 0.22,
            "avg_task_completion_time": 0.16,
            "avg_energy_consumption": 0.16,
            "avg_consensus_error": 0.16,
            "avg_recovery_time": 0.12,
            "load_balance": 0.18,
        }
    )

    def build_algorithm_table(self) -> Dict[str, AlgorithmFlags]:
        return {
            "proposed_method": AlgorithmFlags(
                assignment_mode="proposed",
                topology_mode="adaptive",
                control_mode="consensus",
                reconfig_mode="local",
            ),
            "baseline_centralized_global_planning": AlgorithmFlags(
                assignment_mode="centralized",
                topology_mode="fixed_knn",
                control_mode="consensus",
                reconfig_mode="none",
            ),
            "baseline_auction_rule_cooperation": AlgorithmFlags(
                assignment_mode="auction",
                topology_mode="adaptive",
                control_mode="rule",
                reconfig_mode="none",
            ),
            "baseline_greedy_nearest": AlgorithmFlags(
                assignment_mode="greedy",
                topology_mode="none",
                control_mode="rule",
                reconfig_mode="none",
            ),
        }

    def algorithm_labels(self) -> Dict[str, str]:
        return {
            "proposed_method": "Proposed (4-Module Integrated)",
            "baseline_centralized_global_planning": "Baseline-A (Hungarian + Fixed Topology)",
            "baseline_auction_rule_cooperation": "Baseline-B (CBBA Auction + Local Rule)",
            "baseline_greedy_nearest": "Baseline-C (Nearest Greedy + No Reconfig)",
        }

    def algorithm_order(self) -> List[str]:
        return [
            "proposed_method",
            "baseline_centralized_global_planning",
            "baseline_auction_rule_cooperation",
            "baseline_greedy_nearest",
        ]

    def ensure_output_root(self) -> Path:
        root = Path(self.output_root)
        root.mkdir(parents=True, exist_ok=True)
        return root
