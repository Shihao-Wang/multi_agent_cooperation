"""模块3：一致性状态维持过程中的精准协同。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from config import SimulationConfig
from entities import Agent, Task


@dataclass
class ConsensusStepResult:
    consensus_error: float
    consensus_error_global: float
    consensus_error_edge: float
    energy_consumptions: Dict[int, float]
    task_progress_delta: Dict[int, float]


def mapping_matrix_for_agent(agent: Agent, config: SimulationConfig) -> np.ndarray:
    """M_i：将异构状态映射到统一协同空间 z_i。"""
    p = config.consensus_position_scale
    v = config.consensus_velocity_scale
    if agent.agent_type.value == "patrol_rover":
        return np.diag([p, p, 0.7 * v, 0.7 * v, 0.5])
    if agent.agent_type.value == "transport_rover":
        return np.diag([p, p, 0.5 * v, 0.5 * v, 0.6])
    if agent.agent_type.value == "operation_robot":
        return np.diag([p, p, 0.6 * v, 0.6 * v, 0.7])
    return np.diag([p, p, 0.4 * v, 0.4 * v, 0.8])


def _target_consensus_state(agent_idx: int, tasks: List[Task], assignment_matrix: np.ndarray) -> np.ndarray:
    task_ids = np.where(assignment_matrix[agent_idx] > 0)[0]
    if len(task_ids) == 0:
        return np.zeros(5, dtype=float)
    task_positions = np.array([tasks[t].position for t in task_ids], dtype=float)
    mean_pos = task_positions.mean(axis=0)
    return np.array([mean_pos[0], mean_pos[1], 0.0, 0.0, 1.0], dtype=float)


def _clip_norm(vec: np.ndarray, max_norm: float) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm <= max_norm or norm < 1e-9:
        return vec
    return vec * (max_norm / norm)


def run_consensus_step(
    agents: List[Agent],
    tasks: List[Task],
    assignment_matrix: np.ndarray,
    adjacency_matrix: np.ndarray,
    terrain_factor: float,
    comm_quality_matrix: np.ndarray,
    config: SimulationConfig,
    use_consensus_control: bool,
    k1_gain: float | None = None,
    k2_gain: float | None = None,
    progress_gain: float | None = None,
) -> ConsensusStepResult:
    n = len(agents)
    z_states = np.zeros((n, 5), dtype=float)
    z_tilde = np.zeros((n, 5), dtype=float)
    energy_costs: Dict[int, float] = {}
    task_progress_delta: Dict[int, float] = {task.task_id: 0.0 for task in tasks}
    k1 = config.k1 if k1_gain is None else k1_gain
    k2 = config.k2 if k2_gain is None else k2_gain
    task_progress_gain = config.progress_gain if progress_gain is None else progress_gain

    for i, agent in enumerate(agents):
        x_i = agent.state_vector()
        m_i = mapping_matrix_for_agent(agent, config)
        z_i = m_i @ x_i
        z_states[i] = z_i
        agent.last_z = z_i.copy()

    for i, agent in enumerate(agents):
        z_i = z_states[i]
        z_star_raw = _target_consensus_state(i, tasks, assignment_matrix)
        z_star = mapping_matrix_for_agent(agent, config) @ z_star_raw
        if use_consensus_control:
            neighbors = [j for j in range(n) if adjacency_matrix[i, j] == 1 and comm_quality_matrix[i, j] > 0.05]
            consensus_term = np.zeros(5, dtype=float)
            if neighbors:
                for j in neighbors:
                    consensus_term += comm_quality_matrix[i, j] * (z_states[j] - z_i)
                consensus_term /= float(len(neighbors))
            # 一致性更新：邻域一致 + 任务目标牵引
            z_next = z_i + k1 * consensus_term + k2 * (z_star - z_i)
            z_tilde[i] = config.consensus_relaxation * z_next + (1.0 - config.consensus_relaxation) * z_i
        else:
            z_tilde[i] = z_i + k2 * (z_star - z_i)

        agent.predicted_z = z_tilde[i].copy()

    # 全局一致性误差：全部智能体对平均距离
    pair_dist = []
    for i in range(n):
        for j in range(i + 1, n):
            pair_dist.append(np.linalg.norm(z_states[i] - z_states[j]))
    consensus_error_global = float(np.mean(pair_dist)) if pair_dist else 0.0

    # 边一致性误差：仅邻接边上的平均距离（与控制拓扑一致）
    edge_dist = []
    for i in range(n):
        for j in range(i + 1, n):
            if adjacency_matrix[i, j] == 1:
                edge_dist.append(np.linalg.norm(z_states[i] - z_states[j]))
    consensus_error_edge = float(np.mean(edge_dist)) if edge_dist else consensus_error_global

    for i, agent in enumerate(agents):
        if agent.energy_level <= 0.0:
            energy_costs[i] = 0.0
            continue
        m_i = mapping_matrix_for_agent(agent, config)
        # 将统一协同空间中的位置目标反映射回物理坐标空间
        pos_target = z_tilde[i][:2] / max(config.consensus_position_scale, 1e-9)
        pos_error = pos_target - agent.position
        desired_velocity = _clip_norm(pos_error / max(config.dt, 1e-6), agent.max_speed)
        task_ids = np.where(assignment_matrix[i] > 0)[0]
        if use_consensus_control and len(task_ids) > 0:
            nearest_task = min(task_ids, key=lambda tid: np.linalg.norm(tasks[tid].position - agent.position))
            task_direct = _clip_norm(tasks[nearest_task].position - agent.position, agent.max_speed)
            # 精准协同：一致性目标与任务直达项融合，避免过度一致导致执行效率下降
            desired_velocity = _clip_norm(0.7 * desired_velocity + 0.3 * task_direct, agent.max_speed)

        if not use_consensus_control:
            # 基线3：无一致性协同，仅朝任务推进
            if len(task_ids) > 0:
                nearest_task = min(task_ids, key=lambda tid: np.linalg.norm(tasks[tid].position - agent.position))
                desired_velocity = _clip_norm(tasks[nearest_task].position - agent.position, agent.max_speed)

        control = _clip_norm(desired_velocity - agent.velocity, config.max_accel)
        next_velocity = _clip_norm(agent.velocity + control * config.dt, agent.max_speed)
        next_position = agent.position + next_velocity * config.dt * (1.0 - 0.30 * terrain_factor)
        next_position = np.clip(next_position, 0.0, config.space_size)

        move_distance = float(np.linalg.norm(next_position - agent.position))
        control_cost = float(np.linalg.norm(control) ** 2)
        neighbor_consistency = 0.0
        neighbors = np.where(adjacency_matrix[i] > 0)[0]
        if len(neighbors) > 0:
            neighbor_consistency = float(
                np.mean([np.linalg.norm(z_tilde[i] - z_tilde[j]) for j in neighbors])
            )

        # 局部目标函数 J_i：映射误差 + 邻居一致性 + 控制代价
        _ = (
            np.linalg.norm(m_i @ np.array([next_position[0], next_position[1], next_velocity[0], next_velocity[1], agent.normalized_energy]) - z_tilde[i]) ** 2
            + config.lambda1 * neighbor_consistency
            + config.lambda2 * control_cost
        )

        agent.position = next_position
        agent.velocity = next_velocity

        task_intensity = 0.2 + 0.8 * agent.load_ratio
        e_cost = agent.consume_energy(move_distance, task_intensity)
        energy_costs[i] = e_cost

    for task in tasks:
        if task.completed:
            continue
        support_agents = np.where(assignment_matrix[:, task.task_id] > 0)[0]
        if len(support_agents) == 0:
            continue
        min_team = 2 if (task.collaborative_required and task.demand_strength(config.alpha) > 0.62) else 1
        effective = 0.0
        near_agents = []
        for idx in support_agents:
            agent = agents[idx]
            dist = np.linalg.norm(agent.position - task.position)
            if dist <= config.task_reach_radius and agent.energy_level > 0:
                near_agents.append(idx)
                ability_gain = np.dot(agent.ability_vector, task.requirement_vector) / (
                    np.linalg.norm(task.requirement_vector) ** 2 + 1e-6
                )
                effective += max(0.0, ability_gain) * (0.5 + 0.5 * agent.normalized_energy)

        gain_scale = 1.20 if use_consensus_control else 1.0
        if task.collaborative_required and len(near_agents) < min_team:
            # 高协同需求任务在协同不足时仅缓慢推进
            delta = 0.35 * gain_scale * task_progress_gain * effective / max(1, len(support_agents))
        else:
            delta = gain_scale * task_progress_gain * effective / max(1, len(support_agents))
        task.progress = min(1.0, task.progress + delta)
        task_progress_delta[task.task_id] = float(delta)
        if task.progress >= 1.0 and not task.completed:
            task.completed = True

    return ConsensusStepResult(
        consensus_error=consensus_error_edge,
        consensus_error_global=consensus_error_global,
        consensus_error_edge=consensus_error_edge,
        energy_consumptions=energy_costs,
        task_progress_delta=task_progress_delta,
    )
