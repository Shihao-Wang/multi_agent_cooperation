"""模块4：协同异常触发的自适应修正重组。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from config import SimulationConfig
from consensus_coordination import mapping_matrix_for_agent
from demand_recognition import recognize_and_build_units
from entities import Agent, Task
from relation_generation import generate_relations


@dataclass
class AnomalyResult:
    anomaly_indices: Dict[int, float]
    triggered_agents: List[int]
    impacted_agents: List[int]
    updated_assignment: np.ndarray
    updated_units: Dict[int, List[int]]
    updated_adjacency: np.ndarray
    updated_roles: Dict[int, str]
    recovered_agent_ids: List[int]


def detect_and_reconfigure(
    agents: List[Agent],
    tasks: List[Task],
    assignment_matrix: np.ndarray,
    collaboration_units: Dict[int, List[int]],
    adjacency_matrix: np.ndarray,
    comm_quality_matrix: np.ndarray,
    config: SimulationConfig,
    terrain_factor: float,
    comm_noise: float,
) -> AnomalyResult:
    omega1, omega2, omega3, omega4 = config.omega
    anomaly_indices: Dict[int, float] = {}
    triggered_agents: List[int] = []

    for i, agent in enumerate(agents):
        if agent.predicted_z is None:
            residual = 0.0
        else:
            # 异常残差：当前实际映射状态与预测状态偏差
            m_i = mapping_matrix_for_agent(agent, config)
            z_actual = m_i @ agent.state_vector()
            residual = float(np.linalg.norm(z_actual - agent.predicted_z))
        comm_indicator = 1.0 if np.mean(comm_quality_matrix[i]) < config.comm_threshold else 0.0
        energy_indicator = 1.0 if agent.normalized_energy < config.energy_threshold else 0.0
        chi = (
            omega1 * residual
            + omega2 * comm_indicator
            + omega3 * energy_indicator
            + omega4 * float(agent.fault_flag)
        )
        anomaly_indices[i] = chi
        if chi > config.anomaly_threshold:
            triggered_agents.append(i)

    if not triggered_agents:
        return AnomalyResult(
            anomaly_indices=anomaly_indices,
            triggered_agents=[],
            impacted_agents=[],
            updated_assignment=assignment_matrix,
            updated_units=collaboration_units,
            updated_adjacency=adjacency_matrix,
            updated_roles={idx: agent.role for idx, agent in enumerate(agents)},
            recovered_agent_ids=[],
        )

    impacted: Set[int] = set(triggered_agents)
    for i in triggered_agents:
        neighbors = np.where(adjacency_matrix[i] > 0)[0].tolist()
        impacted.update(neighbors)
    impacted_agents = sorted(impacted)
    max_impacted = max(1, int(len(agents) * config.max_reconfig_ratio_per_step))
    if len(impacted_agents) > max_impacted:
        impacted_agents = sorted(impacted_agents, key=lambda idx: anomaly_indices.get(idx, 0.0), reverse=True)[:max_impacted]
        impacted = set(impacted_agents)

    impacted_tasks = set()
    for tid, members in collaboration_units.items():
        if any(m in impacted for m in members):
            if not tasks[tid].completed:
                impacted_tasks.add(tid)

    new_assignment = assignment_matrix.copy()
    new_units = {tid: list(members) for tid, members in collaboration_units.items()}

    # 局部重组：在影响域基础上引入少量邻近健康备援，增强恢复能力
    candidate_ids = set(impacted_agents)
    if impacted_tasks:
        task_center = np.mean([tasks[tid].position for tid in impacted_tasks], axis=0)
        reserve_pool = []
        for idx, agent in enumerate(agents):
            if idx in candidate_ids:
                continue
            if agent.normalized_energy <= config.energy_threshold:
                continue
            dist = np.linalg.norm(agent.position - task_center)
            score = 0.65 * np.exp(-dist / 25.0) + 0.35 * agent.normalized_energy
            reserve_pool.append((score, idx))
        reserve_pool.sort(reverse=True, key=lambda x: x[0])
        for _, idx in reserve_pool[: config.local_reserve_agent_limit]:
            candidate_ids.add(idx)

    local_agent_ids = sorted(candidate_ids)
    local_agents = [agents[idx] for idx in local_agent_ids]
    local_task_list = [tasks[tid] for tid in sorted(impacted_tasks)]
    if local_agents and local_task_list:
        local_res = recognize_and_build_units(local_agents, local_task_list, config, terrain_factor, comm_noise)
        for local_tid_idx, task in enumerate(local_task_list):
            global_tid = task.task_id
            new_assignment[:, global_tid] = 0
            chosen_globals = [local_agent_ids[i] for i, v in enumerate(local_res.assignment_matrix[:, local_tid_idx]) if v > 0]
            new_units[global_tid] = chosen_globals
            for gid in chosen_globals:
                new_assignment[gid, global_tid] = 1

    rel_res = generate_relations(
        agents=agents,
        collaboration_units=new_units,
        config=config,
        comm_noise=comm_noise,
        previous_adjacency=adjacency_matrix,
    )

    recovered = []
    for idx in triggered_agents:
        if anomaly_indices[idx] <= config.anomaly_threshold:
            recovered.append(idx)

    return AnomalyResult(
        anomaly_indices=anomaly_indices,
        triggered_agents=triggered_agents,
        impacted_agents=impacted_agents,
        updated_assignment=new_assignment,
        updated_units=new_units,
        updated_adjacency=rel_res.adjacency_matrix,
        updated_roles=rel_res.role_map,
        recovered_agent_ids=recovered,
    )
