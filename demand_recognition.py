"""模块1：协同需求识别与协同单元构建。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from config import SimulationConfig
from entities import Agent, Task


@dataclass
class DemandRecognitionResult:
    assignment_matrix: np.ndarray
    collaboration_units: Dict[int, List[int]]
    demand_strengths: Dict[int, float]
    compatibility_matrix: np.ndarray


def _cosine_match(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-9:
        return 0.0
    return float(np.dot(a, b) / denom)


def _reachability(agent: Agent, task: Task, terrain_factor: float) -> float:
    distance = np.linalg.norm(agent.position - task.position)
    return float(np.exp(-distance / (agent.max_speed * 16.0 + 1e-6)) * (1.0 - 0.4 * terrain_factor))


def _link_quality(agent: Agent, task: Task, comm_noise: float) -> float:
    distance = np.linalg.norm(agent.position - task.position)
    base = max(0.0, 1.0 - distance / (agent.comm_radius * 1.4 + 1e-6))
    return float(np.clip(base * (1.0 - comm_noise), 0.0, 1.0))


def recognize_and_build_units(
    agents: List[Agent],
    tasks: List[Task],
    config: SimulationConfig,
    terrain_factor: float,
    comm_noise: float,
) -> DemandRecognitionResult:
    num_agents, num_tasks = len(agents), len(tasks)
    assign = np.zeros((num_agents, num_tasks), dtype=int)
    compatibility = np.zeros((num_agents, num_tasks), dtype=float)
    collaboration_units: Dict[int, List[int]] = {}
    demand_strengths: Dict[int, float] = {}
    b1, b2, b3, b4 = config.beta
    virtual_load = np.array([agent.load_ratio for agent in agents], dtype=float)

    for task_col, task in enumerate(tasks):
        if task.completed:
            continue
        d_k = task.demand_strength(config.alpha)
        task.collaborative_required = bool(d_k >= config.demand_threshold)
        demand_strengths[task.task_id] = d_k
        agent_scores: List[Tuple[int, float, np.ndarray]] = []

        for i, agent in enumerate(agents):
            if agent.energy_level <= 1e-6:
                compatibility[i, task_col] = -1.0
                continue
            match = _cosine_match(agent.ability_vector, task.requirement_vector)
            link = _link_quality(agent, task, comm_noise)
            reach = _reachability(agent, task, terrain_factor)
            load = float(virtual_load[i])
            # 适配度：能力匹配 + 链路 + 可达性 - 负载惩罚
            phi = b1 * match + b2 * link + b3 * reach - b4 * load
            compatibility[i, task_col] = phi
            agent_scores.append((i, phi, agent.ability_vector))

        if not agent_scores:
            collaboration_units[task.task_id] = []
            continue

        sorted_scores = sorted(agent_scores, key=lambda x: x[1], reverse=True)
        selected: List[int] = []
        covered = np.zeros_like(task.requirement_vector, dtype=float)
        required = task.requirement_vector.copy()

        for idx, phi, ability in sorted_scores:
            if phi < config.match_threshold:
                continue
            selected.append(idx)
            covered += ability
            if np.all(covered >= required):
                break
            if not task.collaborative_required and len(selected) >= 1:
                break

        if not selected and sorted_scores:
            selected = [sorted_scores[0][0]]

        collaboration_units[task.task_id] = selected
        for idx in selected:
            assign[idx, task_col] = 1
            virtual_load[idx] += 1.0 / max(1, num_tasks)

    return DemandRecognitionResult(
        assignment_matrix=assign,
        collaboration_units=collaboration_units,
        demand_strengths=demand_strengths,
        compatibility_matrix=compatibility,
    )
