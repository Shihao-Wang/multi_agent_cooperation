"""模块2：异构多智能体自组织协同关系生成。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import networkx as nx
import numpy as np

from config import SimulationConfig
from entities import Agent


@dataclass
class RelationGenerationResult:
    adjacency_matrix: np.ndarray
    role_map: Dict[int, str]
    collaboration_graph: nx.Graph
    pair_weight: Dict[Tuple[int, int], float]


def _capability_complementarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.minimum(a, b)) / (np.linalg.norm(np.maximum(a, b)) + 1e-6))


def _pair_link_quality(agent_i: Agent, agent_j: Agent, comm_noise: float) -> float:
    d = np.linalg.norm(agent_i.position - agent_j.position)
    radius = min(agent_i.comm_radius, agent_j.comm_radius)
    base = max(0.0, 1.0 - d / (radius + 1e-6))
    return float(np.clip(base * (1.0 - comm_noise), 0.0, 1.0))


def generate_relations(
    agents: List[Agent],
    collaboration_units: Dict[int, List[int]],
    config: SimulationConfig,
    comm_noise: float,
    previous_adjacency: np.ndarray | None = None,
) -> RelationGenerationResult:
    n = len(agents)
    adjacency = np.zeros((n, n), dtype=int)
    pair_weight: Dict[Tuple[int, int], float] = {}
    g1, g2, g3, g4, g5 = config.gamma

    cooperating_pairs: Set[Tuple[int, int]] = set()
    for unit_agents in collaboration_units.values():
        for i in range(len(unit_agents)):
            for j in range(i + 1, len(unit_agents)):
                a, b = sorted((unit_agents[i], unit_agents[j]))
                cooperating_pairs.add((a, b))

    for i, j in cooperating_pairs:
        ai, aj = agents[i], agents[j]
        c_ij = _capability_complementarity(ai.ability_vector, aj.ability_vector)
        l_ij = _pair_link_quality(ai, aj, comm_noise)
        p_ij = np.exp(-np.linalg.norm(ai.position - aj.position) / 24.0)
        h_ij = np.tanh(0.5 * (ai.history_coop_score + aj.history_coop_score))
        f_ij = abs(ai.load_ratio - aj.load_ratio)
        # 协同关系权重：能力互补 + 链路 + 空间邻近 + 历史协同 - 冲突惩罚
        w_ij = g1 * c_ij + g2 * l_ij + g3 * p_ij + g4 * h_ij - g5 * f_ij
        pair_weight[(i, j)] = float(w_ij)

        if w_ij >= config.edge_high_threshold:
            adjacency[i, j] = adjacency[j, i] = 1
        elif w_ij >= config.edge_low_threshold and previous_adjacency is not None and previous_adjacency[i, j] == 1:
            adjacency[i, j] = adjacency[j, i] = 1

    graph = nx.from_numpy_array(adjacency)
    role_map: Dict[int, str] = {}
    centrality = nx.degree_centrality(graph) if graph.number_of_nodes() > 0 else {}

    for component in nx.connected_components(graph):
        comp = list(component)
        if len(comp) == 1:
            role_map[comp[0]] = "single_executor"
            continue
        role_score = {}
        for idx in comp:
            agent = agents[idx]
            role_score[idx] = (
                0.35 * centrality.get(idx, 0.0)
                + 0.30 * agent.normalized_energy
                + 0.20 * min(1.0, agent.comm_radius / 35.0)
                - 0.15 * agent.load_ratio
            )
        leader = max(role_score, key=role_score.get)
        relay = max(comp, key=lambda x: agents[x].comm_radius)
        for idx in comp:
            if idx == leader:
                role_map[idx] = "coordinator"
            elif idx == relay:
                role_map[idx] = "relay"
            else:
                role_map[idx] = "executor"

    for idx, agent in enumerate(agents):
        if idx not in role_map:
            role_map[idx] = "idle"
        agent.role = role_map[idx]

    return RelationGenerationResult(
        adjacency_matrix=adjacency,
        role_map=role_map,
        collaboration_graph=graph,
        pair_weight=pair_weight,
    )

