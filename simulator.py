"""仿真主循环。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from anomaly_reconfiguration import detect_and_reconfigure
from config import AlgorithmFlags, SimulationConfig
from consensus_coordination import run_consensus_step
from demand_recognition import DemandRecognitionResult, recognize_and_build_units
from entities import Agent, AgentType, ResourceFacility, ResourceType, Task, TaskType, build_agent_library
from relation_generation import RelationGenerationResult, generate_relations


@dataclass
class EpisodeOutput:
    step_df: pd.DataFrame
    task_df: pd.DataFrame
    assignment_df: pd.DataFrame
    role_df: pd.DataFrame


class LunarCooperationSimulator:
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.rng = np.random.default_rng(config.random_seed)
        self.agent_library = build_agent_library()

    def _random_position(self) -> np.ndarray:
        return self.rng.uniform(0.0, self.config.space_size, size=2)

    def _ability_for_type(self, t: AgentType) -> np.ndarray:
        # 能力向量维度：巡视、搬运、部署、检修、应急
        if t == AgentType.PATROL:
            base = np.array([0.95, 0.35, 0.40, 0.45, 0.50], dtype=float)
        elif t == AgentType.TRANSPORT:
            base = np.array([0.30, 0.95, 0.45, 0.35, 0.55], dtype=float)
        elif t == AgentType.WORKER:
            base = np.array([0.40, 0.50, 0.90, 0.92, 0.70], dtype=float)
        else:
            base = np.array([0.25, 0.20, 0.35, 0.25, 0.85], dtype=float)
        noise = self.rng.normal(0.0, 0.03, size=5)
        return np.clip(base + noise, 0.1, 1.0)

    def _create_agents(self) -> List[Agent]:
        agents: List[Agent] = []
        agent_specs = (
            [(AgentType.PATROL, self.config.num_patrol_agents)]
            + [(AgentType.TRANSPORT, self.config.num_transport_agents)]
            + [(AgentType.WORKER, self.config.num_worker_agents)]
            + [(AgentType.RELAY, self.config.num_relay_agents)]
        )
        aid = 0
        for a_type, count in agent_specs:
            for _ in range(count):
                lib = self.agent_library[a_type]
                energy_capacity = lib["energy_capacity"]
                agents.append(
                    Agent(
                        agent_id=aid,
                        agent_type=a_type,
                        position=self._random_position(),
                        velocity=np.zeros(2, dtype=float),
                        ability_vector=self._ability_for_type(a_type),
                        max_speed=lib["max_speed"],
                        energy_capacity=energy_capacity,
                        energy_level=energy_capacity,
                        comm_radius=lib["comm_radius"],
                        payload_capacity=lib["payload_capacity"],
                        energy_rate_move=lib["energy_rate_move"],
                        energy_rate_task=lib["energy_rate_task"],
                    )
                )
                aid += 1
        return agents

    def _create_tasks(self) -> List[Task]:
        task_types = [TaskType.PATROL, TaskType.SAMPLE, TaskType.DEPLOY, TaskType.REPAIR, TaskType.EMERGENCY]
        req_map = {
            TaskType.PATROL: np.array([0.9, 0.2, 0.2, 0.3, 0.4], dtype=float),
            TaskType.SAMPLE: np.array([0.2, 0.9, 0.3, 0.2, 0.4], dtype=float),
            TaskType.DEPLOY: np.array([0.3, 0.4, 0.9, 0.5, 0.4], dtype=float),
            TaskType.REPAIR: np.array([0.3, 0.3, 0.5, 0.95, 0.5], dtype=float),
            TaskType.EMERGENCY: np.array([0.4, 0.4, 0.4, 0.4, 0.95], dtype=float),
        }
        tasks = []
        for tid in range(self.config.num_tasks):
            ttype = task_types[tid % len(task_types)]
            tasks.append(
                Task(
                    task_id=tid,
                    task_type=ttype,
                    position=self._random_position(),
                    requirement_vector=req_map[ttype],
                    urgency=float(self.rng.uniform(0.3, 1.0)),
                    complexity=float(self.rng.uniform(0.2, 1.0)),
                    resource_dependency=float(self.rng.uniform(0.2, 1.0)),
                    environmental_risk=float(self.rng.uniform(0.2, 1.0)),
                )
            )
        return tasks

    def _create_resources(self) -> List[ResourceFacility]:
        facilities: List[ResourceFacility] = []
        fid = 0
        for _ in range(self.config.num_energy_stations):
            facilities.append(ResourceFacility(fid, ResourceType.ENERGY, self._random_position(), 12.0, 200.0))
            fid += 1
        for _ in range(self.config.num_comm_stations):
            facilities.append(ResourceFacility(fid, ResourceType.COMM, self._random_position(), 18.0, 100.0))
            fid += 1
        for _ in range(self.config.num_temp_stations):
            facilities.append(ResourceFacility(fid, ResourceType.TEMP, self._random_position(), 10.0, 80.0))
            fid += 1
        return facilities

    def _terrain_factor(self, step: int) -> float:
        phase = np.sin(step * 0.08) * 0.5 + 0.5
        noise = self.rng.uniform(0.0, self.config.terrain_noise)
        return float(np.clip(0.35 * phase + noise, 0.0, 1.0))

    def _comm_noise(self, step: int) -> float:
        phase = np.cos(step * 0.06) * 0.5 + 0.5
        noise = self.rng.uniform(0.0, self.config.comm_noise)
        return float(np.clip(0.25 * phase + noise, 0.0, 0.95))

    def _build_comm_matrix(self, agents: List[Agent], comm_noise: float) -> np.ndarray:
        n = len(agents)
        q = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i == j:
                    q[i, j] = 1.0
                    continue
                dist = np.linalg.norm(agents[i].position - agents[j].position)
                base = max(0.0, 1.0 - dist / (min(agents[i].comm_radius, agents[j].comm_radius) + 1e-6))
                q[i, j] = np.clip(base * (1.0 - comm_noise), 0.0, 1.0)
        return q

    def _inject_random_events(self, agents: List[Agent], adjacency: np.ndarray, step: int) -> Tuple[List[int], List[Tuple[int, int]]]:
        fault_agents = []
        dropped_links = []
        for i, agent in enumerate(agents):
            p_fault = self.config.base_fault_prob * (1.2 if step > self.config.max_steps * 0.6 else 1.0)
            if self.rng.uniform() < p_fault:
                agent.fault_flag = 1
                fault_agents.append(i)
            else:
                agent.fault_flag = 0
        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                if adjacency[i, j] == 1 and self.rng.uniform() < self.config.base_link_drop_prob:
                    adjacency[i, j] = adjacency[j, i] = 0
                    dropped_links.append((i, j))
        return fault_agents, dropped_links

    def _update_task_times(self, tasks: List[Task], current_step: int) -> None:
        for task in tasks:
            if task.progress > 0 and task.start_step < 0:
                task.start_step = current_step
            if task.completed and task.completion_step < 0:
                task.completion_step = current_step

    def _update_agent_load(self, agents: List[Agent], assignment_matrix: np.ndarray) -> None:
        max_task = max(1, assignment_matrix.shape[1])
        for i, agent in enumerate(agents):
            agent.assigned_task_ids = np.where(assignment_matrix[i] > 0)[0].tolist()
            agent.load_ratio = len(agent.assigned_task_ids) / max_task

    def _agent_task_utility(self, agent: Agent, task: Task, terrain: float, comm_noise: float) -> float:
        ability_norm = np.linalg.norm(agent.ability_vector) * np.linalg.norm(task.requirement_vector)
        match = float(np.dot(agent.ability_vector, task.requirement_vector) / (ability_norm + 1e-9))
        dist = np.linalg.norm(agent.position - task.position)
        reach = float(np.exp(-dist / (agent.max_speed * 18.0 + 1e-9)) * (1.0 - 0.25 * terrain))
        link = float(np.clip((1.0 - dist / (agent.comm_radius * 1.5 + 1e-9)) * (1.0 - comm_noise), 0.0, 1.0))
        return 0.48 * match + 0.28 * reach + 0.16 * link + 0.08 * agent.normalized_energy - 0.12 * agent.load_ratio

    def _make_demand_result(self, assignment: np.ndarray, tasks: List[Task]) -> DemandRecognitionResult:
        for task in tasks:
            task.collaborative_required = bool(task.demand_strength(self.config.alpha) >= self.config.demand_threshold)
        units = {task.task_id: np.where(assignment[:, task.task_id] > 0)[0].tolist() for task in tasks}
        demand_strengths = {task.task_id: task.demand_strength(self.config.alpha) for task in tasks}
        compatibility = np.zeros_like(assignment, dtype=float)
        return DemandRecognitionResult(
            assignment_matrix=assignment,
            collaboration_units=units,
            demand_strengths=demand_strengths,
            compatibility_matrix=compatibility,
        )

    def _assign_tasks_centralized(self, agents: List[Agent], tasks: List[Task], terrain: float, comm_noise: float) -> DemandRecognitionResult:
        """Baseline-A: 基于匈牙利算法的集中式全局分配。"""
        n, m = len(agents), len(tasks)
        assignment = np.zeros((n, m), dtype=int)
        active_tasks = [t for t in tasks if not t.completed]
        if not active_tasks:
            return self._make_demand_result(assignment, tasks)

        task_slots: List[int] = []
        for task in active_tasks:
            team_size = 2 if task.demand_strength(self.config.alpha) >= self.config.demand_threshold else 1
            task_slots.extend([task.task_id] * team_size)
        if not task_slots:
            return self._make_demand_result(assignment, tasks)

        num_slots = len(task_slots)
        cost = np.full((n, num_slots), 1e4, dtype=float)
        for i, agent in enumerate(agents):
            if agent.energy_level <= 1e-6:
                continue
            for s_idx, task_id in enumerate(task_slots):
                task = tasks[task_id]
                utility = self._agent_task_utility(agent, task, terrain, comm_noise)
                # 最大化效用等价于最小化负效用成本
                cost[i, s_idx] = -utility + 0.10 * agent.load_ratio

        row_ind, col_ind = linear_sum_assignment(cost)
        for i, s in zip(row_ind, col_ind):
            if cost[i, s] >= 9e3:
                continue
            task_id = task_slots[s]
            assignment[i, task_id] = 1

        return self._make_demand_result(assignment, tasks)

    def _assign_tasks_auction(self, agents: List[Agent], tasks: List[Task], terrain: float, comm_noise: float) -> DemandRecognitionResult:
        """Baseline-B: 简化CBBA(组合竞价)分配。"""
        n, m = len(agents), len(tasks)
        assignment = np.zeros((n, m), dtype=int)
        active_tasks = [t for t in tasks if not t.completed]
        if not active_tasks:
            return self._make_demand_result(assignment, tasks)

        max_bundle = 2
        winners: Dict[int, List[int]] = {t.task_id: [] for t in active_tasks}
        winning_bid: Dict[Tuple[int, int], float] = {}

        for _ in range(3):
            for i, agent in enumerate(agents):
                if agent.energy_level <= 1e-6:
                    continue
                chosen = []
                for task in active_tasks:
                    if i in winners[task.task_id]:
                        continue
                    team_size = 2 if task.demand_strength(self.config.alpha) >= self.config.demand_threshold else 1
                    if len(winners[task.task_id]) >= team_size:
                        continue
                    bid = self._agent_task_utility(agent, task, terrain, comm_noise) - 0.06 * len(chosen)
                    chosen.append((bid, task.task_id))
                chosen.sort(reverse=True, key=lambda x: x[0])
                for bid, task_id in chosen[:max_bundle]:
                    key = (i, task_id)
                    if bid > winning_bid.get(key, -1e9):
                        winning_bid[key] = bid

            for task in active_tasks:
                tid = task.task_id
                team_size = 2 if task.demand_strength(self.config.alpha) >= self.config.demand_threshold else 1
                candidates = [(winning_bid.get((i, tid), -1e9), i) for i in range(n)]
                candidates = [c for c in candidates if c[0] > -1e8]
                candidates.sort(reverse=True, key=lambda x: x[0])
                winners[tid] = [i for _, i in candidates[:team_size]]

        for tid, members in winners.items():
            for i in members:
                assignment[i, tid] = 1

        return self._make_demand_result(assignment, tasks)

    def _assign_tasks_greedy(self, agents: List[Agent], tasks: List[Task], terrain: float, comm_noise: float) -> DemandRecognitionResult:
        n, m = len(agents), len(tasks)
        assignment = np.zeros((n, m), dtype=int)
        for task in tasks:
            if task.completed:
                continue
            best_idx, best_val = None, -1e9
            for i, agent in enumerate(agents):
                if agent.energy_level <= 1e-6:
                    continue
                dist = np.linalg.norm(agent.position - task.position)
                utility = self._agent_task_utility(agent, task, terrain, comm_noise) - 0.02 * dist
                if utility > best_val:
                    best_val, best_idx = utility, i
            if best_idx is not None:
                assignment[best_idx, task.task_id] = 1
        return self._make_demand_result(assignment, tasks)

    def _assign_tasks_by_mode(
        self, agents: List[Agent], tasks: List[Task], mode: str, terrain: float, comm_noise: float
    ) -> DemandRecognitionResult:
        if mode == "proposed":
            return recognize_and_build_units(agents, tasks, self.config, terrain, comm_noise)
        if mode == "centralized":
            return self._assign_tasks_centralized(agents, tasks, terrain, comm_noise)
        if mode == "auction":
            return self._assign_tasks_auction(agents, tasks, terrain, comm_noise)
        return self._assign_tasks_greedy(agents, tasks, terrain, comm_noise)

    def _build_fixed_knn_topology(self, agents: List[Agent], k: int = 3) -> np.ndarray:
        n = len(agents)
        adj = np.zeros((n, n), dtype=int)
        for i in range(n):
            dists = []
            for j in range(n):
                if i == j:
                    continue
                dists.append((np.linalg.norm(agents[i].position - agents[j].position), j))
            dists.sort(key=lambda x: x[0])
            for _, j in dists[:k]:
                adj[i, j] = adj[j, i] = 1
        return adj

    def _build_role_map_from_adjacency(self, agents: List[Agent], adjacency: np.ndarray) -> Dict[int, str]:
        role_map: Dict[int, str] = {}
        n = len(agents)
        for i in range(n):
            degree = int(np.sum(adjacency[i]))
            if degree == 0:
                role_map[i] = "idle"
            elif degree >= 3 and agents[i].normalized_energy > 0.45:
                role_map[i] = "coordinator"
            elif agents[i].agent_type == AgentType.RELAY:
                role_map[i] = "relay"
            else:
                role_map[i] = "executor"
            agents[i].role = role_map[i]
        return role_map

    def _online_tune_gains(
        self,
        flags: AlgorithmFlags,
        step: int,
        recent_consensus: List[float],
        recent_progress: List[float],
        current_k1: float,
        current_k2: float,
        current_progress_gain: float,
    ) -> Tuple[float, float, float]:
        """在线参数调整：根据一致性误差与任务推进速率平衡收敛与效率。"""
        if flags.assignment_mode != "proposed":
            return current_k1, current_k2, current_progress_gain
        if step < self.config.adaptive_tuning_window or step % self.config.adaptive_tuning_window != 0:
            return current_k1, current_k2, current_progress_gain

        mean_con = float(np.mean(recent_consensus[-self.config.adaptive_tuning_window :])) if recent_consensus else 0.0
        mean_prog = float(np.mean(recent_progress[-self.config.adaptive_tuning_window :])) if recent_progress else 0.0

        target_con = 0.70
        target_prog = 0.020

        if mean_con > target_con:
            current_k1 = min(self.config.adaptive_k1_max, current_k1 + 0.03)
            current_k2 = max(self.config.adaptive_k2_min, current_k2 - 0.02)
        else:
            current_k1 = max(self.config.adaptive_k1_min, current_k1 - 0.02)
            current_k2 = min(self.config.adaptive_k2_max, current_k2 + 0.01)

        if mean_prog < target_prog:
            current_progress_gain = min(self.config.adaptive_progress_max, current_progress_gain + 0.01)
            current_k2 = min(self.config.adaptive_k2_max, current_k2 + 0.01)
        else:
            current_progress_gain = max(self.config.adaptive_progress_min, current_progress_gain - 0.005)

        return current_k1, current_k2, current_progress_gain

    def run_episode(self, algorithm_name: str, flags: AlgorithmFlags, run_idx: int, output_dir: Path) -> EpisodeOutput:
        agents = self._create_agents()
        tasks = self._create_tasks()
        _ = self._create_resources()

        step_records = []
        assignment_records = []
        role_records = []
        anomaly_start: Dict[int, int] = {}
        anomaly_recovery_records: List[int] = []
        recent_consensus: List[float] = []
        recent_progress: List[float] = []

        adaptive_k1 = self.config.k1
        adaptive_k2 = self.config.k2
        adaptive_progress_gain = self.config.progress_gain

        terrain = self._terrain_factor(0)
        comm_noise = self._comm_noise(0)
        demand_res: DemandRecognitionResult = self._assign_tasks_by_mode(
            agents, tasks, flags.assignment_mode, terrain, comm_noise
        )
        self._update_agent_load(agents, demand_res.assignment_matrix)
        rel_res: RelationGenerationResult = generate_relations(agents, demand_res.collaboration_units, self.config, comm_noise, None)
        fixed_adj = self._build_fixed_knn_topology(agents, k=3)
        if flags.topology_mode == "fixed_knn":
            rel_res.adjacency_matrix = fixed_adj.copy()
            rel_res.role_map = self._build_role_map_from_adjacency(agents, rel_res.adjacency_matrix)
        if flags.topology_mode == "none":
            rel_res.adjacency_matrix = np.zeros_like(rel_res.adjacency_matrix)
            rel_res.role_map = self._build_role_map_from_adjacency(agents, rel_res.adjacency_matrix)

        for step in range(self.config.max_steps):
            terrain = self._terrain_factor(step)
            comm_noise = self._comm_noise(step)
            comm_quality = self._build_comm_matrix(agents, comm_noise)
            assign_interval = 4 if flags.assignment_mode == "proposed" else self.config.assignment_update_interval
            topo_interval = 3 if flags.topology_mode == "adaptive" and flags.assignment_mode == "proposed" else self.config.topology_update_interval

            if step % assign_interval == 0:
                demand_res = self._assign_tasks_by_mode(agents, tasks, flags.assignment_mode, terrain, comm_noise)
                self._update_agent_load(agents, demand_res.assignment_matrix)

            if flags.topology_mode == "adaptive" and step % topo_interval == 0:
                rel_res = generate_relations(
                    agents,
                    demand_res.collaboration_units,
                    self.config,
                    comm_noise,
                    rel_res.adjacency_matrix if step > 0 else None,
                )
            elif flags.topology_mode == "fixed_knn":
                rel_res.adjacency_matrix = fixed_adj.copy()
                rel_res.role_map = self._build_role_map_from_adjacency(agents, rel_res.adjacency_matrix)
            else:
                rel_res.adjacency_matrix = np.zeros_like(rel_res.adjacency_matrix)
                rel_res.role_map = self._build_role_map_from_adjacency(agents, rel_res.adjacency_matrix)

            self._inject_random_events(agents, rel_res.adjacency_matrix, step)
            con_res = run_consensus_step(
                agents=agents,
                tasks=tasks,
                assignment_matrix=demand_res.assignment_matrix,
                adjacency_matrix=rel_res.adjacency_matrix,
                terrain_factor=terrain,
                comm_quality_matrix=comm_quality,
                config=self.config,
                use_consensus_control=(flags.control_mode == "consensus"),
                k1_gain=adaptive_k1,
                k2_gain=adaptive_k2,
                progress_gain=adaptive_progress_gain,
            )
            recent_consensus.append(con_res.consensus_error)
            recent_progress.append(float(np.mean(list(con_res.task_progress_delta.values()))))

            adaptive_k1, adaptive_k2, adaptive_progress_gain = self._online_tune_gains(
                flags=flags,
                step=step,
                recent_consensus=recent_consensus,
                recent_progress=recent_progress,
                current_k1=adaptive_k1,
                current_k2=adaptive_k2,
                current_progress_gain=adaptive_progress_gain,
            )
            self._update_task_times(tasks, step)

            if flags.reconfig_mode == "local" and step % self.config.reconfig_check_interval == 0:
                anom_res = detect_and_reconfigure(
                    agents=agents,
                    tasks=tasks,
                    assignment_matrix=demand_res.assignment_matrix,
                    collaboration_units=demand_res.collaboration_units,
                    adjacency_matrix=rel_res.adjacency_matrix,
                    comm_quality_matrix=comm_quality,
                    config=self.config,
                    terrain_factor=terrain,
                    comm_noise=comm_noise,
                )
                if anom_res.triggered_agents:
                    for aid in anom_res.triggered_agents:
                        anomaly_start.setdefault(aid, step)
                if anom_res.impacted_agents:
                    demand_res.assignment_matrix = anom_res.updated_assignment
                    demand_res.collaboration_units = anom_res.updated_units
                    rel_res.adjacency_matrix = anom_res.updated_adjacency
                    rel_res.role_map = anom_res.updated_roles
                    self._update_agent_load(agents, demand_res.assignment_matrix)

                for aid, chi in anom_res.anomaly_indices.items():
                    if aid in anomaly_start and chi <= self.config.anomaly_threshold:
                        anomaly_recovery_records.append(step - anomaly_start[aid])
                        anomaly_start.pop(aid, None)
                anomaly_count = len(anom_res.triggered_agents)
            else:
                anomaly_count = 0

            for i, agent in enumerate(agents):
                role = rel_res.role_map.get(i, "idle")
                role_records.append(
                    {
                        "algorithm": algorithm_name,
                        "run_idx": run_idx,
                        "step": step,
                        "agent_id": i,
                        "role": role,
                    }
                )
                assignment_records.append(
                    {
                        "algorithm": algorithm_name,
                        "run_idx": run_idx,
                        "step": step,
                        "agent_id": i,
                        "assigned_tasks": ";".join(map(str, np.where(demand_res.assignment_matrix[i] > 0)[0].tolist())),
                    }
                )
                step_records.append(
                    {
                        "algorithm": algorithm_name,
                        "run_idx": run_idx,
                        "step": step,
                        "agent_id": i,
                        "agent_type": agent.agent_type.value,
                        "x": float(agent.position[0]),
                        "y": float(agent.position[1]),
                        "vx": float(agent.velocity[0]),
                        "vy": float(agent.velocity[1]),
                        "energy_level": float(agent.energy_level),
                        "energy_cost": float(con_res.energy_consumptions.get(i, 0.0)),
                        "load_ratio": float(agent.load_ratio),
                        "consensus_error": con_res.consensus_error,
                        "consensus_error_global": con_res.consensus_error_global,
                        "consensus_error_edge": con_res.consensus_error_edge,
                        "anomaly_count": anomaly_count,
                        "anomaly_recovery_time": int(anomaly_recovery_records[-1]) if anomaly_recovery_records else -1,
                        "terrain_factor": terrain,
                        "comm_noise": comm_noise,
                        "k1_gain": adaptive_k1,
                        "k2_gain": adaptive_k2,
                        "progress_gain": adaptive_progress_gain,
                    }
                )

            if all(t.completed for t in tasks):
                break

            for agent in agents:
                natural_decay = self.config.energy_decay_scale * (0.5 + terrain)
                agent.energy_level = max(0.0, agent.energy_level - natural_decay)

        task_records = []
        for t in tasks:
            task_records.append(
                {
                    "algorithm": algorithm_name,
                    "run_idx": run_idx,
                    "task_id": t.task_id,
                    "task_type": t.task_type.value,
                    "completed": int(t.completed),
                    "progress": float(t.progress),
                    "start_step": int(t.start_step),
                    "completion_step": int(t.completion_step if t.completion_step >= 0 else self.config.max_steps),
                }
            )

        return EpisodeOutput(
            step_df=pd.DataFrame(step_records),
            task_df=pd.DataFrame(task_records),
            assignment_df=pd.DataFrame(assignment_records),
            role_df=pd.DataFrame(role_records),
        )
