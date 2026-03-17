"""实体定义：智能体、任务、资源设施。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np


class AgentType(str, Enum):
    PATROL = "patrol_rover"
    TRANSPORT = "transport_rover"
    WORKER = "operation_robot"
    RELAY = "comm_relay_node"


class TaskType(str, Enum):
    PATROL = "patrol_detection"
    SAMPLE = "sample_transport"
    DEPLOY = "equipment_deployment"
    REPAIR = "fault_repair"
    EMERGENCY = "emergency_support"


class ResourceType(str, Enum):
    ENERGY = "energy_station"
    COMM = "comm_support_station"
    TEMP = "temporary_worksite"


@dataclass
class Agent:
    agent_id: int
    agent_type: AgentType
    position: np.ndarray
    velocity: np.ndarray
    ability_vector: np.ndarray
    max_speed: float
    energy_capacity: float
    energy_level: float
    comm_radius: float
    payload_capacity: float
    energy_rate_move: float
    energy_rate_task: float
    load_ratio: float = 0.0
    fault_flag: int = 0
    assigned_task_ids: List[int] = field(default_factory=list)
    role: str = "member"
    history_coop_score: float = 0.0
    prev_comm_quality: float = 1.0
    last_z: Optional[np.ndarray] = None
    predicted_z: Optional[np.ndarray] = None

    def state_vector(self) -> np.ndarray:
        return np.array(
            [self.position[0], self.position[1], self.velocity[0], self.velocity[1], self.energy_level / self.energy_capacity],
            dtype=float,
        )

    def consume_energy(self, move_distance: float, task_intensity: float) -> float:
        cost = self.energy_rate_move * move_distance + self.energy_rate_task * task_intensity
        self.energy_level = max(0.0, self.energy_level - cost)
        return cost

    @property
    def normalized_energy(self) -> float:
        return float(self.energy_level / max(self.energy_capacity, 1e-6))


@dataclass
class Task:
    task_id: int
    task_type: TaskType
    position: np.ndarray
    requirement_vector: np.ndarray
    urgency: float
    complexity: float
    resource_dependency: float
    environmental_risk: float
    progress: float = 0.0
    completed: bool = False
    start_step: int = -1
    completion_step: int = -1
    collaborative_required: bool = False

    def demand_strength(self, alpha: List[float]) -> float:
        a1, a2, a3, a4 = alpha
        # 协同需求强度：综合紧急度、复杂度、资源依赖和环境风险
        return float(a1 * self.urgency + a2 * self.complexity + a3 * self.resource_dependency + a4 * self.environmental_risk)


@dataclass
class ResourceFacility:
    facility_id: int
    facility_type: ResourceType
    position: np.ndarray
    service_radius: float
    capacity: float


def build_agent_library() -> Dict[AgentType, Dict[str, float]]:
    """不同类型智能体参数模板。"""
    return {
        AgentType.PATROL: {
            "max_speed": 2.3,
            "energy_capacity": 120.0,
            "comm_radius": 26.0,
            "payload_capacity": 25.0,
            "energy_rate_move": 0.65,
            "energy_rate_task": 0.80,
        },
        AgentType.TRANSPORT: {
            "max_speed": 1.9,
            "energy_capacity": 140.0,
            "comm_radius": 22.0,
            "payload_capacity": 60.0,
            "energy_rate_move": 0.82,
            "energy_rate_task": 0.70,
        },
        AgentType.WORKER: {
            "max_speed": 1.7,
            "energy_capacity": 130.0,
            "comm_radius": 20.0,
            "payload_capacity": 35.0,
            "energy_rate_move": 0.78,
            "energy_rate_task": 1.05,
        },
        AgentType.RELAY: {
            "max_speed": 1.5,
            "energy_capacity": 110.0,
            "comm_radius": 36.0,
            "payload_capacity": 10.0,
            "energy_rate_move": 0.55,
            "energy_rate_task": 0.35,
        },
    }

