# agents.py
"""
Agent module with profiling and execution logic.

Option A correctness fix:
- DO NOT overwrite config['agents']['num_agents'] when building subset registries.
  That field must represent TOTAL SLOTS (e.g., 6), not "currently loaded agents".
- Track loaded count separately via self.num_active_agents.
- add_agent() respects total slots (cannot exceed).

Additional fixes / improvements:
- Preserve agent_id from profile if provided (so held-out agent keeps its ID).
- Allow sparse / subset registries without reindexing IDs unintentionally.
- copy() now preserves original agent_id values and meta.
- get_agent() error message clarifies total slots vs active loaded ids.
"""

from __future__ import annotations

import hashlib
import logging
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# -----------------------------
# Stable hashing utilities
# -----------------------------
def _stable_bytes_hash(b: bytes, digest_size: int = 8) -> int:
    h = hashlib.blake2b(b, digest_size=digest_size)
    return int.from_bytes(h.digest(), byteorder="little", signed=False)


def _stable_array_hash(x: np.ndarray) -> int:
    x = np.asarray(x, dtype=np.float32)
    payload = x.tobytes() + str(x.shape).encode("utf-8")
    return _stable_bytes_hash(payload, digest_size=8)


def _stable_str_hash(s: str) -> int:
    return _stable_bytes_hash(s.encode("utf-8"), digest_size=4)


# -----------------------------
# Agent
# -----------------------------
class Agent:
    def __init__(
        self,
        agent_id: int,
        name: str,
        skills: np.ndarray,
        expertise: np.ndarray,
        reliability: float,
        history_window: int = 10,
        alpha: float = 0.3,
        meta: Optional[Dict[str, Any]] = None,
    ):
        if not 0.0 <= float(reliability) <= 1.0:
            raise ValueError(f"Reliability must be in [0, 1], got {reliability}")

        self.agent_id = int(agent_id)
        self.name = str(name)
        self.skills = np.asarray(skills, dtype=np.float32)
        self.expertise = np.asarray(expertise, dtype=np.float32)
        self.reliability = float(reliability)
        self.alpha = float(alpha)
        self.history_window = int(history_window)
        self.meta = dict(meta) if meta is not None else {}

        self.history = deque(maxlen=self.history_window)

        # Cache keyed by (task_id, domain, hash(task_vector), hash(context_vector))
        self._task_cache: Dict[Tuple[int, str, int, int], float] = {}

        self._total_tasks = 0
        self._domain_stats: Dict[str, List[float]] = {}

        logger.debug(
            f"Initialized {self.name} (ID: {self.agent_id}, reliability: {self.reliability:.2f})"
        )

    def _make_cache_key(self, task: Dict) -> Tuple[int, str, int, int]:
        task_id = int(task["id"])
        domain = str(task.get("domain", "unknown"))
        tv = np.asarray(task["task_vector"], dtype=np.float32)
        cv = np.asarray(task["context_vector"], dtype=np.float32)
        return (task_id, domain, _stable_array_hash(tv), _stable_array_hash(cv))

    def execute_task(self, task: Dict) -> float:
        required_fields = ["id", "task_vector", "context_vector"]
        for field in required_fields:
            if field not in task:
                raise KeyError(f"Task missing required field: {field}")

        task_vector = np.asarray(task["task_vector"], dtype=np.float32)
        context_vector = np.asarray(task["context_vector"], dtype=np.float32)

        if task_vector.shape != self.skills.shape:
            raise ValueError(
                f"Task vector shape {task_vector.shape} does not match skills shape {self.skills.shape}"
            )
        if context_vector.shape != self.expertise.shape:
            raise ValueError(
                f"Context vector shape {context_vector.shape} does not match expertise shape {self.expertise.shape}"
            )

        cache_key = self._make_cache_key(task)
        if cache_key in self._task_cache:
            return self._task_cache[cache_key]

        # 1) Skill match (negative distance)
        skill_match = -float(np.linalg.norm(self.skills - task_vector))

        # 2) Context cosine similarity
        dot_product = float(np.dot(context_vector, self.expertise))
        context_norm = float(np.linalg.norm(context_vector))
        expertise_norm = float(np.linalg.norm(self.expertise))
        if context_norm > 1e-8 and expertise_norm > 1e-8:
            cos_sim = dot_product / (context_norm * expertise_norm)
        else:
            cos_sim = 0.0
        context_bonus = self.alpha * float(cos_sim)

        # 3) Deterministic noise per (task_id, agent_id, domain)
        task_id = int(task["id"])
        domain = str(task.get("domain", "unknown"))
        domain_hash = _stable_str_hash(domain)

        seed = (task_id * 1_000_003 + self.agent_id * 10_000_019 + domain_hash * 97) % (2**32)
        rng = np.random.default_rng(seed)

        noise_std = 1.0 - self.reliability
        noise = float(rng.normal(0.0, noise_std))

        score = float(skill_match + context_bonus + noise)

        self._task_cache[cache_key] = score
        self._total_tasks += 1
        return score

    def update_history(self, fuzzy_score: float, domain: Optional[str] = None):
        self.history.append(float(fuzzy_score))
        if domain:
            self._domain_stats.setdefault(domain, []).append(float(fuzzy_score))

    def get_history_features(self) -> np.ndarray:
        if len(self.history) == 0:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        scores = np.asarray(list(self.history), dtype=np.float32)
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores)) if len(scores) > 1 else 0.0
        normalized_count = float(len(scores) / self.history_window)
        return np.array([mean_score, std_score, normalized_count], dtype=np.float32)

    def get_domain_performance(self, domain: str) -> float:
        if domain not in self._domain_stats or len(self._domain_stats[domain]) == 0:
            return 0.0
        return float(np.mean(self._domain_stats[domain]))

    def get_stats(self) -> Dict[str, Any]:
        history_features = self.get_history_features()
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "reliability": self.reliability,
            "total_tasks": self._total_tasks,
            "history_length": len(self.history),
            "mean_score": float(history_features[0]),
            "std_score": float(history_features[1]),
            "domain_performance": {
                domain: float(np.mean(scores)) for domain, scores in self._domain_stats.items()
            },
            "meta": dict(self.meta),
        }

    def to_dict(self) -> Dict[str, Any]:
        return self.get_stats()

    def reset_history(self):
        self.history.clear()
        self._domain_stats.clear()

    def reset_cache(self):
        self._task_cache.clear()

    def reset_all(self):
        self.reset_history()
        self.reset_cache()
        self._total_tasks = 0

    def __repr__(self) -> str:
        return (
            f"Agent(id={self.agent_id}, name='{self.name}', "
            f"reliability={self.reliability:.2f}, tasks={self._total_tasks})"
        )

    def __str__(self) -> str:
        return f"{self.name} (ID: {self.agent_id})"


# -----------------------------
# AgentRegistry
# -----------------------------
class AgentRegistry:
    """
    Manages a collection of agents.

    IMPORTANT (Option A):
    - config['agents']['num_agents'] is treated as TOTAL SLOTS (fixed).
    - This registry may load only a subset of profiles (active agents).
    - Agent IDs are *stable*:
        - If a profile provides 'agent_id', we use it.
        - Otherwise we assign sequential IDs starting at 0.
    """

    def __init__(self, config: Dict, profiles_override: Optional[List[Dict]] = None):
        self.config = config
        self.agents: List[Agent] = []
        self._agent_map: Dict[int, Agent] = {}

        if "agents" not in self.config:
            raise KeyError("Config missing 'agents' section")
        if "profiles" not in self.config["agents"]:
            raise KeyError("Config missing 'agents.profiles' section")

        # total slots (fixed)
        if "num_agents" not in self.config["agents"]:
            # Backward compatible: default to number of configured profiles
            self.config["agents"]["num_agents"] = len(self.config["agents"]["profiles"])

        self.num_agents_total = int(self.config["agents"]["num_agents"])
        self.num_active_agents = 0

        self._initialize_agents(profiles_override=profiles_override)

        logger.info(
            f"AgentRegistry initialized: active={len(self.agents)}, total_slots={self.num_agents_total}"
        )

    @classmethod
    def from_profiles(cls, config: Dict, profiles: List[Dict]) -> "AgentRegistry":
        return cls(config=config, profiles_override=profiles)

    def copy(self) -> "AgentRegistry":
        """
        Copy the currently-loaded ACTIVE agents into a new registry,
        preserving agent_id and meta.
        """
        profiles: List[Dict[str, Any]] = []
        for a in self.agents:
            profiles.append(
                {
                    "agent_id": int(a.agent_id),
                    "name": a.name,
                    "skills": a.skills.tolist(),
                    "expertise": a.expertise.tolist(),
                    "reliability": float(a.reliability),
                    "meta": dict(a.meta),
                }
            )
        return AgentRegistry.from_profiles(self.config, profiles)

    def _initialize_agents(self, profiles_override: Optional[List[Dict]] = None):
        agent_configs = profiles_override if profiles_override is not None else self.config["agents"]["profiles"]

        history_window = int(self.config["agents"].get("history_window", 10))
        alpha = float(self.config["agents"].get("alpha", 0.3))

        self.num_active_agents = len(agent_configs)
        if self.num_active_agents > self.num_agents_total:
            raise ValueError(
                f"Active profiles ({self.num_active_agents}) exceed total slots ({self.num_agents_total}). "
                f"Increase agents.num_agents or reduce profiles."
            )

        used_ids: set[int] = set()

        for idx, agent_config in enumerate(agent_configs):
            required = ["name", "skills", "expertise", "reliability"]
            for field in required:
                if field not in agent_config:
                    raise KeyError(f"Agent config missing field: {field}")

            # Preserve stable IDs if provided, else fall back to idx.
            agent_id = int(agent_config.get("agent_id", idx))

            if agent_id < 0 or agent_id >= self.num_agents_total:
                raise ValueError(
                    f"Agent id {agent_id} out of bounds for total slots={self.num_agents_total}"
                )
            if agent_id in used_ids:
                raise ValueError(f"Duplicate agent_id {agent_id} in profiles")
            used_ids.add(agent_id)

            agent = Agent(
                agent_id=agent_id,
                name=str(agent_config["name"]),
                skills=np.asarray(agent_config["skills"], dtype=np.float32),
                expertise=np.asarray(agent_config["expertise"], dtype=np.float32),
                reliability=float(agent_config["reliability"]),
                history_window=history_window,
                alpha=alpha,
                meta=agent_config.get("meta", None),
            )

            self.agents.append(agent)
            self._agent_map[agent_id] = agent
            logger.info(f"Initialized {agent.name} (ID: {agent_id}, reliability: {agent.reliability:.2f})")

        # Keep agents in ascending id order for consistent iteration/features
        self.agents.sort(key=lambda a: int(a.agent_id))

    def add_agent(
        self,
        name: str,
        skills: np.ndarray,
        expertise: np.ndarray,
        reliability: float,
        meta: Optional[Dict[str, Any]] = None,
        agent_id: Optional[int] = None,
    ) -> Agent:
        """
        Add a new agent at runtime (Option A), without exceeding total slots.

        If agent_id is None, picks the smallest free id in [0, total_slots).
        """
        if agent_id is None:
            used = set(self._agent_map.keys())
            free = [i for i in range(self.num_agents_total) if i not in used]
            if not free:
                raise ValueError(
                    f"Cannot add agent: no free slots (total_slots={self.num_agents_total}). "
                    f"Increase config['agents']['num_agents'] if you want more slots."
                )
            agent_id = int(free[0])
        else:
            agent_id = int(agent_id)
            if agent_id < 0 or agent_id >= self.num_agents_total:
                raise ValueError(
                    f"agent_id {agent_id} out of bounds for total slots={self.num_agents_total}"
                )
            if agent_id in self._agent_map:
                raise ValueError(f"agent_id {agent_id} already occupied")

        history_window = int(self.config["agents"].get("history_window", 10))
        alpha = float(self.config["agents"].get("alpha", 0.3))

        agent = Agent(
            agent_id=agent_id,
            name=str(name),
            skills=np.asarray(skills, dtype=np.float32),
            expertise=np.asarray(expertise, dtype=np.float32),
            reliability=float(reliability),
            history_window=history_window,
            alpha=alpha,
            meta=meta,
        )

        self.agents.append(agent)
        self._agent_map[agent_id] = agent
        self.num_active_agents = len(self.agents)

        # Maintain stable ordering
        self.agents.sort(key=lambda a: int(a.agent_id))

        logger.info(f"Added new agent: {agent.name} (ID: {agent.agent_id})")
        return agent

    def get_agent(self, agent_id: int) -> Agent:
        agent_id = int(agent_id)
        if agent_id not in self._agent_map:
            raise IndexError(
                f"Agent ID {agent_id} not found in ACTIVE registry. "
                f"Active IDs: {sorted(self._agent_map.keys())} | total_slots={self.num_agents_total}"
            )
        return self._agent_map[agent_id]

    def get_all_agents(self) -> List[Agent]:
        return list(self.agents)

    def get_agent_names(self) -> List[str]:
        # Names aligned to active agents (not total slots).
        return [a.name for a in self.agents]

    def reset_all_histories(self):
        for agent in self.agents:
            agent.reset_history()

    def reset_all_caches(self):
        for agent in self.agents:
            agent.reset_cache()

    def reset_all(self):
        for agent in self.agents:
            agent.reset_all()

    def summary(self) -> List[Dict[str, Any]]:
        return [a.to_dict() for a in self.agents]

    def __len__(self) -> int:
        return len(self.agents)

    def __iter__(self):
        return iter(self.agents)

    def __repr__(self) -> str:
        return f"AgentRegistry(active={len(self.agents)}, total_slots={self.num_agents_total})"


if __name__ == "__main__":
    import yaml
    from data import TaskGenerator

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print("AGENT MODULE TEST")
    print("=" * 60)

    print("\n1. Initializing Agent Registry...")
    registry = AgentRegistry(config)
    print(f"   Registry: {registry}")
    print(f"   Active IDs: {[a.agent_id for a in registry.agents]}")
    print(f"   Agents: {registry.get_agent_names()}")
    print(f"   Total slots: {registry.num_agents_total}")

    print("\n2. Generating Test Task...")
    generator = TaskGenerator(config)
    task = generator.generate_task(0, config["data"]["domains"][0])
    print(f"   Task: domain={task['domain']}, id={task['id']}")

    print("\n3. Executing Task with All Agents...")
    for agent in registry.agents:
        score = agent.execute_task(task)
        print(f"   {agent.name:20s}: score={score:7.3f}")

    print("\n4. Testing deterministic caching...")
    agent0 = registry.get_agent(registry.agents[0].agent_id)
    s1 = agent0.execute_task(task)
    s2 = agent0.execute_task(task)
    print(f"   Score 1: {s1:.6f}")
    print(f"   Score 2: {s2:.6f}")
    print(f"   Deterministic: {s1 == s2}")

    print("\n5. Testing Option A: add unknown agent...")
    a_new = registry.add_agent(
        name="Agent-New",
        skills=np.random.default_rng(1).normal(0, 1, size=registry.agents[0].skills.shape),
        expertise=np.random.default_rng(2).normal(0, 1, size=registry.agents[0].expertise.shape),
        reliability=0.75,
        meta={"is_unknown": True},
    )
    print(f"   Added: {a_new}")

    print("\n" + "=" * 60)
    print("AGENT MODULE TEST COMPLETE")
    print("=" * 60)
