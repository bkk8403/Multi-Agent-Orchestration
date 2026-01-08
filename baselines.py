"""
Baseline agent selection strategies.

This module implements simple baseline strategies for agent selection,
used as comparison points for the neural and classical ML orchestrators.

UPDATES (Option A + Streamlit ready):
- Adds support for "allowed_agent_ids" so baselines can:
    (a) operate on A1..A5 even if registry contains A6 (closed-world)
    (b) include A6 when allowed (open-world)
- Adds optional attach_registry() / update_num_agents() for dynamic environments.
- Adds to_dict() for Streamlit display and easy serialization.
- Keeps local RNG usage (no global randomness side effects).
"""

from __future__ import annotations

import random
import numpy as np
from typing import List, Dict, Optional, Sequence, Any
import logging

logger = logging.getLogger(__name__)


def _validate_allowed_ids(num_agents: int, allowed_agent_ids: Optional[Sequence[int]]) -> Optional[List[int]]:
    """Validate and normalize allowed agent IDs."""
    if allowed_agent_ids is None:
        return None
    allowed = [int(i) for i in allowed_agent_ids]
    if len(allowed) == 0:
        raise ValueError("allowed_agent_ids cannot be empty if provided")
    bad = [i for i in allowed if i < 0 or i >= num_agents]
    if bad:
        raise ValueError(f"allowed_agent_ids contains invalid ids: {bad} for num_agents={num_agents}")
    # de-dup but preserve order
    seen = set()
    out = []
    for a in allowed:
        if a not in seen:
            out.append(a)
            seen.add(a)
    return out


class BaseSelector:
    """Abstract base class for agent selectors."""

    def __init__(self, num_agents: int, allowed_agent_ids: Optional[Sequence[int]] = None):
        if num_agents <= 0:
            raise ValueError(f"num_agents must be positive, got {num_agents}")
        self.num_agents = int(num_agents)
        self.allowed_agent_ids = _validate_allowed_ids(self.num_agents, allowed_agent_ids)
        self._selections_made = 0

        # Optional runtime attachment (useful in Streamlit)
        self.agent_registry = None

    # -----------------------------
    # Runtime hooks (Streamlit)
    # -----------------------------
    def attach_registry(self, agent_registry) -> None:
        """Attach a registry (optional). Helpful for dynamic experiments."""
        self.agent_registry = agent_registry
        self.update_num_agents(len(agent_registry))

    def update_num_agents(self, num_agents: int) -> None:
        """Update internal num_agents (e.g., after adding A6)."""
        if num_agents <= 0:
            raise ValueError(f"num_agents must be positive, got {num_agents}")
        self.num_agents = int(num_agents)
        # Revalidate allowed list (drop invalids)
        if self.allowed_agent_ids is not None:
            self.allowed_agent_ids = _validate_allowed_ids(self.num_agents, self.allowed_agent_ids)

    # -----------------------------
    # Core API
    # -----------------------------
    def select(self, task: Dict) -> int:
        raise NotImplementedError("Subclass must implement select()")

    def reset(self):
        self._selections_made = 0

    # -----------------------------
    # Introspection
    # -----------------------------
    def get_statistics(self) -> Dict:
        return {
            "strategy": self.__class__.__name__,
            "selections_made": self._selections_made,
            "num_agents": self.num_agents,
            "allowed_agent_ids": list(self.allowed_agent_ids) if self.allowed_agent_ids is not None else None,
        }

    def to_dict(self) -> Dict:
        """Streamlit-friendly representation."""
        return self.get_statistics()

    def _choice_space(self) -> List[int]:
        """Return list of selectable agent IDs."""
        if self.allowed_agent_ids is None:
            return list(range(self.num_agents))
        return list(self.allowed_agent_ids)


class RandomSelector(BaseSelector):
    """
    Randomly select an agent with uniform probability.

    Important: uses a LOCAL RNG so it does not affect global randomness elsewhere.
    Supports allowed_agent_ids.
    """

    def __init__(self, num_agents: int, seed: Optional[int] = None, allowed_agent_ids: Optional[Sequence[int]] = None):
        super().__init__(num_agents, allowed_agent_ids=allowed_agent_ids)
        self._rng = random.Random(seed)
        logger.info(
            f"RandomSelector: {num_agents} agents (seed={'set' if seed is not None else 'none'}), "
            f"allowed={self.allowed_agent_ids if self.allowed_agent_ids is not None else 'ALL'}"
        )

    def select(self, task: Dict) -> int:
        self._selections_made += 1
        space = self._choice_space()
        return int(space[self._rng.randrange(len(space))])

    def __repr__(self) -> str:
        return f"RandomSelector(num_agents={self.num_agents}, allowed={self.allowed_agent_ids})"


class RoundRobinSelector(BaseSelector):
    """Select agents in cyclic round-robin fashion (over allowed ids if provided)."""

    def __init__(self, num_agents: int, allowed_agent_ids: Optional[Sequence[int]] = None):
        super().__init__(num_agents, allowed_agent_ids=allowed_agent_ids)
        self.current = 0
        logger.info(
            f"RoundRobinSelector: {num_agents} agents, allowed={self.allowed_agent_ids if self.allowed_agent_ids is not None else 'ALL'}"
        )

    def select(self, task: Dict) -> int:
        self._selections_made += 1
        space = self._choice_space()
        agent_id = int(space[self.current % len(space)])
        self.current = (self.current + 1) % len(space)
        return agent_id

    def reset(self):
        super().reset()
        self.current = 0

    def get_statistics(self) -> Dict:
        stats = super().get_statistics()
        stats["current_position"] = int(self.current)
        return stats

    def __repr__(self) -> str:
        return f"RoundRobinSelector(num_agents={self.num_agents}, allowed={self.allowed_agent_ids}, current={self.current})"


class StaticBestSelector(BaseSelector):
    """
    Always select the historically best-performing agent on TRAIN data.

    Note: relies on fuzzy_evaluator, so fuzzy evaluation must be deterministic
    for stable results (see evaluation.py fixes).

    Supports allowed_agent_ids:
    - If provided, only evaluates those agents for "best" computation.
    """

    def __init__(
        self,
        agent_registry,
        train_data: List[Dict],
        fuzzy_evaluator,
        allowed_agent_ids: Optional[Sequence[int]] = None,
    ):
        super().__init__(len(agent_registry), allowed_agent_ids=allowed_agent_ids)
        if not train_data:
            raise ValueError("train_data cannot be empty")

        self.agent_registry = agent_registry
        self.fuzzy_evaluator = fuzzy_evaluator

        allowed = self._choice_space()
        logger.info(
            f"StaticBestSelector: Evaluating {len(allowed)} agents (allowed set) on {len(train_data)} tasks..."
        )

        agent_scores: Dict[int, List[float]] = {i: [] for i in allowed}

        for task in train_data:
            for agent_id in allowed:
                agent = agent_registry.get_agent(agent_id)
                score = agent.execute_task(task)
                eval_result = fuzzy_evaluator.evaluate(task, agent, score)
                agent_scores[agent.agent_id].append(float(eval_result["fuzzy_score"]))

        avg_scores = {agent_id: float(np.mean(scores)) for agent_id, scores in agent_scores.items()}

        self.best_agent = int(max(avg_scores, key=avg_scores.get))
        self.best_score = float(avg_scores[self.best_agent])
        self.avg_scores = {int(k): float(v) for k, v in avg_scores.items()}

        agent_name = agent_registry.get_agent(self.best_agent).name
        logger.info(
            f"StaticBestSelector: Selected {agent_name} (ID {self.best_agent}) with avg score {self.best_score:.3f}"
        )

    def select(self, task: Dict) -> int:
        self._selections_made += 1
        return int(self.best_agent)

    def get_statistics(self) -> Dict:
        stats = super().get_statistics()
        stats["best_agent"] = int(self.best_agent)
        stats["best_score"] = float(self.best_score)
        stats["all_avg_scores"] = {int(k): float(v) for k, v in self.avg_scores.items()}
        return stats

    def __repr__(self) -> str:
        return f"StaticBestSelector(best_agent={self.best_agent}, score={self.best_score:.3f}, allowed={self.allowed_agent_ids})"


class UniformRandomSelector(BaseSelector):
    """
    Select agents with a custom probability distribution.

    Supports allowed_agent_ids by renormalizing probabilities over the allowed subset.
    """

    def __init__(
        self,
        num_agents: int,
        probabilities: Optional[List[float]] = None,
        seed: Optional[int] = None,
        allowed_agent_ids: Optional[Sequence[int]] = None,
    ):
        super().__init__(num_agents, allowed_agent_ids=allowed_agent_ids)

        if probabilities is None:
            probs = np.full(num_agents, 1.0 / num_agents, dtype=np.float64)
        else:
            if len(probabilities) != num_agents:
                raise ValueError(f"Probabilities length {len(probabilities)} != num_agents {num_agents}")
            s = float(sum(probabilities))
            if not np.isclose(s, 1.0):
                raise ValueError(f"Probabilities must sum to 1.0, got {s}")
            probs = np.array(probabilities, dtype=np.float64)

        self._rng = np.random.default_rng(seed)

        # If allowed subset, renormalize
        allowed = self._choice_space()
        if self.allowed_agent_ids is not None:
            sub = probs[allowed]
            sub_sum = float(np.sum(sub))
            if sub_sum <= 0:
                raise ValueError("Sum of probabilities over allowed_agent_ids must be > 0")
            self._allowed_probs = (sub / sub_sum).astype(np.float64)
            self._allowed_ids = allowed
        else:
            self._allowed_probs = probs.astype(np.float64)
            self._allowed_ids = list(range(num_agents))

        logger.info(
            f"UniformRandomSelector: allowed={self.allowed_agent_ids if self.allowed_agent_ids is not None else 'ALL'}"
        )

    def select(self, task: Dict) -> int:
        self._selections_made += 1
        idx = int(self._rng.choice(len(self._allowed_ids), p=self._allowed_probs))
        return int(self._allowed_ids[idx])

    def __repr__(self) -> str:
        return f"UniformRandomSelector(num_agents={self.num_agents}, allowed={self.allowed_agent_ids})"


# IMPORTANT:
# Do NOT keep a second "evaluate_baseline" implementation here.
# Evaluation should live in experiments.py so oracle/predictions are computed consistently.
