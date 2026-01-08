"""
Data generation and task representation module.

This module handles synthetic task generation for multi-agent orchestration.
Tasks are the units of work that agents execute, characterized by skill
requirements and contextual information.

UPDATES (Option C ready + Streamlit-ready):
- Deterministic weighted domain selection via config['data']['domain_probs'] (optional).
- Optional non-stationary generation (phase shift) via config['data']['phase_shift'].
  Supports:
    - domain probability shift after N tasks
    - domain_weights shift after N tasks
- Task now includes 'phase' field: 1 or 2 (useful in Streamlit and analysis).
"""

import numpy as np
import random
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class TaskGenerator:
    """
    Generates synthetic tasks across multiple domains with deterministic generation.

    Key fixes for accuracy and reproducibility:
    - Task vectors + context vectors are generated deterministically from (seed, task_id, domain)
      instead of using global RNG state.
    - Uses local RNG (np.random.default_rng) rather than np.random.seed.
    - Avoids global random module state coupling (still uses a local RNG for shuffling if needed).

    New:
    - Optional weighted domain selection using config['data']['domain_probs']
      (deterministic given task_id + seed).
    - Optional phase shift via config['data']['phase_shift'].
    """

    def __init__(self, config: Dict):
        self._validate_config(config)

        self.config = config
        self.task_dim = int(config["data"]["task_vector_dim"])
        self.context_dim = int(config["data"]["context_vector_dim"])
        self.domains = list(config["data"]["domains"])
        self.domain_weights = dict(config["data"]["domain_weights"])

        self.seed = int(config.get("seed", 42))

        # Optional deterministic weighted domain distribution
        self.domain_probs = self._read_domain_probs(config)

        # Optional phase shift config (Option C)
        self.phase_shift = self._read_phase_shift(config)

        # Local RNGs (no global side effects)
        self._rng = np.random.default_rng(self.seed)
        self._py_rng = random.Random(self.seed)

        logger.info(
            f"TaskGenerator: task_dim={self.task_dim}, context_dim={self.context_dim}, domains={len(self.domains)}"
        )
        if self.domain_probs is not None:
            logger.info(f"TaskGenerator: using deterministic weighted domain_probs={self.domain_probs}")
        if self.phase_shift is not None:
            logger.info(f"TaskGenerator: phase_shift enabled: {self.phase_shift}")

    # -------------------------
    # Config validation / parsing
    # -------------------------
    def _validate_config(self, config: Dict):
        if "data" not in config:
            raise KeyError("Config missing 'data' section")

        required = ["task_vector_dim", "context_vector_dim", "domains", "domain_weights"]
        for field in required:
            if field not in config["data"]:
                raise KeyError(f"Config missing 'data.{field}'")

        if config["data"]["task_vector_dim"] <= 0:
            raise ValueError("task_vector_dim must be positive")
        if config["data"]["context_vector_dim"] <= 0:
            raise ValueError("context_vector_dim must be positive")

        # Validate domain weights match task_dim
        for domain in config["data"]["domains"]:
            if domain not in config["data"]["domain_weights"]:
                raise KeyError(f"Missing weights for domain: {domain}")
            weights = config["data"]["domain_weights"][domain]
            if len(weights) != config["data"]["task_vector_dim"]:
                raise ValueError(
                    f"Domain '{domain}' weights length mismatch "
                    f"({len(weights)} != {config['data']['task_vector_dim']})"
                )

        # Optional: validate domain_probs if present
        if "domain_probs" in config["data"]:
            dp = config["data"]["domain_probs"]
            if not isinstance(dp, dict):
                raise ValueError("data.domain_probs must be a dict {domain: prob}")
            if set(dp.keys()) != set(config["data"]["domains"]):
                raise ValueError("data.domain_probs must include exactly the domains in data.domains")
            s = float(sum(dp.values()))
            if s <= 0:
                raise ValueError("data.domain_probs sum must be > 0")

        # Optional: phase shift validation (lightweight)
        if "phase_shift" in config["data"]:
            ps = config["data"]["phase_shift"]
            if not isinstance(ps, dict):
                raise ValueError("data.phase_shift must be a dict")
            if "shift_at" not in ps:
                raise KeyError("data.phase_shift must include 'shift_at'")
            if int(ps["shift_at"]) <= 0:
                raise ValueError("data.phase_shift.shift_at must be positive")

    def _read_domain_probs(self, config: Dict) -> Optional[np.ndarray]:
        """
        Returns normalized probabilities over domains in the order of self.domains,
        or None if not provided.
        """
        dp = config["data"].get("domain_probs", None)
        if dp is None:
            return None
        probs = np.array([float(dp[d]) for d in self.domains], dtype=np.float64)
        probs = probs / (probs.sum() + 1e-12)
        return probs.astype(np.float64)

    def _read_phase_shift(self, config: Dict) -> Optional[Dict]:
        """
        Read phase shift config.
        Supported keys:
          - shift_at: int  (task_id >= shift_at => phase 2)
          - phase2_domain_probs: dict {domain: prob}  (optional)
          - phase2_domain_weights: dict {domain: [weights...]} (optional)
        """
        ps = config["data"].get("phase_shift", None)
        if ps is None:
            return None

        out = {"shift_at": int(ps["shift_at"])}

        if "phase2_domain_probs" in ps:
            dp2 = ps["phase2_domain_probs"]
            if set(dp2.keys()) != set(self.domains):
                raise ValueError("phase2_domain_probs must include exactly the same domains as data.domains")
            probs2 = np.array([float(dp2[d]) for d in self.domains], dtype=np.float64)
            probs2 = probs2 / (probs2.sum() + 1e-12)
            out["phase2_domain_probs"] = probs2.astype(np.float64)

        if "phase2_domain_weights" in ps:
            w2 = ps["phase2_domain_weights"]
            if set(w2.keys()) != set(self.domains):
                raise ValueError("phase2_domain_weights must include exactly the same domains as data.domains")
            # validate shapes
            for d in self.domains:
                if len(w2[d]) != self.task_dim:
                    raise ValueError(f"phase2_domain_weights['{d}'] length != task_vector_dim")
            out["phase2_domain_weights"] = {d: np.asarray(w2[d], dtype=np.float32) for d in self.domains}

        if ("phase2_domain_probs" not in out) and ("phase2_domain_weights" not in out):
            raise ValueError("phase_shift provided but no phase2_domain_probs or phase2_domain_weights set")

        return out

    # -------------------------
    # Deterministic helpers
    # -------------------------
    def _domain_idx(self, domain: str) -> int:
        return self.domains.index(domain)

    def _rng_for_task(self, task_id: int, domain: str) -> np.random.Generator:
        """
        Deterministic RNG for each (task_id, domain).
        This makes generate_task() reproducible independent of call order.
        """
        d_idx = self._domain_idx(domain)
        mixed = (self.seed * 1_000_003 + int(task_id) * 10_000_019 + d_idx * 100_000_007) % (2**32)
        return np.random.default_rng(mixed)

    def _rng_for_domain_pick(self, task_id: int, salt: int = 2025) -> np.random.Generator:
        """
        Separate deterministic RNG for choosing the domain (so domain choice is stable
        even if task vector logic changes).
        """
        mixed = (self.seed * 1_000_003 + int(task_id) * 10_000_019 + salt * 97) % (2**32)
        return np.random.default_rng(mixed)

    def _pick_domain(self, task_id: int, probs: Optional[np.ndarray]) -> str:
        """
        Deterministic domain pick for task_id.
        If probs is None, fall back to round-robin deterministic choice.
        """
        if probs is None:
            return self.domains[int(task_id) % len(self.domains)]
        rng = self._rng_for_domain_pick(task_id)
        idx = int(rng.choice(len(self.domains), p=probs))
        return self.domains[idx]

    def _phase_for_task(self, task_id: int) -> int:
        if self.phase_shift is None:
            return 1
        return 2 if int(task_id) >= int(self.phase_shift["shift_at"]) else 1

    def _domain_probs_for_task(self, task_id: int) -> Optional[np.ndarray]:
        if self.phase_shift is None:
            return self.domain_probs
        phase = self._phase_for_task(task_id)
        if phase == 1:
            return self.domain_probs
        return self.phase_shift.get("phase2_domain_probs", self.domain_probs)

    def _domain_weights_for_task(self, task_id: int, domain: str) -> np.ndarray:
        if self.phase_shift is None:
            return np.asarray(self.domain_weights[domain], dtype=np.float32)

        phase = self._phase_for_task(task_id)
        if phase == 1:
            return np.asarray(self.domain_weights[domain], dtype=np.float32)

        w2 = self.phase_shift.get("phase2_domain_weights", None)
        if w2 is None:
            return np.asarray(self.domain_weights[domain], dtype=np.float32)
        return np.asarray(w2[domain], dtype=np.float32)

    # -------------------------
    # Task generation
    # -------------------------
    def generate_task(self, task_id: int, domain: Optional[str] = None) -> Dict:
        """
        Generate a single task deterministically from (seed, task_id, domain).

        Returns:
            Task dict with keys:
            'id', 'task_vector', 'context_vector', 'domain', 'domain_idx', 'phase'
        """
        task_id = int(task_id)
        phase = self._phase_for_task(task_id)

        if domain is None:
            probs = self._domain_probs_for_task(task_id)
            domain = self._pick_domain(task_id, probs)
        elif domain not in self.domains:
            raise ValueError(f"Invalid domain '{domain}'. Valid: {self.domains}")

        rng = self._rng_for_task(task_id, domain)

        # Task vector with domain-specific weighting (phase-aware if enabled)
        raw_task = rng.normal(0.0, 1.0, size=self.task_dim).astype(np.float32)
        weights = self._domain_weights_for_task(task_id, domain).astype(np.float32)
        task_vector = raw_task * weights

        # Normalize
        norm = float(np.linalg.norm(task_vector))
        task_vector = task_vector / (norm + 1e-8)

        # Context vector (independent but deterministic)
        context_vector = rng.normal(0.0, 1.0, size=self.context_dim).astype(np.float32)
        c_norm = float(np.linalg.norm(context_vector))
        context_vector = context_vector / (c_norm + 1e-8)

        return {
            "id": int(task_id),
            "task_vector": task_vector.astype(np.float32),
            "context_vector": context_vector.astype(np.float32),
            "domain": domain,
            "domain_idx": self._domain_idx(domain),
            "phase": int(phase),
        }

    def generate_dataset(
        self,
        num_tasks: int,
        domain_distribution: Optional[Dict[str, int]] = None,
        start_id: int = 0,
        shuffle: bool = True,
    ) -> List[Dict]:
        """
        Generate a dataset of tasks.

        Notes:
        - Allows start_id so train/test IDs don't overlap.
        - Shuffling uses local RNG.
        - If domain_distribution is provided, it overrides domain_probs/phase selection.
        """
        if num_tasks <= 0:
            raise ValueError(f"num_tasks must be positive, got {num_tasks}")

        tasks: List[Dict] = []
        start_id = int(start_id)

        if domain_distribution is None:
            # Generate tasks by letting generate_task() pick the domain deterministically
            for i in range(num_tasks):
                task_id = start_id + i
                tasks.append(self.generate_task(task_id, domain=None))
        else:
            if set(domain_distribution.keys()) - set(self.domains):
                bad = set(domain_distribution.keys()) - set(self.domains)
                raise ValueError(f"Invalid domain(s) in distribution: {sorted(bad)}")

            if sum(domain_distribution.values()) != num_tasks:
                raise ValueError("Distribution sum != num_tasks")

            task_id = start_id
            for domain in self.domains:
                if domain not in domain_distribution:
                    continue
                count = int(domain_distribution[domain])
                for _ in range(count):
                    tasks.append(self.generate_task(task_id, domain))
                    task_id += 1

        if shuffle:
            self._py_rng.shuffle(tasks)

        return tasks

    def __repr__(self) -> str:
        return f"TaskGenerator(dims={self.task_dim}+{self.context_dim}, domains={len(self.domains)})"


class TaskRepresentation:
    """Static utility methods for task feature extraction."""

    @staticmethod
    def get_task_features(task: Dict) -> np.ndarray:
        return np.concatenate([task["task_vector"], task["context_vector"]]).astype(np.float32)

    @staticmethod
    def get_domain_encoding(task: Dict, num_domains: int) -> np.ndarray:
        encoding = np.zeros(num_domains, dtype=np.float32)
        encoding[int(task["domain_idx"])] = 1.0
        return encoding


def create_datasets(config: Dict) -> Tuple[List[Dict], List[Dict]]:
    """
    Create training and test datasets from configuration.

    Key fix:
    - Ensure train and test task IDs DO NOT overlap by offsetting test IDs.
    """
    generator = TaskGenerator(config)

    n_train = int(config["data"]["num_train_tasks"])
    n_test = int(config["data"]["num_test_tasks"])

    train_tasks = generator.generate_dataset(n_train, start_id=0, shuffle=True)
    test_tasks = generator.generate_dataset(n_test, start_id=n_train, shuffle=True)

    logger.info(f"Created {len(train_tasks)} train, {len(test_tasks)} test tasks")

    train_dist: Dict[str, int] = {}
    test_dist: Dict[str, int] = {}

    for t in train_tasks:
        train_dist[t["domain"]] = train_dist.get(t["domain"], 0) + 1
    for t in test_tasks:
        test_dist[t["domain"]] = test_dist.get(t["domain"], 0) + 1

    logger.info(f"Train distribution: {train_dist}")
    logger.info(f"Test distribution: {test_dist}")

    # Helpful if phase shift is enabled
    if any("phase" in t for t in train_tasks + test_tasks):
        train_phase = {1: 0, 2: 0}
        test_phase = {1: 0, 2: 0}
        for t in train_tasks:
            train_phase[int(t.get("phase", 1))] += 1
        for t in test_tasks:
            test_phase[int(t.get("phase", 1))] += 1
        logger.info(f"Train phase counts: {train_phase} | Test phase counts: {test_phase}")

    return train_tasks, test_tasks


def analyze_tasks(tasks: List[Dict], name: str = "Dataset"):
    if not tasks:
        print(f"{name}: Empty")
        return

    domain_counts: Dict[str, int] = {}
    phase_counts: Dict[int, int] = {}

    for task in tasks:
        domain_counts[task["domain"]] = domain_counts.get(task["domain"], 0) + 1
        phase = int(task.get("phase", 1))
        phase_counts[phase] = phase_counts.get(phase, 0) + 1

    task_vecs = np.array([t["task_vector"] for t in tasks])
    context_vecs = np.array([t["context_vector"] for t in tasks])

    print(f"\n{'='*50}")
    print(f"{name} Statistics")
    print(f"{'='*50}")
    print(f"Total: {len(tasks)}")

    print(f"\nDomains:")
    for domain, count in sorted(domain_counts.items()):
        pct = (count / len(tasks)) * 100
        print(f"  {domain:12s}: {count:4d} ({pct:5.1f}%)")

    if len(phase_counts) > 1 or (1 in phase_counts and phase_counts[1] != len(tasks)):
        print("\nPhases:")
        for ph, count in sorted(phase_counts.items()):
            pct = (count / len(tasks)) * 100
            print(f"  Phase {ph}: {count:4d} ({pct:5.1f}%)")

    print(
        f"\nTask vectors: shape={task_vecs.shape}, mean_norm={np.mean(np.linalg.norm(task_vecs, axis=1)):.3f}"
    )
    print(
        f"Context vecs: shape={context_vecs.shape}, mean_norm={np.mean(np.linalg.norm(context_vecs, axis=1)):.3f}"
    )
    print(f"{'='*50}\n")


if __name__ == "__main__":
    """Test task generation."""
    import yaml

    print("=" * 60)
    print("DATA MODULE TEST")
    print("=" * 60)

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    print("\n1. Creating datasets...")
    train_tasks, test_tasks = create_datasets(config)
    analyze_tasks(train_tasks, "Training Set")
    analyze_tasks(test_tasks, "Test Set")

    print("\n2. Testing task features...")
    sample = train_tasks[0]
    print(f"Sample task: {sample['domain']} (ID: {sample['id']}) phase={sample.get('phase', 1)}")

    features = TaskRepresentation.get_task_features(sample)
    print(f"  Basic features: shape={features.shape}")

    encoding = TaskRepresentation.get_domain_encoding(sample, len(config["data"]["domains"]))
    print(f"  Domain encoding: {encoding}")

    print("\n3. Testing determinism for same (task_id, domain)...")
    gen = TaskGenerator(config)
    t1 = gen.generate_task(0, "emergency")
    t2 = gen.generate_task(0, "emergency")
    match_tv = np.allclose(t1["task_vector"], t2["task_vector"])
    match_cv = np.allclose(t1["context_vector"], t2["context_vector"])
    print(f"  Task vector deterministic: {match_tv}")
    print(f"  Context vector deterministic: {match_cv}")

    print("\n4. Testing train/test id separation...")
    print(f"  Train id min/max: {min(t['id'] for t in train_tasks)} / {max(t['id'] for t in train_tasks)}")
    print(f"  Test  id min/max: {min(t['id'] for t in test_tasks)} / {max(t['id'] for t in test_tasks)}")

    print("=" * 60)
    print("DATA MODULE TEST COMPLETE")
    print("=" * 60)
