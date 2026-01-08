"""
Evaluation module with fuzzy evaluation and metrics.

Option A compatibility:
- evaluate_predictions() supports:
  - active_agent_ids: masked oracle computation
  - num_agents_total: FIXED-SLOT confusion matrices (stable shape even if registry is subset)
- Handles predictions that reference agent ids not loaded in the current registry
  (counts as wrong; quality_score=0.0 instead of crashing).

Adds paper-style SOFT evaluation (when predicted_probs is provided):
- Soft oracle distribution p*(a|x) from oracle agent fuzzy scores using temperature-softmax
- KL(p* || q), CE(p*, q), soft-oracle-accuracy = q[argmax p*], expected-quality under q
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import logging

logger = logging.getLogger(__name__)


# -----------------------------
# Fuzzy evaluator
# -----------------------------
class FuzzyEvaluator:
    """
    Fuzzy evaluation module for agent performance assessment.

    Critical fix for reproducibility + learnability:
    - Confidence noise is deterministic per (task_id, agent_id) instead of random each call.
    """

    def __init__(self, config: Dict):
        self._validate_config(config)

        self.config = config
        self.weights = {
            "completeness": float(config["fuzzy"]["completeness_weight"]),
            "relevance": float(config["fuzzy"]["relevance_weight"]),
            "confidence": float(config["fuzzy"]["confidence_weight"]),
        }

        self.conf_noise_std = float(config["fuzzy"].get("confidence_noise_std", 0.10))
        self.conf_min = float(config["fuzzy"].get("confidence_min", 0.10))
        self.conf_max = float(config["fuzzy"].get("confidence_max", 1.00))

        weight_sum = sum(self.weights.values())
        if not np.isclose(weight_sum, 1.0):
            logger.warning(f"Fuzzy weights sum to {weight_sum:.3f}, not 1.0")

        logger.info(
            f"FuzzyEvaluator: weights={self.weights}, confidence_noise_std={self.conf_noise_std:.3f}"
        )

    def _validate_config(self, config: Dict):
        if "fuzzy" not in config:
            raise KeyError("Config missing 'fuzzy' section")

        required = ["completeness_weight", "relevance_weight", "confidence_weight"]
        for field in required:
            if field not in config["fuzzy"]:
                raise KeyError(f"Config missing 'fuzzy.{field}'")

    @staticmethod
    def _deterministic_noise(task_id: int, agent_id: int, std: float, salt: int = 1337) -> float:
        mixed = (salt * 1_000_003 + int(task_id) * 10_000_019 + int(agent_id) * 100_000_007) % (2**32)
        rng = np.random.default_rng(mixed)
        return float(rng.normal(0.0, std))

    def evaluate(self, task: Dict, agent, score: float) -> Dict:
        task_id = int(task.get("id", 0))
        agent_id = int(getattr(agent, "agent_id", 0))

        completeness = np.clip((score + 3.0) / 4.0, 0.0, 1.0)
        relevance = np.clip((score + 2.0) / 3.0, 0.0, 1.0)

        base_confidence = float(getattr(agent, "reliability", 0.5))
        noise = self._deterministic_noise(task_id, agent_id, self.conf_noise_std)
        confidence = float(np.clip(base_confidence + noise, self.conf_min, self.conf_max))

        fuzzy_score = (
            self.weights["completeness"] * completeness
            + self.weights["relevance"] * relevance
            + self.weights["confidence"] * confidence
        )

        return {
            "completeness": float(completeness),
            "relevance": float(relevance),
            "confidence": float(confidence),
            "fuzzy_score": float(fuzzy_score),
        }

    def evaluate_batch(self, tasks: List[Dict], agents: List, scores: List[float]) -> List[Dict]:
        if not (len(tasks) == len(agents) == len(scores)):
            raise ValueError(
                f"Length mismatch: {len(tasks)} tasks, {len(agents)} agents, {len(scores)} scores"
            )
        return [self.evaluate(t, a, s) for t, a, s in zip(tasks, agents, scores)]

    def __repr__(self) -> str:
        return f"FuzzyEvaluator(weights={self.weights})"


# -----------------------------
# Metrics helper
# -----------------------------
class MetricsCalculator:
    @staticmethod
    def calculate_accuracy(predictions: List[int], targets: List[int]) -> float:
        if not predictions or not targets:
            raise ValueError("Predictions and targets cannot be empty")
        if len(predictions) != len(targets):
            raise ValueError(f"Length mismatch: {len(predictions)} predictions, {len(targets)} targets")
        return float(accuracy_score(targets, predictions))

    @staticmethod
    def calculate_confusion_matrix(
        predictions: List[int],
        targets: List[int],
        num_agents: int
    ) -> np.ndarray:
        # Important: use labels=range(num_agents) for stable matrix shape
        return confusion_matrix(targets, predictions, labels=list(range(num_agents)))

    @staticmethod
    def calculate_average_quality(fuzzy_scores: List[float]) -> float:
        if not fuzzy_scores:
            raise ValueError("Fuzzy scores cannot be empty")
        return float(np.mean(fuzzy_scores))

    @staticmethod
    def calculate_per_domain_accuracy(
        predictions: List[int],
        targets: List[int],
        domains: List[str]
    ) -> Dict[str, float]:
        if not (len(predictions) == len(targets) == len(domains)):
            raise ValueError("All lists must have same length")

        domain_results: Dict[str, Dict[str, int]] = {}
        for pred, target, domain in zip(predictions, targets, domains):
            if domain not in domain_results:
                domain_results[domain] = {"correct": 0, "total": 0}
            domain_results[domain]["total"] += 1
            if pred == target:
                domain_results[domain]["correct"] += 1

        return {d: stats["correct"] / stats["total"] for d, stats in domain_results.items()}

    @staticmethod
    def generate_classification_report(
        predictions: List[int],
        targets: List[int],
        agent_names: Optional[List[str]] = None
    ) -> str:
        target_names = agent_names if agent_names else None
        return classification_report(targets, predictions, target_names=target_names)

    @staticmethod
    def calculate_comprehensive_metrics(
        predictions: List[int],
        targets: List[int],
        fuzzy_scores: List[float],
        domains: List[str],
        num_agents: int
    ) -> Dict:
        calc = MetricsCalculator()
        return {
            "accuracy": calc.calculate_accuracy(predictions, targets),
            "avg_quality": calc.calculate_average_quality(fuzzy_scores),
            "confusion_matrix": calc.calculate_confusion_matrix(predictions, targets, num_agents),
            "per_domain_accuracy": calc.calculate_per_domain_accuracy(predictions, targets, domains),
            "num_predictions": len(predictions),
        }


# -----------------------------
# Soft-label utilities
# -----------------------------
def _softmax_temperature(scores: np.ndarray, temperature: float) -> np.ndarray:
    """
    Stable softmax over 1D scores with temperature.
    """
    t = float(max(temperature, 1e-8))
    x = np.asarray(scores, dtype=np.float64).reshape(-1) / t
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-12)


def _normalize_probs(q: np.ndarray, active_ids: Optional[List[int]] = None) -> np.ndarray:
    """
    Ensure q is a proper distribution (non-negative, sums to 1).
    Optionally mask to active agent ids then renormalize.
    """
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    q = np.maximum(q, 0.0)

    if active_ids is not None:
        mask = np.zeros_like(q, dtype=np.float64)
        for i in active_ids:
            ii = int(i)
            if 0 <= ii < len(q):
                mask[ii] = 1.0
        q = q * mask

    s = float(np.sum(q))
    if s <= 0:
        # fallback: uniform over active ids (or all if active not given)
        if active_ids is not None and len(active_ids) > 0:
            q = np.zeros_like(q, dtype=np.float64)
            for i in active_ids:
                ii = int(i)
                if 0 <= ii < len(q):
                    q[ii] = 1.0
            q = q / (np.sum(q) + 1e-12)
        else:
            q = np.ones_like(q, dtype=np.float64) / float(len(q))
    else:
        q = q / s

    return q


def _kl_div(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return float(np.sum(p * (np.log(p) - np.log(q))))


def _cross_entropy(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=np.float64).reshape(-1)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    p = np.clip(p, 0.0, 1.0)
    q = np.clip(q, eps, 1.0)
    return float(-np.sum(p * np.log(q)))


# -----------------------------
# Main evaluation function
# -----------------------------
def evaluate_predictions(
    predictions: List[int],
    tasks: List[Dict],
    agent_registry,
    fuzzy_evaluator: FuzzyEvaluator,
    active_agent_ids: Optional[List[int]] = None,
    *,
    num_agents_total: Optional[int] = None,
    predicted_probs: Optional[np.ndarray] = None,
    soft_oracle_temperature: float = 1.0,
) -> Tuple[List[int], List[float], Dict]:
    """
    Evaluate predictions and compute oracle labels + quality scores.

    Option A:
      - active_agent_ids: compute oracle over a subset (masked oracle).
      - num_agents_total: force confusion matrix size to TOTAL slots (fixed).

    Robustness:
      - If a prediction points to an agent id not loaded in registry, we:
          quality_score = 0.0
          keep prediction as-is (counts as incorrect)

    Soft (paper-style) metrics if predicted_probs is provided:
      - p*(a|x) from softmax(fuzzy_scores / temperature) over oracle candidates (and expanded to full slots)
      - avg_kl_p_oracle_to_q
      - avg_ce_p_oracle_to_q
      - soft_oracle_accuracy = mean q[argmax p*]
      - avg_expected_quality = mean sum_a q[a] * fuzzy_score[a]
    """
    if len(predictions) != len(tasks):
        raise ValueError(f"Length mismatch: {len(predictions)} predictions vs {len(tasks)} tasks")

    # IMPORTANT (Option A): default to fixed-slot total if not provided
    if num_agents_total is None:
        num_agents_total = int(getattr(agent_registry, "num_agents_total", 0))
        if num_agents_total <= 0:
            # last-resort fallback
            num_agents_total = len(getattr(agent_registry, "agents", []))

    N = len(tasks)
    C = int(num_agents_total)

    if predicted_probs is not None:
        predicted_probs = np.asarray(predicted_probs, dtype=np.float64)

        if predicted_probs.ndim != 2 or predicted_probs.shape[0] != N:
            raise ValueError(f"predicted_probs must have shape (N, C). Got {predicted_probs.shape}")

        # Robustness: pad/truncate to fixed-slot C instead of hard failing
        if predicted_probs.shape[1] != C:
            qpad = np.zeros((N, C), dtype=np.float64)
            m = min(C, predicted_probs.shape[1])
            qpad[:, :m] = predicted_probs[:, :m]
            predicted_probs = qpad

    oracle_labels: List[int] = []
    quality_scores: List[float] = []

    # Soft accumulators
    kl_list: List[float] = []
    ce_list: List[float] = []
    soft_oracle_acc_list: List[float] = []
    exp_quality_list: List[float] = []

    # Build oracle candidate set
    if active_agent_ids is not None:
        allowed = set(int(x) for x in active_agent_ids)
        oracle_agents = [a for a in agent_registry.agents if int(getattr(a, "agent_id", -1)) in allowed]
        if len(oracle_agents) == 0:
            raise ValueError("active_agent_ids produced an empty oracle agent set")
    else:
        oracle_agents = list(agent_registry.agents)
        allowed = set(int(getattr(a, "agent_id", -1)) for a in oracle_agents)

    for i, (task, pred_agent_id) in enumerate(zip(tasks, predictions)):
        # Compute fuzzy score per oracle candidate
        ids = []
        fs = []
        for agent in oracle_agents:
            raw = agent.execute_task(task)
            ev = fuzzy_evaluator.evaluate(task, agent, raw)
            ids.append(int(agent.agent_id))
            fs.append(float(ev["fuzzy_score"]))

        ids_np = np.asarray(ids, dtype=np.int64)
        fs_np = np.asarray(fs, dtype=np.float64)

        # Hard oracle label: argmax fuzzy among candidates
        best_idx = int(np.argmax(fs_np))
        best_agent_id = int(ids_np[best_idx])
        oracle_labels.append(best_agent_id)

        # Quality of predicted agent (if present)
        try:
            pred_agent = agent_registry.get_agent(int(pred_agent_id))
            pred_raw = pred_agent.execute_task(task)
            pred_ev = fuzzy_evaluator.evaluate(task, pred_agent, pred_raw)
            quality_scores.append(float(pred_ev["fuzzy_score"]))
        except Exception:
            quality_scores.append(0.0)

        # Soft metrics (if q provided)
        if predicted_probs is not None:
            # Build p* over FULL slots (C) from oracle candidates
            p_full = np.zeros((C,), dtype=np.float64)
            p_subset = _softmax_temperature(fs_np, soft_oracle_temperature)

            for aid, pv in zip(ids_np, p_subset):
                ii = int(aid)
                if 0 <= ii < C:
                    p_full[ii] = float(pv)

            # Normalize p* (and keep it consistent with the oracle candidate set)
            p_full = _normalize_probs(p_full, active_ids=list(allowed) if allowed else None)

            # Normalize q and mask to the same candidate set for closed-world soft metrics
            q_full = _normalize_probs(predicted_probs[i], active_ids=list(allowed) if allowed else None)

            # KL / CE
            kl_list.append(_kl_div(p_full, q_full))
            ce_list.append(_cross_entropy(p_full, q_full))

            # soft-oracle-accuracy: probability mass q assigns to oracle best
            soft_oracle_acc_list.append(float(q_full[best_agent_id]) if 0 <= best_agent_id < C else 0.0)

            # expected fuzzy quality under q (agents outside oracle set treated as 0)
            fuzzy_full = np.zeros((C,), dtype=np.float64)
            for aid, fv in zip(ids_np, fs_np):
                ii = int(aid)
                if 0 <= ii < C:
                    fuzzy_full[ii] = float(fv)
            exp_quality_list.append(float(np.sum(q_full * fuzzy_full)))

    domains = [task["domain"] for task in tasks]
    metrics = MetricsCalculator.calculate_comprehensive_metrics(
        predictions, oracle_labels, quality_scores, domains, C
    )

    # Attach soft metrics if available
    if predicted_probs is not None:
        metrics["avg_kl_p_oracle_to_q"] = float(np.mean(kl_list)) if kl_list else 0.0
        metrics["avg_ce_p_oracle_to_q"] = float(np.mean(ce_list)) if ce_list else 0.0
        metrics["soft_oracle_accuracy"] = float(np.mean(soft_oracle_acc_list)) if soft_oracle_acc_list else 0.0
        metrics["avg_expected_quality"] = float(np.mean(exp_quality_list)) if exp_quality_list else 0.0
        metrics["soft_oracle_temperature"] = float(soft_oracle_temperature)

    return oracle_labels, quality_scores, metrics


if __name__ == "__main__":
    import yaml
    from agents import Agent

    print("=" * 60)
    print("EVALUATION MODULE TEST")
    print("=" * 60)

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    evaluator = FuzzyEvaluator(config)
    print(f"   {evaluator}")

    mock_agent = Agent(
        agent_id=0,
        name="TestAgent",
        skills=np.array([0.8, 0.7, 0.6]),
        expertise=np.array([0.9, 0.5]),
        reliability=0.85,
    )

    mock_task = {
        "id": 0,
        "task_vector": np.array([0.7, 0.8, 0.5]),
        "context_vector": np.array([0.8, 0.6]),
        "domain": "test",
    }

    raw_score = -1.0
    r1 = evaluator.evaluate(mock_task, mock_agent, raw_score)
    r2 = evaluator.evaluate(mock_task, mock_agent, raw_score)
    print(f"   Deterministic confidence: {r1['confidence']:.4f} vs {r2['confidence']:.4f}")

    print("\n" + "=" * 60)
    print("EVALUATION MODULE TEST COMPLETE")
    print("=" * 60)
