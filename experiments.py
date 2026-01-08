"""
Experiment orchestration and comparison.

This module coordinates complete experiments comparing neural orchestration,
attention networks, Random Forest, XGBoost, ensemble methods, and baseline strategies.

MODIFICATION (Option A + Streamlit readiness):
- Uses fixed-size agent-slot features via models.construct_features(task, agents, num_agents_total)
- Adds Unknown Agent / New Agent Generalization Experiment:
    Train on agents A1..A(K)
    Test-time introduce A(K+1) and measure degradation + recovery via fine-tuning
- Adds SubsetAgentRegistry wrapper to train/evaluate on a subset of agents without changing core code.

Paper-aligned evaluation (soft supervision / KL-based):
- Computes predicted distribution q(a|x)
- Computes oracle soft distribution p*(a|x) from fuzzy scores using temperature softmax
- Reports KL(p*||q), CE(p*, q), expected quality, and soft-oracle accuracy
"""

import copy
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
import pandas as pd
import time
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Helper: Subset agent registry (train on A1..A5, keep total slots=6)
# -------------------------------------------------------------------
class SubsetAgentRegistry:
    """
    Wrap a full AgentRegistry but expose only a subset of agents.

    Important:
    - Keeps agent_id values as the ORIGINAL global IDs.
    - Only allows get_agent() for active ids.
    - Exposes .agents list for feature construction.

    This lets you:
      - Train with only the first K agents (A1..A5)
      - Keep total slots fixed for features (num_agents_total=6)
      - Later evaluate with the full registry (A1..A6)
    """

    def __init__(self, full_registry, active_agent_ids: List[int], *, num_agents_total: Optional[int] = None):
        self.full_registry = full_registry
        self.active_agent_ids = [int(x) for x in active_agent_ids]
        self.agents = [full_registry.get_agent(i) for i in self.active_agent_ids]
        self._agent_map = {int(a.agent_id): a for a in self.agents}

        # Optional: expose total slots to downstream code that wants it
        if num_agents_total is None:
            num_agents_total = int(getattr(full_registry, "num_agents_total", 0)) or len(getattr(full_registry, "agents", []))
        self.num_agents_total = int(num_agents_total)

    def get_agent(self, agent_id: int):
        agent_id = int(agent_id)
        if agent_id not in self._agent_map:
            raise IndexError(f"Agent ID {agent_id} not in subset. Active: {self.active_agent_ids}")
        return self._agent_map[agent_id]

    def __len__(self):
        return len(self.agents)

    def __iter__(self):
        return iter(self.agents)

    def reset_all_histories(self):
        for a in self.agents:
            a.reset_history()

    def reset_all_caches(self):
        for a in self.agents:
            a.reset_cache()

    def __repr__(self):
        return f"SubsetAgentRegistry(active={self.active_agent_ids}, total_slots={self.num_agents_total})"


# -------------------------------------------------------------------
# Internal helpers
# -------------------------------------------------------------------
def _get_total_agents(config: Dict) -> int:
    return int(config["agents"]["num_agents"])


def _mask_logits(logits: np.ndarray, active_ids: List[int]) -> np.ndarray:
    """
    Mask logits for inactive IDs by setting them to a very negative number.
    Safe for argmax.
    """
    masked = np.array(logits, copy=True)
    active = set(int(i) for i in active_ids)
    idx = [i for i in range(masked.shape[-1]) if i not in active]
    if idx:
        masked[..., idx] = -1e9
    return masked


def _mask_probs(probs: np.ndarray, active_ids: List[int]) -> np.ndarray:
    """
    Mask probabilities for inactive IDs by setting them to 0, then renormalize.
    """
    masked = np.array(probs, copy=True).astype(np.float32).reshape(-1)
    active = set(int(i) for i in active_ids)

    for j in range(masked.shape[0]):
        if j not in active:
            masked[j] = 0.0

    s = float(np.sum(masked))
    return masked / (s + 1e-12)


def _ensure_len(vec: np.ndarray, L: int) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    if vec.shape[0] == L:
        return vec
    out = np.zeros((L,), dtype=np.float32)
    m = min(L, vec.shape[0])
    out[:m] = vec[:m]
    return out


# -------------------------------------------------------------------
# Core evaluation (paper-aligned)
# -------------------------------------------------------------------
def evaluate_model(
    model,
    test_data: List[Dict],
    agent_registry,
    config: Dict,
    model_type: str,
    *,
    num_agents_total: Optional[int] = None,
    feature_agents_override: Optional[List] = None,
    active_agent_ids_for_prediction: Optional[List[int]] = None,
    active_agent_ids_for_oracle: Optional[List[int]] = None,
) -> Dict:
    """
    Evaluate a trained model on test data.

    Paper-aligned soft evaluation:
      - predicted_probs q(a|x)
      - oracle soft distribution p*(a|x) from fuzzy scores via temperature softmax
      - KL(p*||q), cross-entropy, expected quality, soft-oracle accuracy

    Also keeps:
      - fixed-slot features
      - masking for subset training
    """
    from models import construct_features
    from evaluation import FuzzyEvaluator, evaluate_predictions

    valid_types = {"neural", "attention", "rf", "xgboost", "ensemble"}
    if model_type not in valid_types:
        raise ValueError(f"Invalid model_type: {model_type}. Must be one of {sorted(valid_types)}")

    if num_agents_total is None:
        num_agents_total = _get_total_agents(config)
    num_agents_total = int(num_agents_total)

    agents_for_features = feature_agents_override if feature_agents_override is not None else agent_registry.agents

    if active_agent_ids_for_prediction is None:
        active_agent_ids_for_prediction = [int(a.agent_id) for a in agent_registry.agents]
    active_agent_ids_for_prediction = [int(x) for x in active_agent_ids_for_prediction]

    if active_agent_ids_for_oracle is None:
        active_agent_ids_for_oracle = [int(a.agent_id) for a in agent_registry.agents]
    active_agent_ids_for_oracle = [int(x) for x in active_agent_ids_for_oracle]

    logger.info(
        f"Evaluating {model_type} on {len(test_data)} tasks... "
        f"(num_agents_total={num_agents_total}, active_pred={active_agent_ids_for_prediction}, "
        f"active_oracle={active_agent_ids_for_oracle})"
    )

    fuzzy_evaluator = FuzzyEvaluator(config)
    soft_T = float(config.get("training", {}).get("soft_oracle_temperature", 1.0))

    predictions: List[int] = []
    inference_times: List[float] = []
    probs_all: List[np.ndarray] = []  # each: (num_agents_total,)

    # -------------------------
    # Step 1: predictions + probs q(a|x)
    # -------------------------
    if model_type in {"neural", "attention"}:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.eval()

        for task in test_data:
            feats = construct_features(task, agents_for_features, num_agents_total, include_presence=True)
            x = torch.as_tensor(feats, dtype=torch.float32).unsqueeze(0).to(device)

            start_time = time.time()
            with torch.no_grad():
                logits = model(x)  # (1, C)
                logits_np = logits.detach().cpu().numpy()  # (1, C)

                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]  # (C,)
                probs = _ensure_len(probs, num_agents_total)

                masked_logits = _mask_logits(logits_np, active_agent_ids_for_prediction)
                pred = int(np.argmax(masked_logits, axis=1)[0])

            inference_times.append(time.time() - start_time)
            predictions.append(pred)

            probs_masked = _mask_probs(probs, active_agent_ids_for_prediction)
            probs_all.append(probs_masked)

    elif model_type in {"rf", "xgboost", "ensemble"}:
        for task in test_data:
            feats = construct_features(task, agents_for_features, num_agents_total, include_presence=True)

            start_time = time.time()
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(feats.reshape(1, -1))
                probs = np.asarray(probs, dtype=np.float32).reshape(-1)
                probs = _ensure_len(probs, num_agents_total)

                probs_masked = _mask_probs(probs, active_agent_ids_for_prediction)
                pred = int(np.argmax(probs_masked))
            else:
                pred = int(model.predict(feats.reshape(1, -1))[0])
                probs_masked = np.zeros((num_agents_total,), dtype=np.float32)
                if 0 <= pred < num_agents_total and pred in set(active_agent_ids_for_prediction):
                    probs_masked[pred] = 1.0

            inference_times.append(time.time() - start_time)
            predictions.append(pred)
            probs_all.append(probs_masked)

    pred_probs_mat = np.vstack(probs_all) if probs_all else None

    # -------------------------
    # Step 2: oracle + metrics (hard + soft)
    # -------------------------
    oracle_labels, quality_scores, metrics = evaluate_predictions(
        predictions=predictions,
        tasks=test_data,
        agent_registry=agent_registry,
        fuzzy_evaluator=fuzzy_evaluator,
        active_agent_ids=active_agent_ids_for_oracle,  # oracle mask (not prediction mask)
        num_agents_total=num_agents_total,
        predicted_probs=pred_probs_mat,
        soft_oracle_temperature=soft_T,
    )

    avg_inference_time = float(np.mean(inference_times)) if inference_times else 0.0

    logger.info(
        f"{model_type.upper()} - Acc: {metrics['accuracy']:.3f}, AvgQ: {metrics['avg_quality']:.3f}"
        + (f", KL(p*||q): {metrics.get('avg_kl_p_oracle_to_q', 0.0):.4f}" if "avg_kl_p_oracle_to_q" in metrics else "")
    )

    out = {
        "accuracy": float(metrics["accuracy"]),
        "avg_quality": float(metrics["avg_quality"]),
        "confusion_matrix": metrics["confusion_matrix"],
        "predictions": predictions,
        "oracle_labels": oracle_labels,
        "quality_scores": quality_scores,
        "per_domain_accuracy": metrics["per_domain_accuracy"],
        "avg_inference_time": avg_inference_time,
        "predicted_probs": pred_probs_mat,
    }

    for k in ["soft_oracle_accuracy", "avg_expected_quality", "avg_kl_p_oracle_to_q", "avg_ce_p_oracle_to_q"]:
        if k in metrics:
            out[k] = float(metrics[k])

    return out


def evaluate_baseline(
    selector,
    test_data: List[Dict],
    agent_registry,
    config: Dict,
    baseline_name: str,
    *,
    num_agents_total: Optional[int] = None,
) -> Dict:
    """
    Evaluate a baseline selector on test data (hard-only).
    """
    from evaluation import FuzzyEvaluator, MetricsCalculator

    if num_agents_total is None:
        num_agents_total = _get_total_agents(config)
    num_agents_total = int(num_agents_total)

    logger.info(f"Evaluating {baseline_name} on {len(test_data)} tasks...")

    fuzzy_evaluator = FuzzyEvaluator(config)

    oracle_labels = []
    predictions = []
    quality_scores = []
    inference_times = []

    for task in test_data:
        best_agent_id = None
        best_fuzzy = -float("inf")
        for agent in agent_registry.agents:
            s = agent.execute_task(task)
            ev = fuzzy_evaluator.evaluate(task, agent, s)
            if ev["fuzzy_score"] > best_fuzzy:
                best_fuzzy = ev["fuzzy_score"]
                best_agent_id = int(agent.agent_id)
        oracle_labels.append(int(best_agent_id))

        start_time = time.time()
        pred_agent_id = int(selector.select(task))
        inference_times.append(time.time() - start_time)
        predictions.append(pred_agent_id)

        try:
            agent = agent_registry.get_agent(pred_agent_id)
            s = agent.execute_task(task)
            ev = fuzzy_evaluator.evaluate(task, agent, s)
            quality_scores.append(float(ev["fuzzy_score"]))
        except Exception:
            quality_scores.append(0.0)

    calc = MetricsCalculator()
    accuracy = calc.calculate_accuracy(predictions, oracle_labels)
    cm = calc.calculate_confusion_matrix(predictions, oracle_labels, num_agents_total)
    avg_quality = float(np.mean(quality_scores)) if quality_scores else 0.0
    avg_inference_time = float(np.mean(inference_times)) if inference_times else 0.0
    domains = [t["domain"] for t in test_data]
    per_domain_acc = calc.calculate_per_domain_accuracy(predictions, oracle_labels, domains)

    logger.info(f"{baseline_name} - Accuracy: {accuracy:.3f}, Avg Quality: {avg_quality:.3f}")

    return {
        "accuracy": float(accuracy),
        "avg_quality": float(avg_quality),
        "confusion_matrix": cm,
        "predictions": predictions,
        "oracle_labels": oracle_labels,
        "quality_scores": quality_scores,
        "per_domain_accuracy": per_domain_acc,
        "avg_inference_time": avg_inference_time,
    }


# -------------------------------------------------------------------
# Standard comparison (updated to fixed-slot features + soft metrics)
# -------------------------------------------------------------------
def run_comparison(
    config: Dict,
    train_data: List[Dict],
    test_data: List[Dict],
    save_results: bool = True,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Run complete comparison experiment (feature-safe + paper-aligned soft metrics).
    """
    from agents import AgentRegistry
    from models import (
        NeuralOrchestrator, AttentionOrchestrator,
        RandomForestOrchestrator, VotingEnsemble, construct_features
    )
    from train import train_neural, train_attention, train_random_forest
    from baselines import RandomSelector, RoundRobinSelector, StaticBestSelector
    from evaluation import FuzzyEvaluator

    # XGBoost optional
    try:
        from models import XGBoostOrchestrator
        _HAS_XGB = True
    except Exception:
        XGBoostOrchestrator = None
        _HAS_XGB = False
        logger.warning("XGBoostOrchestrator unavailable; skipping XGBoost in experiment.")
    if _HAS_XGB:
        from train import train_xgboost

    logger.info("=" * 60)
    logger.info("RUNNING COMPREHENSIVE COMPARISON EXPERIMENT")
    logger.info("=" * 60)

    agent_registry = AgentRegistry(config)
    num_agents_total = _get_total_agents(config)

    sample_features = construct_features(train_data[0], agent_registry.agents, num_agents_total, include_presence=True)
    input_dim = len(sample_features)

    logger.info(f"Dataset: {len(train_data)} train, {len(test_data)} test")
    logger.info(f"Agents (active): {len(agent_registry)} | Total slots: {num_agents_total}")
    logger.info(f"Feature dimension: {input_dim}")

    results = []
    detailed_results = {}

    # 1) Neural
    neural_model = NeuralOrchestrator(input_dim, num_agents_total, config)
    t0 = time.time()
    neural_history = train_neural(neural_model, train_data, agent_registry, config)
    neural_train_time = time.time() - t0

    neural_results = evaluate_model(
        neural_model, test_data, agent_registry, config, "neural",
        num_agents_total=num_agents_total,
        feature_agents_override=agent_registry.agents,
        active_agent_ids_for_prediction=[a.agent_id for a in agent_registry.agents],
        active_agent_ids_for_oracle=[a.agent_id for a in agent_registry.agents],
    )
    neural_results["train_time"] = neural_train_time
    neural_results["history"] = neural_history
    results.append({
        "Model": "Neural",
        "Accuracy": neural_results["accuracy"],
        "Avg_Quality": neural_results["avg_quality"],
        "Train_Time": neural_train_time,
        "Inference_Time": neural_results["avg_inference_time"],
        "KL(p*||q)": float(neural_results.get("avg_kl_p_oracle_to_q", 0.0)),
    })
    detailed_results["neural"] = neural_results

    # 2) Attention
    attention_model = AttentionOrchestrator(input_dim, num_agents_total, config)
    t0 = time.time()
    attention_history = train_attention(attention_model, train_data, agent_registry, config)
    attention_train_time = time.time() - t0

    attention_results = evaluate_model(
        attention_model, test_data, agent_registry, config, "attention",
        num_agents_total=num_agents_total,
        feature_agents_override=agent_registry.agents,
        active_agent_ids_for_prediction=[a.agent_id for a in agent_registry.agents],
        active_agent_ids_for_oracle=[a.agent_id for a in agent_registry.agents],
    )
    attention_results["train_time"] = attention_train_time
    attention_results["history"] = attention_history
    results.append({
        "Model": "Attention",
        "Accuracy": attention_results["accuracy"],
        "Avg_Quality": attention_results["avg_quality"],
        "Train_Time": attention_train_time,
        "Inference_Time": attention_results["avg_inference_time"],
        "KL(p*||q)": float(attention_results.get("avg_kl_p_oracle_to_q", 0.0)),
    })
    detailed_results["attention"] = attention_results

    # 3) RandomForest
    rf_model = RandomForestOrchestrator(config)
    t0 = time.time()
    train_random_forest(rf_model, train_data, agent_registry, config)
    rf_train_time = time.time() - t0

    rf_results = evaluate_model(
        rf_model, test_data, agent_registry, config, "rf",
        num_agents_total=num_agents_total,
        feature_agents_override=agent_registry.agents,
        active_agent_ids_for_prediction=[a.agent_id for a in agent_registry.agents],
        active_agent_ids_for_oracle=[a.agent_id for a in agent_registry.agents],
    )
    rf_results["train_time"] = rf_train_time
    results.append({
        "Model": "RandomForest",
        "Accuracy": rf_results["accuracy"],
        "Avg_Quality": rf_results["avg_quality"],
        "Train_Time": rf_train_time,
        "Inference_Time": rf_results["avg_inference_time"],
        "KL(p*||q)": float(rf_results.get("avg_kl_p_oracle_to_q", 0.0)),
    })
    detailed_results["random_forest"] = rf_results

    # 4) XGBoost optional
    if _HAS_XGB:
        xgb_model = XGBoostOrchestrator(config, num_class=num_agents_total)
        t0 = time.time()
        train_xgboost(xgb_model, train_data, agent_registry, config)
        xgb_train_time = time.time() - t0

        xgb_results = evaluate_model(
            xgb_model, test_data, agent_registry, config, "xgboost",
            num_agents_total=num_agents_total,
            feature_agents_override=agent_registry.agents,
            active_agent_ids_for_prediction=[a.agent_id for a in agent_registry.agents],
            active_agent_ids_for_oracle=[a.agent_id for a in agent_registry.agents],
        )
        xgb_results["train_time"] = xgb_train_time
        results.append({
            "Model": "XGBoost",
            "Accuracy": xgb_results["accuracy"],
            "Avg_Quality": xgb_results["avg_quality"],
            "Train_Time": xgb_train_time,
            "Inference_Time": xgb_results["avg_inference_time"],
            "KL(p*||q)": float(xgb_results.get("avg_kl_p_oracle_to_q", 0.0)),
        })
        detailed_results["xgboost"] = xgb_results
    else:
        xgb_model = None

    # 5) Ensemble (use the models requested in config if available)
    ensemble_models_dict = {
        "neural": neural_model,
        "random_forest": rf_model,
    }
    if _HAS_XGB and xgb_model is not None:
        ensemble_models_dict["xgboost"] = xgb_model

    ensemble_model_names = [n for n in config.get("ensemble", {}).get("models", []) if n in ensemble_models_dict]
    if not ensemble_model_names:
        ensemble_model_names = list(ensemble_models_dict.keys())

    ensemble_models_list = [ensemble_models_dict[n] for n in ensemble_model_names]

    ensemble = VotingEnsemble(
        ensemble_models_list,
        voting=config.get("ensemble", {}).get("voting", "soft"),
        num_agents_total=num_agents_total
    )

    ensemble_results = evaluate_model(
        ensemble, test_data, agent_registry, config, "ensemble",
        num_agents_total=num_agents_total,
        feature_agents_override=agent_registry.agents,
        active_agent_ids_for_prediction=[a.agent_id for a in agent_registry.agents],
        active_agent_ids_for_oracle=[a.agent_id for a in agent_registry.agents],
    )
    results.append({
        "Model": "Ensemble",
        "Accuracy": ensemble_results["accuracy"],
        "Avg_Quality": ensemble_results["avg_quality"],
        "Train_Time": 0.0,
        "Inference_Time": ensemble_results["avg_inference_time"],
        "KL(p*||q)": float(ensemble_results.get("avg_kl_p_oracle_to_q", 0.0)),
    })
    detailed_results["ensemble"] = ensemble_results

    # 6-8) Baselines (hard-only)
    fuzzy_eval = FuzzyEvaluator(config)

    random_selector = RandomSelector(len(agent_registry), seed=config.get("seed", 42))
    random_results = evaluate_baseline(random_selector, test_data, agent_registry, config, "Random",
                                       num_agents_total=num_agents_total)
    results.append({"Model": "Random", "Accuracy": random_results["accuracy"], "Avg_Quality": random_results["avg_quality"],
                    "Train_Time": 0.0, "Inference_Time": random_results["avg_inference_time"], "KL(p*||q)": 0.0})
    detailed_results["random"] = random_results

    rr_selector = RoundRobinSelector(len(agent_registry))
    rr_results = evaluate_baseline(rr_selector, test_data, agent_registry, config, "RoundRobin",
                                   num_agents_total=num_agents_total)
    results.append({"Model": "RoundRobin", "Accuracy": rr_results["accuracy"], "Avg_Quality": rr_results["avg_quality"],
                    "Train_Time": 0.0, "Inference_Time": rr_results["avg_inference_time"], "KL(p*||q)": 0.0})
    detailed_results["round_robin"] = rr_results

    static_selector = StaticBestSelector(agent_registry, train_data, fuzzy_eval)
    static_results = evaluate_baseline(static_selector, test_data, agent_registry, config, "StaticBest",
                                       num_agents_total=num_agents_total)
    results.append({"Model": "StaticBest", "Accuracy": static_results["accuracy"], "Avg_Quality": static_results["avg_quality"],
                    "Train_Time": 0.0, "Inference_Time": static_results["avg_inference_time"], "KL(p*||q)": 0.0})
    detailed_results["static_best"] = static_results

    df = pd.DataFrame(results)

    logger.info("\n" + "=" * 60)
    logger.info("FINAL RESULTS - ALL MODELS")
    logger.info("=" * 60)
    print("\n" + df.to_string(index=False))
    logger.info("=" * 60)

    if save_results:
        results_path = Path(config["paths"]["metrics_file"])
        results_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(results_path, index=False)
        logger.info(f"\nResults saved to {results_path}")

    return df, detailed_results


# -------------------------------------------------------------------
# Option A: Unknown Agent / New Agent Generalization Experiment
# -------------------------------------------------------------------
def run_unknown_agent_generalization(
    config: Dict,
    train_data: List[Dict],
    test_data: List[Dict],
    *,
    train_active_k: Optional[int] = None,
    adapt_fraction: float = 0.2,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Train on agents A1..A(K) and test with A(K+1) introduced.

    Output:
      - baseline test on subset (A1..AK)
      - test with full registry (A1..A(K+1))
      - recovery via quick fine-tuning (neural/attention) on a small adaptation split
    """
    from agents import AgentRegistry
    from models import NeuralOrchestrator, AttentionOrchestrator, RandomForestOrchestrator, VotingEnsemble
    from models import construct_features
    from train import train_neural, train_attention, train_random_forest

    # XGB optional
    try:
        from models import XGBoostOrchestrator
        _HAS_XGB = True
    except Exception:
        XGBoostOrchestrator = None
        _HAS_XGB = False
    if _HAS_XGB:
        from train import train_xgboost

    full_registry = AgentRegistry(config)
    num_agents_total = _get_total_agents(config)

    if train_active_k is None:
        train_active_k = max(1, num_agents_total - 1)

    if train_active_k >= num_agents_total:
        raise ValueError(f"train_active_k must be < total agents. Got {train_active_k} vs {num_agents_total}")

    held_out_agent_id = int(train_active_k)
    subset_ids = list(range(int(train_active_k)))
    full_ids = list(range(int(num_agents_total)))

    train_registry = SubsetAgentRegistry(full_registry, subset_ids, num_agents_total=num_agents_total)
    test_subset_registry = SubsetAgentRegistry(full_registry, subset_ids, num_agents_total=num_agents_total)

    sample_features = construct_features(train_data[0], train_registry.agents, num_agents_total, include_presence=True)
    input_dim = len(sample_features)

    n_adapt = int(len(test_data) * float(adapt_fraction))
    adapt_data = test_data[:n_adapt]
    eval_data = test_data[n_adapt:]

    results_rows = []
    detailed = {
        "setup": {
            "num_agents_total": num_agents_total,
            "train_active_k": train_active_k,
            "subset_ids": subset_ids,
            "held_out_agent_id": held_out_agent_id,
            "adapt_fraction": adapt_fraction,
            "adapt_tasks": len(adapt_data),
            "eval_tasks": len(eval_data),
        }
    }

    logger.info("=" * 60)
    logger.info("OPTION A: UNKNOWN AGENT GENERALIZATION")
    logger.info("=" * 60)
    logger.info(f"Train agents: {subset_ids} | Held-out agent: {held_out_agent_id} | Total slots: {num_agents_total}")

    # Train models on subset
    neural = NeuralOrchestrator(input_dim, num_agents_total, config)
    t0 = time.time()
    hist_neural = train_neural(neural, train_data, train_registry, config)
    t_neural = time.time() - t0

    attention = AttentionOrchestrator(input_dim, num_agents_total, config)
    t0 = time.time()
    hist_attention = train_attention(attention, train_data, train_registry, config)
    t_attention = time.time() - t0

    rf = RandomForestOrchestrator(config)
    t0 = time.time()
    train_random_forest(rf, train_data, train_registry, config)
    t_rf = time.time() - t0

    if _HAS_XGB:
        xgbm = XGBoostOrchestrator(config, num_class=num_agents_total)
        t0 = time.time()
        train_xgboost(xgbm, train_data, train_registry, config)
        t_xgb = time.time() - t0
    else:
        xgbm = None
        t_xgb = 0.0

    ens_models = [rf]
    if xgbm is not None:
        ens_models.append(xgbm)

    ens = VotingEnsemble(
        ens_models,
        voting=config.get("ensemble", {}).get("voting", "soft"),
        num_agents_total=num_agents_total
    )

    models_bundle = [
        ("Neural", neural, "neural", t_neural, hist_neural),
        ("Attention", attention, "attention", t_attention, hist_attention),
        ("RandomForest", rf, "rf", t_rf, None),
    ]
    if xgbm is not None:
        models_bundle.append(("XGBoost", xgbm, "xgboost", t_xgb, None))
    models_bundle.append(("Ensemble", ens, "ensemble", 0.0, None))

    # 1) Evaluate in subset-only world
    for name, mdl, typ, tr_time, hist in models_bundle:
        out = evaluate_model(
            mdl,
            eval_data,
            test_subset_registry,
            config,
            typ,
            num_agents_total=num_agents_total,
            feature_agents_override=test_subset_registry.agents,
            active_agent_ids_for_prediction=subset_ids,
            active_agent_ids_for_oracle=subset_ids,
        )
        out["train_time"] = float(tr_time)
        if hist is not None:
            out["history"] = hist

        results_rows.append({
            "Scenario": "SubsetOnly(A1..AK)",
            "Model": name,
            "Accuracy": out["accuracy"],
            "Avg_Quality": out["avg_quality"],
            "Train_Time": float(tr_time),
            "Inference_Time": out["avg_inference_time"],
            "KL(p*||q)": float(out.get("avg_kl_p_oracle_to_q", 0.0)),
        })
        detailed[f"{name}_subset"] = out

    # 2) Evaluate with unknown agent present (full oracle)
    for name, mdl, typ, tr_time, _ in models_bundle:
        out = evaluate_model(
            mdl,
            eval_data,
            full_registry,
            config,
            typ,
            num_agents_total=num_agents_total,
            feature_agents_override=full_registry.agents,
            active_agent_ids_for_prediction=full_ids,
            active_agent_ids_for_oracle=full_ids,
        )
        results_rows.append({
            "Scenario": "WithUnknownAgent(A1..A(K+1))",
            "Model": name,
            "Accuracy": out["accuracy"],
            "Avg_Quality": out["avg_quality"],
            "Train_Time": float(tr_time),
            "Inference_Time": out["avg_inference_time"],
            "KL(p*||q)": float(out.get("avg_kl_p_oracle_to_q", 0.0)),
        })
        detailed[f"{name}_unknown"] = out

    # 3) Recovery: quick fine-tune neural/attention on adapt_data with full agents
    cfg_ft = copy.deepcopy(config)
    cfg_ft.setdefault("experiments", {})
    ft_epochs = int(cfg_ft["experiments"].get("finetune_epochs", 20))
    ft_scale = float(cfg_ft["experiments"].get("finetune_lr_scale", 0.3))
    cfg_ft["neural"]["epochs"] = ft_epochs
    cfg_ft["attention"]["epochs"] = ft_epochs
    cfg_ft["neural"]["learning_rate"] = float(cfg_ft["neural"]["learning_rate"]) * ft_scale
    cfg_ft["attention"]["learning_rate"] = float(cfg_ft["attention"]["learning_rate"]) * ft_scale

    logger.info(f"Fine-tuning on adapt split: epochs={ft_epochs}, lr_scale={ft_scale}")

    _ = train_neural(neural, adapt_data, full_registry, cfg_ft)
    _ = train_attention(attention, adapt_data, full_registry, cfg_ft)

    for name, mdl, typ in [("Neural", neural, "neural"), ("Attention", attention, "attention")]:
        out = evaluate_model(
            mdl,
            eval_data,
            full_registry,
            cfg_ft,
            typ,
            num_agents_total=num_agents_total,
            feature_agents_override=full_registry.agents,
            active_agent_ids_for_prediction=full_ids,
            active_agent_ids_for_oracle=full_ids,
        )
        results_rows.append({
            "Scenario": "RecoveredAfterFinetune",
            "Model": name,
            "Accuracy": out["accuracy"],
            "Avg_Quality": out["avg_quality"],
            "Train_Time": 0.0,
            "Inference_Time": out["avg_inference_time"],
            "KL(p*||q)": float(out.get("avg_kl_p_oracle_to_q", 0.0)),
        })
        detailed[f"{name}_recovered"] = out

    df = pd.DataFrame(results_rows)
    logger.info("\n" + df.to_string(index=False))
    return df, detailed


# -------------------------------------------------------------------
# Hyperparameter search placeholder
# -------------------------------------------------------------------
def hyperparameter_search(
    config: Dict,
    train_data: List[Dict],
    val_data: List[Dict],
    model_type: str = "neural",
    param_grid: Optional[Dict] = None,
) -> Dict:
    logger.info(f"Starting hyperparameter search for {model_type}...")
    logger.warning("Hyperparameter search not yet implemented")
    return config


if __name__ == "__main__":
    import yaml
    from data import create_datasets

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    train_data, test_data = create_datasets(config)

    results_df, detailed_results = run_comparison(config, train_data, test_data)

    print("\nExperiment complete!")
    print(f"Results saved to {config['paths']['metrics_file']}")
    print(f"\nTop 3 models by accuracy:")
    top_3 = results_df.nlargest(3, "Accuracy")[["Model", "Accuracy", "Avg_Quality"]]
    print(top_3.to_string(index=False))
