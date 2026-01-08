"""
Training logic for all orchestrator models.

Option A compatibility:
- Uses FIXED-SLOT feature construction based on config['agents']['num_agents'] (TOTAL slots).
- Supervision generation can be restricted to a subset of agents (candidate_agent_ids),
  while still producing FULL-SLOT labels/distributions of size num_agents_total.

Robustness fix (IMPORTANT after agents.py change):
- When training on subset registry, candidate_agent_ids must refer to LOADED agents.
  This file now throws a clear error if you pass ids not present in the registry.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional, Iterable
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)

print("USING TRAIN.PY FROM:", __file__)


# -----------------------------
# Helpers
# -----------------------------
def _softmax_np(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Stable softmax for numpy arrays (1D)."""
    t = max(float(temperature), 1e-8)
    z = x / t
    z = z - np.max(z)
    exp_z = np.exp(z)
    return exp_z / (np.sum(exp_z) + 1e-12)


def _get_label_config(config: Dict) -> Tuple[str, float, str]:
    training_cfg = config.get("training", {})
    label_type = str(training_cfg.get("label_type", "hard")).lower().strip()
    temperature = float(training_cfg.get("softmax_temperature", 1.0))
    soft_loss = str(training_cfg.get("soft_loss", "kl")).lower().strip()

    if label_type not in {"hard", "soft"}:
        raise ValueError(f"training.label_type must be 'hard' or 'soft', got: {label_type}")
    if soft_loss not in {"kl", "soft_ce"}:
        raise ValueError(f"training.soft_loss must be 'kl' or 'soft_ce', got: {soft_loss}")

    return label_type, temperature, soft_loss


def _soft_cross_entropy_from_logits(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    """Soft cross entropy against a target distribution."""
    log_q = torch.log_softmax(logits, dim=-1)
    return -(target_probs * log_q).sum(dim=-1).mean()


def _num_agents_total(config: Dict) -> int:
    # TOTAL SLOTS (fixed). Should NOT depend on current registry size.
    return int(config["agents"]["num_agents"])


def _get_unknown_agent_train_ids(config: Dict) -> Optional[List[int]]:
    ucfg = config.get("unknown_agent_test", {})
    if not ucfg or not bool(ucfg.get("enabled", False)):
        return None
    ids = ucfg.get("train_agent_ids", None)
    if ids is None:
        return None
    return [int(x) for x in ids]


def _resolve_candidate_agents(agent_registry, candidate_agent_ids: Optional[Iterable[int]]) -> List:
    if candidate_agent_ids is None:
        return list(agent_registry.agents)

    want = [int(a) for a in candidate_agent_ids]
    by_id = {int(a.agent_id): a for a in agent_registry.agents}

    cand = []
    missing = []
    for aid in want:
        if aid in by_id:
            cand.append(by_id[aid])
        else:
            missing.append(aid)

    if missing:
        loaded = sorted(by_id.keys())
        raise ValueError(
            f"candidate_agent_ids contains ids not loaded in this AgentRegistry: {missing}. "
            f"Loaded agent_ids are: {loaded}."
        )
    return cand

def _validate_candidate_ids(candidate_agents: List, num_agents_total: int) -> List[int]:
    ids = [int(a.agent_id) for a in candidate_agents]
    if len(ids) == 0:
        raise ValueError("Candidate agent set is empty")

    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate agent_id in candidate set: {ids}")

    bad = [i for i in ids if i < 0 or i >= num_agents_total]
    if bad:
        raise ValueError(f"Candidate agent IDs out of range 0..{num_agents_total-1}: {bad}")

    return ids


# -----------------------------
# Supervision label generation
# -----------------------------
def generate_supervision(
    tasks: List[Dict],
    agent_registry,
    fuzzy_evaluator,
    config: Dict,
    label_type: str = "hard",
    temperature: float = 1.0,
    candidate_agent_ids: Optional[List[int]] = None,
) -> Tuple[List[int], Optional[np.ndarray], Dict]:
    if not tasks:
        raise ValueError("Tasks list cannot be empty")

    label_type = str(label_type).lower().strip()
    if label_type not in {"hard", "soft"}:
        raise ValueError(f"label_type must be 'hard' or 'soft', got: {label_type}")

    num_agents_total = _num_agents_total(config)

    candidate_agents = _resolve_candidate_agents(agent_registry, candidate_agent_ids)
    candidate_ids = _validate_candidate_ids(candidate_agents, num_agents_total)

    logger.info(
        f"Generating supervision for {len(tasks)} tasks (label_type={label_type}, candidates={candidate_ids})..."
    )

    hard_labels: List[int] = []
    soft_labels = np.zeros((len(tasks), num_agents_total), dtype=np.float32) if label_type == "soft" else None
    margins = np.zeros((len(tasks),), dtype=np.float32)

    for i, task in enumerate(tqdm(tasks, desc="Generating labels", disable=len(tasks) < 100)):
        cand_scores = np.zeros((len(candidate_agents),), dtype=np.float32)

        best_agent_id = None
        best_fuzzy_score = -float("inf")

        for k, agent in enumerate(candidate_agents):
            raw = agent.execute_task(task)
            eval_result = fuzzy_evaluator.evaluate(task, agent, raw)
            fz = float(eval_result["fuzzy_score"])
            cand_scores[k] = fz

            if fz > best_fuzzy_score:
                best_fuzzy_score = fz
                best_agent_id = int(agent.agent_id)

        hard_labels.append(int(best_agent_id))

        if len(cand_scores) >= 2:
            srt = np.sort(cand_scores)
            margins[i] = float(srt[-1] - srt[-2])
        else:
            margins[i] = 0.0

        if label_type == "soft":
            probs_cand = _softmax_np(cand_scores, temperature=temperature).astype(np.float32)
            for k, aid in enumerate(candidate_ids):
                soft_labels[i, aid] = probs_cand[k]

    label_counts: Dict[int, int] = {}
    for label in hard_labels:
        label_counts[label] = label_counts.get(label, 0) + 1

    logger.info("Oracle label distribution (hard labels):")
    for agent_id, count in sorted(label_counts.items(), key=lambda x: x[0]):
        # In subset registries, get_agent may fail for ids not loaded (shouldn't happen here),
        # but keep safe logging anyway.
        try:
            agent_name = agent_registry.get_agent(agent_id).name
        except Exception:
            agent_name = "Unknown/NotLoaded"
        pct = (count / len(hard_labels)) * 100
        logger.info(f"  Agent {agent_id} ({agent_name}): {count} ({pct:.1f}%)")

    stats = {
        "label_type": label_type,
        "temperature": float(temperature),
        "candidate_agent_ids": list(candidate_ids),
        "hard_label_counts": {int(k): int(v) for k, v in label_counts.items()},
        "avg_margin": float(np.mean(margins)),
        "median_margin": float(np.median(margins)),
    }

    if label_type == "soft":
        logger.info(f"Soft supervision enabled: temperature={temperature} | full-slot dim={num_agents_total}")

    return hard_labels, soft_labels, stats


def generate_supervision_labels(
    tasks: List[Dict],
    agent_registry,
    fuzzy_evaluator,
    config: Dict,
    candidate_agent_ids: Optional[List[int]] = None,
) -> List[int]:
    hard_labels, _, _ = generate_supervision(
        tasks=tasks,
        agent_registry=agent_registry,
        fuzzy_evaluator=fuzzy_evaluator,
        config=config,
        label_type="hard",
        temperature=1.0,
        candidate_agent_ids=candidate_agent_ids,
    )
    return hard_labels


# -----------------------------
# Neural training
# -----------------------------
def train_neural(
    model,
    train_data: List[Dict],
    agent_registry,
    config: Dict,
    val_data: Optional[List[Dict]] = None
) -> Dict:
    from models import construct_features
    from evaluation import FuzzyEvaluator

    if not train_data:
        raise ValueError("train_data cannot be empty")

    logger.info("=" * 60)
    logger.info("TRAINING NEURAL ORCHESTRATOR")
    logger.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    logger.info(f"Using device: {device}")

    learning_rate = config["neural"]["learning_rate"]
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=config["neural"].get("weight_decay", 0.0001)
    )

    label_type, temperature, soft_loss = _get_label_config(config)

    candidate_ids = _get_unknown_agent_train_ids(config)

    fuzzy_evaluator = FuzzyEvaluator(config)
    hard_labels, soft_labels, label_stats = generate_supervision(
        train_data,
        agent_registry,
        fuzzy_evaluator,
        config=config,
        label_type=label_type,
        temperature=temperature,
        candidate_agent_ids=candidate_ids,
    )

    num_agents_total = _num_agents_total(config)

    if label_type == "hard":
        if config["neural"].get("use_class_weights", False):
            from collections import Counter
            label_counts = Counter(hard_labels)
            total_samples = len(hard_labels)

            class_weights = torch.FloatTensor([
                total_samples / (num_agents_total * label_counts.get(i, 1))
                for i in range(num_agents_total)
            ]).to(device)

            logger.info(f"Using class weights: {[f'{w:.3f}' for w in class_weights.tolist()]}")
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = nn.CrossEntropyLoss()
        logger.info("Loss: CrossEntropyLoss (hard labels)")
    else:
        if soft_labels is None:
            raise RuntimeError("label_type='soft' but soft_labels is None")
        if soft_loss == "kl":
            criterion = nn.KLDivLoss(reduction="batchmean")
            logger.info("Loss: KLDivLoss (soft labels)")
        else:
            criterion = None
            logger.info("Loss: Soft Cross Entropy (soft labels)")

    logger.info("Constructing features...")
    X = []
    for task in train_data:
        features = construct_features(
            task,
            agent_registry.agents,
            num_agents_total,
            include_presence=True
        )
        X.append(features)

    X = torch.FloatTensor(np.array(X, dtype=np.float32)).to(device)

    y_hard = torch.LongTensor(np.array(hard_labels, dtype=np.int64)).to(device)
    y_soft = torch.FloatTensor(soft_labels.astype(np.float32)).to(device) if soft_labels is not None else None

    logger.info(f"Feature shape: {X.shape}")
    logger.info(f"Hard labels shape: {y_hard.shape}")
    if y_soft is not None:
        logger.info(f"Soft labels shape: {y_soft.shape}")

    batch_size = config["neural"]["batch_size"]
    epochs = config["neural"]["epochs"]
    log_interval = config["training"]["log_interval"]
    logger.info(f"Training: {epochs} epochs, batch_size={batch_size}")

    scheduler = None
    if config["neural"].get("use_lr_scheduler", False):
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config["neural"].get("lr_scheduler_factor", 0.5),
            patience=config["neural"].get("lr_scheduler_patience", 30)
        )
        logger.info("Using ReduceLROnPlateau scheduler")

    history = {
        "loss": [],
        "epoch": [],
        "label_stats": label_stats,
        "label_type": label_type,
        "temperature": float(temperature),
        "soft_loss": soft_loss,
    }

    best_loss = float("inf")
    patience_counter = 0
    patience = config["neural"].get("early_stopping_patience", 50)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        indices = torch.randperm(len(X))
        X_shuffled = X[indices]
        y_hard_shuffled = y_hard[indices]
        y_soft_shuffled = y_soft[indices] if y_soft is not None else None

        for i in range(0, len(X_shuffled), batch_size):
            batch_X = X_shuffled[i:i + batch_size]

            optimizer.zero_grad()
            logits = model(batch_X)

            if label_type == "hard":
                batch_y = y_hard_shuffled[i:i + batch_size]
                loss = criterion(logits, batch_y)
            else:
                batch_p = y_soft_shuffled[i:i + batch_size]
                if soft_loss == "kl":
                    log_probs = torch.log_softmax(logits, dim=-1)
                    loss = criterion(log_probs, batch_p)
                else:
                    loss = _soft_cross_entropy_from_logits(logits, batch_p)

            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        history["loss"].append(avg_loss)
        history["epoch"].append(epoch + 1)

        if scheduler is not None:
            scheduler.step(avg_loss)

        if (epoch + 1) % log_interval == 0 or epoch == 0:
            logger.info(f"Epoch {epoch + 1:4d}/{epochs} | Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            logger.info(f"Early stopping at epoch {epoch + 1} (patience={patience})")
            break

    logger.info("=" * 60)
    logger.info(f"Training complete. Final loss: {avg_loss:.4f}")
    logger.info("=" * 60)

    return history


# -----------------------------
# Attention training
# -----------------------------
def train_attention(
    model,
    train_data: List[Dict],
    agent_registry,
    config: Dict,
    val_data: Optional[List[Dict]] = None
) -> Dict:
    from models import construct_features
    from evaluation import FuzzyEvaluator

    if not train_data:
        raise ValueError("train_data cannot be empty")

    logger.info("=" * 60)
    logger.info("TRAINING ATTENTION ORCHESTRATOR")
    logger.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    logger.info(f"Using device: {device}")

    learning_rate = config["attention"]["learning_rate"]
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=config["attention"].get("weight_decay", 0.0001)
    )

    label_type, temperature, soft_loss = _get_label_config(config)
    candidate_ids = _get_unknown_agent_train_ids(config)

    fuzzy_evaluator = FuzzyEvaluator(config)
    hard_labels, soft_labels, label_stats = generate_supervision(
        train_data,
        agent_registry,
        fuzzy_evaluator,
        config=config,
        label_type=label_type,
        temperature=temperature,
        candidate_agent_ids=candidate_ids,
    )

    num_agents_total = _num_agents_total(config)

    if label_type == "hard":
        if config["attention"].get("use_class_weights", False):
            from collections import Counter
            label_counts = Counter(hard_labels)
            total_samples = len(hard_labels)

            class_weights = torch.FloatTensor([
                total_samples / (num_agents_total * label_counts.get(i, 1))
                for i in range(num_agents_total)
            ]).to(device)

            logger.info(f"Using class weights: {[f'{w:.3f}' for w in class_weights.tolist()]}")
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = nn.CrossEntropyLoss()
        logger.info("Loss: CrossEntropyLoss (hard labels)")
    else:
        if soft_labels is None:
            raise RuntimeError("label_type='soft' but soft_labels is None")
        if soft_loss == "kl":
            criterion = nn.KLDivLoss(reduction="batchmean")
            logger.info("Loss: KLDivLoss (soft labels)")
        else:
            criterion = None
            logger.info("Loss: Soft Cross Entropy (soft labels)")

    logger.info("Constructing features...")
    X = []
    for task in train_data:
        features = construct_features(
            task,
            agent_registry.agents,
            num_agents_total,
            include_presence=True
        )
        X.append(features)

    X = torch.FloatTensor(np.array(X, dtype=np.float32)).to(device)

    y_hard = torch.LongTensor(np.array(hard_labels, dtype=np.int64)).to(device)
    y_soft = torch.FloatTensor(soft_labels.astype(np.float32)).to(device) if soft_labels is not None else None

    logger.info(f"Feature shape: {X.shape}")
    logger.info(f"Hard labels shape: {y_hard.shape}")
    if y_soft is not None:
        logger.info(f"Soft labels shape: {y_soft.shape}")

    batch_size = config["attention"]["batch_size"]
    epochs = config["attention"]["epochs"]
    log_interval = config["training"]["log_interval"]
    logger.info(f"Training: {epochs} epochs, batch_size={batch_size}")

    scheduler = None
    if config["attention"].get("use_lr_scheduler", False):
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config["attention"].get("lr_scheduler_factor", 0.5),
            patience=config["attention"].get("lr_scheduler_patience", 30)
        )
        logger.info("Using ReduceLROnPlateau scheduler")

    history = {
        "loss": [],
        "epoch": [],
        "label_stats": label_stats,
        "label_type": label_type,
        "temperature": float(temperature),
        "soft_loss": soft_loss,
    }

    best_loss = float("inf")
    patience_counter = 0
    patience = config["attention"].get("early_stopping_patience", 50)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        indices = torch.randperm(len(X))
        X_shuffled = X[indices]
        y_hard_shuffled = y_hard[indices]
        y_soft_shuffled = y_soft[indices] if y_soft is not None else None

        for i in range(0, len(X_shuffled), batch_size):
            batch_X = X_shuffled[i:i + batch_size]

            optimizer.zero_grad()
            logits = model(batch_X)

            if label_type == "hard":
                batch_y = y_hard_shuffled[i:i + batch_size]
                loss = criterion(logits, batch_y)
            else:
                batch_p = y_soft_shuffled[i:i + batch_size]
                if soft_loss == "kl":
                    log_probs = torch.log_softmax(logits, dim=-1)
                    loss = criterion(log_probs, batch_p)
                else:
                    loss = _soft_cross_entropy_from_logits(logits, batch_p)

            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        history["loss"].append(avg_loss)
        history["epoch"].append(epoch + 1)

        if scheduler is not None:
            scheduler.step(avg_loss)

        if (epoch + 1) % log_interval == 0 or epoch == 0:
            logger.info(f"Epoch {epoch + 1:4d}/{epochs} | Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            logger.info(f"Early stopping at epoch {epoch + 1} (patience={patience})")
            break

    logger.info("=" * 60)
    logger.info(f"Training complete. Final loss: {avg_loss:.4f}")
    logger.info("=" * 60)

    return history


# -----------------------------
# RandomForest training (hard labels only)
# -----------------------------
def train_random_forest(model, train_data: List[Dict], agent_registry, config: Dict) -> Dict:
    from models import construct_features
    from evaluation import FuzzyEvaluator

    if not train_data:
        raise ValueError("train_data cannot be empty")

    logger.info("=" * 60)
    logger.info("TRAINING RANDOM FOREST ORCHESTRATOR")
    logger.info("=" * 60)

    fuzzy_evaluator = FuzzyEvaluator(config)
    candidate_ids = _get_unknown_agent_train_ids(config)

    labels = generate_supervision_labels(
        train_data, agent_registry, fuzzy_evaluator, config=config, candidate_agent_ids=candidate_ids
    )

    num_agents_total = _num_agents_total(config)

    X = []
    for task in train_data:
        features = construct_features(task, agent_registry.agents, num_agents_total, include_presence=True)
        X.append(features)

    X = np.array(X, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    logger.info(f"Feature shape: {X.shape}")
    logger.info(f"Labels shape: {y.shape}")

    logger.info("Training Random Forest...")
    model.train(X, y)

    logger.info("=" * 60)
    logger.info("Random Forest training complete")
    logger.info("=" * 60)

    return {"trained": True, "n_samples": len(X), "n_features": X.shape[1]}


# -----------------------------
# XGBoost training (hard labels only)
# -----------------------------
def train_xgboost(model, train_data: List[Dict], agent_registry, config: Dict) -> Dict:
    from models import construct_features
    from evaluation import FuzzyEvaluator

    if not train_data:
        raise ValueError("train_data cannot be empty")

    logger.info("=" * 60)
    logger.info("TRAINING XGBOOST ORCHESTRATOR")
    logger.info("=" * 60)

    fuzzy_evaluator = FuzzyEvaluator(config)
    candidate_ids = _get_unknown_agent_train_ids(config)

    labels = generate_supervision_labels(
        train_data, agent_registry, fuzzy_evaluator, config=config, candidate_agent_ids=candidate_ids
    )

    num_agents_total = _num_agents_total(config)

    X = []
    for task in train_data:
        features = construct_features(task, agent_registry.agents, num_agents_total, include_presence=True)
        X.append(features)

    X = np.array(X, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    logger.info(f"Feature shape: {X.shape}")
    logger.info(f"Labels shape: {y.shape}")

    logger.info("Training XGBoost...")
    model.train(X, y)

    logger.info("=" * 60)
    logger.info("XGBoost training complete")
    logger.info("=" * 60)

    return {"trained": True, "n_samples": len(X), "n_features": X.shape[1]}


# -----------------------------
# Validation (kept hard accuracy)
# -----------------------------
def validate_model(model, val_data: List[Dict], agent_registry, config: Dict, model_type: str) -> float:
    from models import construct_features
    from evaluation import FuzzyEvaluator, MetricsCalculator

    fuzzy_evaluator = FuzzyEvaluator(config)
    num_agents_total = _num_agents_total(config)

    # Oracle over ACTIVE agents (loaded in this registry)
    oracle_labels = []
    for task in val_data:
        best_agent_id = None
        best_score = -float("inf")
        for agent in agent_registry.agents:
            raw = agent.execute_task(task)
            eval_result = fuzzy_evaluator.evaluate(task, agent, raw)
            if eval_result["fuzzy_score"] > best_score:
                best_score = eval_result["fuzzy_score"]
                best_agent_id = agent.agent_id
        oracle_labels.append(int(best_agent_id))

    predictions: List[int] = []

    if model_type in ["neural", "attention"]:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.eval()

        for task in val_data:
            features = construct_features(task, agent_registry.agents, num_agents_total, include_presence=True)
            features = torch.FloatTensor(features).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(features)
                pred = torch.argmax(logits, dim=-1).item()
            predictions.append(int(pred))

    elif model_type in ["rf", "xgboost"]:
        for task in val_data:
            features = construct_features(task, agent_registry.agents, num_agents_total, include_presence=True)
            pred = model.predict(features.reshape(1, -1))[0]
            predictions.append(int(pred))

    calc = MetricsCalculator()
    return calc.calculate_accuracy(predictions, oracle_labels)


if __name__ == "__main__":
    pass
