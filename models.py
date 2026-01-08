"""
Neural / Attention / RandomForest / XGBoost orchestrator models + Voting Ensemble.

Option A support (fixed-slot agents):
- Feature construction uses a FIXED total number of agents (num_agents_total).
- If fewer agents are present, remaining slots are zero-padded.
- Optional per-agent presence flag is appended (recommended ON).

AttentionOrchestrator (IMPORTANT FIX):
- Performs real attention over AGENT SLOTS (sequence length = num_agents_total),
  not a dummy seq_len=1 attention.

Ensemble robustness fixes:
- Torch models are run on their own device (CPU/CUDA) for both soft and hard voting.
- RandomForest predict_proba is padded to full num_agents_total based on class indices.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Neural Orchestrator
# -------------------------------------------------------------------
class NeuralOrchestrator(nn.Module):
    """
    Feedforward neural network orchestrator.
    Returns raw logits (B, num_agents).
    """

    def __init__(self, input_dim: int, num_agents: int, config: Dict):
        super().__init__()

        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if num_agents <= 0:
            raise ValueError(f"num_agents must be positive, got {num_agents}")

        self.config = config
        self.input_dim = int(input_dim)
        self.num_agents = int(num_agents)

        hidden_dims = list(config["neural"]["hidden_dims"])
        dropout = float(config["neural"].get("dropout", 0.0))

        layers: List[nn.Module] = []
        prev_dim = self.input_dim
        for h in hidden_dims:
            h = int(h)
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h

        layers.append(nn.Linear(prev_dim, self.num_agents))
        self.network = nn.Sequential(*layers)

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            f"NeuralOrchestrator: {self.input_dim} -> {' -> '.join(map(str, hidden_dims))} -> {self.num_agents}"
        )
        logger.info(f"Total parameters: {total_params:,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)  # logits

    def predict_agent(self, x: torch.Tensor) -> int:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            logits = self.forward(x)
            return int(torch.argmax(logits, dim=-1).item())

    def get_agent_probabilities(self, x: torch.Tensor) -> np.ndarray:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.forward(x), dim=-1)
        return probs.detach().cpu().numpy()

    def __repr__(self) -> str:
        return f"NeuralOrchestrator(input_dim={self.input_dim}, num_agents={self.num_agents})"


# -------------------------------------------------------------------
# Attention Orchestrator (real attention over agent slots)
# -------------------------------------------------------------------
class AttentionOrchestrator(nn.Module):
    """
    Attention-based orchestrator that attends over agent slots.

    Input features must match construct_features():
      [ task_vector | context_vector | agent_slot_0 | ... | agent_slot_{A-1} ]

    Each agent slot contains:
      [skills (task_dim), expertise (context_dim), reliability (1), presence (1 if enabled)]
    """

    def __init__(self, input_dim: int, num_agents: int, config: Dict, *, include_presence: bool = True):
        super().__init__()

        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if num_agents <= 0:
            raise ValueError(f"num_agents must be positive, got {num_agents}")

        self.config = config
        self.input_dim = int(input_dim)
        self.num_agents = int(num_agents)
        self.include_presence = bool(include_presence)

        # Infer the feature layout from config (must match construct_features())
        task_dim = int(config["data"]["task_vector_dim"])
        context_dim = int(config["data"]["context_vector_dim"])
        skill_dim = task_dim
        expertise_dim = context_dim

        self.task_feat_dim = task_dim + context_dim
        self.per_agent_dim = skill_dim + expertise_dim + 1 + (1 if self.include_presence else 0)

        expected_agent_flat = self.per_agent_dim * self.num_agents
        expected_input = self.task_feat_dim + expected_agent_flat
        if expected_input != self.input_dim:
            raise ValueError(
                f"AttentionOrchestrator input_dim mismatch. "
                f"Expected {expected_input} (task={self.task_feat_dim} + agents={expected_agent_flat}) "
                f"but got input_dim={self.input_dim}. "
                f"Make sure get_feature_dimension()/construct_features() match this model."
            )

        hidden_dim = int(config["attention"]["hidden_dims"][0])
        num_heads = int(config["attention"]["num_heads"])
        dropout = float(config["attention"].get("dropout", 0.0))

        # Project each agent token and task context
        self.agent_proj = nn.Linear(self.per_agent_dim, hidden_dim)
        self.task_proj = nn.Linear(self.task_feat_dim, hidden_dim)

        # Multi-head self-attention over agent tokens
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Pooling + classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, self.num_agents),
        )

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            f"AttentionOrchestrator: tokens={self.num_agents}, per_agent_dim={self.per_agent_dim}, "
            f"hidden={hidden_dim}, heads={num_heads} -> {self.num_agents}"
        )
        logger.info(f"Total parameters: {total_params:,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, input_dim)
        if x.dim() == 1:
            x = x.unsqueeze(0)

        task_part = x[:, : self.task_feat_dim]  # (B, T)
        agent_part = x[:, self.task_feat_dim :]  # (B, A*P)

        B = agent_part.shape[0]
        agents = agent_part.view(B, self.num_agents, self.per_agent_dim)  # (B, A, P)

        # (B, A, H)
        agent_tokens = self.agent_proj(agents)

        # Inject task context into each token
        task_ctx = self.task_proj(task_part).unsqueeze(1)  # (B, 1, H)
        agent_tokens = agent_tokens + task_ctx  # broadcast over A

        # Mask padded tokens if presence flag enabled
        if self.include_presence:
            presence = agents[:, :, -1]  # (B, A)
            key_padding_mask = (presence <= 0.0)  # True means ignore
        else:
            key_padding_mask = None

        attended, _ = self.attn(
            agent_tokens,
            agent_tokens,
            agent_tokens,
            key_padding_mask=key_padding_mask,
            attn_mask=None,
            need_weights=False,
        )  # (B, A, H)

        # Pool over agents (masked mean if presence)
        if key_padding_mask is not None:
            keep = (~key_padding_mask).float().unsqueeze(-1)  # (B, A, 1)
            summed = (attended * keep).sum(dim=1)             # (B, H)
            denom = keep.sum(dim=1).clamp_min(1.0)            # (B, 1)
            pooled = summed / denom
        else:
            pooled = attended.mean(dim=1)

        logits = self.classifier(pooled)  # (B, num_agents)
        return logits

    def predict_agent(self, x: torch.Tensor) -> int:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            logits = self.forward(x)
            return int(torch.argmax(logits, dim=-1).item())

    def get_agent_probabilities(self, x: torch.Tensor) -> np.ndarray:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.forward(x), dim=-1)
        return probs.detach().cpu().numpy()

    def __repr__(self) -> str:
        return f"AttentionOrchestrator(input_dim={self.input_dim}, num_agents={self.num_agents})"


# -------------------------------------------------------------------
# Random Forest Orchestrator (pads predict_proba to full classes)
# -------------------------------------------------------------------
class RandomForestOrchestrator:
    """Random Forest orchestrator for agent selection."""

    def __init__(self, config: Dict):
        if "random_forest" not in config:
            raise KeyError("Config missing 'random_forest' section")

        self.config = config
        rf = config["random_forest"]
        self.num_agents_total = int(config["agents"]["num_agents"])

        self.model = RandomForestClassifier(
            n_estimators=int(rf["n_estimators"]),
            max_depth=int(rf["max_depth"]) if rf["max_depth"] is not None else None,
            min_samples_split=int(rf["min_samples_split"]),
            min_samples_leaf=int(rf.get("min_samples_leaf", 1)),
            max_features=rf.get("max_features", "sqrt"),
            class_weight=rf.get("class_weight", "balanced_subsample"),
            random_state=int(rf.get("random_state", 42)),
            n_jobs=-1,
            bootstrap=bool(rf.get("bootstrap", True)),
        )
        self._is_trained = False

        logger.info(f"RandomForestOrchestrator: n_estimators={rf['n_estimators']}, max_depth={rf['max_depth']}")

    def train(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X)
        y = np.asarray(y)
        if len(X) != len(y):
            raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y)}")
        if len(X) == 0:
            raise ValueError("Cannot train on empty dataset")

        self.model.fit(X, y)
        self._is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._is_trained:
            raise RuntimeError("Model must be trained before prediction")
        return self.model.predict(np.asarray(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Always returns shape (N, num_agents_total), padding missing classes if RF was trained on a subset.
        """
        if not self._is_trained:
            raise RuntimeError("Model must be trained before prediction")

        X = np.asarray(X)
        p = np.asarray(self.model.predict_proba(X), dtype=np.float32)  # (N, C_seen)
        classes = np.asarray(self.model.classes_, dtype=int)           # (C_seen,)

        out = np.zeros((p.shape[0], self.num_agents_total), dtype=np.float32)
        for j, cls in enumerate(classes):
            if 0 <= int(cls) < self.num_agents_total:
                out[:, int(cls)] = p[:, j]
        return out

    def get_feature_importance(self) -> np.ndarray:
        if not self._is_trained:
            raise RuntimeError("Model must be trained to get feature importance")
        return self.model.feature_importances_

    def __repr__(self) -> str:
        status = "trained" if self._is_trained else "untrained"
        return f"RandomForestOrchestrator(n_estimators={self.config['random_forest']['n_estimators']}, {status})"


# -------------------------------------------------------------------
# XGBoost Orchestrator
# -------------------------------------------------------------------
class XGBoostOrchestrator:
    """
    XGBoost orchestrator for multi-class agent selection.
    Uses objective='multi:softprob' so predict_proba is available.
    """

    def __init__(self, config: Dict, num_class: Optional[int] = None):
        if "xgboost" not in config:
            raise KeyError("Config missing 'xgboost' section")

        self.config = config
        xcfg = config["xgboost"]

        if num_class is None:
            num_class = int(config["agents"]["num_agents"])
        self.num_class = int(num_class)

        self.model = xgb.XGBClassifier(
            n_estimators=int(xcfg["n_estimators"]),
            max_depth=int(xcfg["max_depth"]),
            learning_rate=float(xcfg["learning_rate"]),
            subsample=float(xcfg.get("subsample", 0.8)),
            colsample_bytree=float(xcfg.get("colsample_bytree", 0.8)),
            objective="multi:softprob",
            num_class=self.num_class,
            random_state=int(xcfg.get("random_state", 42)),
            tree_method=xcfg.get("tree_method", "hist"),
            n_jobs=-1,
        )

        self._is_trained = False
        logger.info(
            f"XGBoostOrchestrator: n_estimators={xcfg['n_estimators']}, "
            f"max_depth={xcfg['max_depth']}, lr={xcfg['learning_rate']}, num_class={self.num_class}"
        )

    def train(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X)
        y = np.asarray(y)
        if len(X) != len(y):
            raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y)}")
        if len(X) == 0:
            raise ValueError("Cannot train on empty dataset")

        self.model.fit(X, y, verbose=False)
        self._is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._is_trained:
            raise RuntimeError("Model must be trained before prediction")
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1).astype(np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._is_trained:
            raise RuntimeError("Model must be trained before prediction")
        p = np.asarray(self.model.predict_proba(np.asarray(X)), dtype=np.float32)
        if p.ndim == 1:
            p = p.reshape(1, -1)
        if p.shape[1] != self.num_class:
            out = np.zeros((p.shape[0], self.num_class), dtype=np.float32)
            m = min(out.shape[1], p.shape[1])
            out[:, :m] = p[:, :m]
            return out
        return p

    def get_feature_importance(self) -> np.ndarray:
        if not self._is_trained:
            raise RuntimeError("Model must be trained to get feature importance")
        return self.model.feature_importances_

    def __repr__(self) -> str:
        status = "trained" if self._is_trained else "untrained"
        return f"XGBoostOrchestrator(n_estimators={self.config['xgboost']['n_estimators']}, {status})"


# -------------------------------------------------------------------
# Voting Ensemble
# -------------------------------------------------------------------
class VotingEnsemble:
    """
    Soft/Hard voting ensemble over heterogeneous models.
    Ensures predict_proba() always returns shape (N, num_agents_total).
    """

    def __init__(self, models, voting: str = "soft", num_agents_total: Optional[int] = None):
        self.models = list(models)
        self.voting = str(voting).lower().strip()
        if self.voting not in {"soft", "hard"}:
            raise ValueError("voting must be 'soft' or 'hard'")
        self.num_agents_total = int(num_agents_total) if num_agents_total is not None else None

        logger.info(f"VotingEnsemble: {len(self.models)} models, voting={self.voting}")

    @staticmethod
    def _softmax_np(x: np.ndarray) -> np.ndarray:
        x = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(x)
        return e / (np.sum(e, axis=-1, keepdims=True) + 1e-12)

    def _infer_num_classes(self, proba: np.ndarray) -> int:
        if proba.ndim != 2:
            raise ValueError(f"Expected proba 2D, got shape {proba.shape}")
        return int(proba.shape[1])

    def _torch_logits_to_proba(self, model, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            xt = torch.as_tensor(X, dtype=torch.float32)
            if isinstance(model, torch.nn.Module):
                device = next(model.parameters()).device
                xt = xt.to(device)
            logits = model(xt)
            if isinstance(logits, torch.Tensor):
                logits = logits.detach().cpu().numpy()
            logits = np.asarray(logits, dtype=np.float32)
            if logits.ndim == 1:
                logits = logits.reshape(1, -1)
            return self._softmax_np(logits)

    def _model_proba(self, model, X: np.ndarray) -> np.ndarray:
        if hasattr(model, "predict_proba"):
            p = model.predict_proba(X)
            p = np.asarray(p, dtype=np.float32)
            if p.ndim == 1:
                p = p.reshape(-1, 1)
            return p

        if callable(model):
            return self._torch_logits_to_proba(model, X)

        raise TypeError(f"Model of type {type(model)} does not support predict_proba or callable logits.")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        probs_list = [self._model_proba(m, X) for m in self.models]

        if self.num_agents_total is None:
            self.num_agents_total = self._infer_num_classes(probs_list[0])
        C = int(self.num_agents_total)

        fixed = []
        for p in probs_list:
            if p.shape[1] == C:
                fixed.append(p)
            elif p.shape[1] < C:
                pad = np.zeros((p.shape[0], C), dtype=np.float32)
                pad[:, : p.shape[1]] = p
                fixed.append(pad)
            else:
                fixed.append(p[:, :C])

        return np.mean(np.stack(fixed, axis=0), axis=0).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        if self.voting == "soft":
            p = self.predict_proba(X)
            return np.argmax(p, axis=1).astype(np.int64)

        # hard voting: majority over class predictions
        preds = []
        for m in self.models:
            if hasattr(m, "predict"):
                pr = np.asarray(m.predict(X), dtype=np.int64).reshape(-1)
                preds.append(pr)
            else:
                with torch.no_grad():
                    xt = torch.as_tensor(X, dtype=torch.float32)
                    if isinstance(m, torch.nn.Module):
                        device = next(m.parameters()).device
                        xt = xt.to(device)
                    logits = m(xt)
                    if isinstance(logits, torch.Tensor):
                        logits = logits.detach().cpu().numpy()
                    pr = np.argmax(np.asarray(logits), axis=1).astype(np.int64)
                    preds.append(pr)

        votes = np.stack(preds, axis=0)  # (M, N)
        out = []
        for i in range(votes.shape[1]):
            vals, counts = np.unique(votes[:, i], return_counts=True)
            out.append(int(vals[np.argmax(counts)]))
        return np.asarray(out, dtype=np.int64)


# -------------------------------------------------------------------
# Feature Construction (Option A compatible)
# -------------------------------------------------------------------
def construct_features(
    task: Dict,
    agents: List,
    num_agents_total: int,
    *,
    include_presence: bool = True
) -> np.ndarray:
    """
    Construct FIXED-DIM feature vector.

    Layout:
      [ task_vector | context_vector | agent_slot_0 | ... | agent_slot_{A-1} ]

    agent_slot = [skills, expertise, reliability, presence?]

    Pads missing agents with zeros (presence=0 if enabled).
    """
    if num_agents_total <= 0:
        raise ValueError(f"num_agents_total must be positive, got {num_agents_total}")
    if "task_vector" not in task or "context_vector" not in task:
        raise KeyError("Task missing 'task_vector' or 'context_vector'")

    if len(agents) > num_agents_total:
        raise ValueError(f"Too many agents provided: {len(agents)} > num_agents_total={num_agents_total}")

    task_features = np.concatenate([task["task_vector"], task["context_vector"]]).astype(np.float32)

    if len(agents) == 0:
        raise ValueError("At least one agent must be provided to infer feature dimensions")

    skill_dim = int(len(agents[0].skills))
    expertise_dim = int(len(agents[0].expertise))

    per_agent_dim = skill_dim + expertise_dim + 1 + (1 if include_presence else 0)

    agent_features = []

    # Real agents
    for agent in agents:
        base = np.concatenate(
            [
                agent.skills,
                agent.expertise,
                np.array([agent.reliability], dtype=np.float32),
            ]
        ).astype(np.float32)

        if include_presence:
            base = np.concatenate([base, np.array([1.0], dtype=np.float32)])

        agent_features.append(base)

    # Pad missing slots
    missing = num_agents_total - len(agents)
    if missing > 0:
        pad_vec = np.zeros((per_agent_dim,), dtype=np.float32)
        if include_presence:
            pad_vec[-1] = 0.0
        agent_features.extend([pad_vec.copy() for _ in range(missing)])

    agent_features_flat = np.concatenate(agent_features).astype(np.float32)
    return np.concatenate([task_features, agent_features_flat]).astype(np.float32)


def get_feature_dimension(
    task_dim: int,
    context_dim: int,
    skill_dim: int,
    expertise_dim: int,
    num_agents_total: int,
    *,
    include_presence: bool = True
) -> int:
    task_features = int(task_dim) + int(context_dim)
    agent_features_per_agent = int(skill_dim) + int(expertise_dim) + 1 + (1 if include_presence else 0)
    total_agent_features = agent_features_per_agent * int(num_agents_total)
    return task_features + total_agent_features


if __name__ == "__main__":
    # Minimal sanity test (no stray "??")
    import yaml
    from agents import Agent

    logging.basicConfig(level=logging.INFO)

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    task_dim = int(config["data"]["task_vector_dim"])
    context_dim = int(config["data"]["context_vector_dim"])
    skill_dim = task_dim
    expertise_dim = context_dim
    num_agents_total = int(config["agents"]["num_agents"])

    expected_dim = get_feature_dimension(
        task_dim, context_dim, skill_dim, expertise_dim, num_agents_total, include_presence=True
    )
    print(f"Expected feature dimension: {expected_dim}")

    # Create only 5 agents, total slots=6
    real_agents = []
    for i in range(num_agents_total - 1):
        real_agents.append(
            Agent(
                agent_id=i,
                name=f"Agent{i}",
                skills=np.random.rand(skill_dim).astype(np.float32),
                expertise=np.random.rand(expertise_dim).astype(np.float32),
                reliability=0.8,
            )
        )

    mock_task = {
        "id": 0,
        "task_vector": np.random.rand(task_dim).astype(np.float32),
        "context_vector": np.random.rand(context_dim).astype(np.float32),
        "domain": "test",
    }

    feats = construct_features(mock_task, real_agents, num_agents_total, include_presence=True)
    print(f"Constructed feature shape: {feats.shape}")
    print(f"Matches expected: {len(feats) == expected_dim}")

    neural = NeuralOrchestrator(expected_dim, num_agents_total, config)
    attn = AttentionOrchestrator(expected_dim, num_agents_total, config, include_presence=True)

    x = torch.FloatTensor(feats).unsqueeze(0)
    with torch.no_grad():
        p1 = torch.softmax(neural(x), dim=-1)
        p2 = torch.softmax(attn(x), dim=-1)

    print(f"Neural probs sum: {float(p1.sum()):.6f}")
    print(f"Attn probs sum:   {float(p2.sum()):.6f}")
