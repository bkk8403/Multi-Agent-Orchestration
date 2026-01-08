# streamlit_app.py
"""
Streamlit viewer (Option A): experiment results dashboard.

Supports viewing:
1) Standard comparison experiment:
   - results/metrics/metrics.csv
   - results/metrics/detailed_results.pkl

2) Unknown-agent (Option A) experiment (if you ran it):
   - results/metrics/unknown_agent_metrics.csv
   - results/metrics/unknown_agent_details.pkl

Also reconstructs deterministic tasks + agents (data.py, agents.py) so we can
show per-task breakdowns and fuzzy scores without storing raw tasks in pickle.

IMPORTANT FIXES (vs earlier version):
- Unknown-agent runs evaluate on eval_data = test_data[adapt_offset:], but saved
  per-task indices start at 0. We now map viewer indices to the correct global
  test index using setup["adapt_tasks"] as an offset (when present).
- Confusion-matrix axis labels now use the matrix dimension (num_agents_total),
  not len(agent_names), so shapes are always consistent even with fixed-slot padding.
- Pretty names now handle keys like "Neural_subset", "Neural_unknown", etc.
- Task explorer can optionally show only the *active oracle/prediction* IDs if stored.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import yaml


# -----------------------------
# Streamlit config
# -----------------------------
st.set_page_config(page_title="Multi-Agent Orchestration Viewer", layout="wide")


# -----------------------------
# Cached loaders
# -----------------------------
@st.cache_data(show_spinner=False)
def load_config(config_path: str) -> Dict[str, Any]:
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Missing config file: {p.resolve()}")
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data(show_spinner=False)
def load_metrics_csv(metrics_path: str) -> pd.DataFrame:
    p = Path(metrics_path)
    if not p.exists():
        raise FileNotFoundError(f"Missing metrics CSV: {p.resolve()}")
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_pickle(path: str) -> Any:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing pickle file: {p.resolve()}")
    with p.open("rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def build_runtime_objects(config: Dict[str, Any]):
    """
    Reconstruct deterministic train/test tasks + agent registry so the viewer
    can do per-task deep dives.
    """
    from data import create_datasets
    from agents import AgentRegistry
    from evaluation import FuzzyEvaluator

    train_tasks, test_tasks = create_datasets(config)
    registry = AgentRegistry(config)
    fuzzy = FuzzyEvaluator(config)

    # This is the *loaded* agent list (usually equals total slots)
    agent_names = [a.name for a in registry.agents]
    return train_tasks, test_tasks, registry, fuzzy, agent_names


# -----------------------------
# Helpers
# -----------------------------
def _pretty_model_name(key: str) -> str:
    # normalize common suffixes used in unknown-agent experiment
    # examples: "Neural_subset", "Neural_unknown", "Neural_recovered"
    k = str(key)

    mapping = {
        "neural": "Neural",
        "attention": "Attention",
        "random_forest": "RandomForest",
        "round_robin": "RoundRobin",
        "static_best": "StaticBest",
        "xgboost": "XGBoost",
        "ensemble": "Ensemble",
        "random": "Random",
    }

    # handle exact keys
    if k in mapping:
        return mapping[k]

    # handle experiment-style suffixes
    for base in ["Neural", "Attention", "RandomForest", "XGBoost", "Ensemble"]:
        if k.startswith(base + "_"):
            suffix = k.split("_", 1)[1]
            return f"{base} ({suffix})"

    # handle "open_world:Neural" style
    if ":" in k:
        left, right = k.split(":", 1)
        return f"{left} / {right}"

    # handle snake_case keys
    if k in mapping:
        return mapping[k]
    if "_" in k:
        return " ".join([w.capitalize() for w in k.split("_")])

    return k.capitalize()


def _is_prediction_entry(obj: Any) -> bool:
    return isinstance(obj, dict) and ("predictions" in obj) and ("oracle_labels" in obj)


def _model_key_options(detailed_results: Dict[str, Any]) -> List[str]:
    """
    Return only entries that actually have per-task predictions.
    Avoids letting users pick 'setup' for unknown-agent runs.
    """
    keys: List[str] = []
    for k, v in detailed_results.items():
        if _is_prediction_entry(v):
            keys.append(k)
    return keys


def _compute_task_table(detailed_results: Dict[str, Any], model_key: str) -> pd.DataFrame:
    r = detailed_results[model_key]
    preds = r.get("predictions", [])
    oracles = r.get("oracle_labels", [])
    qs = r.get("quality_scores", [])

    n = min(len(preds), len(oracles))
    if qs:
        n = min(n, len(qs))

    rows = []
    for i in range(n):
        pred = int(preds[i])
        oracle = int(oracles[i])
        correct = int(pred == oracle)
        row = {
            "test_index": i,
            "pred_agent_id": pred,
            "oracle_agent_id": oracle,
            "correct": correct,
        }
        if qs:
            row["quality_score"] = float(qs[i])
        rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df["correct"] = df["correct"].astype(int)
    return df


def _softmax_np(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-8)
    z = (np.asarray(x, dtype=np.float32).reshape(-1)) / t
    z = z - np.max(z)
    e = np.exp(z)
    return e / (np.sum(e) + 1e-12)


def _safe_agent_name(agent_names: List[str], agent_id: int) -> str:
    if 0 <= agent_id < len(agent_names):
        return agent_names[agent_id]
    return f"(id {agent_id})"


def _infer_test_len_from_entry(entry: Dict[str, Any]) -> int:
    preds = entry.get("predictions", [])
    oracles = entry.get("oracle_labels", [])
    return int(min(len(preds), len(oracles)))


def _get_eval_offset(detailed_results: Dict[str, Any], exp_type: str) -> int:
    """
    For unknown-agent experiments, predictions were produced on eval_data = test_data[adapt_offset:].
    The detailed_results dict stores setup["adapt_tasks"].
    """
    if exp_type != "unknown_agent":
        return 0
    setup = detailed_results.get("setup", {})
    if isinstance(setup, dict) and "adapt_tasks" in setup:
        try:
            return int(setup["adapt_tasks"])
        except Exception:
            return 0
    return 0


def _axis_agent_labels(C: int, agent_names: List[str]) -> List[str]:
    labels = []
    for i in range(C):
        labels.append(agent_names[i] if i < len(agent_names) else f"Slot{i}")
    return labels


# -----------------------------
# UI
# -----------------------------
st.sidebar.title("Viewer Settings")

default_config_path = "config.yaml"
config_path = st.sidebar.text_input("Config path", value=default_config_path)

try:
    config = load_config(config_path)
except Exception as e:
    st.error(f"Failed to load config: {e}")
    st.stop()

paths_cfg = config.get("paths", {})

exp_type = st.sidebar.selectbox(
    "Experiment",
    options=["comparison", "unknown_agent"],
    index=0,
    help="Choose which saved outputs to load.",
)

# Paths for comparison
metrics_path = st.sidebar.text_input(
    "Comparison Metrics CSV",
    value=str(paths_cfg.get("metrics_file", "results/metrics/metrics.csv")),
)
details_path = st.sidebar.text_input(
    "Comparison Detailed PKL",
    value=str(paths_cfg.get("detailed_results_file", "results/metrics/detailed_results.pkl")),
)

# Paths for unknown-agent
unknown_metrics_path = st.sidebar.text_input(
    "Unknown-agent Metrics CSV",
    value=str(paths_cfg.get("unknown_agent_metrics_file", "results/metrics/unknown_agent_metrics.csv")),
)
unknown_details_path = st.sidebar.text_input(
    "Unknown-agent Detailed PKL",
    value=str(paths_cfg.get("unknown_agent_detailed_results_file", "results/metrics/unknown_agent_details.pkl")),
)

st.sidebar.divider()

if exp_type == "comparison":
    st.sidebar.caption("Tip: run `python main.py --mode comparison` first to generate results.")
    selected_metrics_path = metrics_path
    selected_details_path = details_path
else:
    st.sidebar.caption("Tip: run `python main.py --mode unknown_agent` first to generate results.")
    selected_metrics_path = unknown_metrics_path
    selected_details_path = unknown_details_path

# Load outputs
try:
    metrics_df = load_metrics_csv(selected_metrics_path)
except Exception as e:
    st.warning(f"Could not load metrics CSV yet: {e}")
    metrics_df = None

try:
    detailed_results = load_pickle(selected_details_path)
except Exception as e:
    st.warning(f"Could not load detailed results yet: {e}")
    detailed_results = None

# Reconstruct tasks + agents for deep dives
train_tasks, test_tasks, agent_registry, fuzzy_eval, agent_names = build_runtime_objects(config)

st.title("Multi-Agent Orchestration: Results Viewer")

st.markdown(
    """
This dashboard is a **viewer mode** for the orchestration experiments.

- It reads saved experiment outputs (CSV + PKL).
- It can also rebuild the deterministic test set and agents to explain *why* a model chose an agent.
"""
)

if metrics_df is None or detailed_results is None:
    if exp_type == "comparison":
        st.info("Run the experiment first, then refresh this page:\n\n`python main.py --mode comparison`")
    else:
        st.info("Run the experiment first, then refresh this page:\n\n`python main.py --mode unknown_agent`")
    st.stop()

eval_offset = _get_eval_offset(detailed_results, exp_type)

# -----------------------------
# Tabs
# -----------------------------
tab_overview, tab_conf, tab_domain, tab_labels, tab_tasks = st.tabs(
    ["Overview", "Confusion Matrices", "Per-Domain", "Labeling (Train)", "Task Explorer"]
)

# -----------------------------
# Overview
# -----------------------------
with tab_overview:
    st.subheader("Summary Table")
    st.dataframe(metrics_df, use_container_width=True)

    if "Accuracy" in metrics_df.columns and len(metrics_df) > 0:
        best = metrics_df.loc[metrics_df["Accuracy"].idxmax()]
        if "Scenario" in metrics_df.columns:
            st.success(f"Best accuracy: **{best['Model']}** ({best['Scenario']}) = {best['Accuracy']:.3f}")
        else:
            st.success(f"Best accuracy: **{best['Model']}** = {best['Accuracy']:.3f}")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Train tasks", int(config["data"]["num_train_tasks"]))
    with col2:
        st.metric("Test tasks", int(config["data"]["num_test_tasks"]))
    with col3:
        st.metric("Agents (registry)", int(len(agent_names)))

    if exp_type == "unknown_agent":
        st.info(f"Unknown-agent viewer: mapping viewer test_index -> global test index = {eval_offset} + test_index")

# -----------------------------
# Confusion Matrices
# -----------------------------
with tab_conf:
    st.subheader("Confusion Matrices")

    keys = _model_key_options(detailed_results)
    if not keys:
        st.warning("No per-model confusion matrices found (or detailed PKL doesn't contain prediction entries).")
        st.stop()

    default_left = "neural" if "neural" in keys else (keys[0])
    default_right = "random_forest" if "random_forest" in keys else (keys[1] if len(keys) > 1 else keys[0])

    left_key = st.selectbox("Left matrix model", options=keys, index=keys.index(default_left) if default_left in keys else 0, format_func=_pretty_model_name)
    right_key = st.selectbox("Right matrix model", options=keys, index=keys.index(default_right) if default_right in keys else 0, format_func=_pretty_model_name)

    left_cm = detailed_results[left_key].get("confusion_matrix", None)
    right_cm = detailed_results[right_key].get("confusion_matrix", None)

    if left_cm is None or right_cm is None:
        st.warning("Confusion matrices not found in detailed results for one or both models.")
    else:
        import matplotlib.pyplot as plt

        def show_cm(cm_in: np.ndarray, title: str):
            cm = np.asarray(cm_in)
            C = int(cm.shape[0])
            labels = _axis_agent_labels(C, agent_names)

            fig, ax = plt.subplots(figsize=(6.5, 5.5))
            ax.imshow(cm, aspect="auto")
            ax.set_title(title)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_xticks(range(C))
            ax.set_yticks(range(C))
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_yticklabels(labels)

            for i in range(C):
                for j in range(C):
                    ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=8)

            fig.tight_layout()
            st.pyplot(fig)

        c1, c2 = st.columns(2)
        with c1:
            show_cm(np.array(left_cm), f"{_pretty_model_name(left_key)}")
        with c2:
            show_cm(np.array(right_cm), f"{_pretty_model_name(right_key)}")

# -----------------------------
# Per-domain
# -----------------------------
with tab_domain:
    st.subheader("Per-Domain Accuracy")

    domain_rows = []
    for k, r in detailed_results.items():
        if not _is_prediction_entry(r):
            continue
        pda = r.get("per_domain_accuracy", {})
        if not isinstance(pda, dict):
            continue
        for domain, acc in pda.items():
            domain_rows.append({"model": _pretty_model_name(k), "domain": str(domain), "accuracy": float(acc)})

    if not domain_rows:
        st.warning("No per-domain data found in detailed results.")
    else:
        df_dom = pd.DataFrame(domain_rows)
        st.dataframe(df_dom, use_container_width=True)

        st.caption("Chart (grouped by domain):")
        import matplotlib.pyplot as plt

        domains = list(config["data"]["domains"])
        models = sorted(df_dom["model"].unique().tolist())

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(domains))
        width = 0.8 / max(1, len(models))

        for i, m in enumerate(models):
            vals = []
            for d in domains:
                row = df_dom[(df_dom["model"] == m) & (df_dom["domain"] == d)]
                vals.append(float(row["accuracy"].iloc[0]) if len(row) else 0.0)
            ax.bar(x + (i - len(models) / 2) * width + width / 2, vals, width, label=m)

        ax.set_xticks(x)
        ax.set_xticklabels(domains)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Accuracy")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)

# -----------------------------
# Labeling (Train)
# -----------------------------
with tab_labels:
    st.subheader("Training Labeling Mode")

    label_type = str(config.get("training", {}).get("label_type", "hard"))
    temperature = float(config.get("training", {}).get("softmax_temperature", 1.0))
    soft_loss = str(config.get("training", {}).get("soft_loss", "kl"))

    st.write(f"- **label_type**: `{label_type}`")
    st.write(f"- **softmax_temperature**: `{temperature}`")
    st.write(f"- **soft_loss**: `{soft_loss}`")

    # Show label stats if present in history (only for comparison-style keys like "neural")
    hist = detailed_results.get("neural", {}).get("history", None)
    if hist and isinstance(hist, dict) and "label_stats" in hist:
        st.subheader("Neural training label stats")
        st.json(hist["label_stats"])
    else:
        st.info("No label_stats found in neural history inside detailed results (that’s okay).")

# -----------------------------
# Task Explorer
# -----------------------------
with tab_tasks:
    st.subheader("Task Explorer (Explain a single prediction)")

    keys = _model_key_options(detailed_results)
    if not keys:
        st.warning("No per-task predictions found in this detailed results PKL.")
        st.stop()

    model_key = st.selectbox(
        "Model",
        options=keys,
        format_func=_pretty_model_name,
    )

    df_tasks = _compute_task_table(detailed_results, model_key)
    if df_tasks.empty:
        st.warning("No per-task predictions found for this model.")
        st.stop()

    # Filters
    only_errors = st.checkbox("Show only mistakes", value=False)
    df_view = df_tasks[df_tasks["correct"] == 0].copy() if only_errors else df_tasks.copy()

    st.dataframe(df_view.head(200), use_container_width=True)
    st.caption("Showing up to first 200 rows for responsiveness.")

    entry_len = _infer_test_len_from_entry(detailed_results[model_key])
    max_idx = max(0, entry_len - 1)

    idx = st.number_input("Pick test_index", min_value=0, max_value=max_idx, value=0, step=1)

    row = df_tasks[df_tasks["test_index"] == int(idx)].iloc[0]
    pred_id = int(row["pred_agent_id"])
    oracle_id = int(row["oracle_agent_id"])

    global_idx = int(eval_offset + idx)

    if global_idx >= len(test_tasks):
        st.error(
            f"Reconstructed test set has only {len(test_tasks)} tasks, but you selected global_idx={global_idx}. "
            "Check that config seed and dataset generation match the experiment run."
        )
        st.stop()

    task = test_tasks[global_idx]
    pred_name = _safe_agent_name(agent_names, pred_id)
    oracle_name = _safe_agent_name(agent_names, oracle_id)

    st.markdown(
        f"""
**Task**
- viewer test_index: `{idx}`
- global test_index: `{global_idx}`
- task_id: `{task['id']}`
- domain: `{task['domain']}`

**Decision**
- predicted: **{pred_name}** (id {pred_id})
- oracle: **{oracle_name}** (id {oracle_id})
"""
    )

    # Explain: fuzzy score breakdown for each agent (in *current reconstructed registry*)
    expl_rows = []
    raw_scores = []

    for agent in agent_registry.agents:
        raw = agent.execute_task(task)
        ev = fuzzy_eval.evaluate(task, agent, raw)
        raw_scores.append(float(ev["fuzzy_score"]))
        expl_rows.append(
            {
                "agent_id": int(agent.agent_id),
                "agent": str(agent.name),
                "raw_exec_score": float(raw),
                "fuzzy_score": float(ev["fuzzy_score"]),
                "completeness": float(ev["completeness"]),
                "relevance": float(ev["relevance"]),
                "confidence": float(ev["confidence"]),
            }
        )

    df_expl = pd.DataFrame(expl_rows).sort_values("fuzzy_score", ascending=False)
    st.subheader("Per-agent fuzzy scores (this defines the oracle)")
    st.dataframe(df_expl, use_container_width=True)

    # Soft label view (informative even for hard training)
    temp = float(config.get("training", {}).get("softmax_temperature", 1.0))
    dist = _softmax_np(
        np.array([r["fuzzy_score"] for r in expl_rows], dtype=np.float32),
        temperature=temp,
    )

    df_dist = pd.DataFrame({"agent": [r["agent"] for r in expl_rows], "soft_label_prob": dist}).sort_values(
        "soft_label_prob", ascending=False
    )

    st.subheader("Soft label distribution from fuzzy scores")
    st.write(f"temperature = {temp}")
    st.dataframe(df_dist, use_container_width=True)

    # Margin (oracle confidence)
    sorted_scores = np.sort(np.array(raw_scores, dtype=np.float32))
    margin = float(sorted_scores[-1] - sorted_scores[-2]) if len(sorted_scores) >= 2 else 0.0
    st.metric("Oracle margin (best - 2nd best fuzzy)", f"{margin:.4f}")
