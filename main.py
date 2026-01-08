# main.py
"""
Main entry point for multi-agent orchestration experiments.

CLI modes:
    python main.py --mode comparison
    python main.py --mode neural
    python main.py --mode rf
    python main.py --mode unknown_agent

Notes:
- Uses FIXED-SLOT features based on config['agents']['num_agents']
  (required for unknown-agent generalization tests and Streamlit stability).
- Saves detailed results to config['paths']['detailed_results_file'] (matches config.yaml).

CHANGES (important):
- Saves BOTH comparison and unknown-agent outputs consistently to the *paths* keys in config.yaml.
- Ensures unknown-agent PKL filename matches Streamlit defaults (unknown_agent_details.pkl).
- Adds small robustness: if unknown_agent_test.train_agent_ids exists, pass it via config and CLI
  doesn't silently conflict.
"""

import argparse
import yaml
import torch
import pickle
import sys
from pathlib import Path
from typing import Dict, Optional
import logging
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("experiment.log"),
    ],
)
logger = logging.getLogger(__name__)


def _num_agents_total(config: Dict) -> int:
    return int(config["agents"]["num_agents"])


def setup_directories(config: Dict) -> None:
    if "paths" not in config:
        raise KeyError("Config missing 'paths' section")

    paths = config["paths"]

    required_paths = ["results_dir", "models_dir", "plots_dir", "metrics_dir"]
    for path_key in required_paths:
        if path_key not in paths:
            raise KeyError(f"Config missing 'paths.{path_key}'")
        Path(paths[path_key]).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {paths[path_key]}")

    # Ensure parents for configured files exist
    file_keys = [
        "metrics_file",
        "detailed_results_file",
        "unknown_agent_metrics_file",
        "unknown_agent_detailed_results_file",
    ]
    for file_key in file_keys:
        if file_key in paths:
            Path(paths[file_key]).parent.mkdir(parents=True, exist_ok=True)


def _print_soft_metrics(results: Dict) -> None:
    """
    Helper: print paper-aligned soft metrics if present.
    These come from modified evaluate_model() -> evaluate_predictions(...).
    """
    if "avg_kl_p_oracle_to_q" in results:
        print(f"KL(p*||q):      {results['avg_kl_p_oracle_to_q']:.6f}")
    if "avg_ce_p_oracle_to_q" in results:
        print(f"CE(p*,q):       {results['avg_ce_p_oracle_to_q']:.6f}")
    if "soft_oracle_accuracy" in results:
        print(f"SoftOracleAcc:  {results['soft_oracle_accuracy']:.4f}")
    if "avg_expected_quality" in results:
        print(f"E[Quality|q]:   {results['avg_expected_quality']:.4f}")


def run_neural_only(config: Dict) -> None:
    from data import create_datasets
    from agents import AgentRegistry
    from models import NeuralOrchestrator, construct_features
    from train import train_neural
    from experiments import evaluate_model

    logger.info("=" * 60)
    logger.info("RUNNING NEURAL-ONLY EXPERIMENT")
    logger.info("=" * 60)

    train_data, test_data = create_datasets(config)

    agent_registry = AgentRegistry(config)
    num_agents_total = _num_agents_total(config)

    sample_features = construct_features(
        train_data[0],
        agent_registry.agents,
        num_agents_total,
        include_presence=True,
    )
    input_dim = len(sample_features)
    logger.info(f"Feature dimension: {input_dim} | Total agent slots: {num_agents_total}")

    model = NeuralOrchestrator(input_dim, num_agents_total, config)

    history = train_neural(model, train_data, agent_registry, config)

    results = evaluate_model(
        model,
        test_data,
        agent_registry,
        config,
        "neural",
        num_agents_total=num_agents_total,
        feature_agents_override=agent_registry.agents,
        active_agent_ids_for_prediction=[a.agent_id for a in agent_registry.agents],
    )

    print("\n" + "=" * 60)
    print("NEURAL ORCHESTRATOR RESULTS")
    print("=" * 60)
    print(f"Accuracy:       {results['accuracy']:.4f}")
    print(f"Avg Quality:    {results['avg_quality']:.4f}")
    print(f"Inference Time: {results['avg_inference_time'] * 1000:.2f}ms")
    _print_soft_metrics(results)
    print("=" * 60 + "\n")

    model_path = Path(config["paths"]["models_dir"]) / "neural_orchestrator.pth"
    torch.save(model.state_dict(), model_path)
    logger.info(f"Model saved to {model_path}")

    history_path = Path(config["paths"]["models_dir"]) / "neural_history.pkl"
    with open(history_path, "wb") as f:
        pickle.dump(history, f)
    logger.info(f"Training history saved to {history_path}")


def run_rf_only(config: Dict) -> None:
    from data import create_datasets
    from agents import AgentRegistry
    from models import RandomForestOrchestrator
    from train import train_random_forest
    from experiments import evaluate_model

    logger.info("=" * 60)
    logger.info("RUNNING RANDOM FOREST-ONLY EXPERIMENT")
    logger.info("=" * 60)

    train_data, test_data = create_datasets(config)

    agent_registry = AgentRegistry(config)
    num_agents_total = _num_agents_total(config)

    model = RandomForestOrchestrator(config)

    train_random_forest(model, train_data, agent_registry, config)

    results = evaluate_model(
        model,
        test_data,
        agent_registry,
        config,
        "rf",
        num_agents_total=num_agents_total,
        feature_agents_override=agent_registry.agents,
        active_agent_ids_for_prediction=[a.agent_id for a in agent_registry.agents],
    )

    print("\n" + "=" * 60)
    print("RANDOM FOREST RESULTS")
    print("=" * 60)
    print(f"Accuracy:       {results['accuracy']:.4f}")
    print(f"Avg Quality:    {results['avg_quality']:.4f}")
    print(f"Inference Time: {results['avg_inference_time'] * 1000:.2f}ms")
    _print_soft_metrics(results)
    print("=" * 60 + "\n")

    model_path = Path(config["paths"]["models_dir"]) / "rf_orchestrator.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"Model saved to {model_path}")


def run_comparison_mode(config: Dict) -> None:
    from data import create_datasets
    from experiments import run_comparison
    from visualize import plot_all_results
    from agents import AgentRegistry

    logger.info("=" * 60)
    logger.info("RUNNING FULL COMPARISON EXPERIMENT")
    logger.info("=" * 60)

    train_data, test_data = create_datasets(config)

    results_df, detailed_results = run_comparison(config, train_data, test_data)

    # OPTIONAL: add soft metrics columns to the summary df if available
    def _add_soft_cols(df: np.ndarray):
        df = df.copy()
        name_to_key = {
            "Neural": "neural",
            "Attention": "attention",
            "RandomForest": "random_forest",
            "XGBoost": "xgboost",
            "Ensemble": "ensemble",
            "Random": "random",
            "RoundRobin": "round_robin",
            "StaticBest": "static_best",
        }

        df["KL(p*||q)"] = np.nan
        df["CE(p*,q)"] = np.nan
        df["SoftOracleAcc"] = np.nan
        df["E[Quality|q]"] = np.nan

        for i, row in df.iterrows():
            k = name_to_key.get(str(row["Model"]), None)
            if k is None or k not in detailed_results:
                continue
            r = detailed_results[k]
            if isinstance(r, dict):
                if "avg_kl_p_oracle_to_q" in r:
                    df.loc[i, "KL(p*||q)"] = float(r["avg_kl_p_oracle_to_q"])
                if "avg_ce_p_oracle_to_q" in r:
                    df.loc[i, "CE(p*,q)"] = float(r["avg_ce_p_oracle_to_q"])
                if "soft_oracle_accuracy" in r:
                    df.loc[i, "SoftOracleAcc"] = float(r["soft_oracle_accuracy"])
                if "avg_expected_quality" in r:
                    df.loc[i, "E[Quality|q]"] = float(r["avg_expected_quality"])
        return df

    results_df = _add_soft_cols(results_df)

    # Save summary metrics
    metrics_path = Path(config["paths"]["metrics_file"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(metrics_path, index=False)
    logger.info(f"Results saved to {metrics_path}")

    # Save detailed results
    detailed_path = Path(config["paths"]["detailed_results_file"])
    detailed_path.parent.mkdir(parents=True, exist_ok=True)
    with open(detailed_path, "wb") as f:
        pickle.dump(detailed_results, f)
    logger.info(f"Detailed results saved to {detailed_path}")

    logger.info("Generating visualizations...")
    agent_registry = AgentRegistry(config)
    agent_names = [agent.name for agent in agent_registry.agents]

    plot_all_results(
        results_df,
        detailed_results,
        agent_names,
        output_dir=config["paths"]["plots_dir"],
    )
    logger.info(f"Plots saved to {config['paths']['plots_dir']}")

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    print(f"Results:  {metrics_path}")
    print(f"Details:  {detailed_path}")
    print(f"Plots:    {config['paths']['plots_dir']}")
    print(f"Models:   {config['paths']['models_dir']}")
    print("=" * 60 + "\n")


def run_unknown_agent_mode(
    config: Dict,
    train_active_k: Optional[int] = None,
    adapt_fraction: Optional[float] = None,
) -> None:
    """
    Unknown-agent generalization experiment.

    Prefer config.yaml's unknown_agent_test block, but allow CLI overrides.
    """
    from data import create_datasets
    from experiments import run_unknown_agent_generalization

    logger.info("=" * 60)
    logger.info("RUNNING UNKNOWN-AGENT GENERALIZATION EXPERIMENT")
    logger.info("=" * 60)

    ua = config.get("unknown_agent_test", {}) or {}

    # If config provides explicit train_agent_ids, trust it (unless user explicitly overrides via CLI)
    train_agent_ids = ua.get("train_agent_ids", None)
    if train_active_k is not None:
        train_active_k_cfg = int(train_active_k)
    elif train_agent_ids is not None:
        train_active_k_cfg = len(train_agent_ids)
    else:
        train_active_k_cfg = max(1, _num_agents_total(config) - 1)

    adapt_fraction_cfg = float(adapt_fraction) if adapt_fraction is not None else float(ua.get("adapt_fraction", 0.2))

    train_data, test_data = create_datasets(config)

    df, detailed = run_unknown_agent_generalization(
        config,
        train_data,
        test_data,
        train_active_k=train_active_k_cfg,
        adapt_fraction=adapt_fraction_cfg,
    )

    paths = config.get("paths", {})

    # Ensure these match Streamlit defaults/inputs
    csv_path = Path(paths.get("unknown_agent_metrics_file", "results/metrics/unknown_agent_metrics.csv"))
    pkl_path = Path(paths.get("unknown_agent_detailed_results_file", "results/metrics/unknown_agent_details.pkl"))

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pkl_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(csv_path, index=False)
    logger.info(f"Unknown-agent metrics saved to {csv_path}")

    with open(pkl_path, "wb") as f:
        pickle.dump(detailed, f)
    logger.info(f"Unknown-agent detailed saved to {pkl_path}")

    print("\n" + "=" * 60)
    print("UNKNOWN-AGENT GENERALIZATION COMPLETE")
    print("=" * 60)
    print(df.to_string(index=False))
    print("=" * 60 + "\n")


def validate_config(config: Dict) -> bool:
    required_sections = [
        "seed",
        "data",
        "agents",
        "neural",
        "random_forest",
        "fuzzy",
        "training",
        "paths",
    ]
    for section in required_sections:
        if section not in config:
            raise KeyError(f"Config missing required section: {section}")

    if config["data"]["num_train_tasks"] <= 0:
        raise ValueError("num_train_tasks must be positive")
    if config["data"]["num_test_tasks"] <= 0:
        raise ValueError("num_test_tasks must be positive")

    if len(config["agents"]["profiles"]) == 0:
        raise ValueError("Must have at least one agent")

    for k in ["results_dir", "models_dir", "plots_dir", "metrics_dir", "metrics_file", "detailed_results_file"]:
        if k not in config["paths"]:
            raise KeyError(f"Config missing 'paths.{k}'")

    logger.info("Configuration validated successfully")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Agent Orchestration: Neural vs Classical ML",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode comparison
  python main.py --mode neural
  python main.py --mode rf
  python main.py --mode unknown_agent --train_active_k 5 --adapt_fraction 0.2
        """,
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="comparison",
        choices=["neural", "rf", "comparison", "unknown_agent"],
        help="Experiment mode (default: comparison)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    parser.add_argument("--train_active_k", type=int, default=None)
    parser.add_argument("--adapt_fraction", type=float, default=None)

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        logger.info(f"Loading configuration from {args.config}")
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        validate_config(config)
        setup_directories(config)

        logger.info(f"Experiment mode: {args.mode}")
        logger.info(f"Random seed: {config['seed']}")
        logger.info(f"Training tasks: {config['data']['num_train_tasks']}")
        logger.info(f"Test tasks: {config['data']['num_test_tasks']}")
        logger.info(f"Total agent slots: {_num_agents_total(config)}")

        if args.mode == "neural":
            run_neural_only(config)
        elif args.mode == "rf":
            run_rf_only(config)
        elif args.mode == "comparison":
            run_comparison_mode(config)

            if bool((config.get("unknown_agent_test", {}) or {}).get("enabled", False)):
                logger.info("unknown_agent_test.enabled=true -> running unknown-agent experiment after comparison")
                run_unknown_agent_mode(
                    config, train_active_k=args.train_active_k, adapt_fraction=args.adapt_fraction
                )
        elif args.mode == "unknown_agent":
            run_unknown_agent_mode(config, train_active_k=args.train_active_k, adapt_fraction=args.adapt_fraction)

        logger.info("Experiment completed successfully!")

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        sys.exit(1)
    except KeyError as e:
        logger.error(f"Configuration error: {e}")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"Invalid value: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
