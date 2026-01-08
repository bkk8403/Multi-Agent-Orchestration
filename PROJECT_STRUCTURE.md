# Project Structure Documentation

**Multi-Agent Orchestration System**  
Authors: Krishna Kishore Buddi, Aneesh Krishna Chepuri, Karthik Vakada  
Date: December 2025

---

## Complete Folder Tree

```
multi-agent-orchestration/
│
├── README.md
├── PROJECT_STRUCTURE.md
├── requirements.txt
├── config.yaml
├── FOLDER_TREE.txt
├── experiment.log
│
├── Core Python Modules
│   ├── data.py
│   ├── agents.py
│   ├── models.py
│   ├── evaluation.py
│   ├── train.py
│   ├── baselines.py
│   ├── experiments.py
│   ├── visualize.py
│   └── main.py
│
└── streamlit_app.py
```

---

## Quick Start

### Installation
```bash
cd multi-agent-orchestration
pip install -r requirements.txt
```

### Run Complete Experiment
```bash
python main.py --mode comparison
```

### Check Results
```bash
cat results/metrics/metrics.csv
```

---

## File Descriptions

### README.md
Project overview, setup instructions, usage examples, and team information. Contains the complete documentation for getting started with the project including installation steps and example commands.

### PROJECT_STRUCTURE.md
Detailed architecture documentation explaining the system design, data flow, and implementation details of the multi-agent orchestration framework.

### requirements.txt
Python package dependencies required to run the project. Includes torch, scikit-learn, xgboost, numpy, pandas, matplotlib, seaborn, pyyaml, tqdm, scipy, and streamlit.

### config.yaml
Central configuration file containing all hyperparameters, agent profiles, domain definitions, training settings, and system parameters. This is the single source of truth for all configurable aspects of the system.

### FOLDER_TREE.txt
Visual representation of the complete project directory structure showing all files and folders with their hierarchical organization.

### experiment.log
Detailed execution log capturing training progress, epoch-by-epoch loss values, model evaluation metrics, and timing information from experimental runs.

---

## Core Python Modules

### data.py
Task generation and vectorization module. Implements TaskGenerator class for creating synthetic tasks across five domains (emergency, document, analytics, creative, general). Each task includes an 8-dimensional skill vector and 4-dimensional context vector. Handles domain-specific distributions and random seed management for reproducibility.

### agents.py
Agent implementation and management. Contains Agent class with execution logic based on skill matching, context relevance, and reliability-based noise. Implements deterministic caching so identical tasks produce identical scores. AgentRegistry class manages the collection of six specialized agents and handles agent initialization from configuration file.

### models.py
All machine learning orchestrator implementations. Includes NeuralOrchestrator (feedforward network with 256-128-64 hidden layers), AttentionOrchestrator (multi-head attention mechanism over agent representations), RandomForestOrchestrator (300 tree ensemble), XGBoostOrchestrator (gradient boosting with 200 estimators), and EnsembleOrchestrator (soft voting combination). Also contains feature construction utilities that build 96-dimensional input vectors from task and agent profiles.

### evaluation.py
Fuzzy evaluation system and metrics calculation. FuzzyEvaluator class scores agent performance using three weighted components: completeness (30%), relevance (50%), and confidence (20%). MetricsCalculator computes accuracy, average quality scores, confusion matrices, per-domain performance breakdowns, and soft label metrics including KL divergence and cross-entropy for probability calibration assessment.

### train.py
Training loops for neural and attention-based models. Handles batch creation, forward and backward passes, loss computation (cross-entropy for hard labels, KL divergence for soft labels), gradient updates, early stopping, and learning rate scheduling. Supports both hard one-hot labels and soft probability distributions derived from fuzzy scores. Implements validation monitoring and model checkpointing.

### baselines.py
Simple baseline strategy implementations for comparison. Includes RandomSelector (uniform random agent selection), RoundRobinSelector (cyclic rotation through agents), and StaticBestSelector (always picks the agent with highest average training performance). Used to establish performance floor and validate that machine learning approaches provide meaningful improvements.

### experiments.py
High-level experiment orchestration and coordination. Contains functions to run complete model comparisons, train all models (neural, attention, random forest, xgboost, ensemble), evaluate on test data, compute comprehensive metrics, and save results. Manages the full experimental pipeline from data generation through final result compilation. Handles both standard comparison experiments and specialized scenarios like unknown agent testing.

### visualize.py
Visualization and plotting utilities. Generates training curves showing loss over epochs for neural models, comparison bar charts displaying accuracy across all models and baselines, confusion matrices revealing prediction patterns, and per-domain performance breakdowns showing model accuracy across emergency, document, analytics, creative, and general task types. Uses matplotlib and seaborn for publication-quality figures.

### main.py
Command-line interface entry point. Parses command-line arguments for different execution modes (comparison, neural, attention, rf, unknown_agent), loads configuration from YAML file, orchestrates the requested experiment, and saves results to appropriate output directories. Provides the primary user interface for running experiments.

### streamlit_app.py
Interactive web dashboard for results exploration. Provides tabbed interface showing summary metrics tables, side-by-side confusion matrix comparisons, per-domain performance charts, training curve visualizations, and task-level exploration tool. Task explorer allows users to inspect individual test cases, view fuzzy scores for all agents, understand oracle decisions, and compare model predictions against ground truth. Enables interactive analysis of model behavior and failure modes.

---

## Implementation Phases

### Phase 1: Foundation
1. **data.py** - Generate tasks
2. **agents.py** - Create agents

### Phase 2: Models
3. **models.py** - Neural and RF orchestrators
4. **evaluation.py** - Fuzzy evaluation

### Phase 3: Training
5. **train.py** - Training logic
6. **baselines.py** - Simple baselines

### Phase 4: Experiments
7. **experiments.py** - Full comparison
8. **visualize.py** - Generate plots
9. **main.py** - CLI interface

---

## Dependencies

| Package | Purpose |
|---------|---------|
| torch | Neural network implementation |
| scikit-learn | Random Forest and metrics |
| xgboost | Gradient boosting |
| numpy | Numerical operations |
| pandas | Data handling |
| matplotlib | Plotting |
| seaborn | Statistical visualizations |
| pyyaml | Configuration file parsing |
| tqdm | Progress bars |
| scipy | Scientific computing |
| streamlit | Interactive dashboard |