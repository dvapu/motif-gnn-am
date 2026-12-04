"""Central configuration for Motif-GNN-AML research benchmark."""

import os

# Reproducibility
RANDOM_SEED = 42
BENCHMARK_SEEDS = [42, 123, 2026]

# Temporal & Motif Mining Parameters
TEMPORAL_WINDOW_MINUTES = 30
RAPID_WINDOW_MINUTES = 15
FAN_OUT_MIN_DEGREE = 5
FAN_IN_MIN_DEGREE = 5
PASS_THROUGH_MAX_MINUTES = 15
MAX_CYCLE_LENGTH = 5

# Dynamic Risk Scoring Weights (sum = 1.0)
WEIGHT_MOTIF = 0.30
WEIGHT_COMMUNITY = 0.20
WEIGHT_BEHAVIOR = 0.25
WEIGHT_GNN = 0.25

# Friction Delay Decision Thresholds
RISK_THRESHOLD_PASS = 0.40
RISK_THRESHOLD_FREEZE = 0.75
SOFT_DELAY_MINUTES = 20
HARD_FREEZE_HOURS = 2

# GNN Hyperparameters
GNN_HIDDEN_DIM = 64
GNN_EPOCHS = 150
GNN_LR = 0.005
GNN_WEIGHT_DECAY = 5e-4
GNN_DROPOUT = 0.3

# Paths
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(PACKAGE_DIR))
RESULTS_DIR = os.path.join(REPO_ROOT, "results", "benchmarks")

# External raw dataset root: defaults to AML_DATA_ROOT env var, else sibling ../graph-mining
DEFAULT_SIBLING_DATA_ROOT = os.path.join(os.path.dirname(REPO_ROOT), "graph-mining")
DATA_ROOT = os.environ.get("AML_DATA_ROOT", DEFAULT_SIBLING_DATA_ROOT)
