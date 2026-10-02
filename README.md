<div align="center">

# ECHO-grip

This repository is a fork of https://github.com/Graph-ECHO-Benchmark/ECHO.git. The

</div>



## Overview

**ECHO** is a novel benchmark designed to rigorously test the long-range information propagation capabilities of Graph Neural Networks (GNNs). While current benchmarks often focus on local interactions, ECHO introduces both synthetic and real-world tasks where successful prediction requires traversing up to **40 hops** in a graph.

## 🚀 Getting Started

### Installation

Use a standard Python virtual environment and install dependencies from `requirements.txt` (or use `pyproject.toml` if you prefer `pip`/`poetry`). If your experiments require the separate `graph-grip` package, install it into the same environment.

```bash
# Create and activate a virtual environment (macOS / zsh)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# If needed, install graph-grip separately
pip install graph-grip
```



### Downloading Data

You can download the datasets using the provided script. The helper will fetch files from the configured sources (Hugging Face by default).

```bash
# Download all tasks into ./data
python scripts/download-all.py --root ./data

# Or download a specific task
python scripts/download-all.py --root ./data --task diam
```

---

## 📦 Datasets

### 🧪 ECHO-Synth
A synthetic dataset suite of **10,080 graphs** across six topologies: `line`, `ladder`, `grid-like`, `tree`, `caterpillar`, `lobster`.

Tasks:
- **Single-source shortest path (sssp)**
- **Node eccentricity (ecc)**
- **Graph diameter (diam)**

Each task isolates different aspects of global graph property prediction.

### 🧪 ECHO-Chem
A **real-world molecular dataset** of **200k molecular graphs**.

Tasks:
- **Atomic partial charges (charge)**: Node-level regression requiring long-range atomic interaction modeling.
- **Energy (energy)**: Graph-level regression task.

---

## 💻 Usage

### 📓 Notebooks (Recommended)
For ease of use, we provide Jupyter notebooks to guide you through training and inference:

- **`notebooks/train-model.ipynb`**: Step-by-step guide to training a model on ECHO tasks.
- **`notebooks/make-predictions.ipynb`**: Load a trained checkpoint and generate predictions.

### 🧠 Training from CLI
You can also train models directly using the command line script:

```bash
python scripts/train.py \
    --task diam \
    --gnn_type GNN \
    --conv_layer GCNConv \
    --hidden_dim 128 \
    --num_layers 8 \
    --lr 0.001 \
    --batch_size 512
```

### 🔎 Hyperparameter Search
To run a hyperparameter search (using Ray Tune and Optuna):

```bash
# Run search for diameter task
python scripts/search.py --tasks diam --n_samples 32

# Or use the helper script
bash scripts/run_search.sh
```

---


## This Fork: Grip features & small fixes

- This fork (`ECHO-grip`) adds support for "grip" preprocessing and a few additional model variants and layers (see `utils/grip_transform.py`, `models/grit_layer.py`, and `models/drew_delay.py`).

## Examples & Quick Commands
Below are concrete examples you can copy/paste to run common workflows.

- **Hyperparameter sweep (example)** — use the helper script which sets GPU env and calls `search.py`.

```bash
# default: runs on TASK="ecc-trip" with K=2 and a set of default models
bash scripts/run_search.sh

# override task or K and select models
bash scripts/run_search.sh --task charge-trip --k 4 --models gcn graphcon
```

- **Minimal sweep YAML example** — an example file has been added at `scripts/sweep_example.yaml` to show the expected structure for `eval_best.py`/selection:

```yaml
iterators:
    conv_layer: [GCNConv]
    k: [2]

groups:
    - task: ecc
        gnn_type: gcn
        conv_layer: GCNConv
        k: 2
```

- **Run original baselines (paper final configs)** — trains paper's selected configs and saves artifacts:

```bash
python scripts/run_original_baselines.py \
    --tasks ecc diam \
    --output-dir ./artifacts/final-config-runs \
    --data-root ./data \
    --accelerator cpu \
    --devices 1
```

- **Evaluate top configurations (select best rows from a wandb CSV)** — `eval_best.py` filters a wandb CSV and runs final seed evaluations. Example:

```bash
python scripts/eval_best.py \
    --csv_file ./wandb-exports/your_wandb_runs.csv \
    --yaml_file scripts/sweep_example.yaml \
    --output_file eval_results.json \
    --num_gpus 1
```

Notes:
- Replace `--accelerator cpu` with `--accelerator gpu` and set `--devices` appropriately when GPUs are available.
- The bash helper `scripts/run_search.sh` downloads required data (calls `download-all.py`) before running searches; ensure `./data` is populated or provide `--root` flags to the download script.

```

