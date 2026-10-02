"""Train the paper's selected configurations and compute long-range measures.

This script trains each supported task/model pair using the final hyperparameter
values reported in Appendix F of the paper, stores the best checkpoint, runs a
test evaluation, and saves long-range measure values for 50 sampled test graphs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from copy import deepcopy
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch_geometric.loader import DataLoader
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import KHopTransform, get_dataset  # noqa: E402
from utils.litmodels import LitGraphNN  # noqa: E402
from utils.long_range_measure import measure_long_range_interactions  # noqa: E402
from utils.paper_configs import available_models, available_tasks, get_final_config  # noqa: E402


DEFAULT_MAX_EPOCHS = 1000
DEFAULT_PATIENCE = 50
DEFAULT_BATCH_SIZE = 256
DEFAULT_NUM_WORKERS = 4
DEFAULT_NUM_TEST_GRAPHS = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=available_tasks(), choices=available_tasks())
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./artifacts/final-config-runs")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--num-test-graphs", type=int, default=DEFAULT_NUM_TEST_GRAPHS)
    parser.add_argument("--accelerator", type=str, default="gpu")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--constant-feature", type=float, default=None)
    parser.add_argument("--use-ray", action="store_true", help="Use Ray to parallelize experiments across GPUs.")
    parser.add_argument("--num-cpus", type=int, default=None, help="Total number of CPUs to use for Ray.")
    parser.add_argument("--num-gpus", type=int, default=None, help="Total number of GPUs to use for Ray.")
    parser.add_argument("--ray-cpus-per-task", type=int, default=8, help="Number of CPUs per task for Ray.")
    parser.add_argument("--ray-gpus-per-task", type=float, default=1, help="Number of GPUs per task for Ray.")
    return parser.parse_args()


def resolve_models(task: str, requested_models: list[str] | None) -> list[str]:
    task_models = available_models(task)
    if requested_models is None:
        return task_models
    
    task_models_set = set(task_models)
    missing_models = [m for m in requested_models if m not in task_models_set]
    if missing_models:
        raise ValueError(f"Unknown models requested for task '{task}': {missing_models}. Available models for this task: {task_models}")
        
    requested_set = set(requested_models)
    return [model_name for model_name in task_models if model_name in requested_set]


def build_dataset(task: str, config: dict, data_root: str, constant_feature: float | None):
    if constant_feature is not None:
        raise ValueError(
            "--constant-feature is not supported by this script because get_dataset() "
            "does not apply or forward constant_feature. Remove the option or "
            "implement constant-feature support in the dataset layer."
        )
    pre_transform = KHopTransform(k=config["k_hop"]) if config.get("gnn_type") in {"DRew", "DRew_GCN"} else None
    data_train, data_val, data_test, num_feat, num_class = get_dataset(
        root=data_root,
        task=task,
        pre_transform=pre_transform,
        trip_transform=False,
    )
    scaling_factor = data_train.scaling_factor[task]
    return data_train, data_val, data_test, num_feat, num_class, scaling_factor


def create_loaders(data_train, data_val, data_test, batch_size: int, num_workers: int):
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
    }
    train_loader = DataLoader(data_train, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(data_val, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(data_test, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


def build_runtime_config(task: str, model_name: str) -> dict:
    config = get_final_config(task, model_name)
    config = deepcopy(config)
    config["task"] = task
    config["model_name"] = model_name
    config["node_level_task"] = task not in {"diam", "energy"}
    if task in {"charge", "energy"} and "edge_dim" not in config:
        config["edge_dim"] = 2
    return config


def make_trainer(run_dir: Path, max_epochs: int, patience: int, accelerator: str, devices: int):
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="best-{epoch:03d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    early_stopping = EarlyStopping(monitor="val_loss", patience=patience, mode="min")
    
    trainer_kwargs = {
        "max_epochs": max_epochs,
        "accelerator": accelerator,
        "devices": devices,
        "callbacks": [early_stopping, checkpoint_callback],
        "enable_progress_bar": True,
        "log_every_n_steps": 25,
    }
    
    # When running multiple experiments in a single script on multiple GPUs,
    # the default ddp strategy re-launches the script, which can lead to deadlocks or loops.
    # ddp_spawn handles these loops correctly without crashing or hanging.
    if accelerator in ("gpu", "cuda") and isinstance(devices, int) and devices > 1:
        trainer_kwargs["strategy"] = "ddp_spawn"

    trainer = L.Trainer(**trainer_kwargs)
    return trainer, checkpoint_callback


def save_json(path: Path, payload) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def save_torch_model(model: LitGraphNN, run_dir: Path, runtime_config: dict) -> Path:
    model_dir = run_dir / "pytorch_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pt"
    torch.save(
        {
            "task": runtime_config["task"],
            "model_name": runtime_config["model_name"],
            "config": runtime_config,
            "model_state_dict": model.model.state_dict(),
        },
        model_path,
    )
    return model_path


def copy_checkpoint(source_path: str, destination_path: Path) -> None:
    if not source_path:
        raise RuntimeError("Training finished without a checkpoint path.")
    shutil.copy2(source_path, destination_path)


def sample_test_graphs(test_dataset, num_graphs: int, seed: int):
    sample_count = min(num_graphs, len(test_dataset))
    generator = torch.Generator().manual_seed(seed)
    sampled_indices = torch.randperm(len(test_dataset), generator=generator)[:sample_count].tolist()
    return sampled_indices


def compute_measurements(model, test_dataset, sampled_indices: list[int], device: torch.device):
    measurements = []
    model = model.to(device)
    model.eval()
    for graph_index in tqdm(sampled_indices, desc="Long-range measure"):
        graph = test_dataset[graph_index]
        if hasattr(graph, "to"):
            graph = graph.to(device)
        node_measures = measure_long_range_interactions(model, graph)
        measurements.append(
            {
                "graph_index": graph_index,
                "num_nodes": int(graph.num_nodes),
                "node_measures": [float(value) for value in node_measures],
            }
        )
    return measurements


def run_single_experiment(task: str, model_name: str, args: argparse.Namespace, summary_rows: list[dict]):
    runtime_config = build_runtime_config(task, model_name)
    model_kwargs = {
        key: value
        for key, value in runtime_config.items()
        if key not in {"task", "model_name", "node_level_task"}
    }
    run_dir = Path(args.output_dir) / task / model_name
    run_dir.mkdir(parents=True, exist_ok=True)

    data_train, data_val, data_test, num_feat, num_class, scaling_factor = build_dataset(
        task=task,
        config=runtime_config,
        data_root=args.data_root,
        constant_feature=args.constant_feature,
    )
    train_loader, val_loader, test_loader = create_loaders(
        data_train=data_train,
        data_val=data_val,
        data_test=data_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = LitGraphNN(
        input_dim=num_feat,
        output_dim=num_class,
        node_level_task=runtime_config["node_level_task"],
        scaling_factor=scaling_factor,
        task=task,
        **model_kwargs,
    )

    trainer, checkpoint_callback = make_trainer(
        run_dir=run_dir,
        max_epochs=args.max_epochs,
        patience=args.patience,
        accelerator=args.accelerator,
        devices=args.devices,
    )

    trainer.fit(model, train_loader, val_loader)

    best_checkpoint_path = checkpoint_callback.best_model_path
    if not best_checkpoint_path:
        raise RuntimeError(f"No best checkpoint was produced for {task}/{model_name}.")

    copy_checkpoint(best_checkpoint_path, run_dir / "best.ckpt")
    if checkpoint_callback.last_model_path:
        copy_checkpoint(checkpoint_callback.last_model_path, run_dir / "last.ckpt")

    device = trainer.strategy.root_device
    best_model = LitGraphNN.load_from_checkpoint(best_checkpoint_path, map_location="cpu")
    best_model.to(device)
    best_model.eval()

    model_pt_path = save_torch_model(best_model, run_dir, runtime_config)

    val_results = trainer.validate(best_model, val_loader, verbose=False)
    test_results = trainer.test(best_model, test_loader, verbose=False)

    sampled_indices = sample_test_graphs(data_test, args.num_test_graphs, args.seed)
    measurements = compute_measurements(best_model, data_test, sampled_indices, device)

    save_json(run_dir / "config.json", runtime_config)
    save_json(run_dir / "metrics.json", {"validation": val_results, "test": test_results})
    save_json(
        run_dir / "long_range_measures.json",
        {
            "task": task,
            "model_name": model_name,
            "sampled_test_graph_indices": sampled_indices,
            "measurements": measurements,
        },
    )

    summary_rows.append(
        {
            "task": task,
            "model_name": model_name,
            "best_checkpoint_path": str(Path(best_checkpoint_path).resolve()),
            "best_checkpoint_copy": str((run_dir / "best.ckpt").resolve()),
            "model_pt_path": str(model_pt_path.resolve()),
            "num_test_graphs": len(sampled_indices),
            "best_val_loss": float(val_results[0]["val_loss"]),
            "test_loss": float(test_results[0]["test_loss"]),
            "test_mae": float(test_results[0].get("test_mae", test_results[0]["test_loss"])),
        }
    )


def write_summary_csv(summary_rows: list[dict], output_dir: Path) -> None:
    if not summary_rows:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.csv"
    fieldnames = [
        "task",
        "model_name",
        "best_checkpoint_path",
        "best_checkpoint_copy",
        "model_pt_path",
        "num_test_graphs",
        "best_val_loss",
        "test_loss",
        "test_mae",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    torch.set_float32_matmul_precision("high")
    L.seed_everything(args.seed)

    # Validate GPU availability if using GPU with multiple devices
    if args.accelerator in ("gpu", "cuda") and args.devices > 1:
        num_gpus = torch.cuda.device_count()
        if num_gpus < args.devices:
            raise RuntimeError(
                f"Requested {args.devices} GPU(s) but only {num_gpus} available. "
                f"Set --devices {num_gpus} or lower, or use --accelerator cpu."
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    
    experiments = []
    for task in args.tasks:
        task_models = resolve_models(task, args.models)
        for model_name in task_models:
            experiments.append((task, model_name))

    if args.use_ray:
        import ray
        ray.init(num_cpus=args.num_cpus, num_gpus=args.num_gpus)

        @ray.remote(num_cpus=args.ray_cpus_per_task, num_gpus=args.ray_gpus_per_task)
        def run_remote_experiment(task_idx, model_idx, remote_args):
            import torch
            import lightning as L
            torch.set_float32_matmul_precision("high")
            L.seed_everything(remote_args.seed)
            local_summary = []
            print(f"\n=== Training {model_idx} on {task_idx} (Ray Worker) ===")
            run_single_experiment(task_idx, model_idx, remote_args, local_summary)
            return local_summary[0] if local_summary else None

        futures = []
        for task, model_name in experiments:
            futures.append(run_remote_experiment.remote(task, model_name, args))
            
        results = ray.get(futures)
        for r in results:
            if r is not None:
                summary_rows.append(r)
        
        ray.shutdown()
    else:
        for task, model_name in experiments:
            print(f"\n=== Training {model_name} on {task} ===")
            run_single_experiment(task, model_name, args, summary_rows)

    write_summary_csv(summary_rows, output_dir)
    print(f"\nSaved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()