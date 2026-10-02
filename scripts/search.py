import os
import sys
import re
sys.path.append('..')

import yaml
import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch
import pandas as pd
import argparse
from pathlib import Path


PROJECT_NAME = os.getenv("WANDB_PROJECT", "your-project")  # replace with your wandb project name or set WANDB_PROJECT
ENTITY_NAME = os.getenv("WANDB_ENTITY", "your-wandb-entity")  # replace with your wandb entity name or set WANDB_ENTITY
SEEDS = [43]


def create_data_loaders(task, config):
    """Create train, validation, and test data loaders."""
    sys.path.append('..')
    from utils import get_dataset, KHopTransform
    from torch_geometric.loader import DataLoader
    
    default_batch_size = 256 if config.get("conv_layer") == "GPSConv" or config.get("conv_layer") == 'GRIT' else (512 if not config.get("trip_transform", True) else 4096)
    batch_size = config.get("batch_size", default_batch_size)
    
    pre_transform = None
    if config.get("gnn_type") == "DRew_GCN":
        pre_transform = KHopTransform(k=config.get("k_hop", 1))

    
    data_root = config.get("data_root") or "./data"

    data_train, data_val, data_test, num_feat, num_class = get_dataset(
        root=data_root,
        task=task,
        trip_transform=config.get("trip_transform", True),
        khop=config.get("k_hop", None),
        pre_transform=pre_transform,
        k=config.get("k", 1),
    )

    scaling_factor = data_train.scaling_factor[task]
    if scaling_factor is None and task == "chem":
        scaling_factor = 1.0
    
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": 4,
        "pin_memory": True
    }
    
    train_loader = DataLoader(data_train, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(data_val, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(data_test, shuffle=False, **loader_kwargs)
    
    return train_loader, val_loader, test_loader, num_feat, num_class, scaling_factor


def create_model_and_trainer(config, num_feat, num_class, scaling_factor, task, logger_type="wandb", experiment_name=None):
    """Create the model and trainer with appropriate callbacks."""
    import lightning as L
    from lightning.pytorch.loggers import WandbLogger, CSVLogger
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from utils.litmodels import LitGraphNN
    import uuid
    
    if not experiment_name and logger_type != "wandb":
        import ray
        if ray.is_initialized():
            try:
                from ray.train import get_context
                experiment_name = get_context().get_trial_id()
            except Exception:
                try:
                    from ray.air import session
                    experiment_name = session.get_trial_id()
                except Exception:
                    pass
        if not experiment_name:
            experiment_name = uuid.uuid4().hex
    
    if logger_type == "wandb":
        logger_kwargs = {
            "log_model": True, # to log model checkpoints
            "project": PROJECT_NAME,
            "save_dir": f"./logs/wandb/{task}",
            "entity": ENTITY_NAME,
        }
        if experiment_name:
            logger_kwargs["name"] = experiment_name
            
        logger = WandbLogger(**logger_kwargs)
        # Fallback to wandb's randomly generated name if no explicit name was provided
        experiment_name = logger.experiment.name if hasattr(logger.experiment, 'name') and logger.experiment.name else experiment_name
    else:
        logger_kwargs = {"save_dir": f"./logs/csv/{task}", "name": "logs"}
        if experiment_name:
            logger_kwargs["version"] = experiment_name
            
        logger = CSVLogger(**logger_kwargs)
        experiment_name = f"version_{logger.version}" if not experiment_name else str(logger.version)
    
    model = LitGraphNN(
        input_dim=num_feat,
        output_dim=num_class,
        node_level_task=True if task not in ["diam", "energy"] else False,
        scaling_factor=scaling_factor or 1.0,
        edge_dim=2 if task in ['energy', 'charge'] else None,
        **config,
    )
    def sanitize(name):
        return re.sub(r'[^A-Za-z0-9_.-]', '_', str(name))

    safe_task = sanitize(task)
    safe_conv = sanitize(config.get('conv_layer', 'default'))
    safe_exp = sanitize(experiment_name)

    # checkpoint callback
    ckpt_callback = ModelCheckpoint(
        monitor="val_loss",
        dirpath=f"./checkpoints/{safe_task}/{safe_conv}/{safe_exp}/",
        save_top_k=1,
        filename="{epoch:02d}-{val_loss:.4f}",
        mode="min",
    )
    es_callback = EarlyStopping(
        monitor="val_loss",
        patience=50,
    )

    callbacks = [es_callback, ckpt_callback]
    
    trainer = L.Trainer(
        max_epochs=config.get("max_epochs", 500),
        accelerator="gpu",
        logger=logger,
        log_every_n_steps=50,
        callbacks=callbacks,
        enable_progress_bar=False,
        accumulate_grad_batches=config.get("accumulate_grad_batches", 1),
    )
    
    return model, trainer


def train_model_tune(config):
    """Training function compatible with Ray Tune"""
    import lightning as L
    import wandb
    import torch
    from ray.air import session
    
    #set matmul precision
    torch.set_float32_matmul_precision("high")

    L.seed_everything(SEEDS[0])
    
    logger_type = config.get("logger_type", "wandb")

    if logger_type == "wandb":
        wandb.init(
            project=PROJECT_NAME, config=config, reinit=True, entity=ENTITY_NAME
        )
    
    task = config["task"]
    
    # Create data loaders
    train_loader, val_loader, test_loader, num_feat, num_class, scaling_factor = create_data_loaders(task, config)
    
    # Create model and trainer
    model, trainer = create_model_and_trainer(config, num_feat, num_class, scaling_factor, task, logger_type)
    
    # Train model
    trainer.fit(model, train_loader, val_loader)
    
    # Get results
    val_results = trainer.validate(model, val_loader, ckpt_path="best")
    test_results = trainer.test(model, test_loader, ckpt_path="best")
    
    # Report to Ray Tune
    session.report({
        "val_loss": val_results[0]["val_loss"],
        "val_mae": val_results[0].get("val_mae", val_results[0]["val_loss"]),
        "test_loss": test_results[0]["test_loss"],
        "test_mae": test_results[0].get("test_mae", test_results[0]["test_loss"])
    })
    
    if logger_type == "wandb":
        wandb.finish()


def load_search_space(config_path):
    """Load YAML config and convert to Ray Tune search space."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    search_space = {}
    parameters = config.get("parameters", {}) or {}
    for param, values in parameters.items():
        if isinstance(values, dict):
            if "min" in values and "max" in values:
                if isinstance(values["min"], int) and isinstance(values["max"], int):
                    search_space[param] = tune.randint(values["min"], values["max"] + 1)
                else:
                    search_space[param] = tune.uniform(values["min"], values["max"])
            elif "values" in values:
                search_space[param] = tune.choice(values["values"])
            elif "value" in values:
                # Fixed (non-swept) parameter specified in W&B-style config.
                # Inject the constant directly into the Ray Tune search space
                # without wrapping it in a Tune distribution.
                search_space[param] = values["value"]
        elif isinstance(values, list):
            search_space[param] = tune.choice(values)
    
    # Infer run/display name from gnn_type and conv_layer only.
    gnn_param = parameters.get("gnn_type", {})
    conv_param = parameters.get("conv_layer", {})
    gnn_name = None
    conv_name = None
    if isinstance(gnn_param, dict):
        gnn_name = gnn_param.get("value")
        if gnn_name is None and isinstance(gnn_param.get("values"), list) and gnn_param["values"]:
            gnn_name = gnn_param["values"][0]
    if isinstance(conv_param, dict):
        conv_name = conv_param.get("value")
        if conv_name is None and isinstance(conv_param.get("values"), list) and conv_param["values"]:
            conv_name = conv_param["values"][0]
    model_name = f"{gnn_name}_{conv_name}" if gnn_name and conv_name else "model"

    # Keep support for optional top-level fixed gnn_type without affecting model_name logic.
    top_level_gnn_type = config.get("gnn_type")
    if top_level_gnn_type:
        search_space["gnn_type"] = top_level_gnn_type
    
    return search_space, model_name


def save_trial_results(trials, task, output_dir):
    """Save all trial results to CSV file."""
    csv_file = os.path.join(output_dir, f"search_{task}.csv")
    
    results = []
    for trial in trials:
        if not trial.last_result:
            continue
            
        # Combine config and results
        row_data = {**trial.config, **trial.last_result}
        row_data["trial_id"] = getattr(trial, 'trial_id', "")
        results.append(row_data)
    
    if not results:
        return
    
    df = pd.DataFrame(results)
    
    # Reorder columns for better readability
    priority_cols = ['conv_layer', 'gnn_type', 'val_mae', 'val_loss', 'test_mae', 'test_loss']
    other_cols = [col for col in df.columns if col not in priority_cols]
    column_order = [col for col in priority_cols if col in df.columns] + other_cols
    
    df = df[column_order]
    df.to_csv(csv_file, index=False)


def get_config_files(task, model_names=None):
    """Get YAML config files for a task, optionally filtered by model names."""
    config_dir = Path(f"../search-space/{task}")
    if not config_dir.exists():
        print(f"Warning: Config directory {config_dir} does not exist")
        return []
    
    yaml_files = list(config_dir.rglob("*.yaml"))
    
    if model_names:
        yaml_files = [f for f in yaml_files if f.stem in model_names]
        if not yaml_files:
            print(f"No config files found for models {model_names} in task {task}")
    
    return yaml_files


def create_scheduler_and_search_alg(args):
    """Create scheduler and search algorithm based on arguments."""
    scheduler = None
    if args.scheduler == "asha":
        scheduler = ASHAScheduler(
            time_attr="training_iteration",
            metric="val_loss",
            mode="min",
            max_t=1000,
            grace_period=50,
            reduction_factor=2,
        )
    
    search_alg = None
    if args.search_alg == "optuna":
        search_alg = OptunaSearch(metric="val_loss", mode="min")
    
    return scheduler, search_alg


def run_experiments_for_task(task, args, scheduler, search_alg):
    """Run all experiments for a single task."""
    config_files = get_config_files(task, args.models)
    if not config_files:
        print(f"No config files found for task {task}")
        return
    
    all_trials = []
    
    for config_file in config_files:
        search_space, gnn_type = load_search_space(config_file)
        print(f"Processing {gnn_type} for task {task}")

        # Add task and override parameters
        # Keep task from YAML when present (e.g., ecc-trip folder configs set task=ecc)
        if "task" not in search_space:
            search_space["task"] = task
        search_space["logger_type"] = args.logger
        search_space["max_epochs"] = args.max_epochs
        search_space["data_root"] = args.data_root

        
        # Run Ray Tune
        analysis = tune.run(
            train_model_tune,
            config=search_space,
            num_samples=args.n_samples,
            scheduler=scheduler,
            search_alg=search_alg,
            resources_per_trial={"cpu": 8, "gpu": 1.0},
            name=f"{task}_{gnn_type}",
            storage_path="/tmp/ray_results",
            verbose=1,
        )
        
        all_trials.extend(analysis.trials)
    
    # Save all results for this task
    save_trial_results(all_trials, task, args.output_dir)
    print(f"Saved {len(all_trials)} trials for task {task}")


def print_experiment_summary(tasks, output_dir):
    """Print summary of all experiments."""
    print("\nExperiment Summary:")
    for task in tasks:
        csv_file = os.path.join(output_dir, f"search_{task}.csv")
        if not os.path.exists(csv_file):
            continue
            
        df = pd.read_csv(csv_file)
        print(f"\nTask {task}:")
        print(f"  Total experiments: {len(df)}")
        
        if "gnn_type" in df.columns:
            print(f"  GNN types: {df['gnn_type'].unique()}")
        
        if "val_loss" in df.columns:
            valid_val_loss = df["val_loss"].dropna()
            if len(valid_val_loss) > 0:
                print(f"  Best validation loss: {valid_val_loss.min():.4f}")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=32, help="Number of random samples per configuration")
    parser.add_argument("--tasks", nargs="+", default=["diam", "sssp", "ecc"], help="Tasks to run experiments on")
    parser.add_argument("--output_dir", type=str, default="./results", help="Directory to save results CSV files")
    parser.add_argument("--num_cpus", type=int, default=None, help="Number of CPUs to use for Ray")
    parser.add_argument("--num_gpus", type=int, default=None, help="Number of GPUs to use for Ray")
    parser.add_argument("--models", nargs="+", default=None, help="Specific model names to test")
    parser.add_argument("--entity_name", type=str, default=ENTITY_NAME, help="Wandb entity name for logging")
    parser.add_argument("--scheduler", type=str, default="asha", choices=["asha", "none"], help="Scheduler to use")
    parser.add_argument("--search_alg", type=str, default="optuna", choices=["optuna", "random"], help="Search algorithm")
    parser.add_argument("--logger", type=str, default="csv", choices=["wandb", "csv"], help="Logger to use (wandb or csv)")
    parser.add_argument("--max_epochs", type=int, default=500, help="Maximum number of epochs for training")
    parser.add_argument("--data_root", type=str, default=None, help="Dataset root path. Defaults to <project_root>/data")
    
    args = parser.parse_args()
    
    return args


def main():
    args = parse_arguments()
    
    # Initialize Ray
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if args.data_root is None:
        args.data_root = os.path.abspath("./data")
    else:
        args.data_root = os.path.abspath(args.data_root)

    ray.init(
        num_cpus=args.num_cpus, 
        num_gpus=args.num_gpus,
        runtime_env={
            "working_dir": project_root,
            "excludes": ["data/", "checkpoints/", "logs/", ".git/", "__pycache__/", ".vscode/"]
        }
    )
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create scheduler and search algorithm
    scheduler, search_alg = create_scheduler_and_search_alg(args)
    
    # Run experiments for each task
    for task in args.tasks:
        print(f"Processing task: {task}")
        print(f"Using data root: {args.data_root}")
        run_experiments_for_task(task, args, scheduler, search_alg)
    
    # Print summary
    print_experiment_summary(args.tasks, args.output_dir)


if __name__ == "__main__":
    main()
    ray.shutdown()

