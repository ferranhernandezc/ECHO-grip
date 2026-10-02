import argparse
import yaml
import pandas as pd
import json
import sys
import os
import ray
import re
from pathlib import Path

# Ensure the parent directory is in the path
sys.path.append('..')

import itertools
import ast
from utils import safe_convert

@ray.remote(num_gpus=1)
def evaluate_group_with_gpu(current_idx, total_tasks, group, config):
    
    # Re-import locally for the spawned process to ensure clean PyTorch/CUDA states
    import torch
    import lightning as L
    import shutil
    from search import create_data_loaders, create_model_and_trainer
    
    print(f"\n[{current_idx}/{total_tasks}] Evaluating group: {group}")
    task = config.get("task")
    config["logger_type"] = "csv"
    
    # Prevent crashing from paths logged during HPC wandb runs when running locally/elsewhere
    if "data_root" in config:
        config["data_root"] = "./data"
        
    # Prevent duplicate argument injections from wandb config
    # LitGraphNN accepts certain explicit arguments in create_model_and_trainer.
    # If they are also inside config, it causes "multiple values for keyword argument"
    for param in ["input_dim", "output_dim", "node_level_task", "scaling_factor", "edge_dim"]:
        if param in config:
            del config[param]
    
    # Store the pre-existing best run's validation/test metric if available 
    # (extracted from the subset matching in the main process)
    prior_test_mse = config.get("test_mse")
    
    group_results = []
    
    # We add the existing best sweep result to our final seed evaluations
    if prior_test_mse is not None:
        group_results.append({
            "seed": "original_search_run",
            "test_mse": prior_test_mse
        })
    else:
        print("Warning: 'test_mse' not found in prior config for group")

    seeds = [43, 44, 45]
    for seed in seeds:
        print(f"\n--- Running seed {seed} for task {task} ---")
        torch.set_float32_matmul_precision("high")
        L.seed_everything(seed)
        
        # Setup environment
        train_loader, val_loader, test_loader, num_feat, num_class, scaling_factor = create_data_loaders(task, config)
        
        # When evaluating inside a multiprocess mapped pool, Lightning/PyTorch 
        # cannot spawn inner dataloader processes via 'num_workers > 0'
        train_loader.num_workers = 0
        val_loader.num_workers = 0
        test_loader.num_workers = 0
        
        # Create a unique, deterministic experiment name per (group, seed)
        # using the identifier from group and seed to avoid filesystem race conditions
        def sanitize_name(name):
            return re.sub(r'[^A-Za-z0-9_.-]', '_', str(name))
            
        identifying_name = f"{sanitize_name(task)}_{sanitize_name(config.get('gnn_type'))}_k{sanitize_name(config.get('k'))}"
        if config.get("conv_layer"):
            identifying_name += f"_{sanitize_name(config.get('conv_layer'))}"
        exp_name = f"{identifying_name}_seed_{seed}"
        
        model, trainer = create_model_and_trainer(config, num_feat, num_class, scaling_factor, task, logger_type="csv", experiment_name=exp_name)
        
        # Train & Test
        trainer.fit(model, train_loader, val_loader)
        test_res = trainer.test(model, test_loader, ckpt_path="best")
        
        if len(test_res) > 0:
            res = {"seed": seed}
            res.update(test_res[0])
            group_results.append(res)
            
            # Save the first model trained for this group
            if seed == 43:
                model_dir = "saved_models"
                os.makedirs(model_dir, exist_ok=True)
                saved_model_path = os.path.join(model_dir, f"{identifying_name}_best.ckpt")
                
                # PyTorch Lightning trainer.checkpoint_callback.best_model_path holds the best model path
                best_ckpt_path = trainer.checkpoint_callback.best_model_path
                if best_ckpt_path and os.path.exists(best_ckpt_path):
                    shutil.copy(best_ckpt_path, saved_model_path)
                    print(f"Saved best model checkpoint to: {saved_model_path}")
            
            # Clean up the original run's checkpoint directory to conserve disk space
            if hasattr(trainer, 'checkpoint_callback') and trainer.checkpoint_callback is not None:
                ckpt_dir = getattr(trainer.checkpoint_callback, 'dirpath', None)
                if ckpt_dir and os.path.exists(ckpt_dir):
                    try:
                        target_path = Path(ckpt_dir).resolve()
                        safe_base = Path.cwd().resolve()
                        if safe_base in target_path.parents and target_path != safe_base:
                            shutil.rmtree(target_path)
                        else:
                            print(f"Warning: Skipping deletion, path {target_path} is not securely within {safe_base}")
                    except Exception as e:
                        print(f"Warning: Failed to clean up checkpoint directory {ckpt_dir}: {e}")
        else:
            print(f"Warning: No test results returned for seed {seed}")

    # Average test_mse logic
    collected_mses = [res.get("test_mse") for res in group_results if res.get("test_mse") is not None]
    avg_test_mse = sum(collected_mses) / len(collected_mses) if collected_mses else None

    return {
        "group_filter": group,
        "best_config": config,
        "seed_results": group_results,
        "average_test_mse": avg_test_mse
    }

def run_evaluation(csv_file, yaml_file, output_file, num_gpus=4):
    # Load CSV and YAML parameters
    df = pd.read_csv(csv_file)
    
    # Process nested 'config' and 'summary' mapping them into separate columns
    def parse_nested_dict(val):
        if pd.isna(val):
            return {}
        if isinstance(val, dict):
            return val
        try:
            return ast.literal_eval(val) # For pandas stringified dicts
        except (ValueError, SyntaxError):
            try:
                import json
                return json.loads(val.replace("'", '"'))
            except Exception:
                return {}

    if 'config' in df.columns and 'summary' in df.columns:
        configs_df = pd.json_normalize(df['config'].apply(parse_nested_dict))
        summaries_df = pd.json_normalize(df['summary'].apply(parse_nested_dict))
        df = pd.concat([df.drop(['config', 'summary'], axis=1), configs_df, summaries_df], axis=1)

    with open(yaml_file, 'r') as f:
        yaml_content = yaml.safe_load(f)
        
    if isinstance(yaml_content, list):
        iterators = {}
        groups = yaml_content
    else:
        iterators = yaml_content.get("iterators", {})
        groups = yaml_content.get("groups", [])
        
    # Expecting groups to be a list of dictionaries
    if not isinstance(groups, list):
        groups = [groups]

    # Generate combinations from iterators
    keys = list(iterators.keys())
    values = [v if isinstance(v, list) else [v] for v in iterators.values()]
    combinations = list(itertools.product(*values)) if iterators else [()]

    tasks = []
    total_evals = len(combinations) * len(groups)
    eval_count = 0

    for combo in combinations:
        combo_dict = dict(zip(keys, combo))
        
        for base_group in groups:
            eval_count += 1
            group = {**base_group, **combo_dict}
            
            # Filter CSV based on the group
            subset = df.copy()
            for k, v in group.items():
                if k in subset.columns:
                    if isinstance(v, bool):
                        subset = subset[subset[k].astype(str).str.lower() == str(v).lower()]
                    elif isinstance(v, (int, float)):
                        subset = subset[pd.to_numeric(subset[k], errors='coerce') == v]
                    else:
                        subset = subset[subset[k].astype(str) == str(v)]
                else:
                    print(f"Warning: Column {k} not found in CSV.")
                
            if len(subset) == 0:
                print(f"[{eval_count}/{total_evals}] No matching rows found for group: {group}")
                continue
            
            # Determine the column to sort by
            subset_valid = None
            sort_col = None
            
            for col in ['val_loss', 'train_loss']:
                if col in subset.columns:
                    subset_temp = subset.copy()
                    subset_temp[col] = pd.to_numeric(subset_temp[col], errors='coerce')
                    subset_temp = subset_temp.dropna(subset=[col])
                    if len(subset_temp) > 0:
                        subset_valid = subset_temp
                        sort_col = col
                        break
            
            if subset_valid is None:
                print(f"[{eval_count}/{total_evals}] No valid 'val_loss' or 'train_loss' found (or all are NaN) for this group.")
                continue
                
            subset = subset_valid
            
            best_row = subset.sort_values(by=sort_col, ascending=True).iloc[0]
            config = best_row.to_dict()

            # Cleanup: remove NaN values and safely convert types to avoid breaking the model initialization
            config = {k: safe_convert(v) for k, v in config.items() if pd.notna(v)}
            
            # Ensure critical keys are present
            task = config.get("task")
            if task is None:
                print("Config is missing 'task'. Skipping.")
                continue
                
            tasks.append((group, config))

    print(f"\nFound {len(tasks)} valid configurations to test across {num_gpus} GPUs.")
    
    all_results = []
    if len(tasks) > 0:
        ray.init(num_gpus=num_gpus, ignore_reinit_error=True)
        try:
            futures = [evaluate_group_with_gpu.remote(i + 1, len(tasks), group, config) for i, (group, config) in enumerate(tasks)]
            all_results = ray.get(futures)
        finally:
            if ray.is_initialized():
                ray.shutdown()

    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if hasattr(obj, 'item'):
                return obj.item()
            if hasattr(obj, 'tolist'):
                return obj.tolist()
            return super(NumpyEncoder, self).default(obj)

    # Save the output
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=4, cls=NumpyEncoder)
        
    print(f"\nEvaluation complete. Results saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate top configurations from parameter groups.")
    parser.add_argument("--csv_file", type=str, required=True, help="Path to wandb logs CSV file.")
    parser.add_argument("--yaml_file", type=str, required=True, help="Path to YAML file specifying parameter groups to filter by.")
    parser.add_argument("--output_file", type=str, default="eval_results.json", help="Output JSON file for storing the results.")
    parser.add_argument("--num_gpus", type=int, default=4, help="Number of GPUs to parallelize the evaluation across.")
    
    args = parser.parse_args()
    
    run_evaluation(args.csv_file, args.yaml_file, args.output_file, args.num_gpus)