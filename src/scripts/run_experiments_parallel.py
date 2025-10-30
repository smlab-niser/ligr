#!/usr/bin/env python3
"""
Parallel experiment runner for LIGR - distributes work across multiple GPUs.

Usage:
    python src/scripts/run_experiments_parallel.py --mode full --gpus 0 1 2 3
    python src/scripts/run_experiments_parallel.py --mode full --datasets cora citeseer pubmed --gpus 0 1
"""
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import argparse
import torch
import subprocess
import time
import os
from itertools import product
import pandas as pd


def run_single_experiment(dataset, model, rewiring, gpu_id, num_runs, output_dir):
    """
    Run a single experiment configuration on a specific GPU.

    Args:
        dataset: Dataset name
        model: Model name
        rewiring: Rewiring method
        gpu_id: GPU device ID
        num_runs: Number of runs
        output_dir: Output directory

    Returns:
        subprocess.Popen object for the running process
    """
    # Create unique output file for this configuration
    exp_id = f"{dataset}_{model}_{rewiring}_gpu{gpu_id}"
    log_file = f"{output_dir}/logs/{exp_id}.log"

    # Ensure log directory exists
    Path(f"{output_dir}/logs").mkdir(parents=True, exist_ok=True)

    # Build command
    # Important: When using CUDA_VISIBLE_DEVICES, always use cuda:0
    # because it becomes the first (and only) visible device
    cmd = [
        "python", "src/scripts/run_single_config.py",
        "--dataset", dataset,
        "--model", model,
        "--rewiring", rewiring,
        "--device", "cuda:0",  # Always cuda:0 when using CUDA_VISIBLE_DEVICES
        "--num_runs", str(num_runs),
        "--output_dir", output_dir
    ]

    # Set environment variable for GPU visibility
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Run process
    with open(log_file, 'w') as f:
        process = subprocess.Popen(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            env=env
        )

    return process, exp_id, log_file


def main():
    parser = argparse.ArgumentParser(description='Run LIGR experiments in parallel across GPUs')
    parser.add_argument('--mode', type=str, default='full',
                       choices=['full', 'quick'],
                       help='Experiment mode')
    parser.add_argument('--datasets', type=str, nargs='+', default=None,
                       help='Datasets to use')
    parser.add_argument('--models', type=str, nargs='+', default=None,
                       help='Models to use')
    parser.add_argument('--rewiring', type=str, nargs='+', default=None,
                       help='Rewiring methods to use')
    parser.add_argument('--gpus', type=int, nargs='+', default=[0, 1, 2, 3],
                       help='GPU IDs to use (default: 0 1 2 3)')
    parser.add_argument('--jobs_per_gpu', type=int, default=2,
                       help='Number of jobs to run per GPU simultaneously (default: 2)')
    parser.add_argument('--num_runs', type=int, default=5,
                       help='Number of runs per experiment')
    parser.add_argument('--output_dir', type=str, default='./results',
                       help='Output directory for results')

    args = parser.parse_args()

    # Default configurations
    if args.mode == 'full':
        datasets = args.datasets or ['cora', 'citeseer', 'pubmed', 'texas', 'wisconsin',
                                      'cornell', 'chameleon', 'squirrel', 'actor']
        models = args.models or ['gcn', 'sage', 'gat']
        rewiring_methods = args.rewiring or ['none', 'ligr', 'refine', 'dhgr', 'homophily']
    else:  # quick mode
        datasets = args.datasets or ['cora']
        models = args.models or ['gcn']
        rewiring_methods = args.rewiring or ['none', 'ligr', 'homophily']

    print("="*80)
    print("LIGR: Parallel Experiments Across Multiple GPUs")
    print("="*80)
    print(f"Mode: {args.mode}")
    print(f"GPUs: {args.gpus}")
    print(f"Jobs per GPU: {args.jobs_per_gpu}")
    print(f"Total parallel jobs: {len(args.gpus) * args.jobs_per_gpu}")
    print(f"Datasets: {datasets}")
    print(f"Models: {models}")
    print(f"Rewiring methods: {rewiring_methods}")
    print(f"Runs per config: {args.num_runs}")
    print("="*80)

    # Create all experiment configurations
    all_configs = list(product(datasets, models, rewiring_methods))
    total_configs = len(all_configs)

    print(f"\nTotal configurations to run: {total_configs}")
    print(f"Parallel workers: {len(args.gpus)} GPUs × {args.jobs_per_gpu} jobs/GPU = {len(args.gpus) * args.jobs_per_gpu} parallel jobs")
    print(f"Expected speedup: ~{len(args.gpus) * args.jobs_per_gpu}x")
    print()

    # Job queue
    job_queue = all_configs.copy()
    # running_jobs now maps (gpu_id, slot) -> (process, exp_id, log_file, config)
    # Each GPU can run multiple jobs in different "slots"
    running_jobs = {}
    completed_jobs = []
    failed_jobs = []

    # Start time
    start_time = time.time()

    # Main scheduling loop
    while job_queue or running_jobs:
        # Check for free slots on each GPU and start new jobs
        for gpu_id in args.gpus:
            for slot in range(args.jobs_per_gpu):
                job_key = (gpu_id, slot)
                
                # If this slot is free and we have jobs to run
                if job_key not in running_jobs and job_queue:
                    # Get next job
                    dataset, model, rewiring = job_queue.pop(0)

                    # Start job
                    print(f"[GPU {gpu_id}:{slot}] Starting: {dataset}/{model}/{rewiring}")
                    process, exp_id, log_file = run_single_experiment(
                        dataset, model, rewiring, gpu_id, args.num_runs, args.output_dir
                    )
                    running_jobs[job_key] = (process, exp_id, log_file, (dataset, model, rewiring))

        # Check for completed jobs
        for job_key in list(running_jobs.keys()):
            gpu_id, slot = job_key
            process, exp_id, log_file, config = running_jobs[job_key]

            # Check if process finished
            retcode = process.poll()
            if retcode is not None:
                dataset, model, rewiring = config

                if retcode == 0:
                    print(f"[GPU {gpu_id}:{slot}] ✓ Completed: {dataset}/{model}/{rewiring}")
                    completed_jobs.append(config)
                else:
                    print(f"[GPU {gpu_id}:{slot}] ✗ Failed: {dataset}/{model}/{rewiring} (see {log_file})")
                    failed_jobs.append(config)

                # Remove from running jobs
                del running_jobs[job_key]

                # Print progress
                done = len(completed_jobs) + len(failed_jobs)
                print(f"Progress: {done}/{total_configs} ({done/total_configs*100:.1f}%) | "
                      f"Running: {len(running_jobs)} | "
                      f"Queue: {len(job_queue)} | "
                      f"Failed: {len(failed_jobs)}")
                print()

        # Sleep briefly to avoid busy waiting
        time.sleep(2)

    # Done
    elapsed = time.time() - start_time

    print("="*80)
    print("All experiments completed!")
    print("="*80)
    print(f"Total time: {elapsed/3600:.2f} hours ({elapsed/60:.1f} minutes)")
    print(f"Completed: {len(completed_jobs)}/{total_configs}")
    print(f"Failed: {len(failed_jobs)}/{total_configs}")

    if failed_jobs:
        print("\nFailed configurations:")
        for dataset, model, rewiring in failed_jobs:
            print(f"  - {dataset}/{model}/{rewiring}")

    print("\nCombining results...")

    # Combine all result files
    result_files = list(Path(args.output_dir).glob("results_*.csv"))
    if result_files:
        dfs = [pd.read_csv(f) for f in result_files]
        combined_df = pd.concat(dfs, ignore_index=True)

        # Save combined results
        output_file = f"{args.output_dir}/combined_results.csv"
        combined_df.to_csv(output_file, index=False)
        print(f"Combined results saved to: {output_file}")

        # Print summary
        print("\n" + "="*80)
        print("Summary Statistics:")
        print("="*80)
        summary = combined_df.groupby('rewiring')['accuracy_mean'].agg(['mean', 'std', 'count'])
        print(summary)

    print("\n" + "="*80)
    print(f"All results saved to: {args.output_dir}")
    print("="*80)


if __name__ == '__main__':
    main()
