#!/usr/bin/env python3
"""
Main script to run LIGR experiments.

Usage:
    python src/scripts/run_experiments.py --mode full          # Run full experiments
    python src/scripts/run_experiments.py --mode ablation      # Run ablation studies
    python src/scripts/run_experiments.py --mode dynamics      # Track LI dynamics during rewiring
    python src/scripts/run_experiments.py --mode quick         # Quick test on one dataset
"""
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import argparse
import torch
from src.utils import ExperimentRunner, generate_all_figures, plot_li_dynamics
import json


def main():
    parser = argparse.ArgumentParser(description='Run LIGR experiments')
    parser.add_argument('--mode', type=str, default='quick',
                       choices=['full', 'ablation', 'dynamics', 'quick', 'class_sensitivity', 'extended_ablation'],
                       help='Experiment mode')
    parser.add_argument('--datasets', type=str, nargs='+', default=None,
                       help='Datasets to use (default: all)')
    parser.add_argument('--models', type=str, nargs='+', default=None,
                       help='Models to use (default: gcn, sage, gat)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device for computation')
    parser.add_argument('--num_runs', type=int, default=5,
                       help='Number of runs per experiment')
    parser.add_argument('--output_dir', type=str, default='./results',
                       help='Output directory for results')

    args = parser.parse_args()

    print("="*80)
    print("LIGR: Label Informativeness-Guided Rewiring Experiments")
    print("="*80)
    print(f"Mode: {args.mode}")
    print(f"Device: {args.device}")
    print(f"Number of runs: {args.num_runs}")
    print("="*80)

    # Initialize experiment runner
    runner = ExperimentRunner(
        output_dir=args.output_dir,
        device=args.device,
        num_runs=args.num_runs,
        verbose=True
    )

    if args.mode == 'quick':
        # Quick test on one dataset
        datasets = args.datasets if args.datasets else ['cora']
        models = args.models if args.models else ['gcn']
        rewiring_methods = ['none', 'ligr', 'homophily']

        print(f"\nRunning quick test on {datasets[0].upper()} dataset...")

        results_df = runner.run_full_experiment(
            datasets=datasets,
            models=models,
            rewiring_methods=rewiring_methods
        )

        print("\n" + "="*80)
        print("Quick Test Results:")
        print("="*80)
        print(results_df[['dataset', 'rewiring', 'model', 'accuracy_mean', 'accuracy_std']])

    elif args.mode == 'ablation':
        # Run ablation studies on both heterophilous and homophilous datasets
        print("\nRunning ablation studies...")

        # Datasets for ablation: Squirrel (heterophilous) and Cora (homophilous)
        ablation_datasets = ['squirrel', 'cora']

        all_ablation_results = {}

        for dataset_name in ablation_datasets:
            print(f"\n{'='*80}")
            print(f"Running ablations on {dataset_name.upper()}")
            print(f"{'='*80}")

            ablation_results = runner.run_ablation_study(
                dataset_name=dataset_name,
                model_name='gcn'
            )

            all_ablation_results[dataset_name] = ablation_results

        # Generate ablation figures
        from src.utils.visualization import (
            plot_budget_ablation,
            plot_threshold_ablation,
            plot_operation_comparison
        )

        print("\nGenerating ablation figures...")

        # Generate figures for each dataset
        for dataset_name in ablation_datasets:
            ablation_results = all_ablation_results[dataset_name]

            print(f"\nGenerating figures for {dataset_name.upper()}...")
            plot_budget_ablation(ablation_results['budget_ablation'],
                               f'{args.output_dir}/budget_ablation_{dataset_name}.png')
            plot_threshold_ablation(ablation_results['threshold_ablation'],
                                  f'{args.output_dir}/threshold_ablation_{dataset_name}.png')
            plot_operation_comparison(ablation_results['operation_ablation'],
                                    f'{args.output_dir}/operation_comparison_{dataset_name}.png')

            # Generate correlation analysis figure
            if 'correlation_ablation' in ablation_results:
                from src.utils.visualization import plot_correlation_analysis
                plot_correlation_analysis(ablation_results['correlation_ablation'],
                                        f'{args.output_dir}/correlation_analysis_{dataset_name}.png')

        print(f"\n{'='*80}")
        print("Ablation Summary")
        print(f"{'='*80}")
        print(f"Datasets tested: {', '.join([d.upper() for d in ablation_datasets])}")
        print(f"Ablation studies per dataset: 4 (budget, threshold, operation, correlation)")
        print(f"Total experiments: {len(ablation_datasets)} datasets × 22 configs")
        print(f"Results saved to: {args.output_dir}")
        print(f"{'='*80}")

    elif args.mode == 'dynamics':
        # Track rewiring dynamics
        print("\nTracking rewiring dynamics (LI and accuracy evolution)...")
        print("This implements Figure \\ref{fig:li_dynamics} from the paper.")

        # Get dataset and model (use defaults or from args)
        dataset = args.datasets[0] if args.datasets else 'squirrel'
        model = args.models[0] if args.models else 'gcn'

        dynamics = runner.track_rewiring_dynamics(
            dataset_name=dataset,
            model_name=model,
            budget_ratio=0.15
        )

        # Generate dynamics plot
        print("\nGenerating dynamics figure...")
        plot_li_dynamics(dynamics, f'{args.output_dir}/li_dynamics.png')

        # Print summary
        print("\n" + "="*80)
        print("Dynamics Tracking Summary:")
        print("="*80)
        print(f"Dataset: {dynamics['dataset'].upper()}")
        print(f"Model: {dynamics['model'].upper()}")
        print(f"Iterations: {len(dynamics['iterations'])}")
        print(f"Initial LI: {dynamics['initial_li']:.4f}")
        print(f"Final LI: {dynamics['final_li']:.4f}")
        print(f"LI Improvement: {dynamics['final_li'] - dynamics['initial_li']:.4f}")

        if len(dynamics['accuracy']) > 0:
            print(f"Initial Accuracy: {dynamics['initial_accuracy']:.4f}")
            print(f"Final Accuracy: {dynamics['accuracy'][-1]:.4f}")
            print(f"Accuracy Improvement: {dynamics['accuracy'][-1] - dynamics['initial_accuracy']:.4f}")

        print(f"Edges Added: {dynamics['edges_added']}")
        print(f"Edges Deleted: {dynamics['edges_deleted']}")
        print("="*80)

    elif args.mode == 'full':
        # Run full experiments
        print("\nRunning full experiments...")
        print("This may take several hours depending on your hardware.")

        results_df = runner.run_full_experiment(
            datasets=args.datasets,
            models=args.models
        )

        print("\n" + "="*80)
        print("Full Experiment Summary:")
        print("="*80)

        # Print summary statistics
        summary = results_df.groupby('rewiring')['accuracy_mean'].agg(['mean', 'std'])
        print("\nAverage accuracy across all datasets and models:")
        print(summary)

        # Generate all figures
        print("\nGenerating figures...")
        generate_all_figures(results_df, output_dir=f'{args.output_dir}/figures')

        print("\n" + "="*80)
        print("Experiments completed successfully!")
        print(f"Results saved to: {args.output_dir}")
        print("="*80)

    elif args.mode == 'class_sensitivity':
        # Run class sensitivity study
        print("\nRunning class sensitivity study...")
        print("Testing LIGR across different numbers of classes (3, 5, 7)")

        model = args.models[0] if args.models else 'gcn'

        results = runner.run_class_sensitivity_study(model_name=model)

        # Generate figure
        from src.utils.visualization import plot_class_sensitivity
        print("\nGenerating class sensitivity figure...")
        plot_class_sensitivity(results['class_sensitivity'],
                             f'{args.output_dir}/class_sensitivity.png')

        print("\n" + "="*80)
        print("Class Sensitivity Study Summary:")
        print("="*80)
        print(f"Model: {model.upper()}")
        print(f"Datasets tested: Pubmed (3 classes), Actor (5 classes), Cora (7 classes)")
        print(f"Results saved to: {args.output_dir}")
        print("="*80)

    elif args.mode == 'extended_ablation':
        # Run all extended ablation studies
        print("\nRunning extended ablation studies...")
        print("This includes all ablations: budget, threshold, operation, correlation, and class sensitivity")

        # Datasets for ablation: Squirrel (heterophilous) and Cora (homophilous)
        ablation_datasets = ['squirrel', 'cora']

        all_ablation_results = {}

        # Standard ablations on both datasets
        for dataset_name in ablation_datasets:
            print(f"\n{'='*80}")
            print(f"Running ablations on {dataset_name.upper()}")
            print(f"{'='*80}")

            ablation_results = runner.run_ablation_study(
                dataset_name=dataset_name,
                model_name='gcn'
            )

            all_ablation_results[dataset_name] = ablation_results

        # Class sensitivity study
        print(f"\n{'='*80}")
        print("Running class sensitivity study")
        print(f"{'='*80}")

        class_results = runner.run_class_sensitivity_study(model_name='gcn')

        # Generate all figures
        from src.utils.visualization import (
            plot_budget_ablation,
            plot_threshold_ablation,
            plot_operation_comparison,
            plot_correlation_analysis,
            plot_class_sensitivity
        )

        print("\nGenerating all ablation figures...")

        # Figures for each dataset
        for dataset_name in ablation_datasets:
            ablation_results = all_ablation_results[dataset_name]

            print(f"\nGenerating figures for {dataset_name.upper()}...")
            plot_budget_ablation(ablation_results['budget_ablation'],
                               f'{args.output_dir}/budget_ablation_{dataset_name}.png')
            plot_threshold_ablation(ablation_results['threshold_ablation'],
                                  f'{args.output_dir}/threshold_ablation_{dataset_name}.png')
            plot_operation_comparison(ablation_results['operation_ablation'],
                                    f'{args.output_dir}/operation_comparison_{dataset_name}.png')
            plot_correlation_analysis(ablation_results['correlation_ablation'],
                                    f'{args.output_dir}/correlation_analysis_{dataset_name}.png')

        # Class sensitivity figure
        plot_class_sensitivity(class_results['class_sensitivity'],
                             f'{args.output_dir}/class_sensitivity.png')

        print(f"\n{'='*80}")
        print("Extended Ablation Summary")
        print(f"{'='*80}")
        print(f"Datasets tested: {', '.join([d.upper() for d in ablation_datasets])} + class sensitivity")
        print(f"Ablation studies: 4 per dataset + 1 class sensitivity = 9 total")
        print(f"Total configurations: ~50 configs")
        print(f"Results saved to: {args.output_dir}")
        print(f"{'='*80}")


if __name__ == '__main__':
    main()
