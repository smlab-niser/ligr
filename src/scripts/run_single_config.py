#!/usr/bin/env python3
"""
Run a single experiment configuration (used by parallel runner).
"""
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import argparse
import torch
from datetime import datetime
from src.utils import ExperimentRunner


def main():
    parser = argparse.ArgumentParser(description='Run single LIGR experiment configuration')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Dataset name')
    parser.add_argument('--model', type=str, required=True,
                       help='Model name')
    parser.add_argument('--rewiring', type=str, required=True,
                       help='Rewiring method')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device for computation')
    parser.add_argument('--num_runs', type=int, default=5,
                       help='Number of runs')
    parser.add_argument('--output_dir', type=str, default='./results',
                       help='Output directory for results')

    args = parser.parse_args()

    try:
        print(f"Starting experiment: {args.dataset}/{args.model}/{args.rewiring}")
        print(f"Device: {args.device}")
        print(f"Runs: {args.num_runs}")
        print("-" * 80)

        # Initialize experiment runner
        runner = ExperimentRunner(
            output_dir=args.output_dir,
            device=args.device,
            num_runs=args.num_runs,
            verbose=True
        )

        # Run experiment
        results_df = runner.run_full_experiment(
            datasets=[args.dataset],
            models=[args.model],
            rewiring_methods=[args.rewiring]
        )

        # Save results with unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"{args.output_dir}/results_{args.dataset}_{args.model}_{args.rewiring}_{timestamp}.csv"
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        results_df.to_csv(output_file, index=False)

        print("-" * 80)
        print(f"Completed: {args.dataset}/{args.model}/{args.rewiring}")
        print(f"Results saved to: {output_file}")

        # Print results
        print("\nResults:")
        print(results_df[['dataset', 'rewiring', 'model', 'accuracy_mean', 'accuracy_std']])

        sys.exit(0)

    except Exception as e:
        print(f"ERROR: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
