"""
Experiment runner for comparing rewiring methods.
"""
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import time
import os
import json
from tqdm import tqdm

from ..datasets import DatasetLoader, get_all_datasets, compute_dataset_statistics
from ..models import create_model, train_and_evaluate
from ..rewiring import LIGR, REFine, DHGR, HomophilyMaximization
from ..rewiring import compute_label_informativeness, compute_homophily


class ExperimentRunner:
    """
    Runs comprehensive experiments comparing rewiring methods.
    """

    def __init__(self, output_dir: str = './results', device: str = 'cpu',
                 num_runs: int = 5, verbose: bool = True):
        """
        Initialize experiment runner.

        Args:
            output_dir: Directory for saving results
            device: Device for computation
            num_runs: Number of runs per experiment
            verbose: Print progress
        """
        self.output_dir = output_dir
        self.device = device
        self.num_runs = num_runs
        self.verbose = verbose

        os.makedirs(output_dir, exist_ok=True)

        # Initialize dataset loader
        self.loader = DatasetLoader()

    def run_full_experiment(self, datasets: List[str] = None,
                           models: List[str] = None,
                           rewiring_methods: List[str] = None) -> pd.DataFrame:
        """
        Run complete experiment across all datasets, models, and rewiring methods.

        Args:
            datasets: List of dataset names (None = all)
            models: List of model names (None = ['gcn', 'sage', 'gat'])
            rewiring_methods: List of rewiring methods (None = all)

        Returns:
            DataFrame with all results
        """
        if datasets is None:
            datasets = get_all_datasets()

        if models is None:
            models = ['gcn', 'sage', 'gat']

        if rewiring_methods is None:
            rewiring_methods = ['none', 'ligr', 'refine', 'dhgr', 'homophily']

        all_results = []

        for dataset_name in datasets:
            if self.verbose:
                print(f"\n{'='*80}")
                print(f"Dataset: {dataset_name.upper()}")
                print(f"{'='*80}")

            # Load dataset
            data, info = self.loader.load(dataset_name)
            info = compute_dataset_statistics(data, info)

            if self.verbose:
                print(f"Nodes: {info['num_nodes']}, Edges: {info['num_edges']}, "
                      f"Homophily: {info['homophily']:.4f}, LI: {info['label_informativeness']:.4f}")

            # Run experiments for each rewiring method
            for rewiring_method in rewiring_methods:
                if self.verbose:
                    print(f"\n  Rewiring: {rewiring_method.upper()}")

                # Apply rewiring
                rewired_data, rewiring_time = self._apply_rewiring(
                    data, rewiring_method, info
                )

                # Compute post-rewiring statistics
                post_homophily = compute_homophily(rewired_data.edge_index,
                                                   rewired_data.y)
                post_li = compute_label_informativeness(rewired_data.edge_index,
                                                       rewired_data.y,
                                                       info['num_classes'])

                # Train and evaluate models
                for model_name in models:
                    if self.verbose:
                        print(f"    Model: {model_name.upper()}")

                    results = self._train_model(rewired_data, model_name, info)

                    # Store results
                    result_dict = {
                        'dataset': dataset_name,
                        'rewiring': rewiring_method,
                        'model': model_name,
                        'accuracy_mean': results['mean']['accuracy'],
                        'accuracy_std': results['std']['accuracy'],
                        'f1_micro_mean': results['mean']['f1_micro'],
                        'f1_micro_std': results['std']['f1_micro'],
                        'f1_macro_mean': results['mean']['f1_macro'],
                        'f1_macro_std': results['std']['f1_macro'],
                        'homophily_before': info['homophily'],
                        'homophily_after': post_homophily,
                        'li_before': info['label_informativeness'],
                        'li_after': post_li,
                        'rewiring_time': rewiring_time,
                        'num_edges_before': info['num_edges'],
                        'num_edges_after': rewired_data.edge_index.shape[1] // 2
                    }

                    all_results.append(result_dict)

                    if self.verbose:
                        print(f"      Accuracy: {results['mean']['accuracy']:.4f} ± "
                              f"{results['std']['accuracy']:.4f}")

        # Create DataFrame
        results_df = pd.DataFrame(all_results)

        # Save results
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results_path = os.path.join(self.output_dir, f'results_{timestamp}.csv')
        results_df.to_csv(results_path, index=False)

        if self.verbose:
            print(f"\nResults saved to: {results_path}")

        return results_df

    def _apply_rewiring(self, data, method: str, info: Dict) -> Tuple:
        """
        Apply rewiring method to data.

        Args:
            data: PyG Data object
            method: Rewiring method name
            info: Dataset info

        Returns:
            Tuple of (rewired_data, rewiring_time)
        """
        rewired_data = data.clone()
        start_time = time.time()

        if method == 'none':
            # No rewiring
            pass

        elif method == 'ligr':
            # Use regular LIGR for best accuracy (slower but exact)
            # Note: IncrementalLIGR is 100x faster but may make suboptimal choices on large graphs
            rewirer = LIGR(threshold=1.31, budget_ratio=0.15,
                          add_edges=True, delete_edges=True,
                          device=self.device, verbose=self.verbose)
            rewired_edge_index = rewirer.rewire(
                data.edge_index, data.y, data.num_nodes, info['num_classes']
            )
            rewired_data.edge_index = rewired_edge_index

        elif method == 'incremental_ligr':
            # Use IncrementalLIGR for speed (100-1000x faster)
            from ..rewiring import IncrementalLIGR
            rewirer = IncrementalLIGR(threshold=1.31, budget_ratio=0.15,
                                     add_edges=True, delete_edges=True,
                                     device=self.device, verbose=self.verbose)
            rewired_edge_index = rewirer.rewire(
                data.edge_index, data.y, data.num_nodes, info['num_classes']
            )
            rewired_data.edge_index = rewired_edge_index

        elif method == 'refine':
            rewirer = REFine(budget_ratio=0.15, diffusion_steps=3,
                           device=self.device, verbose=False)
            rewired_edge_index = rewirer.rewire(
                data.edge_index, data.y, data.num_nodes
            )
            rewired_data.edge_index = rewired_edge_index

        elif method == 'dhgr':
            rewirer = DHGR(budget_ratio=0.15, k_hop=2,
                         device=self.device, verbose=False)
            rewired_edge_index = rewirer.rewire(
                data.edge_index, data.y, data.num_nodes
            )
            rewired_data.edge_index = rewired_edge_index

        elif method == 'homophily':
            rewirer = HomophilyMaximization(budget_ratio=0.15,
                                          add_edges=True, delete_edges=False,
                                          device=self.device, verbose=False)
            rewired_edge_index = rewirer.rewire(
                data.edge_index, data.y, data.num_nodes
            )
            rewired_data.edge_index = rewired_edge_index

        else:
            raise ValueError(f"Unknown rewiring method: {method}")

        rewiring_time = time.time() - start_time

        return rewired_data, rewiring_time

    def _train_model(self, data, model_name: str, info: Dict) -> Dict:
        """
        Train and evaluate model.

        Args:
            data: PyG Data object
            model_name: Model name
            info: Dataset info

        Returns:
            Dictionary with mean and std metrics
        """
        # Create model
        model = create_model(
            model_name,
            in_channels=info['num_features'],
            hidden_channels=64,
            out_channels=info['num_classes'],
            num_layers=2,
            dropout=0.5
        )

        # Train and evaluate
        mean_metrics, std_metrics = train_and_evaluate(
            model, data,
            device=self.device,
            epochs=200,
            lr=0.01,
            weight_decay=5e-4,
            num_runs=self.num_runs,
            verbose=False
        )

        return {'mean': mean_metrics, 'std': std_metrics}

    def run_ablation_study(self, dataset_name: str = 'squirrel',
                          model_name: str = 'gcn') -> Dict:
        """
        Run ablation studies:
        1. Varying budget
        2. Varying threshold
        3. Add-only vs Delete-only vs Both
        4. LI vs Accuracy correlation

        Args:
            dataset_name: Dataset to use
            model_name: Model to use

        Returns:
            Dictionary with ablation results
        """
        if self.verbose:
            print(f"\nRunning Ablation Studies on {dataset_name} with {model_name}")

        # Load dataset
        data, info = self.loader.load(dataset_name)
        info = compute_dataset_statistics(data, info)

        results = {}

        # 1. Budget ablation
        if self.verbose:
            print("\n1. Budget Ablation")

        budget_results = []
        budgets = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.75]

        for i, budget in enumerate(budgets, 1):
            if self.verbose:
                print(f"\n  [{i}/{len(budgets)}] Testing budget={budget:.2f}")
            # Use optimized regular LIGR for exact optimal rewiring decisions
            rewirer = LIGR(budget_ratio=budget, threshold=1.31, add_edges=True, delete_edges=True,
                          device=self.device, verbose=self.verbose)
            rewired_edge_index = rewirer.rewire(
                data.edge_index, data.y, data.num_nodes, info['num_classes']
            )

            rewired_data = data.clone()
            rewired_data.edge_index = rewired_edge_index

            if self.verbose:
                print(f"  Training {model_name.upper()} (budget={budget:.2f})...")
            model_results = self._train_model(rewired_data, model_name, info)

            budget_results.append({
                'budget': budget,
                'accuracy': model_results['mean']['accuracy'],
                'li': compute_label_informativeness(rewired_edge_index, data.y,
                                                    info['num_classes'])
            })

            if self.verbose:
                print(f"  ✓ Budget {budget:.2f}: Acc={model_results['mean']['accuracy']:.4f}")

        results['budget_ablation'] = budget_results

        # 2. Threshold ablation
        if self.verbose:
            print("\n2. Threshold Ablation")

        threshold_results = []
        thresholds = [1.1, 1.2, 1.31, 1.4, 1.5]

        for i, threshold in enumerate(thresholds, 1):
            if self.verbose:
                print(f"\n  [{i}/{len(thresholds)}] Testing threshold={threshold:.2f}")
            # Use optimized regular LIGR for exact optimal rewiring decisions
            rewirer = LIGR(threshold=threshold, budget_ratio=0.15, add_edges=True, delete_edges=True,
                          device=self.device, verbose=self.verbose)
            rewired_edge_index = rewirer.rewire(
                data.edge_index, data.y, data.num_nodes, info['num_classes']
            )

            rewired_data = data.clone()
            rewired_data.edge_index = rewired_edge_index

            if self.verbose:
                print(f"  Training {model_name.upper()} (threshold={threshold:.2f})...")
            model_results = self._train_model(rewired_data, model_name, info)

            threshold_results.append({
                'threshold': threshold,
                'accuracy': model_results['mean']['accuracy']
            })

            if self.verbose:
                print(f"  ✓ Threshold {threshold:.2f}: Acc={model_results['mean']['accuracy']:.4f}")

        results['threshold_ablation'] = threshold_results

        # 3. Operation ablation (add vs delete vs both)
        if self.verbose:
            print("\n3. Operation Ablation")

        operation_results = []
        operations = [
            ('add_only', True, False),
            ('delete_only', False, True),
            ('both', True, True)
        ]

        for i, (op_name, add, delete) in enumerate(operations, 1):
            if self.verbose:
                print(f"\n  [{i}/{len(operations)}] Testing operation={op_name}")
            # Use optimized regular LIGR for exact optimal rewiring decisions
            rewirer = LIGR(threshold=1.31, budget_ratio=0.15, add_edges=add, delete_edges=delete,
                          device=self.device, verbose=self.verbose)
            rewired_edge_index = rewirer.rewire(
                data.edge_index, data.y, data.num_nodes, info['num_classes']
            )

            rewired_data = data.clone()
            rewired_data.edge_index = rewired_edge_index

            if self.verbose:
                print(f"  Training {model_name.upper()} ({op_name})...")
            model_results = self._train_model(rewired_data, model_name, info)

            operation_results.append({
                'operation': op_name,
                'accuracy': model_results['mean']['accuracy']
            })

            if self.verbose:
                print(f"  ✓ {op_name}: Acc={model_results['mean']['accuracy']:.4f}")

        results['operation_ablation'] = operation_results

        # 4. LI vs Accuracy Correlation
        if self.verbose:
            print("\n4. LI vs Accuracy Correlation")

        correlation_results = []
        # Test multiple budgets to see how LI correlates with accuracy
        test_budgets = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

        for i, budget in enumerate(test_budgets, 1):
            if self.verbose:
                print(f"\n  [{i}/{len(test_budgets)}] Testing budget={budget:.2f}")

            # Use optimized regular LIGR for exact optimal rewiring decisions
            rewirer = LIGR(threshold=1.31, budget_ratio=budget, add_edges=True, delete_edges=True,
                          device=self.device, verbose=False)
            rewired_edge_index = rewirer.rewire(
                data.edge_index, data.y, data.num_nodes, info['num_classes']
            )

            rewired_data = data.clone()
            rewired_data.edge_index = rewired_edge_index

            # Compute metrics
            li_after = compute_label_informativeness(rewired_edge_index, data.y, info['num_classes'])
            homophily_after = compute_homophily(rewired_edge_index, data.y)

            if self.verbose:
                print(f"  Training {model_name.upper()} (budget={budget:.2f})...")
            model_results = self._train_model(rewired_data, model_name, info)

            correlation_results.append({
                'budget': budget,
                'accuracy': model_results['mean']['accuracy'],
                'li': li_after,
                'homophily': homophily_after
            })

            if self.verbose:
                print(f"  ✓ Budget {budget:.2f}: Acc={model_results['mean']['accuracy']:.4f}, LI={li_after:.4f}, H={homophily_after:.4f}")

        results['correlation_ablation'] = correlation_results

        # Save ablation results
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        ablation_path = os.path.join(self.output_dir, f'ablation_{dataset_name}_{timestamp}.json')
        with open(ablation_path, 'w') as f:
            json.dump(results, f, indent=2)

        if self.verbose:
            print(f"\nAblation results saved to: {ablation_path}")

        return results

    def track_rewiring_dynamics(self, dataset_name: str = 'squirrel',
                               model_name: str = 'gcn',
                               budget_ratio: float = 0.15) -> Dict:
        """
        Track LI and accuracy dynamics during LIGR rewiring iterations.

        This implements the analysis shown in Figure \ref{fig:li_dynamics} from the paper,
        tracking how both LI and test accuracy evolve as edges are added.

        Args:
            dataset_name: Dataset to use (default: squirrel)
            model_name: GNN model to use (default: gcn)
            budget_ratio: Rewiring budget (default: 0.15)

        Returns:
            Dictionary with dynamics tracking data
        """
        if self.verbose:
            print(f"\nTracking Rewiring Dynamics on {dataset_name} with {model_name}")
            print(f"Budget: {budget_ratio * 100:.0f}% of edges")

        # Load dataset
        data, info = self.loader.load(dataset_name)
        info = compute_dataset_statistics(data, info)
        data = data.to(self.device)

        if self.verbose:
            print(f"Dataset: {info['num_nodes']} nodes, {info['num_edges']} edges")
            print(f"Initial LI: {info['label_informativeness']:.4f}")
            print(f"Initial Homophily: {info['homophily']:.4f}")

        # Create and train initial model
        if self.verbose:
            print(f"\nTraining initial {model_name.upper()} model...")

        model = create_model(
            model_name,
            in_channels=info['num_features'],
            hidden_channels=64,
            out_channels=info['num_classes'],
            num_layers=2,
            dropout=0.5
        )

        # Train model on original graph
        from ..models import GNNTrainer

        trainer = GNNTrainer(model, device=self.device, lr=0.01,
                           weight_decay=5e-4, patience=100)
        initial_metrics = trainer.fit(data, epochs=200, verbose=False)

        if self.verbose:
            print(f"Initial test accuracy: {initial_metrics['accuracy']:.4f}")

        # Initialize LIGR with dynamics tracking
        if self.verbose:
            print(f"\nStarting rewiring with dynamics tracking...")

        rewirer = LIGR(
            threshold=1.31,
            budget_ratio=budget_ratio,
            add_edges=True,
            delete_edges=True,
            device=self.device,
            verbose=False,
            track_dynamics=True
        )

        # Set model and data for tracking
        rewirer.set_dynamics_tracking(model, data, eval_mask=data.test_mask)

        # Perform rewiring (this will track metrics at each iteration)
        rewired_edge_index = rewirer.rewire(
            data.edge_index, data.y, data.num_nodes, info['num_classes']
        )

        # Get dynamics
        dynamics = rewirer.get_dynamics()

        # Add metadata
        dynamics['dataset'] = dataset_name
        dynamics['model'] = model_name
        dynamics['budget_ratio'] = budget_ratio
        dynamics['initial_accuracy'] = initial_metrics['accuracy']
        dynamics['initial_li'] = info['label_informativeness']
        dynamics['initial_homophily'] = info['homophily']
        dynamics['initial_edges'] = info['num_edges']
        dynamics['final_edges'] = rewired_edge_index.shape[1] // 2

        # Compute final metrics
        final_li = compute_label_informativeness(rewired_edge_index, data.y,
                                                 info['num_classes'])
        final_homophily = compute_homophily(rewired_edge_index, data.y)

        dynamics['final_li'] = final_li
        dynamics['final_homophily'] = final_homophily

        if self.verbose:
            print(f"\nRewiring complete!")
            print(f"Edges added: {dynamics['edges_added']}")
            print(f"Edges deleted: {dynamics['edges_deleted']}")
            print(f"Final LI: {final_li:.4f} (Δ = {final_li - info['label_informativeness']:.4f})")
            if len(dynamics['accuracy']) > 0:
                final_acc = dynamics['accuracy'][-1]
                print(f"Final accuracy: {final_acc:.4f} (Δ = {final_acc - initial_metrics['accuracy']:.4f})")

        # Save dynamics
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        dynamics_path = os.path.join(self.output_dir,
                                    f'dynamics_{dataset_name}_{model_name}_{timestamp}.json')

        # Convert to serializable format
        serializable_dynamics = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in dynamics.items()
        }

        with open(dynamics_path, 'w') as f:
            json.dump(serializable_dynamics, f, indent=2)

        if self.verbose:
            print(f"\nDynamics saved to: {dynamics_path}")

        return dynamics

    def run_class_sensitivity_study(self, model_name: str = 'gcn') -> Dict:
        """
        Test LIGR's sensitivity to number of classes.

        Tests datasets with different numbers of classes to show
        LIGR works across different class counts.

        Args:
            model_name: Model to use (default: gcn)

        Returns:
            Dictionary with class sensitivity results
        """
        if self.verbose:
            print(f"\nRunning Class Sensitivity Study with {model_name}")

        # Select datasets with different number of classes
        test_datasets = [
            ('pubmed', 3),      # 3 classes
            ('actor', 5),       # 5 classes
            ('cora', 7),        # 7 classes
        ]

        results = []

        for dataset_name, expected_classes in test_datasets:
            if self.verbose:
                print(f"\n{'='*60}")
                print(f"Testing {dataset_name.upper()} ({expected_classes} classes)")
                print(f"{'='*60}")

            # Load dataset
            data, info = self.loader.load(dataset_name)
            info = compute_dataset_statistics(data, info)

            if self.verbose:
                print(f"Classes: {info['num_classes']}, Nodes: {info['num_nodes']}, Edges: {info['num_edges']}")
                print(f"Initial LI: {info['label_informativeness']:.4f}, Homophily: {info['homophily']:.4f}")

            # Test without rewiring
            if self.verbose:
                print(f"\n  Testing baseline (no rewiring)...")
            baseline_results = self._train_model(data, model_name, info)

            # Test with LIGR
            if self.verbose:
                print(f"  Testing LIGR...")
            from ..rewiring import IncrementalLIGR
            rewirer = IncrementalLIGR(budget_ratio=0.15, device=self.device, verbose=False)
            rewired_edge_index = rewirer.rewire(
                data.edge_index, data.y, data.num_nodes, info['num_classes']
            )

            rewired_data = data.clone()
            rewired_data.edge_index = rewired_edge_index

            ligr_results = self._train_model(rewired_data, model_name, info)

            # Compute improvement
            improvement = ligr_results['mean']['accuracy'] - baseline_results['mean']['accuracy']

            results.append({
                'dataset': dataset_name,
                'num_classes': info['num_classes'],
                'baseline_accuracy': baseline_results['mean']['accuracy'],
                'ligr_accuracy': ligr_results['mean']['accuracy'],
                'improvement': improvement,
                'initial_li': info['label_informativeness'],
                'initial_homophily': info['homophily']
            })

            if self.verbose:
                print(f"\n  ✓ Baseline: {baseline_results['mean']['accuracy']:.4f}")
                print(f"  ✓ LIGR: {ligr_results['mean']['accuracy']:.4f}")
                print(f"  ✓ Improvement: {improvement:+.4f}")

        # Save results
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results_path = os.path.join(self.output_dir, f'class_sensitivity_{timestamp}.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

        if self.verbose:
            print(f"\nClass sensitivity results saved to: {results_path}")

        return {'class_sensitivity': results}
