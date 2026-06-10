"""
Main Entry Point for ACOC-GAF Framework

Command-line interface for running the framework.

Usage:
    python main.py --goal "maximize corridor flow" --config config.json
    python main.py --goal "voltage stability analysis" --output results/
"""

import argparse
import sys
import os
from pathlib import Path

from config import SystemConfig
from models import StrategicGoal
from orchestrator_2 import ACOCGAFOrchestrator
from orchestrator_pure_bo import ACOCGAFOrchestratorPureBO
from utils import (
    create_ieee118_system,
    create_contingency_list,
    export_history,
    plot_optimization_history,
    plot_voltage_profile,
    plot_line_flows,
    export_results,
    print_system_summary,
)


def parse_arguments():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description='ACOC-GAF: Autonomous Critical Operating Condition Generation and Analysis Framework'
    )
    
    parser.add_argument(
        '--goal',
        type=str,
        default='maximize power transfer on critical corridor', #maximize generators active power output
        help='Strategic exploration goal (natural language)'
    )
    
    parser.add_argument(
        '--objective',
        type=str,
        default='maximize_corridor',
        choices=['maximize_corridor', 'voltage_stability', 'renewable_curtailment'],
        help='Objective type'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to configuration JSON file'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default="results_39",
        help='Output directory for results (if not provided, uses project/results)'
    )
    
    parser.add_argument(
        '--system',
        type=str,
        default='ieee39',
        help='Power system case file or test system name'
    )
    
    parser.add_argument(
        '--verbose',
        type=int,
        default=1,
        choices=[0, 1, 2],
        help='Verbosity level (0=silent, 1=normal, 2=detailed)'
    )
    
    parser.add_argument(
        '--max-iterations',
        type=int,
        default=40,
        help='Maximum optimization iterations'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    parser.add_argument(
        '--llm-model',
        type=str,
        default=None,
        help='LLM model for cognitive agent (e.g. "mock", "gpt-4", "DeepSeek-V3.2"). If omitted, uses value from config.'
    )
    
    parser.add_argument(
        '--openai-api-key',
        type=str,
        default=None,
        help='OpenAI API key (or set OPENAI_API_KEY environment variable)'
    )

    parser.add_argument(
        '--enable-transient-check',
        action='store_true',
        help='Enable MATLAB/PSAT transient stability screening for each x_next candidate.'
    )

    parser.add_argument(
        '--psat-model',
        type=str,
        default=None,
        help='Path to the Simulink/PSAT model (.mdl/.slx) used for transient screening.'
    )

    parser.add_argument(
        '--fault-clearing-time',
        type=float,
        default=None,
        help='Fault clearing time (s) for post-fault voltage check window.'
    )

    parser.add_argument(
        '--transient-penalty',
        type=float,
        default=None,
        help='Objective penalty assigned when transient check fails.'
    )

    parser.add_argument(
        '--matlab-executable',
        type=str,
        default=None,
        help='MATLAB executable command/path, e.g. matlab or C:/Program Files/MATLAB/R2025b/bin/matlab.exe.'
    )
    
    return parser.parse_args()


def main():
    """Main execution function"""
    # Parse arguments
    args = parse_arguments()
    
    # Load or create configuration
    if args.config:
        config = SystemConfig.from_json(args.config)
    else:
        config = SystemConfig()
    
    # Override config with command-line arguments (result_save_path set later)
    config.verbose = args.verbose
    config.random_seed = args.seed
    
    # Configure cognitive agent LLM model (only override if user provided arg)
    if args.llm_model is not None:
        config.cognitive_agent.llm_model = args.llm_model
    if args.openai_api_key:
        config.cognitive_agent.openai_api_key = args.openai_api_key

    # Optional transient stability screening configuration
    if args.enable_transient_check:
        config.transient_stability.enabled = True
    if args.psat_model is not None:
        config.transient_stability.matlab_model_path = args.psat_model
    if args.fault_clearing_time is not None:
        config.transient_stability.fault_clearing_time = args.fault_clearing_time
    if args.transient_penalty is not None:
        config.transient_stability.infeasible_penalty = args.transient_penalty
    if args.matlab_executable is not None:
        config.transient_stability.matlab_executable = args.matlab_executable
    
    # Determine project root (this file's directory)
    project_root = Path(__file__).resolve().parent

    # Results and runs directories inside project folder
    results_dir = project_root / 'results_39'
    runs_dir = project_root / 'runs'

    # If user provided an explicit output path, prefer it for `results_dir`
    if args.output:
        results_dir = Path(args.output)

    # Create directories
    results_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Store results path in config (use results_dir)
    config.result_save_path = str(results_dir)
    
    print("\n" + "=" * 70)
    print("ACOC-GAF Framework")
    print("Autonomous Critical Operating Condition Generation and Analysis")
    print("=" * 70)
    
    # Load power system
    print("\n📊 Creating IEEE 39-bus test system (New England system)...")
    initial_state = create_ieee118_system()  # Defaults to IEEE 39-bus
    
    print_system_summary(initial_state)
    
    # Create N-1 contingency list
    print("\n⚡ Generating N-1 contingency list...")
    contingencies = create_contingency_list(initial_state)
    print(f"   Total contingencies: {len(contingencies)}")
    
    # Create strategic goal
    strategic_goal = StrategicGoal(
        description=args.goal,
        objective_type=args.objective
    )
    
    # Initialize orchestrator
    print("\n🚀 Initializing ACOC-GAF Orchestrator...")
    orchestrator = ACOCGAFOrchestrator(
        config=config,
        initial_state=initial_state,
        contingencies=contingencies
    )
    
    # Run optimization
    print("\n▶️  Starting optimization...")
    try:
        result = orchestrator.optimize(strategic_goal)
        
        # Display results
        print("\n" + "=" * 70)
        print("OPTIMIZATION RESULTS")
        print("=" * 70)
        print(f"✓ Best Objective Value:     {result.best_objective_value:.4f}")
        print(f"✓ Total Evaluations:        {result.total_evaluations}")
        print(f"✓ Convergence Iteration:    {result.convergence_iteration}")
        print(f"✓ Execution Time:           {result.metadata['execution_time']:.2f} seconds")
        
        if result.power_flow_result:
            print(f"\n📈 Power Flow Analysis:")
            print(f"   Converged:               {result.power_flow_result.converged}")
            print(f"   Max Voltage Violation:   {result.power_flow_result.max_voltage_violation:.4f} p.u.")
            print(f"   Max Line Loading:        {result.power_flow_result.max_line_loading:.2}")
        
        if result.security_result:
            print(f"\n🔒 N-1 Security Assessment:")
            print(f"   Is Secure:               {result.security_result.is_secure}")
            print(f"   Total Voltage Violations: {result.security_result.all_voltage_violations:.4f} p.u.")
            print(f"   Total Overload Violations: {result.security_result.all_line_overloads:.4f} p.u.")
            print(f"   Worst Voltage Violation: {result.security_result.worst_voltage_violation:.4f} p.u.")
            print(f"   Worst Line Overload:     {result.security_result.worst_line_overload:.2} p.u.")
            print(f"   Maximum Voltage Violations (single contingency):      {result.security_result.num_voltage_violations}")
            print(f"   Maximum Line Violations (single contingency):         {result.security_result.num_line_violations}")
        
        # Generate visualizations
        print(f"\n📊 Generating visualizations...")
        
        plot_optimization_history(
            result,
            save_path=str(results_dir / 'convergence_history.png')
        )
        print(f"   ✓ Convergence history saved")
        
        if result.power_flow_result and result.power_flow_result.converged:
            plot_voltage_profile(
                result.best_state,
                result.power_flow_result.voltage_magnitudes,
                save_path=str(results_dir / 'voltage_profile.png')
            )
            print(f"   ✓ Voltage profile saved")
            
            plot_line_flows(
                result.best_state,
                result.power_flow_result.line_flows,
                save_path=str(results_dir / 'line_flows.png')
            )
            print(f"   ✓ Line flows saved")
        
        # Export results
        export_results(result, str(results_dir / 'results.json'))
        print(f"   ✓ Results exported to JSON")

        export_history(result, str(results_dir / 'opt_history.json'))
        print(f"   ✓ History exported to JSON")
        
        # Save configuration
        config.to_json(str(results_dir / 'config_used.json'))
        print(f"   ✓ Configuration saved")
        
        print("\n✅ ACOC-GAF execution completed successfully!")
        print(f"📁 All results saved to: {results_dir}\n")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Error during execution: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
