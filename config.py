"""
Configuration Classes for ACOC-GAF Framework

Centralized configuration management for all system components.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import json


@dataclass
class SimulatorConfig:
    """
    Configuration for power grid simulator.
    
    Attributes:
        tolerance: Convergence tolerance for power flow
        max_iterations: Maximum iterations for Newton-Raphson
        voltage_lower_limit: Lower voltage limit (p.u.)
        voltage_upper_limit: Upper voltage limit (p.u.)
        line_overload_factor: Factor for line thermal limits
        enable_reactive_limits: Whether to enforce generator Q limits
        use_flat_start: Whether to use flat voltage profile for initialization
        corridor_line_ids: Line IDs forming the transfer corridor for objective calculation
    """
    tolerance: float = 1e-6
    max_iterations: int = 200
    voltage_lower_limit: float = 0.9
    voltage_upper_limit: float = 1.1
    line_overload_factor: float = 0.2
    enable_reactive_limits: bool = True
    use_flat_start: bool = False
    # Damping / numerical stability
    voltage_relaxation: float = 1  # damping factor applied to NR updates (0<alpha<=1)
    enable_homotopy: bool = False
    homotopy_steps: int = 10
    jacobian_jitter: float = 1e-8  # small regularization added to Jacobian diagonal
    absolute_mismatch_tolerance: float = 1e-4  # absolute P/Q mismatch stop threshold (p.u.)
    corridor_line_ids: List[int] = field(default_factory=list)  # Line IDs for corridor transfer calculation


@dataclass
class TransientStabilityConfig:
    """
    Configuration for MATLAB/PSAT transient stability screening.

    A candidate operating point passes if for all buses and all times
    t >= fault_clearing_time, the voltage satisfies:
        |V_bus(t) - 1.0| <= voltage_deviation_limit
    """
    enabled: bool = True
    matlab_model_path: str = r"C:\Program Files\MATLAB\R2025b\toolbox\psat\tests\IEEE_39_bus_PSAT_2_Vertical_noAVR_Aligned_mdl.m"           #C:\Users\3.22\VS Code 2024\Thesis Project\sbo_bo\BO + LLM 2\IEEE_118_mdl.m            "C:\Program Files\MATLAB\R2025b\toolbox\psat\tests\IEEE_39_bus_PSAT_2_Vertical_noAVR_Aligned_mdl.m"       
    matlab_executable: str = "matlab"
    fault_apply_time: float = 2
    fault_clearing_time: float = 2.1
    breaker_trip_time: float = 2.1
    fault_bus_id: int = 21
    line_trip_from_bus: int = 21
    line_trip_to_bus: int = 22
    voltage_deviation_limit: float = 0.10
    frequency_deviation_limit: float = 0.01
    phase_angle_diff_limit_deg: float = 180.0
    post_fault_assessment_delay: float = 2.1
    infeasible_penalty: float = -1e9
    timeout_sec: int = 50
    run_eigen_analysis: bool = False
    # Optional override for simulation stop time (seconds). If None, model default is used.
    simulation_stop_time: Optional[float] = 50
    # Optional simulation base frequency (Hz). If None, the bridge default (60 Hz) is used.
    simulation_frequency: Optional[float] = 60
    # Folder for transient run artifacts (JSON I/O and MATLAB logs).
    result_root: str = "./results_39/check/BOLLM"
    output_subdir: str = "transient_stability_Opt"

@dataclass
class BayesianOptimizerConfig:
    """
    Configuration for Bayesian Optimization engine.
    
    Mathematical formulation:
    - GP: f(x) ~ GP(m(x), k(x, x'))
    - Acquisition: α(x) = μ(x) + β*σ(x)
    
    Infinite-GP with Sequential Spatial Dirichlet Process (SDP):
    - Mixture model: y(x) ~ ∑_l w_l(x) N(ξ_l(x), τ²)
    - Spatial stick-breaking: v_l(x) = 1/(1 + φ_l·||x||²)
    - Posterior inference: Gibbs sampling over z, ξ, φ, ν, τ²
    
    Attributes:
        kernel_type: Type of GP kernel ('matern52', 'rbf', 'matern32')
        kernel_lengthscale: Initial lengthscale for kernel
        kernel_variance: Initial variance for kernel
        acquisition_function: Type of acquisition function ('ucb', 'ei', 'pi') for regular BO (thompson sampling is seperately defined)
        exploration_weight: β parameter for UCB (exploration vs exploitation)
        n_initial_samples: Number of initial random samples
        n_max_iterations: Maximum optimization iterations
        optimize_acq_restarts: Number of restarts for acquisition optimization
        jitter: Numerical jitter for GP stability
        
        # Infinite-GP / SDP settings (Zhang et al. 2025)
        use_infinite_gp: Whether to use Infinite-GP with SDP instead of standard GP
        n_max_surfaces: Maximum number of GP surfaces in SDP mixture (L)
        n_gibbs_samples: Number of Gibbs sampling iterations (B)
        use_thompson_sampling: Whether to use Thompson Sampling acquisition
    """
    kernel_type: str = 'matern52'
    kernel_lengthscale: float = 0.8
    kernel_variance: float = 3.0
    acquisition_function: str = 'ucb' 
    exploration_weight: float = 1
    n_initial_samples: int = 4
    n_max_iterations: int = 9 #45
    optimize_acq_restarts: int = 50 #15
    jitter: float = 1e-5
    
    # Infinite-GP / Sequential Spatial Dirichlet Process settings
    use_infinite_gp: bool = False
    n_max_surfaces: int = 10  # L: maximum number of surfaces (replaces n_random_features)
    n_gibbs_samples: int = 850  # B: Gibbs sampling iterations
    use_thompson_sampling: bool = False


@dataclass
class CognitiveAgentConfig:
    """
    Configuration for Cognitive Agent (LLM-based).
    
    Attributes:
        llm_model: LLM model name ('gpt-4', 'openai', 'gpt2', 'mock')
        llm_temperature: Temperature for LLM sampling
        llm_max_tokens: Maximum tokens for LLM response
        knowledge_base_type: Type of knowledge base ('neo4j', 'json', 'embedding')
        knowledge_base_path: Path to knowledge base
        enable_chain_of_thought: Whether to use chain-of-thought prompting
        cognitive_guidance_weight: Initial λ_t for cognitive guidance
        guidance_decay_rate: Decay rate for λ_t over iterations
        min_guidance_weight: Minimum value for λ_t
        hypothesis_update_frequency: How often to update hypothesis (iterations)
    """
    llm_model: str = "deepseek-ai/DeepSeek-V3.2" #deepseek-ai/DeepSeek-V3.2 moonshotai/Kimi-K2.6 zai-org/GLM-5.1
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2000
    llm_top_p: float = 0.7
    llm_top_k: int = 50
    llm_seed: Optional[int] = 42
    llm_n: int = 1
    knowledge_base_type: str = 'json'
    knowledge_base_path: str = './knowledge_base.json'
    enable_chain_of_thought: bool = True
    # If True, the cognitive agent will print the generated hypothesis and
    # pattern details to the terminal. Set to False to suppress those prints.
    print_hypothesis: bool = True
    case_id: int = 30
    cognitive_guidance_weight: float = 1.0
    guidance_decay_rate: float = 0.05
    min_guidance_weight: float = 0.05
    weight_update_frequency: int = 150
    boundary_update_frequency: int = 2


@dataclass
class HierarchicalBoundaryConfig:
    """
    Configuration for hierarchical boundary generation.
    
    Attributes:
        use_dc_opf: Whether to use DC-OPF for simplified model
        boundary_margin: Margin around base point for search space (p.u.)
        min_boundary_size: Minimum size of search space
        max_boundary_size: Maximum size of search space
        enforce_power_balance: Whether to strictly enforce power balance
        penalty_power_imbalance: Penalty coefficient for power imbalance
    """
    use_dc_opf: bool = False
    boundary_margin: float = 0.5
    min_boundary_size: float = 0.1 #0.005
    max_boundary_size: float = 0.1 #0.05
    enforce_power_balance: bool = True
    penalty_power_imbalance: float = 1000.0
    # If True, only generator setpoints will be allowed to vary; loads,
    # renewables and storages will be fixed at their base values (bounds
    # set to a single-point interval). This reduces DOFs and improves
    # AC feasibility during optimization.
    optimize_generators_only: bool = False


@dataclass
class SystemConfig:
    """
    Master configuration for the entire ACOC-GAF system.
    
    Attributes:
        simulator: Simulator configuration
        bayesian_optimizer: Bayesian optimizer configuration
        cognitive_agent: Cognitive agent configuration
        boundary_generator: Boundary generation configuration
        random_seed: Random seed for reproducibility
        verbose: Verbosity level (0: silent, 1: basic, 2: detailed)
        save_intermediate_results: Whether to save results at each iteration
        result_save_path: Path to save results
    """
    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)
    bayesian_optimizer: BayesianOptimizerConfig = field(default_factory=BayesianOptimizerConfig)
    cognitive_agent: CognitiveAgentConfig = field(default_factory=CognitiveAgentConfig)
    boundary_generator: HierarchicalBoundaryConfig = field(default_factory=HierarchicalBoundaryConfig)
    transient_stability: TransientStabilityConfig = field(default_factory=TransientStabilityConfig)
    grid_line : str = 'Vertical'
    min_history_update: int = 10
    random_seed: int = 42
    verbose: int = 1
    save_intermediate_results: bool = True
    result_save_path: str = './results'
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            'simulator': self.simulator.__dict__,
            'bayesian_optimizer': self.bayesian_optimizer.__dict__,
            'cognitive_agent': self.cognitive_agent.__dict__,
            'boundary_generator': self.boundary_generator.__dict__,
            'transient_stability': self.transient_stability.__dict__,
            'random_seed': self.random_seed,
            'verbose': self.verbose,
            'save_intermediate_results': self.save_intermediate_results,
            'result_save_path': self.result_save_path,
        }
    
    def to_json(self, filepath: str) -> None:
        """Save configuration to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def from_json(cls, filepath: str) -> 'SystemConfig':
        """Load configuration from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        config = cls()
        
        # Update simulator config
        if 'simulator' in data:
            for key, value in data['simulator'].items():
                setattr(config.simulator, key, value)
        
        # Update BO config
        if 'bayesian_optimizer' in data:
            for key, value in data['bayesian_optimizer'].items():
                setattr(config.bayesian_optimizer, key, value)
        
        # Update cognitive agent config
        if 'cognitive_agent' in data:
            for key, value in data['cognitive_agent'].items():
                setattr(config.cognitive_agent, key, value)
        
        # Update boundary generator config
        if 'boundary_generator' in data:
            for key, value in data['boundary_generator'].items():
                setattr(config.boundary_generator, key, value)

        # Update transient stability config
        if 'transient_stability' in data:
            for key, value in data['transient_stability'].items():
                setattr(config.transient_stability, key, value)
        
        # Update system-level configs
        config.random_seed = data.get('random_seed', 42)
        config.verbose = data.get('verbose', 1)
        config.save_intermediate_results = data.get('save_intermediate_results', True)
        config.result_save_path = data.get('result_save_path', './results')
        
        return config


@dataclass
class ObjectiveFunctionConfig:
    """
    Configuration for defining objective functions.
    
    Different strategic goals lead to different objective functions:
    - maximize_corridor: f(x) = P_corridor - α*Penalty(violations)
    - voltage_stability: f(x) = -Σ max(0, V_min - V_c)
    - renewable_curtailment: f(x) = P_RES_curtailment
    
    Attributes:
        objective_type: Type of objective
        target_components: List of component IDs to focus on
        weight_corridor: Weight for corridor flow term
        weight_voltage: Weight for voltage violation term
        weight_overload: Weight for line overload term
        weight_renewable: Weight for renewable curtailment term
        penalty_infeasible: Penalty for infeasible solutions
    """
    objective_type: str = 'maximize_corridor'
    target_components: List[int] = field(default_factory=list)
    weight_corridor: float = 1.0
    weight_voltage: float = 100.0
    weight_overload: float = 100.0
    weight_renewable: float = 50.0
    penalty_infeasible: float = -1e9
