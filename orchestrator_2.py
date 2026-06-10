"""
ACOC-GAF Main Orchestrator

This module implements Algorithm 1 from the paper - the main control loop
that coordinates all components of the framework.

Workflow:
1. Cognitive agent generates hypothesis from strategic goal
2. Boundary generator creates search space
3. Initial sampling
4. Cognitive-guided Bayesian optimization loop
5. Return best critical operating condition found
"""

from pathlib import Path

from pathlib import Path

import numpy as np
from typing import List, Tuple, Optional
import time
import os
import json

from pyparsing import line
import transformers

from models import (
    BusType,
    PowerGridState,
    StrategicGoal,
    CognitiveHypothesis,
    N1Contingency,
    OptimizationResult,
    PowerFlowResult,
    SecurityAssessmentResult,
)
from config import SystemConfig, TransientStabilityConfig
from cognitive_agent import CognitiveAgent, KnowledgeBase
from bayesian_optimizer import CognitiveGuidedBO,CognitiveGuidedInfiniteGPBO,CognitivePrior
from boundary_generator import HierarchicalBoundaryGenerator
#from simulator import PowerGridSimulator
from ptdf_corridor_analysis import get_candidate_corridor_ids
from simulator_pypower import PowerGridSimulatorPYPOWER
from base_state_io import load_base_vector, load_base_state
from transient_stability_psat import PSATTransientStabilityChecker


class ACOCGAFOrchestrator:
    """
    Main orchestrator for ACOC-GAF framework.
    
    Implements Algorithm 1: ACOC-GAF Main Flow
    """
    
    def __init__(
        self,
        config: SystemConfig,
        initial_state: PowerGridState,
        contingencies: List[N1Contingency]
    ):
        """
        Initialize ACOC-GAF orchestrator.
        
        Args:
            config: System configuration
            initial_state: Initial power grid state
            contingencies: List of N-1 contingencies to check
        """
        self.config = config
        self.initial_state = initial_state
        self.contingencies = contingencies
        
        # Set random seed
        np.random.seed(config.random_seed)
        
        # Initialize components
        self._initialize_components()
        
        # State tracking
        self.current_iteration = 0
        self.evaluation_count = 0
        self.optimization_history = []
        self.current_hypothesis = None

        
        if config.verbose > 0:
            print("=" * 70)
            print("ACOC-GAF Framework Initialized")
            print("=" * 70)
    
    def _initialize_components(self) -> None:
        """Initialize all framework components"""
        # Knowledge base
        kb_path = self.config.cognitive_agent.knowledge_base_path
        self.knowledge_base = KnowledgeBase(kb_path)
        
        # Cognitive agent
        self.cognitive_agent = CognitiveAgent(
            self.config.cognitive_agent,
            self.knowledge_base
        )
        # Bayesian optimizer will be instantiated after boundaries are known
        # (we need input dimension to configure Infinite-GP etc.)
        self.bayesian_optimizer = None
        
        # Boundary generator
        self.boundary_generator = HierarchicalBoundaryGenerator(
            self.config.boundary_generator
        )
        
        #corridor_ids = get_candidate_corridor_ids(self.initial_state, n_top=7, verbose=True)

        corridor_ids = []

        # case39 (1)
        if SystemConfig.grid_line == 'Horizontal':
            corridor_fr = (6,4,12,15,15,20)
            corridor_to = (7,5,13,18,23,21)

        if SystemConfig.grid_line == 'Vertical':
            corridor_fr = (5,4,3,16,24)
            corridor_to = (6,5,13,17,25)

        if SystemConfig.grid_line == 'Horizontal_118':
            corridor_fr = (22,29,46,48,48,63,59,60)
            corridor_to = (23,37,68,68,65,64,61,61)

        # case9 
        # corridor_fr = (4,7)
        # corridor_to = (5,8)

        # case30 
        # corridor_fr = (11,11,11,8,5,5,7)
        # corridor_to = (13,14,15,9,9,27,27)
        for i in range(len(corridor_to)):
            for ln in self.initial_state.lines:
                if ln.from_bus == corridor_fr[i] and ln.to_bus == corridor_to[i]:
                    corridor_ids.append(ln.id)
                    #print(f"Corridor line found: {ln.from_bus} -> {ln.to_bus}, id: {ln.id}")
        print(corridor_ids)
        # Simulator
        self.simulator = PowerGridSimulatorPYPOWER(
        #self.simulator = PowerGridSimulator(
            self.config.simulator,
            self.contingencies,
            #list(line.id for line in self.initial_state.lines)
            corridor_ids
        )

        # Transient Stability Analysis using Python-PSAT
        ts_cfg = TransientStabilityConfig()
        # Ensure simulation horizon includes the required post-fault assessment window.
        min_stop_time = ts_cfg.fault_clearing_time + ts_cfg.post_fault_assessment_delay + 1.0
        if ts_cfg.simulation_stop_time is None or ts_cfg.simulation_stop_time < min_stop_time:
            ts_cfg.simulation_stop_time = float(min_stop_time)


        # Optional transient stability checker (MATLAB/PSAT)
        self.transient_checker = None
        if self.config.transient_stability.enabled:
            self.transient_checker = PSATTransientStabilityChecker(
                ts_cfg,
                result_root=self.config.result_save_path,
                verbose=self.config.verbose,
            )
    
    def optimize(self, strategic_goal: StrategicGoal) -> OptimizationResult:
        """
        Execute complete ACOC-GAF optimization.
        
        This is Algorithm 1 from the paper.
        
        Args:
            strategic_goal: High-level strategic exploration goal
            
        Returns:
            OptimizationResult with best critical operating condition
        """
        if self.config.verbose > 0:
            print(f"\n🎯 Strategic Goal: {strategic_goal.description}")
            print(f"📋 Objective Type: {strategic_goal.objective_type}\n")
        
        start_time = time.time()
        
        if self.config.verbose > 0:
            print("Phase 0: Finding Feasible Operating State")
        
        init_goal = strategic_goal
        all_converged = False
        # while all_converged is False:
        #     # Generate hypothesis from strategic goal
        #     init_goal.objective_type = None
        #     bs_hypothesis = self.cognitive_agent.generate_base_state(
        #         self.initial_state
        #     )
        #     base_x, param_names = self.boundary_generator.generate_base_state(self.initial_state, bs_hypothesis)
            
        #     if self.config.verbose > 0:
        #         print(f"💡 Base State: {base_x}")
        #     print(len(base_x))
        #     base_state = self._reconstruct_state_from_vector(base_x, self.initial_state)
        #     self._enforce_power_balance(base_state)
        #     objective, pf_res, security_res = self.simulator.evaluate(base_state)

        #     print("worst voltage violation in N-1 test:", security_res.worst_voltage_violation)
        #     print("worst overload violation in N-1 test:", security_res.worst_line_overload)
        #     if pf_res.converged ==  True and  security_res.is_secure ==  True:
        #         all_converged = True
        #         print("Converged and Secure Base State Found!")


        if self.config.grid_line == "Horizontal_118":
            vec, param_names = load_base_vector("./base_state_results/base_state_118.npz")
            print("Pre parameter length: \n", len(vec))
            base_state, param_names = load_base_state("./base_state_results/base_state_118.npz", self.initial_state)
        if self.config.grid_line == "Horizontal" or self.config.grid_line == "Vertical":
            vec, param_names = load_base_vector("./base_state_results/base_state_ori.npz")
            print("Pre parameter length: \n", len(vec))
            base_state, param_names = load_base_state("./base_state_results/base_state_ori.npz", self.initial_state)
        
        if self.config.verbose > 0:
            print("Phase 1: Generating Hypothesis and Search Boundaries...")

        param_state = {key: value for key,value in zip(param_names, vec)}
        # Generate hypothesis from strategic goal
        hypothesis = self.cognitive_agent.generate_hypothesis(
            strategic_goal,
            base_state,
            param_state = param_state
        )
        self.current_hypothesis = hypothesis
        
        if self.config.verbose > 0:
            print(f"💡 Hypothesis: {hypothesis.hypothesis_text}")
        
        # Generate search space boundaries
        bounds, param_names = self.boundary_generator.generate_boundaries(
            base_state,
            hypothesis
        )

        if self.config.verbose > 0:
            print(f"📏 Search space dimension: {len(bounds)}")
            print(f"   Base operating point generated\n")
        
        # Instantiate Bayesian optimizer now that bounds (and input dim) are known
        input_dim = len(bounds)
        if self.config.bayesian_optimizer.use_infinite_gp == True:
            # Infinite-GP optimizer (needs input dim and optional TS)
            self.bayesian_optimizer = CognitiveGuidedInfiniteGPBO(
                self.config.bayesian_optimizer,
                input_dim,
                None,
                use_thompson_sampling=self.config.bayesian_optimizer.use_thompson_sampling,
                cognitive_guidance_weight=self.config.cognitive_agent.cognitive_guidance_weight
            )
        else:
            # Standard cognitive-guided BO
            self.bayesian_optimizer = CognitiveGuidedBO(
                self.config.bayesian_optimizer,
                self.config.cognitive_agent.cognitive_guidance_weight
            )

        # Set cognitive prior in BO
        cognitive_prior = CognitivePrior(self.initial_state,self.cognitive_agent._generate_guidance_function()) #initial state only for converting bus_id to gen_id for generator bounds
        self.bayesian_optimizer.set_cognitive_prior(cognitive_prior, param_names)
        
        # ============================================================
        # Phase 2: Initial Sampling
        # ============================================================
        if self.config.verbose > 0:
            print(f"Phase 2: Initial Sampling ({self.config.bayesian_optimizer.n_initial_samples} samples)...")
        
        X_init, y_init = self._initial_sampling(base_state, bounds)
        print("Post parameter length: \n", len(bounds))

        i = 0
        for x in X_init:
            if self.transient_checker is not None:
                transient_outcome = self.transient_checker.evaluate_candidate(
                    x_next=x,
                    state_template=base_state,
                    param_names=param_names,
                    iteration=0,
                )
                if not transient_outcome.passed:
                    y_init[i] = -1e9
            i += 1

        # Update BO model
        self.bayesian_optimizer.update(X_init, y_init)
        
        if self.config.verbose > 0:
            print(f"✓ Initial sampling complete")
            print(f"   Best objective: {self.bayesian_optimizer.best_value:.4f}\n")
        
        # ============================================================
        # Phase 3: Cognitive-Guided Bayesian Optimization Loop
        # ============================================================
        if self.config.verbose > 0:
            print(f"Phase 3: Cognitive-Guided Bayesian Optimization...")
            print(f"   Max iterations: {self.config.bayesian_optimizer.n_max_iterations}\n")
        
        max_iters = self.config.bayesian_optimizer.n_max_iterations
        n_init = self.config.bayesian_optimizer.n_initial_samples
        
        # initialize guidance_weight in case no BO iterations run
        guidance_weight = self.config.cognitive_agent.cognitive_guidance_weight
        best_acq = -np.inf
        best_state = None
        
        for iteration in range(n_init, max_iters):
            self.current_iteration = iteration
            
            # Cognitive intervention - update guidance weight
            guidance_weight, guidance_params = self.cognitive_agent.update_guidance(
                self.bayesian_optimizer.get_optimization_history(),
                iteration
            )
            self.bayesian_optimizer.update_cognitive_weight(guidance_weight)
            
            # Update cognitive prior
            cognitive_prior = CognitivePrior(self.initial_state,guidance_params) #initial state only for converting bus_id to gen_id for generator bounds
            self.bayesian_optimizer.set_cognitive_prior(cognitive_prior, param_names)
            
            # Cognitive intervention - update search space boundaries
            updated_bounds = self.cognitive_agent.update_boundaries(
                strategic_goal,
                self.bayesian_optimizer.get_optimization_history(),
                bounds,
                param_names,
                iteration
            )
            
            if updated_bounds is not None:
                # Apply physical constraint validation through boundary generator
                bounds = self.boundary_generator.update_boundaries(
                    bounds,
                    param_names,
                    base_state,
                    updated_bounds
                )

                if self.config.verbose > 0:
                    print(f"   📏 Search space boundaries updated at iteration {iteration + 1}")
            
            # Optimize acquisition function to get next sample point
            # Now using BayesianOptimization integrated in bayesian_optimizer.py
            #x_next, best_acq = self.bayesian_optimizer.optimize_acquisition(
            x_next, best_acq, self.optimization_history = self.bayesian_optimizer.optimize_acquisition(
                bounds=bounds,
                best_acq=best_acq,
                param_names=param_names,
                base_state=base_state,
                optimization_history=self.optimization_history,
                simulator=self.simulator,
            )
            
            #Evaluate objective function (expensive black-box simulation)
            y_next = self._evaluate_objective(x_next, base_state)

            new_state = self._reconstruct_state_from_vector(x_next, base_state)
            self._enforce_power_balance(new_state)
            x_next = new_state.to_vector() 

            transient_outcome = self.transient_checker.evaluate_candidate(
            x_next=x_next,
            state_template=base_state,
            param_names=param_names,
            iteration=0,
            )

            if transient_outcome.passed == False:
                y_next = -1e9
                best_acq = y_next

            if self.config.verbose > 0:
                print(f"Current Best objective: {best_acq:.4f}") #New Approach
                
            # Update BO model
            self.bayesian_optimizer.update(
                x_next.reshape(1, -1),
                np.array([best_acq])
            )
            
            # Progress logging
            if self.config.verbose > 0 and (iteration + 1) % 5 == 0:
                # Retrieve best state
                best_state = self._reconstruct_state_from_vector(
                self.bayesian_optimizer.best_x,
                base_state
                )
                self._enforce_power_balance(best_state)
                print("Total generation (MW):", best_state.get_total_generation())
                print("Total Loads (MW):", best_state.get_total_load())
                #best_objective, best_pf, best_security = self.simulator.evaluate(best_state)
                print(f"   Iteration {iteration + 1}/{max_iters} | "
                      f"Best Objective (current interation): {best_acq:.4f} | "
                      f"Best Objective (globally): {self.bayesian_optimizer.best_value:.4f} | "
                      f"λ_t: {guidance_weight:.3f}")
            
            # Save intermediate results if configured
            if self.config.save_intermediate_results and (iteration + 1) % 50 == 0:
                self._save_checkpoint(iteration)
        
        # ============================================================
        # Phase 4: Final Evaluation and Results
        # ============================================================
        if self.config.verbose > 0:
            print(f"\n✓ Optimization complete!")
            print(f"   Total evaluations: {self.evaluation_count}")
            print(f"   Best objective value: {self.bayesian_optimizer.best_value:.4f}")
        
        # Retrieve best state
        best_state = self._reconstruct_state_from_vector(
            self.bayesian_optimizer.best_x,
            base_state
        )
        self._enforce_power_balance(best_state)
        # Final detailed evaluation
        final_objective, final_pf, final_security = self.simulator.evaluate(best_state) #Final objective value and security results came from N-1 Security Result, But pf result still uses base pf result
        

        #best_x = {k:v for k,v in zip(param_names, self.bayesian_optimizer.best_x)}
        best_vec = best_state.to_vector()
        best_x = {k: v for k, v in zip(param_names, best_vec)}

        best_transient = self.transient_checker.evaluate_candidate(
            x_next= self.bayesian_optimizer.best_x,
            state_template=base_state,
            param_names=param_names,
            iteration=0,
        )

        out_path = Path(TransientStabilityConfig().result_root) / "transient_psat_check_result.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(best_transient.details, indent=2), encoding="utf-8")

        # Construct result
        result = OptimizationResult(
            best_x= best_x,
            best_state=best_state,
            best_objective_value= final_objective,
            power_flow_result=final_pf,
            security_result=final_security,
            optimization_history=self.optimization_history,
            total_evaluations=self.evaluation_count,
            convergence_iteration=self.current_iteration,
            cognitive_hypotheses=[hypothesis],
            metadata={
                'strategic_goal': strategic_goal.description,
                'execution_time': time.time() - start_time,
                'final_guidance_weight': guidance_weight,
            }
        )
        
        # Save final results
        if self.config.save_intermediate_results:
            self._save_final_results(result)
        
        return result
    
    def _initial_sampling(
        self,
        base_state: PowerGridState,
        bounds: List[Tuple[float, float]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform initial sampling using Latin Hypercube Sampling.
        
        Args:
            base_state: Base operating point
            bounds: Parameter bounds
            
        Returns:
            Tuple of (X_samples, y_samples)
        """
        n_samples = self.config.bayesian_optimizer.n_initial_samples
        n_dims = len(bounds)
        
        # Latin Hypercube Sampling
        samples = np.random.rand(n_samples, n_dims)
        
        for i in range(n_dims):
            lower, upper = bounds[i]
            samples[:, i] = lower + samples[:, i] * (upper - lower)

        # Ensure base operating point is included as the first sample (improves feasibility)
        try:
            base_vec = base_state.to_vector()
            if base_vec.shape[0] == n_dims:
                samples[0] = base_vec
        except Exception:
            pass
        
        # Evaluate all samples
        # Filter samples by a fast DC-feasibility check to avoid obvious AC infeasibility
        objectives = []
        accepted = []
        max_tries = n_samples * 10
        tries = 0
        i = 0
        while len(accepted) < n_samples and tries < max_tries:
            candidate = samples[i % samples.shape[0]]
            if self._dc_feasible(candidate, base_state):
                accepted.append(candidate)
            i += 1
            tries += 1

        # If not enough feasible samples found, fall back to using available samples
        if len(accepted) < n_samples:
            accepted = samples[:n_samples]

        for s in accepted[:n_samples]:
            obj = self._evaluate_objective(s, base_state)
            objectives.append(obj)
        
        return np.array(accepted[:n_samples]), np.array(objectives)
    
    def _evaluate_objective(
        self,
        x: np.ndarray,
        base_state: PowerGridState
    ) -> float:
        """
        Evaluate objective function (black-box simulation).
        
        This is the expensive operation that we want to minimize calls to.
        
        Args:
            x: Parameter vector
            base_state: Base state for reconstruction
            
        Returns:
            Objective function value
        """
        # Reconstruct state from parameter vector
        state = self._reconstruct_state_from_vector(x, base_state)

        # Make demand follow generation changes, then enforce final balance cleanup.
        #self._make_loads_follow_generation(state, base_state)

        # Enforce approximate power balance to reduce infeasible base cases
        self._enforce_power_balance(state)

        # Evaluate with simulator
        objective_value, pf_result, security_result = self.simulator.evaluate(state)
        
        # Track history
        self.optimization_history.append((x.copy(), objective_value))
        self.evaluation_count += 1
        
        return objective_value

    def _make_loads_follow_generation(
        self,
        state: PowerGridState,
        base_state: PowerGridState,
        tol: float = 1e-6
    ) -> None:
        """
        Scale active/reactive loads based on net generation change.

        Net generation is defined as:
        generation + renewable + storage_net.
        """
        if not state.loads or not base_state.loads:
            return

        base_net_supply = (
            base_state.get_total_generation()
            + base_state.get_total_renewable()
            + sum(s.get_net_power() for s in base_state.storages)
        )
        current_net_supply = (
            state.get_total_generation()
            + state.get_total_renewable()
            + sum(s.get_net_power() for s in state.storages)
        )

        if abs(base_net_supply) <= tol:
            return

        scale = current_net_supply / base_net_supply

        for load, base_load in zip(state.loads, base_state.loads):
            load.p_load = max(0.0, float(base_load.p_load) * scale)
            load.q_load = float(base_load.q_load) * scale

    def _enforce_power_balance(self, state: PowerGridState, tol: float = 1e-3) -> None:
        """
        Adjust demand slightly to enforce active power balance
        (generation + renewables + storage_net ≈ load).

        This adjusts active and reactive loads proportionally.
        """
        # Compute totals
        total_gen = state.get_total_generation()
        total_load = state.get_total_load()
        total_ren = state.get_total_renewable()
        storage_net = sum(s.get_net_power() for s in state.storages)

        imbalance = (total_gen + total_ren + storage_net) - total_load

        if abs(imbalance) <= tol:
            return

        q_supply = 0
        q_demand = 0
        for gen in state.generators:
            q_supply += gen.q_gen
        if state.renewables:
            for ren in state.renewables:
                q_supply += ren.q_output
        for load in state.loads:
            q_demand += load.q_load
        
        q_imbalance = q_supply - q_demand*1.08
        q_frac = []

        for gen in state.generators:
            q_frac.append(gen.q_gen / q_supply)
        
        for gen in state.generators:
            gen.q_gen = max(gen.q_min, min(gen.q_gen - q_imbalance * q_frac[gen.id], gen.q_max))

        if SystemConfig.grid_line == "Horizontal":
            movable_gen_bus = [30,31,33,32,35,34]
        if SystemConfig.grid_line == "Vertical":
            movable_gen_bus = [30,31,32,33,34,35,37]
        if SystemConfig.grid_line == 'Horizontal_118':
            #movable_gen_bus = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]
            movable_gen_bus = [23, 37, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115]

         # Try to correct imbalance by adjusting generators proportionally
        # Enforcing P imbalances
        movable_gen = [g for g in state.generators if g.bus_id in movable_gen_bus]
        total_movable = sum(g.p_gen for g in state.generators if g.bus_id in movable_gen_bus)
        if imbalance > 0:
            # actually negative numbers; compute reducible headroom
            reducible = [g.p_gen - g.p_min for g in state.generators if g.bus_id in movable_gen_bus]
            total_reducible = sum(reducible)
            if total_reducible <= 0:
                return
            for i, g in enumerate(movable_gen) :
                    #frac = g.p_gen/total_gen
                    frac = g.p_gen/total_movable
                    #frac = reducible[i] / total_reducible if total_reducible > 0 else 0
                    change = frac * imbalance
                    g.p_gen = max(g.p_min, g.p_gen - change)
        else:
            # too little generation -> increase generators where possible
            increase = -imbalance
            headroom = [g.p_max - g.p_gen for g in state.generators if g.bus_id in movable_gen_bus]
            total_headroom = sum(headroom)
            if total_headroom <= 0:
                return
            for i, g in enumerate(movable_gen) :
                #frac = g.p_gen/total_gen
                frac = g.p_gen/total_movable
                #frac = headroom[i] / total_headroom if total_headroom > 0 else 0
                change = frac * increase
                g.p_gen = min(g.p_max, g.p_gen + change)

        # # Scale all loads by a common factor so demand follows available supply.
        # target_total_load = max(0.0, total_gen + total_ren + storage_net)
        # if SystemConfig.grid_line == "Horizontal":
        #     movable_load = [0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]
        # if SystemConfig.grid_line == "Vertical":
        #     movable_load = [0,1,2,3,4,6,7,8,17,24,29,36,38]

        # current_load = 0.0
        # for load in state.loads:
        #     if load.bus_id in   movable_load:
        #         current_load += load.p_load

        # if current_load <= tol:
        #     return
        # for load in state.loads:
        #     if load.bus_id in   movable_load:
        #         p_old = load.p_load
        #         q_old = load.q_load

        #         scale_p = p_old / current_load
        #         change = scale_p * imbalance

        #         p_new = max(0.0, p_old + change)
        #         load.p_load = p_new

        #         # Maintain constant power factor (constant Q/P) for this load.
        #         if abs(p_old) > 1e-12:
        #             load.q_load = q_old * (p_new / p_old)
        #         else:
        #             load.q_load = q_old

        # q_supply = 0
        # q_demand = 0
        # for gen in state.generators:
        #     q_supply += gen.q_gen
        # if state.renewables:
        #     for ren in state.renewables:
        #         q_supply += ren.q_output
        # for load in state.loads:
        #     q_demand += load.q_load
        
        # q_imbalance = q_supply - q_demand*1.08
        # q_frac = []

        # for gen in state.generators:
        #     q_frac.append(gen.q_gen / q_supply)
        
        # for gen in state.generators:
        #     gen.q_gen = max(gen.q_min, min(gen.q_gen - q_imbalance * q_frac[gen.id], gen.q_max))
                # load.p_load = max(0.0, load.p_load * scale)
                # load.q_load = load.q_load * scale
    
    def _reconstruct_state_from_vector(
        self,
        x: np.ndarray,
        base_state: PowerGridState
    ) -> PowerGridState:
        """
        Reconstruct PowerGridState from parameter vector.
        
        Args:
            x: Parameter vector
            base_state: Base state template
            
        Returns:
            Reconstructed PowerGridState
        """
        import copy
        state = copy.deepcopy(base_state)
        state.from_vector(x)
        return state

    def _dc_feasible(self, x: np.ndarray, base_state: PowerGridState) -> bool:
        """
        Fast DC feasibility check: reconstruct state from vector, compute DC line
        flows and return True if max loading is below a conservative threshold.
        """
        import copy
        state = copy.deepcopy(base_state)
        state.from_vector(x)
        #self._make_loads_follow_generation(state, base_state)
        self._enforce_power_balance(state)

        # Build B matrix and P injections
        n = len(state.buses)
        B = np.zeros((n, n))
        for line in state.lines:
            if not line.is_online or abs(line.x) < 1e-10:
                continue
            i, j = line.from_bus, line.to_bus
            b_ij = 1.0 / line.x
            B[i, j] -= b_ij
            B[j, i] -= b_ij
            B[i, i] += b_ij
            B[j, j] += b_ij

        P_inj = np.zeros(n)
        for gen in state.generators:
            P_inj[gen.bus_id] += gen.p_gen
        for ren in state.renewables:
            P_inj[ren.bus_id] += ren.p_output
        for storage in state.storages:
            P_inj[storage.bus_id] += storage.get_net_power()
        for load in state.loads:
            P_inj[load.bus_id] -= load.p_load

        slack = 0
        try:
            slack = self.simulator.power_flow_solver.slack_bus or 0
        except Exception:
            slack = 0
        mask = [i for i in range(n) if i != slack]
        try:
            B_red = B[np.ix_(mask, mask)]
            P_red = P_inj[mask]
            theta_red = np.linalg.solve(B_red + 1e-6 * np.eye(B_red.shape[0]), P_red)
        except Exception:
            return False

        theta = np.zeros(n)
        for k, idx in enumerate(mask):
            theta[idx] = theta_red[k]

        max_loading = 0.0
        for line in state.lines:
            if not line.is_online:
                continue
            i, j = line.from_bus, line.to_bus
            flow = (theta[i] - theta[j]) / line.x
            if line.rate_a > 0:
                loading = abs(flow) / line.rate_a
                max_loading = max(max_loading, loading)

        # Conservative threshold for quick feasibility
        return max_loading < 0.9
    
    def _save_checkpoint(self, iteration: int) -> None:
        """Save intermediate checkpoint"""
        checkpoint_dir = os.path.join(self.config.result_save_path, 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        checkpoint_file = os.path.join(checkpoint_dir, f'checkpoint_{iteration}.json')
        
        data = {
            'iteration': iteration,
            'best_value': float(self.bayesian_optimizer.best_value),
            'evaluation_count': self.evaluation_count,
        }
        
        with open(checkpoint_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    def _save_final_results(self, result: OptimizationResult) -> None:
        """Save final optimization results"""
        os.makedirs(self.config.result_save_path, exist_ok=True)
        
        result_file = os.path.join(self.config.result_save_path, 'optimization_result.json')
        
        # Convert to serializable format
        data = {
            'best_objective_value': float(result.best_objective_value),
            'total_evaluations': result.total_evaluations,
            'convergence_iteration': result.convergence_iteration,
            'metadata': result.metadata,
            'hypotheses': [h.hypothesis_text for h in result.cognitive_hypotheses],
        }
        
        with open(result_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        if self.config.verbose > 0:
            print(f"\n💾 Results saved to: {result_file}")

    def generate_param_names(
        self,
        state: PowerGridState
    ) -> List[str]:
    

        param_names = []

        # Generator base
        for gen in state.generators:
            param_names.append(f"P_gen_{gen.bus_id}")
            param_names.append(f"Q_gen_{gen.bus_id}")

        # Loads base
        for load in state.loads:
                param_names.append(f"P_load_{load.bus_id}")
                param_names.append(f"Q_load_{load.bus_id}")

        # Renewable base
        for ren in state.renewables:
            param_names.append(f"P_ren_{ren.id}")

        for storage in state.storages:
            param_names.append(f"P_storage_{storage.id}")

        for bus in state.buses:
            if bus.bus_type in (BusType.SLACK, BusType.PV):
                param_names.append(f"V_bus_{bus.id}")
        return param_names
