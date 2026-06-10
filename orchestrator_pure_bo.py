"""
Pure Bayesian Optimization Orchestrator (No LLM Cognitive Agent)

This module provides a baseline BO loop with the same structure as the
LLM-guided orchestrator, but without any cognitive agent involvement.
"""

from pathlib import Path
import json
import os
import time
from typing import List, Tuple, Optional

import numpy as np

from models import (
    CognitiveHypothesis,
    N1Contingency,
    OptimizationResult,
    PowerGridState,
    StrategicGoal,
)
from config import SystemConfig, TransientStabilityConfig
from bayesian_optimizer import CognitiveGuidedBO, CognitiveGuidedInfiniteGPBO
from boundary_generator import HierarchicalBoundaryGenerator
from simulator_pypower import PowerGridSimulatorPYPOWER
from base_state_io import load_base_vector, load_base_state
from transient_stability_psat import PSATTransientStabilityChecker


class ACOCGAFOrchestratorPureBO:
    """
    Pure BO orchestrator for benchmarking.

    This mirrors the LLM-guided pipeline but removes all cognitive agent
    interactions. A neutral hypothesis is used only to satisfy the boundary
    generator interface.
    """

    def __init__(
        self,
        config: SystemConfig,
        initial_state: PowerGridState,
        contingencies: List[N1Contingency],
    ):
        self.config = config
        self.initial_state = initial_state
        self.contingencies = contingencies

        np.random.seed(config.random_seed)

        self._initialize_components()

        self.current_iteration = 0
        self.evaluation_count = 0
        self.optimization_history: List[Tuple[np.ndarray, float]] = []
        self.neutral_hypothesis: Optional[CognitiveHypothesis] = None

        if config.verbose > 0:
            print("=" * 70)
            print("ACOC-GAF Pure BO Initialized")
            print("=" * 70)

    def _initialize_components(self) -> None:
        self.bayesian_optimizer = None

        self.boundary_generator = HierarchicalBoundaryGenerator(
            self.config.boundary_generator
        )

        corridor_ids = self._build_corridor_ids(self.initial_state)
        self.simulator = PowerGridSimulatorPYPOWER(
            self.config.simulator,
            self.contingencies,
            corridor_ids,
        )

        ts_cfg = TransientStabilityConfig()
        min_stop_time = ts_cfg.fault_clearing_time + ts_cfg.post_fault_assessment_delay + 1.0
        if ts_cfg.simulation_stop_time is None or ts_cfg.simulation_stop_time < min_stop_time:
            ts_cfg.simulation_stop_time = float(min_stop_time)

        self.transient_checker = None
        if self.config.transient_stability.enabled:
            self.transient_checker = PSATTransientStabilityChecker(
                ts_cfg,
                result_root=self.config.result_save_path,
                verbose=self.config.verbose,
            )

    def _build_corridor_ids(self, state: PowerGridState) -> List[int]:
        corridor_ids: List[int] = []

        if SystemConfig.grid_line == "Horizontal":
            corridor_fr = (6, 4, 12, 15, 15, 20)
            corridor_to = (7, 5, 13, 18, 23, 21)
        elif SystemConfig.grid_line == "Vertical":
            corridor_fr = (5, 4, 3, 16, 24)
            corridor_to = (6, 5, 13, 17, 25)
        elif SystemConfig.grid_line == "Horizontal_118":
            corridor_fr = (22, 29, 46, 48, 48, 63, 59, 60)
            corridor_to = (23, 37, 68, 68, 65, 64, 61, 61)
        else:
            corridor_fr = ()
            corridor_to = ()

        for i in range(len(corridor_to)):
            for ln in state.lines:
                if ln.from_bus == corridor_fr[i] and ln.to_bus == corridor_to[i]:
                    corridor_ids.append(ln.id)
        return corridor_ids

    def _build_neutral_hypothesis(self) -> CognitiveHypothesis:
        return CognitiveHypothesis(
            hypothesis_text="Pure BO baseline (no cognitive agent)",
            generation_pattern={},
            load_pattern={},
            renewable_pattern={},
            storage_pattern={},
            voltage_pattern={},
            focus_contingency=None,
            search_space_prior={},
            confidence=0.0,
        )

    def optimize(self, strategic_goal: StrategicGoal) -> OptimizationResult:
        if self.config.verbose > 0:
            print("Strategic goal:", strategic_goal.description)
            print("Objective type:", strategic_goal.objective_type)

        start_time = time.time()

        if self.config.verbose > 0:
            print("Phase 0: Loading base state")

        vec, param_names = load_base_vector("./base_state_results/base_state_118.npz")
        if self.config.verbose > 0:
            print("Pre parameter length:", len(vec))

        base_state, param_names = load_base_state(
            "./base_state_results/base_state_118.npz", self.initial_state
        )

        if self.config.verbose > 0:
            print("Phase 1: Generating neutral boundaries")

        self.neutral_hypothesis = self._build_neutral_hypothesis()
        bounds, param_names = self.boundary_generator.generate_boundaries(
            base_state, self.neutral_hypothesis
        )

        if self.config.verbose > 0:
            print("Search space dimension:", len(bounds))

        input_dim = len(bounds)
        if self.config.bayesian_optimizer.use_infinite_gp:
            self.bayesian_optimizer = CognitiveGuidedInfiniteGPBO(
                self.config.bayesian_optimizer,
                input_dim,
                None,
                use_thompson_sampling=self.config.bayesian_optimizer.use_thompson_sampling,
                cognitive_guidance_weight=0.0,
            )
        else:
            self.bayesian_optimizer = CognitiveGuidedBO(
                self.config.bayesian_optimizer,
                cognitive_guidance_weight=0.0,
            )

        if self.config.verbose > 0:
            print(
                "Phase 2: Initial sampling ({} samples)".format(
                    self.config.bayesian_optimizer.n_initial_samples
                )
            )

        X_init, y_init = self._initial_sampling(base_state, bounds)

        for i, x in enumerate(X_init):
            if self.transient_checker is not None:
                transient_outcome = self.transient_checker.evaluate_candidate(
                    x_next=x,
                    state_template=base_state,
                    param_names=param_names,
                    iteration=0,
                )
                if not transient_outcome.passed:
                    y_init[i] = -1e9

        self.bayesian_optimizer.update(X_init, y_init)

        if self.config.verbose > 0:
            best_objective, _, _ = self.simulator.evaluate(base_state)
            print("Initial sampling complete")
            print("Best objective:", best_objective)

        if self.config.verbose > 0:
            print("Phase 3: Bayesian optimization loop")
            print("Max iterations:", self.config.bayesian_optimizer.n_max_iterations)

        max_iters = self.config.bayesian_optimizer.n_max_iterations
        n_init = self.config.bayesian_optimizer.n_initial_samples

        best_acq = -np.inf

        for iteration in range(n_init, max_iters):
            self.current_iteration = iteration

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
                print("Current best objective:", best_acq)

            self.bayesian_optimizer.update(
                x_next.reshape(1, -1),
                np.array([best_acq]),
            )

            if self.config.verbose > 0 and (iteration + 1) % 5 == 0:
                best_state = self._reconstruct_state_from_vector(
                    self.bayesian_optimizer.best_x,
                    base_state,
                )
                self._enforce_power_balance(best_state)
                print("Iteration {}/{}".format(iteration + 1, max_iters))
                print(
                    "Best objective (current): {:.4f} | Best objective (global): {:.4f}".format(
                        best_acq,
                        self.bayesian_optimizer.best_value,
                    )
                )

            if self.config.save_intermediate_results and (iteration + 1) % 50 == 0:
                self._save_checkpoint(iteration)

        if self.config.verbose > 0:
            print("Optimization complete")
            print("Total evaluations:", self.evaluation_count)
            print("Best objective value:", self.bayesian_optimizer.best_value)

        best_state = self._reconstruct_state_from_vector(
            self.bayesian_optimizer.best_x,
            base_state,
        )
        self._enforce_power_balance(best_state)

        final_objective, final_pf, final_security = self.simulator.evaluate(best_state)

        best_transient = None
        if self.transient_checker is not None:
            best_transient = self.transient_checker.evaluate_candidate(
                x_next=self.bayesian_optimizer.best_x,
                state_template=base_state,
                param_names=param_names,
                iteration=0,
            )

        best_x = {k: v for k, v in zip(param_names, best_state.to_vector())}

        if best_transient is not None:
            out_path = Path(self.config.result_save_path) / "transient_psat_check_result.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(best_transient.details, indent=2), encoding="utf-8")

        result = OptimizationResult(
            best_x=best_x,
            best_state=best_state,
            best_objective_value=final_objective,
            power_flow_result=final_pf,
            security_result=final_security,
            optimization_history=self.optimization_history,
            total_evaluations=self.evaluation_count,
            convergence_iteration=self.current_iteration,
            cognitive_hypotheses=[self.neutral_hypothesis] if self.neutral_hypothesis else [],
            metadata={
                "strategic_goal": strategic_goal.description,
                "execution_time": time.time() - start_time,
                "mode": "pure_bo",
            },
        )

        if self.config.save_intermediate_results:
            self._save_final_results(result)

        return result

    def _initial_sampling(
        self,
        base_state: PowerGridState,
        bounds: List[Tuple[float, float]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_samples = self.config.bayesian_optimizer.n_initial_samples
        n_dims = len(bounds)

        samples = np.random.rand(n_samples, n_dims)
        for i in range(n_dims):
            lower, upper = bounds[i]
            samples[:, i] = lower + samples[:, i] * (upper - lower)

        try:
            base_vec = base_state.to_vector()
            if base_vec.shape[0] == n_dims:
                samples[0] = base_vec
        except Exception:
            pass

        objectives: List[float] = []
        accepted: List[np.ndarray] = []
        max_tries = n_samples * 10
        tries = 0
        i = 0
        while len(accepted) < n_samples and tries < max_tries:
            candidate = samples[i % samples.shape[0]]
            if self._dc_feasible(candidate, base_state):
                accepted.append(candidate)
            i += 1
            tries += 1

        if len(accepted) < n_samples:
            accepted = list(samples[:n_samples])

        for s in accepted[:n_samples]:
            obj = self._evaluate_objective(s, base_state)
            objectives.append(obj)

        return np.array(accepted[:n_samples]), np.array(objectives)

    def _evaluate_objective(
        self,
        x: np.ndarray,
        base_state: PowerGridState,
    ) -> float:
        state = self._reconstruct_state_from_vector(x, base_state)
        self._enforce_power_balance(state)

        objective_value, _, _ = self.simulator.evaluate(state)

        self.optimization_history.append((x.copy(), objective_value))
        self.evaluation_count += 1

        return objective_value

    def _enforce_power_balance(self, state: PowerGridState, tol: float = 1e-3) -> None:
        total_gen = state.get_total_generation()
        total_load = state.get_total_load()
        total_ren = state.get_total_renewable()
        storage_net = sum(s.get_net_power() for s in state.storages)

        imbalance = (total_gen + total_ren + storage_net) - total_load
        if abs(imbalance) <= tol:
            return

        q_supply = 0.0
        q_demand = 0.0
        for gen in state.generators:
            q_supply += gen.q_gen
        if state.renewables:
            for ren in state.renewables:
                q_supply += ren.q_output
        for load in state.loads:
            q_demand += load.q_load

        q_imbalance = q_supply - q_demand * 1.08
        q_frac = []
        for gen in state.generators:
            q_frac.append(gen.q_gen / q_supply)

        for gen in state.generators:
            gen.q_gen = max(gen.q_min, min(gen.q_gen - q_imbalance * q_frac[gen.id], gen.q_max))

        if SystemConfig.grid_line == "Horizontal":
            movable_gen_bus = [30, 31, 33, 32, 35, 34]
        elif SystemConfig.grid_line == "Vertical":
            movable_gen_bus = [30, 31, 32, 33, 34, 35, 37]
        elif SystemConfig.grid_line == "Horizontal_118":
            movable_gen_bus = [
                23, 37, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75,
                76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91,
                92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106,
                107, 108, 109, 110, 111, 113, 114, 115,
            ]
        else:
            movable_gen_bus = []

        movable_gen = [g for g in state.generators if g.bus_id in movable_gen_bus]
        total_movable = sum(g.p_gen for g in movable_gen)

        if total_movable <= 0:
            return

        if imbalance > 0:
            reducible = [g.p_gen - g.p_min for g in movable_gen]
            total_reducible = sum(reducible)
            if total_reducible <= 0:
                return
            for g in movable_gen:
                frac = g.p_gen / total_movable
                change = frac * imbalance
                g.p_gen = max(g.p_min, g.p_gen - change)
        else:
            increase = -imbalance
            headroom = [g.p_max - g.p_gen for g in movable_gen]
            total_headroom = sum(headroom)
            if total_headroom <= 0:
                return
            for g in movable_gen:
                frac = g.p_gen / total_movable
                change = frac * increase
                g.p_gen = min(g.p_max, g.p_gen + change)

    def _reconstruct_state_from_vector(
        self,
        x: np.ndarray,
        base_state: PowerGridState,
    ) -> PowerGridState:
        import copy

        state = copy.deepcopy(base_state)
        state.from_vector(x)
        return state

    def _dc_feasible(self, x: np.ndarray, base_state: PowerGridState) -> bool:
        import copy

        state = copy.deepcopy(base_state)
        state.from_vector(x)
        self._enforce_power_balance(state)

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

        return max_loading < 0.9

    def _save_checkpoint(self, iteration: int) -> None:
        checkpoint_dir = os.path.join(self.config.result_save_path, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_file = os.path.join(checkpoint_dir, f"checkpoint_{iteration}.json")

        data = {
            "iteration": iteration,
            "best_value": float(self.bayesian_optimizer.best_value),
            "evaluation_count": self.evaluation_count,
        }

        with open(checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def _save_final_results(self, result: OptimizationResult) -> None:
        os.makedirs(self.config.result_save_path, exist_ok=True)

        result_file = os.path.join(self.config.result_save_path, "optimization_result.json")

        data = {
            "best_objective_value": float(result.best_objective_value),
            "total_evaluations": result.total_evaluations,
            "convergence_iteration": result.convergence_iteration,
            "metadata": result.metadata,
            "hypotheses": [h.hypothesis_text for h in result.cognitive_hypotheses],
        }

        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
