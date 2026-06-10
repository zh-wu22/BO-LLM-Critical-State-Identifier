"""
Hierarchical Boundary Generation Model

Translates cognitive agent's macroscopic hypothesis into concrete
parameter boundaries for Bayesian optimization.

Implements a simplified DC-OPF model to find a base operating point
that satisfies the hypothesis, then defines a search space around it.

Mathematical Formulation:
min Σ (P_G,i - P_target)² + (P_L,j - P_target)²
s.t. Σ P_G = Σ P_L (power balance)
     B*θ = P_G - P_L (DC power flow)
     |P_flow| ≤ P_max (line limits)
     P_min ≤ P_G ≤ P_max
"""

import numpy as np
from typing import List, Tuple, Dict, Any
from scipy.optimize import linprog, minimize
import copy

from models import (
    PowerGridState,
    CognitiveHypothesis,
    Bus,
    BusType,
    Generator,
    Load,
    TransmissionLine,
)
from config import HierarchicalBoundaryConfig, SystemConfig


class SimplifiedOPF:
    """
    Simplified Optimal Power Flow using DC approximation.
    
    DC Power Flow Assumptions:
    - Voltage magnitudes = 1.0 p.u.
    - Small angle differences: sin(θ) ≈ θ, cos(θ) ≈ 1
    - Neglect line resistances
    - P_ij = (θ_i - θ_j) / X_ij
    """
    
    def __init__(self, config: HierarchicalBoundaryConfig):
        self.config = config
        self.B_matrix = None  # DC susceptance matrix
    
    def build_b_matrix(self, state: PowerGridState) -> np.ndarray:
        """
        Build DC susceptance matrix B.
        
        B[i,j] = -1/X_ij for connected buses
        B[i,i] = Σ 1/X_ik for all k connected to i
        """
        n_buses = len(state.buses)
        B = np.zeros((n_buses, n_buses))
        
        for line in state.lines:
            if not line.is_online or abs(line.x) < 1e-10:
                continue
            
            i, j = line.from_bus, line.to_bus
            b_ij = 1.0 / line.x
            
            B[i, j] -= b_ij
            B[j, i] -= b_ij
            B[i, i] += b_ij
            B[j, j] += b_ij
        
        self.B_matrix = B
        return B
    
    def solve(
        self,
        state: PowerGridState,
        p_gen_targets: Dict[int, float],
        p_load_targets: Dict[int, float]
    ) -> PowerGridState:
        """
        Solve simplified OPF to find base operating point.
        
        Args:
            state: Initial grid state
            p_gen_targets: Target generation {gen_id: target_power}
            p_load_targets: Target loads {load_id: target_power}
            
        Returns:
            Updated PowerGridState
        """
        # Build B matrix
        self.build_b_matrix(state)
        
        # Construct optimization problem
        n_gen = len(state.generators)
        n_load = len(state.loads)
        n_ren = len(state.renewables)
        n_stor = len(state.storages)
        n_vars = n_gen + n_load
        
        # Objective: minimize deviation from targets
        def objective(x):
            p_gen = x[:n_gen]
            #p_load = x[n_gen:]
            
            cost = 0.0
            for i, gen in enumerate(state.generators):
                target = p_gen_targets.get(gen.bus_id, gen.p_gen)
                cost += (p_gen[i] - target) ** 2
            
            # for j, load in enumerate(state.loads):
            #     target = p_load_targets.get(load.bus_id, load.p_load)
            #     cost += (p_load[j] - target) ** 2
            
            # Power balance penalty
            if self.config.enforce_power_balance:
                total_gen = state.get_total_generation()
                total_load = state.get_total_load()
                total_ren = state.get_total_renewable()
                storage_net = sum(s.get_net_power() for s in state.storages)
                imbalance = (total_gen + total_ren + storage_net) - total_load
                cost += self.config.penalty_power_imbalance * imbalance ** 2
            
            return cost
        
        # Bounds
        bounds = []
        for gen in state.generators:
            bounds.append((gen.p_min, gen.p_max))
        for load in state.loads:
            bounds.append((0, load.p_load * 1.5))  # Allow load variation
        
        # Initial guess
        x0 = []
        for gen in state.generators:
            x0.append(gen.p_gen)
        for load in state.loads:
            x0.append(load.p_load)
        x0 = np.array(x0)
        
        # Solve
        result = minimize(objective, x0, bounds=bounds, method='SLSQP')
        
        # Update state
        updated_state = copy.deepcopy(state)
        p_gen_opt = result.x[:n_gen]
        p_load_opt = result.x[n_gen:]
        
        for i, gen in enumerate(updated_state.generators):
            gen.p_gen = p_gen_opt[i]
        
        for j, load in enumerate(updated_state.loads):
            p_old = float(load.p_load)
            q_old = float(load.q_load)
            p_new = float(p_load_opt[j])
            load.p_load = p_new
            if abs(p_old) > 1e-12:
                load.q_load = q_old * (p_new / p_old)
            else:
                load.q_load = 0.0
        
        return updated_state


class HierarchicalBoundaryGenerator:
    """
    Hierarchical boundary generation from cognitive hypothesis.
    
    Workflow:
    1. Parse cognitive hypothesis for parameter targets
    2. Solve simplified OPF to find base point x_0
    3. Define search space X_H = [x_0 - δ, x_0 + δ]
    """
    
    def __init__(self, config: HierarchicalBoundaryConfig):
        self.config = config
        self.opf_solver = SimplifiedOPF(config)


    def generate_base_state(
        self,
        state: PowerGridState,
        hypothesis: CognitiveHypothesis
    ) -> List[str]:
    
        # Step 1: Extract targets from hypothesis
        p_gen_targets, q_gen_targets = self._extract_generation_targets_2(state, hypothesis)
        p_ren_targets = self._extract_renewable_targets(state, hypothesis)
        p_stor_targets = self._extract_storage_targets(state, hypothesis)
        volt_targets = self._extract_bus_voltage_targets(state, hypothesis)
        
        # Step 3: Define boundaries around base point
        base = []
        param_names = []

        # Generator base
        for gen in state.generators:
            if p_gen_targets.get(gen.bus_id):
                base.append(p_gen_targets.get(gen.bus_id))
            else :
                base.append(gen.p_gen)
            
            param_names.append(f"P_gen_{gen.bus_id}")

            if q_gen_targets.get(gen.bus_id):
                base.append(q_gen_targets.get(gen.bus_id))
            else:
                base.append(gen.q_gen)

            param_names.append(f"Q_gen_{gen.bus_id}")

        # Loads base
        for load in state.loads:
                base.append(load.p_load)
                base.append(load.q_load)
            
                param_names.append(f"P_load_{load.bus_id}")
                param_names.append(f"Q_load_{load.bus_id}")

        # Renewable base
        for ren in state.renewables:
            if p_ren_targets.get(ren.id):
                base.append(p_ren_targets.get(ren.id))
            else:
                base.append(ren.p_output)
            param_names.append(f"P_ren_{ren.id}")

        for storage in state.storages:
            if p_stor_targets.get(storage.bus_id):
                base.append(p_stor_targets.get(storage.bus_id))
            else:
                base.append(storage.get_net_power())
            param_names.append(f"P_storage_{storage.id}")

        for bus in state.buses:
            if bus.bus_type in (BusType.SLACK, BusType.PV):
                if volt_targets.get(bus.id):
                    base.append(volt_targets.get(bus.id))
                else:
                    base.append(bus.v_magnitude)
                
                param_names.append(f"V_bus_{bus.id}")
        return base, param_names
    
    
    def generate_boundaries(
        self,
        state: PowerGridState,
        hypothesis: CognitiveHypothesis
    ) -> Tuple[PowerGridState, List[Tuple[float, float]], List[str]]:
        """
        Generate search space boundaries from hypothesis.
        
        Args:
            state: Base power grid state
            hypothesis: Cognitive hypothesis from agent
            
        Returns:
            Tuple of (base_state, bounds, param_names)
            - base_state: Base operating point x_0
            - bounds: List of (min, max) for each parameter
            - param_names: Parameter names for interpretation
        """
        
        # Step 1: Extract targets from hypothesis
        
        p_gen_targets, q_gen_targets = self._extract_generation_targets_2(state, hypothesis)
        p_ren_targets = self._extract_renewable_targets(state, hypothesis)
        p_stor_targets = self._extract_storage_targets(state, hypothesis)
        volt_targets = self._extract_bus_voltage_targets(state, hypothesis)
        p_load_targets, q_load_targets = self._extract_load_targets_2(state, hypothesis)
        p_gen_avg = {}
        p_load_avg = {}
        for bus_id, p in p_gen_targets.items():
            p_gen_avg[bus_id] = (p[0] + p[1])/2.0
        # for bus_id, p in p_load_targets.items():
        #     p_load_avg[bus_id] = (p[0] + p[1])/2.0
        for loads in state.loads:
            p_load_avg[loads.bus_id] = loads.p_load


        #base_state = self.opf_solver.solve(state, p_gen_avg, p_load_avg)
        
        # Step 3: Define boundaries around base point
        bounds = []
        param_names = []

        # Generator bounds
        for gen in state.generators:
            margin = self.config.boundary_margin * (gen.p_max - gen.p_min)
            margin = np.clip(margin, self.config.min_boundary_size * gen.p_max,
                           self.config.max_boundary_size * gen.p_max)
            
            if p_gen_targets.get(gen.bus_id):
                if SystemConfig.grid_line == 'Horizontal':
                    movable_gens = [30,31,33,32,35,34]
                elif SystemConfig.grid_line == 'Vertical':
                    movable_gens = [30,31,32,33,34,35,37]
                elif SystemConfig.grid_line == 'Horizontal_118':
                    #movable_gens = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]
                    movable_gens = [23, 37, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115]
                if gen.bus_id in movable_gens:
                #if gen.bus_id in state.generators:
                    lower = max(gen.p_min, p_gen_targets.get(gen.bus_id)[0])
                    upper = min(gen.p_max, p_gen_targets.get(gen.bus_id)[1])
                else:
                    lower = gen.p_gen
                    upper = gen.p_gen
            else:
                if SystemConfig.grid_line == 'Horizontal':
                    movable_gens = [30,31,33,32,35,34]
                elif SystemConfig.grid_line == 'Vertical':
                    movable_gens = [30,31,32,33,34,35,37]
                elif SystemConfig.grid_line == 'Horizontal_118':
                    #movable_gens = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]
                    movable_gens = [23, 37, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115]
                
                if gen.bus_id in movable_gens:
                #if gen.bus_id in state.generators:
                    lower = gen.p_min
                    upper = gen.p_max
                else:
                    lower = gen.p_gen
                    upper = gen.p_gen


                # lower = max(gen.p_min, gen.p_gen - margin)
                # upper = min(gen.p_max, gen.p_gen + margin)
                #lower = gen.p_min
                #upper = gen.p_max
            bounds.append((lower, upper))
            param_names.append(f"P_gen_{gen.bus_id}")
        # Generator reactive power bounds (Q)
        for gen in state.generators:
            q_lower = getattr(gen, 'q_min', None)
            q_upper = getattr(gen, 'q_max', None)
            if q_gen_targets.get(gen.bus_id):
                    q_lower = max(q_lower, q_gen_targets.get(gen.bus_id)[0])
                    q_upper = min(q_upper, q_gen_targets.get(gen.bus_id)[1])
            else:
                q_lower = gen.q_max
                q_upper = gen.q_min
            if q_lower is None or q_upper is None:
                # Fallback wide range if Q limits not provided
                q_lower = -abs(gen.p_max)
                q_upper = abs(gen.p_max)
            bounds.append((q_lower, q_upper))
            param_names.append(f"Q_gen_{gen.bus_id}")
        

        # # Load reactive power bounds (Q_load)
        # for load in state.loads:
        #     if getattr(self.config, 'optimize_generators_only', False):
        #         q_lower = q_upper = load.q_load
        #     else:
        #         if abs(load.q_load) > 1e-6:
        #             if p_load_targets.get(load.bus_id):
        #                 if load.bus_id in [0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]:
        #                     q_lower  =  p_load_targets.get(load.bus_id)[0]/load.p_load * load.q_load
        #                     q_upper  =  p_load_targets.get(load.bus_id)[1]/load.p_load * load.q_load

        #             else:
        #                 # q_lower = load.q_load - margin_q
        #                 # q_upper = load.q_load + margin_q
        #                 q_lower = load.q_load
        #                 q_upper = load.q_load
        #         else:
        #             # Fallback to ±50% of active load if Q not provided
        #             q_lower = 0.5 * load.p_load
        #             q_upper = 0.5 * load.p_load

        #     bounds.append((q_lower, q_upper))
        #     param_names.append(f"Q_load_{load.bus_id}")

        # Load bounds
        for load in state.loads:
            if getattr(self.config, 'optimize_generators_only', False):
                # Fix loads at base value (single-point interval)
                lower = upper = load.p_load
            else:
                margin = self.config.boundary_margin * load.p_load
                margin = max(margin, self.config.min_boundary_size * load.p_load)
                if p_load_targets.get(load.bus_id):
                    if SystemConfig.grid_line == 'Horizontal':
                        movable_loads = [0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]
                    elif SystemConfig.grid_line == 'Vertical':
                        movable_loads = [0,1,2,3,4,6,7,8,17,24,29,36,38]
                    elif SystemConfig.grid_line == 'Horizontal_118':
                        movable_loads = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]
                        #movable_loads = [23, 37, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115]
                    if load.bus_id in movable_loads:
                    #if load.bus_id in state.loads:
                        lower = max(0, p_load_targets.get(load.bus_id)[0])
                        upper = p_load_targets.get(load.bus_id)[1]
                    else:
                        lower = load.p_load 
                        upper = load.p_load
                else:
                    if SystemConfig.grid_line == 'Horizontal':
                        movable_loads = [0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]
                    elif SystemConfig.grid_line == 'Vertical':
                        movable_loads = [0,1,2,3,4,6,7,8,17,24,29,36,38]
                    elif SystemConfig.grid_line == 'Horizontal_118':
                        movable_loads = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]
                        #movable_loads = [23, 37, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115]
                    if load.bus_id in movable_loads:
                        lower = max(0, load.p_load - margin)
                        upper = load.p_load + margin
                    else:
                        lower = load.p_load 
                        upper = load.p_load 

                    # lower = max(0, load.p_load - margin)
                    # upper = load.p_load + margin
                    # lower = load.p_load 
                    # upper = load.p_load 
            bounds.append((lower, upper))
            param_names.append(f"P_load_{load.bus_id}")


        # Load reactive power bounds (Q_load)
        for load in state.loads:
            if getattr(self.config, 'optimize_generators_only', False):
                q_lower = q_upper = load.q_load
            else:
                    margin_q = self.config.boundary_margin * abs(load.q_load)
                    if q_load_targets.get(load.bus_id):
                        # q_lower = load.q_load
                        # q_upper = load.q_load
                        q_lower = q_load_targets.get(load.bus_id)[0]
                        q_upper = q_load_targets.get(load.bus_id)[1]

                    else:
                        # q_lower = load.q_load - margin_q
                        # q_upper = load.q_load + margin_q
                        q_lower = load.q_load
                        q_upper = load.q_load

            bounds.append((q_lower, q_upper))
            param_names.append(f"Q_load_{load.bus_id}")
        
        # Renewable bounds
        for ren in state.renewables:
            if getattr(self.config, 'optimize_generators_only', False):
                lower = upper = ren.p_output
            else:
                if p_ren_targets.get(ren.bus_id):
                    lower = max(0,p_ren_targets.get(ren.bus_id)[0])
                    upper = min(ren.p_max,p_ren_targets.get(ren.bus_id)[1])
                else:
                    margin = self.config.boundary_margin * ren.p_max
                    lower = max(0, ren.p_output - margin)
                    upper = min(ren.p_max, ren.p_output + margin)

            bounds.append((lower, upper))
            param_names.append(f"P_ren_{ren.id}")
        
        # Storage bounds
        for storage in state.storages:
            if getattr(self.config, 'optimize_generators_only', False):
                lower = upper = storage.get_net_power()
            else:
                if p_stor_targets.get(storage.bus_id):
                    lower = max(-storage.p_max,p_stor_targets.get(storage.bus_id)[0])
                    upper = min(storage.p_max,p_stor_targets.get(storage.bus_id)[1])
                else:
                    margin = self.config.boundary_margin * storage.p_max
                    lower = -storage.p_max
                    upper = storage.p_max

            bounds.append((lower, upper))
            param_names.append(f"P_storage_{storage.id}")
        # Voltage setpoint bounds for controllable buses (SLACK and PV)
        for bus in state.buses:
            if bus.bus_type in (BusType.SLACK, BusType.PV):

                if volt_targets.get(bus.id):
                    v_lower = max(bus.v_min,volt_targets.get(bus.id)[0])
                    v_upper = min(bus.v_max, volt_targets.get(bus.id)[1])
                    print(v_lower, v_upper)
                else:
                    v_lower = getattr(bus, 'v_min', 0.9)
                    v_upper = getattr(bus, 'v_max', 1.1)
                bounds.append((v_lower, v_upper))
                param_names.append(f"V_bus_{bus.id}")

        # --- Sanitization: ensure bounds are numeric and lower < upper ---
        clean_bounds: List[Tuple[float, float]] = []
        min_size = getattr(self.config, 'min_boundary_size', 1e-3)

        for i, (low, up) in enumerate(bounds):
            # attempt to coerce to floats
            try:
                low_f = float(low)
            except Exception:
                low_f = 0.0
            try:
                up_f = float(up)
            except Exception:
                up_f = low_f + min_size

            # replace NaNs
            if np.isnan(low_f):
                low_f = 0.0
            if np.isnan(up_f):
                up_f = low_f + min_size

            # if bounds reversed, swap
            if low_f > up_f:
                low_f, up_f = up_f, low_f

            # # if still invalid or zero-width, expand symmetrically to meet min_size
            # if up_f - low_f < min_size:
            #     center = (low_f + up_f) / 2.0
            #     low_f = center - min_size / 2.0
            #     up_f = center + min_size / 2.0

            clean_bounds.append((low_f, up_f))

        bounds = clean_bounds

        return bounds, param_names
    
    def _extract_generation_targets(
        self,
        state: PowerGridState,
        hypothesis: CognitiveHypothesis
    ) -> Dict[int, float]:
        """Extract generation targets from hypothesis"""
        targets = {}
        gen_pattern = hypothesis.generation_pattern or {}

        def _parse_range(raw):
            """Return (range, id_list) 
            and id_list is optional list of component ids referenced by the pattern.
            Supported raw formats:
            - [min, max] -> returns average
            - [[id1,id2,...], [min,max]] -> returns average of second list and id list
            - [[id1,id2,...], scalar] -> returns scalar and id list
            - scalar -> returns scalar
            """
            try:
                # Case: tuple/list length 2
                if isinstance(raw, (list, tuple)) and len(raw) == 2:
                    a, b = raw
                    # ids + range
                    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(b) == 2 and all(isinstance(x, (int, float)) for x in b):
                        return float((b[0] + b[1]) / 2.0), list(a)
                    # ids + scalar
                    if isinstance(a, (list, tuple)) and isinstance(b, (int, float)):
                        return float(b), list(a)
                    # numeric range
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                        return float((a + b) / 2.0), None
                # Simple numeric range as list
                if isinstance(raw, (list, tuple)) and len(raw) == 2 and all(isinstance(x, (int, float)) for x in raw):
                    return float((raw[0] + raw[1]) / 2.0), None
                # Single scalar
                if isinstance(raw, (int, float)):
                    return float(raw), None
            except Exception:
                pass
            return None, None

        # Build a quick map from bus id to bus area/name for matching
        bus_by_id = {b.id: b for b in state.buses}

        for pattern_name, raw in gen_pattern.items():
            range, id_list = _parse_range(raw)
            matched = False
            for gen in state.generators:
                # print("pattern_name:\t",pattern_name)
                # print("raw:\t",raw)
                # print("range:\t",range)
                if range is None:
                    # Could be a string region name or other descriptor; attempt basic matches
                    pn = str(pattern_name)
                    # Match by explicit generator id string
                    try:
                        if int(pn) == gen.bus_id:
                            targets[gen.bus_id] = gen.p_max * 1.0
                            matched = True
                            break
                    except Exception:
                        pass

                    # Match by zone name like 'zone_20' using bus area
                    if pn.lower().startswith('bus'):
                        bus = bus_by_id.get(gen.bus_id)
                        if bus and bus.area == pn:
                            # default to 100% if no range specified
                            targets[gen.bus_id] = gen.p_max * 1.0
                            matched = True
                            break
                    # fallback: if pattern mentions 'gen' assume it targets generators
                    if 'gen' in pn.lower() or 'generators' in pn.lower():
                        targets[gen.bus_id] = gen.p_max * 1.0
                        matched = True
                        break
                    continue

                # If id list provided, check membership
                if id_list is not None:
                    if gen.bus_id in id_list:
                        targets[gen.bus_id] = range
                        matched = True
                        break

                # Otherwise, try to match by pattern_name describing a zone or group
                pn = str(pattern_name)
                if pn.lower().startswith('bus'):
                    bus = bus_by_id.get(gen.bus_id)
                    id = pn.strip().lower().split('_')[-1]
                    if bus.id == int(id):
                        targets[gen.bus_id] = range
                        matched = True
                        break

                # If pattern_name is a generic generators key, apply to all
                if 'gen' in pn.lower() or 'generator' in pn.lower() or pn.lower() in ('generators', 'all'):
                    id = pn.strip().lower().split('_')[1]
                    if isinstance(int(id), int):
                        if gen.bus_id ==  int(id):
                            #print("\n generation targets:\n",range)
                            targets[gen.bus_id] = range
                            matched = True
                    elif isinstance(list(id),list):
                        for id_num in list(id):
                            if gen.bus_id ==  id_num:
                                #print("\n generation targets:\n",range)
                                targets[gen.bus_id] = range
                                matched = True
                    break
            
            print("Targets",targets)
            # If no pattern matched, leave generator base unchanged (use current p_gen)
            if not matched:
                targets[gen.bus_id] = gen.p_gen
        
        return targets
    

    def _extract_generation_targets_2(
        self,
        state: PowerGridState,
        hypothesis: CognitiveHypothesis
    ) -> Dict[int, float]:
        """Extract generation targets from hypothesis"""
        p_targets = {}
        q_targets = {}
        gen_pattern = hypothesis.generation_pattern or {}

        for pattern_name, range in gen_pattern.items():
            matched = False
            for gen in state.generators:
                # print("pattern_name:\t",pattern_name)
                # print("raw:\t",raw)
                # print("range:\t",range)
               
                # Otherwise, try to match by pattern_name describing a zone or group
                pn = str(pattern_name)

                # If pattern_name is a generic generators key, apply to all
                if 'gen' in pn.lower() or 'generator' in pn.lower() or 'generators' in pn.lower():
                    id = pn.strip().lower().split('_')[1]
                    if gen.bus_id ==  int(id):
                        if pn.split('_')[-1].lower() == 'p':
                            #print("\n generation targets:\n",range)
                            p_targets[gen.bus_id] = range
                            matched = True
                            break

                        elif pn.split('_')[-1].lower() == 'q':
                            #print("\n generation targets:\n",range)
                            q_targets[gen.bus_id] = range
                            matched = True
                            break
            
        print("P Targets",p_targets)
        print("Q Targets",q_targets)
        return p_targets, q_targets
    

    def _extract_load_targets_2(
        self,
        state: PowerGridState,
        hypothesis: CognitiveHypothesis
    ) -> Dict[int, float]:
        """Extract load targets from hypothesis"""
        p_targets = {}
        q_targets = {}
        load_pattern = hypothesis.load_pattern or {}
        
        for pattern_name, range in load_pattern.items():
            matched = False
            for load in state.loads:
               
                # Otherwise, try to match by pattern_name describing a zone or group
                pn = str(pattern_name)

                # If pattern_name is a generic generators key, apply to all
                if 'load' in pn.lower() or 'loads' in pn.lower():
                    id = pn.strip().lower().split('_')[1]
                    if load.bus_id ==  int(id):
                        if pn.split('_')[-1].lower() == 'p':
                            #print("\n generation targets:\n",range)
                            p_targets[load.bus_id] = range
                            matched = True
                            break

                        elif pn.split('_')[-1].lower() == 'q':
                            #print("\n generation targets:\n",range)
                            q_targets[load.bus_id] = range
                            matched = True
                            break
            
        print("P Targets",p_targets)
        print("Q Targets",q_targets)
        return p_targets, q_targets
    
    def _extract_renewable_targets(
        self,
        state: PowerGridState,
        hypothesis: CognitiveHypothesis
    ) -> Dict[int, float]:
        """Extract renewable targets from hypothesis"""
        p_targets = {}
        renewable_pattern = hypothesis.renewable_pattern or {}

        for pattern_name, range in renewable_pattern.items():
            matched = False
            for renewable in state.renewables:
                pn = str(pattern_name)

                # If pattern_name is a generic generators key, apply to all
                if 'ren' in pn.lower() or 'renewable' in pn.lower():
                    id = pn.strip().lower().split('_')[1]
                    if renewable.bus_id ==  int(id):
                            #print("\n generation targets:\n",range)
                            p_targets[renewable.bus_id] = range
                            break

        return p_targets

    def _extract_storage_targets(
        self,
        state: PowerGridState,
        hypothesis: CognitiveHypothesis
    ) -> Dict[int, float]:
        """Extract storage targets from hypothesis"""
        p_targets = {}
        storage_pattern = hypothesis.storage_pattern or {}

        for pattern_name, range in storage_pattern.items():
            matched = False
            for stor in state.storages:
                pn = str(pattern_name)

                # If pattern_name is a generic generators key, apply to all
                if 'stor' in pn.lower() or 'storage' in pn.lower():
                    id = pn.strip().lower().split('_')[1]
                    if stor.bus_id ==  int(id):
                            #print("\n generation targets:\n",range)
                            p_targets[stor.bus_id] = range
                            break

        return p_targets

    def _extract_bus_voltage_targets(
        self,
        state: PowerGridState,
        hypothesis: CognitiveHypothesis
    ) -> Dict[int, float]:
        """Extract storage targets from hypothesis"""
        p_targets = {}
        voltage_pattern = hypothesis.voltage_pattern or {}

        for pattern_name, range in voltage_pattern.items():
            pn = str(pattern_name)
            matched = False
            for bus in state.buses:
                if bus.bus_type in (BusType.SLACK, BusType.PV):
                    if 'volt' in pn.lower() or 'voltage' in pn.lower() or 'v' in pn.lower():
                        id = pn.strip().lower().split('_')[1]
                        if bus.id ==  int(id):
                                #print("\n generation targets:\n",range)
                                p_targets[bus.id] = range
                                break

        return p_targets

    
    def _extract_load_targets(
        self,
        state: PowerGridState,
        hypothesis: CognitiveHypothesis
    ) -> Dict[int, float]:
        """Extract load targets from hypothesis"""
        targets = {}
        load_pattern = hypothesis.load_pattern or {}

        def _parse_range(raw):
            try:
                if isinstance(raw, (list, tuple)) and len(raw) == 2:
                    a, b = raw
                    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(b) == 2 and all(isinstance(x, (int, float)) for x in b):
                        return float((b[0] + b[1]) / 2.0), list(a)
                    if isinstance(a, (list, tuple)) and isinstance(b, (int, float)):
                        return float(b), list(a)
                    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                        return float((a + b) / 2.0), None
                if isinstance(raw, (list, tuple)) and len(raw) == 2 and all(isinstance(x, (int, float)) for x in raw):
                    return float((raw[0] + raw[1]) / 2.0), None
                if isinstance(raw, (int, float)):
                    return float(raw), None
            except Exception:
                pass
            return None, None

        # Map bus id -> bus
        bus_by_id = {b.id: b for b in state.buses}

        for pattern_name, raw in load_pattern.items():
            range, id_list = _parse_range(raw)
            for load in state.loads:
                matched = False
                if range is None:
                    pn = str(pattern_name)
                    # match by bus id
                    try:
                        if int(pn) == load.bus_id:
                            targets[load.bus_id] = load.p_load * 1.0
                            matched = True
                            break
                    except Exception:
                        pass

                    if pn.lower().startswith('bus'):
                        bus = bus_by_id.get(load.bus_id)
                        if bus and bus.area == pn:
                            targets[load.bus_id] = load.p_load * 1.0
                            matched = True
                            break
                    continue

                if id_list is not None:
                    if load.bus_id in id_list or load.bus_id in id_list:
                        targets[load.bus_id] = load.p_load * range
                        matched = True
                        break

                pn = str(pattern_name)
                if pn.lower().startswith('bus'):
                    bus = load.bus_id
                    id = pn.strip().lower().split('_')[1]
                    if bus == int(id):
                        targets[load.bus_id] = load.p_load * range
                        matched = True
                        break

                # generic loads key
                if 'load' in pn.lower() or 'loads' in pn.lower() or pn.lower() in ('all',):
                    id = pn.strip().lower().split('_')[1]
                    if isinstance(int(id), int):
                        if load.bus_id ==  int(id):
                            #print("\n load targets:\n",targets)
                            targets[load.bus_id] = load.p_load * range
                            matched = True
                    elif isinstance(list(id),list):
                        for id_num in list(id):
                            if load.bus_id == id_num:
                                #print("\n load targets:\n",targets)
                                targets[load.bus_id] = load.p_load * range
                                matched = True
                    break
                
                print("Targets",targets)
                if not matched:
                    targets[load.bus_id] = load.p_load

            #print("\n Load targets:\n",targets)
            return targets
    
    def update_boundaries(
        self,
        current_bounds: List[Tuple[float, float]],
        param_names: List[str],
        state: PowerGridState,
        adjustments: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        """
        Update search space boundaries while respecting physical constraints.
        
        Args:
            current_bounds: Current parameter bounds
            param_names: Names of parameters
            state: Current grid state for physical limits
            adjustments: Suggested new bounds from cognitive agent
            
        Returns:
            Updated bounds respecting physical constraints
        """
        updated_bounds = []
        
        if SystemConfig.grid_line == 'Horizontal':
            movable_gens = [30,31,33,32,35,34]
            movable_loads = [0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]
        elif SystemConfig.grid_line == 'Vertical':
            movable_gens = [30,31,32,33,34,35,37]
            movable_loads = [0,1,2,3,4,6,7,8,17,24,29,36,38]
        elif SystemConfig.grid_line == 'Horizontal_118':
            #movable_gens = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]
            movable_gens = [23, 37, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115]
            movable_loads = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]
            #movable_loads = [23, 37, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115]
        # Build lookup for physical limits
        gen_limits = {gen.bus_id: (gen.p_min, gen.p_max, getattr(gen, 'q_min', -gen.p_max), getattr(gen, 'q_max', gen.p_max)) 
                      for gen in state.generators}
        load_limits = {load.bus_id: (0.0, load.p_load)  # Allow up to 200% of nominal load
                       for load in state.loads}
        
        for i, (param_name, current_bound, suggested_bound) in enumerate(zip(param_names, current_bounds, adjustments)):
            lower_suggested, upper_suggested = suggested_bound
            lower_current, upper_current = current_bound
            
            # Apply physical constraints based on parameter type
            if "P_gen_" in param_name:
                # Generator active power
                gen_id = int(param_name.split('_')[-1])
                if gen_id in gen_limits:
                    p_min, p_max, _, _ = gen_limits[gen_id]
                    # suggested bounds are provided in p.u. relative to generator rated P_max
                    if gen_id in movable_gens:
                    #if gen_id in state.generators:
                        lower_suggested_mw = float(lower_suggested)
                        upper_suggested_mw = float(upper_suggested)
                    else:
                        lower_suggested_mw = lower_current
                        upper_suggested_mw = upper_current

                    lower_final = max(p_min, min(lower_suggested_mw, p_max))
                    upper_final = min(p_max, max(upper_suggested_mw, p_min))
                else:
                    if gen_id in movable_gens:
                        #if gen_id in state.generators:
                        lower_final = float(p_min)
                        upper_final = float(p_max)
                    else:
                        lower_final, upper_final = lower_suggested, upper_suggested
                

            elif "Q_gen_" in param_name:
                # Generator reactive power
                gen_id = int(param_name.split('_')[-1])
                if gen_id in gen_limits:
                    _, _, q_min, q_max = gen_limits[gen_id]
                    lower_final = max(q_min, min(lower_suggested, q_max))
                    upper_final = min(q_max, max(upper_suggested, q_min))
                else:
                    lower_final, upper_final = q_min, q_max
            
            elif "P_load_" in param_name:
                # Load active power
                load_id = int(param_name.split('_')[-1])
                if load_id in load_limits:
                    p_min, p_max = load_limits[load_id]
                        #if load_id in state.loads:
                    if load_id in movable_loads:
                        lower_suggested_mw = float(lower_suggested)
                        upper_suggested_mw = float(upper_suggested)
                    else:
                        lower_suggested_mw = lower_current
                        upper_suggested_mw = upper_current

                    lower_final = max(p_min, min(lower_suggested_mw, p_max))
                    upper_final = min(p_max, max(upper_suggested_mw, p_min))
                else:
                    if load_id in movable_loads:
                        #if load_id in state.loads:
                        lower_final, upper_final = max(0.0, lower_suggested), upper_suggested
                    else:
                        lower_final, upper_final = lower_current, upper_current

            elif "Q_load_" in param_name:
                # Load reactive power
                load_id = int(param_name.split('_')[-1])
                if load_id in load_limits:
                    q_min, q_max = load_limits[load_id]
                    # suggested bounds are provided in p.u. relative to nominal load
                    try:
                        lower_suggested_mw = float(lower_suggested)
                        upper_suggested_mw = float(upper_suggested)
                    except Exception:
                        lower_suggested_mw = lower_suggested
                        upper_suggested_mw = upper_suggested

                    lower_final = max(q_min, min(lower_suggested_mw, q_max))
                    upper_final = min(q_max, max(upper_suggested_mw, q_min))
                else:
                    lower_final, upper_final = max(0.0, lower_suggested), upper_suggested
                
            
            elif "V_bus_" in param_name:
                # Voltage bounds (typically 0.9-1.1 p.u.)
                lower_final = max(0.9, min(lower_suggested, 1.1))
                upper_final = min(1.1, max(upper_suggested, 0.9))
            
            elif "P_ren_" in param_name or "P_storage_" in param_name:
                # Renewable/storage - use suggested bounds but ensure non-negative for renewables
                if "P_ren_" in param_name:
                    lower_final = max(0.0, lower_suggested)
                else:
                    lower_final = lower_suggested
                upper_final = upper_suggested
            
            else:
                # Unknown parameter type - use suggested bounds
                lower_final, upper_final = lower_suggested, upper_suggested
            

            # replace NaNs
            if np.isnan(lower_final):
                lower_final = 0.0
            if np.isnan(upper_final):
                upper_final = lower_final + min_size

            # Ensure bounds are valid
            if lower_final >= upper_final:
                # Invalid bounds - keep current
                lower_final, upper_final = upper_final, lower_final

            # Apply minimum bound size constraint
            range_size = upper_final - lower_final
            min_size = getattr(self.config, 'min_boundary_size', 0.01)
            
            if range_size < min_size:
                # Expand bounds symmetrically to meet minimum size
                center = (lower_final + upper_final) / 2
                lower_final = center - min_size / 2
                upper_final = center + min_size / 2
                
            updated_bounds.append((lower_final, upper_final))
    
        return updated_bounds

