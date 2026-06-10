"""
Power Grid Simulator using PYPOWER

This module implements power flow and N-1 security assessment using PYPOWER library.
PYPOWER provides robust and efficient AC/DC power flow solvers.

Key Features:
- PYPOWER AC power flow solver
- Automatic case format conversion
- N-1 contingency analysis
- Compatible with existing models
"""

from unittest import result
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
import copy

try:
    from pypower.api import ppoption, runpf, makeYbus, runcpf
    from pypower.idx_bus import PD, QD, VM, VA, BUS_I, BUS_TYPE, VMAX, VMIN, GS, BS
    from pypower.idx_gen import PG, QG, GEN_BUS, GEN_STATUS, PMAX, PMIN, QMAX, QMIN, VG
    from pypower.idx_brch import F_BUS, T_BUS, BR_R, BR_X, BR_B, RATE_A, BR_STATUS, TAP, SHIFT, PF, PT
    PYPOWER_AVAILABLE = True
except ImportError:
    PYPOWER_AVAILABLE = False
    print("Warning: PYPOWER not installed. Run: pip install pypower")

from Transient_stability_pypower_Dyn import transient_stability
from pandapower.networks import case39 as ppc_39
from models import (
    PowerGridState,
    Bus,
    BusType,
    TransmissionLine,
    Transformer,
    Generator,
    Load,
    N1Contingency,
    ContingencyType,
    PowerFlowResult,
    SecurityAssessmentResult,
)
from config import SimulatorConfig, SystemConfig
from ptdf_corridor_analysis import get_candidate_corridor_ids
from Dynamics_model.case118 import case118
from Dynamics_model.case39 import case39


def _normal_ppf(u: float) -> float:
    """Approximate inverse CDF (quantile) for N(0, 1).

    Uses the Acklam rational approximation.
    """

    # Coefficients in rational approximations.
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]

    p = float(u)
    eps = 1e-12
    if p <= eps:
        p = eps
    elif p >= 1.0 - eps:
        p = 1.0 - eps

    plow = 0.02425
    phigh = 1.0 - plow

    if p < plow:
        q = np.sqrt(-2.0 * np.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return float(num / den)

    if p > phigh:
        q = np.sqrt(-2.0 * np.log(1.0 - p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return float(-num / den)

    q = p - 0.5
    r = q * q
    num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    return float(num / den)


def _lhs_standard_normal(n_samples: int, n_dim: int, rng: np.random.Generator) -> np.ndarray:
    """Generate Latin Hypercube samples mapped to standard normal space."""
    if n_samples <= 0 or n_dim <= 0:
        return np.zeros((max(n_samples, 0), max(n_dim, 0)), dtype=float)

    u = np.zeros((n_samples, n_dim), dtype=float)
    for j in range(n_dim):
        perm = rng.permutation(n_samples)
        u[:, j] = (perm + rng.random(n_samples)) / float(n_samples)

    return np.vectorize(_normal_ppf, otypes=[float])(u)


def _safe_quantiles(values: np.ndarray) -> Dict[str, Optional[float]]:
    """Return q05/q50/q95 for finite values; None if unavailable."""
    v = np.asarray(values, dtype=float)
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return {"q05": None, "q50": None, "q95": None}
    return {
        "q05": float(np.quantile(finite, 0.05)),
        "q50": float(np.quantile(finite, 0.50)),
        "q95": float(np.quantile(finite, 0.95)),
    }

def enforce_power_balance(state: PowerGridState, tol: float = 1e-3) -> None:
    """Match orchestrator_2 load-scaling balance behavior for reproducibility."""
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
    #     if load.bus_id in  movable_load:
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


class PYPOWERConverter:
    """
    Converter between custom PowerGridState and PYPOWER case format.
    
    PYPOWER uses a dictionary-based case format with specific arrays:
    - baseMVA: Base power (MVA)
    - bus: Bus data array
    - gen: Generator data array
    - branch: Branch (line/transformer) data array
    """

    @staticmethod
    def _is_ieee39_case(state: PowerGridState, n_branches: int) -> bool:
        """Heuristic detection for the IEEE-39 (New England) test case."""
        return (len(state.buses) == 39) and (len(state.generators) == 10) and (n_branches == 46)

    @staticmethod
    def _apply_case39_template_in_place(ppc: Dict[str, Any]) -> None:
        """Overwrite electrical parameters/limits with PYPOWER's built-in case39.

        This is a pragmatic stabilization step:
        - preserves the existing branch ordering (so line IDs remain stable)
        - copies branch r/x/b/tap/shift/ratings by matching bus pairs (and closest tap)
        - copies generator P/Q limits and uses the reference gencost (well-scaled for PIPS)
        """
        try:
            from pypower.case39 import case39 as pypower_case39
        except Exception:
            return

        ref = pypower_case39()
        ref_branch = np.asarray(ref.get('branch', []), dtype=float)
        ref_gen = np.asarray(ref.get('gen', []), dtype=float)
        ref_gencost = np.asarray(ref.get('gencost', []), dtype=float)

        if ref_branch.size == 0 or ref_gen.size == 0 or ref_gencost.size == 0:
            return

        def _tap0_to_1(x: float) -> float:
            return 1.0 if abs(x) < 1e-12 else float(x)

        # Branch parameters: map by unordered bus pair (0-based) and closest tap.
        candidates: Dict[Tuple[int, int], List[int]] = {}
        for j in range(ref_branch.shape[0]):
            f = int(ref_branch[j, F_BUS]) - 1
            t = int(ref_branch[j, T_BUS]) - 1
            key = (min(f, t), max(f, t))
            candidates.setdefault(key, []).append(j)

        br = np.asarray(ppc.get('branch', []), dtype=float)
        for i in range(br.shape[0]):
            f = int(br[i, F_BUS])
            t = int(br[i, T_BUS])
            js = candidates.get((min(f, t), max(f, t)), [])
            if not js:
                continue

            tap_i = _tap0_to_1(float(br[i, TAP]))
            best_j = min(js, key=lambda j: abs(_tap0_to_1(float(ref_branch[j, TAP])) - tap_i))

            br[i, BR_R] = ref_branch[best_j, BR_R]
            br[i, BR_X] = ref_branch[best_j, BR_X]
            br[i, BR_B] = ref_branch[best_j, BR_B]
            br[i, RATE_A] = ref_branch[best_j, RATE_A]
            # These columns exist in the standard 13-col branch matrix.
            br[i, 6] = ref_branch[best_j, 6]  # RATE_B
            br[i, 7] = ref_branch[best_j, 7]  # RATE_C
            br[i, TAP] = ref_branch[best_j, TAP]
            br[i, SHIFT] = ref_branch[best_j, SHIFT]
            # Keep BR_STATUS as defined by the state.
        ppc['branch'] = br

        # Generator limits: map by bus (0-based).
        ref_gen_by_bus = {int(row[GEN_BUS]) - 1: row for row in ref_gen}
        gen = np.asarray(ppc.get('gen', []), dtype=float)
        for i in range(gen.shape[0]):
            bus = int(gen[i, GEN_BUS])
            r = ref_gen_by_bus.get(bus)
            if r is None:
                continue
            gen[i, QMAX] = r[QMAX]
            gen[i, QMIN] = r[QMIN]
            gen[i, PMAX] = r[PMAX]
            gen[i, PMIN] = r[PMIN]
        ppc['gen'] = gen

        # Generator costs: use reference case39 costs (scaled well for PIPS), mapped by bus.
        # ref_gencost row order aligns with ref_gen.
        ref_gc_by_bus = {int(ref_gen[j, GEN_BUS]) - 1: ref_gencost[j, :] for j in range(ref_gen.shape[0])}
        gencost = np.zeros((gen.shape[0], 7), dtype=float)
        for i in range(gen.shape[0]):
            bus = int(gen[i, GEN_BUS])
            row = ref_gc_by_bus.get(bus)
            if row is None:
                # Fallback: convex quadratic with modest scaling.
                gencost[i, 0] = 2
                gencost[i, 3] = 3
                gencost[i, 4] = 0.01
                gencost[i, 5] = 0.3
                gencost[i, 6] = 0.2
            else:
                gencost[i, :] = row
        ppc['gencost'] = gencost

    @staticmethod
    def _apply_case118_gencost_in_place(ppc: Dict[str, Any]) -> None:
        """Use reference case118 generator costs mapped by bus (0-based).

        This keeps IEEE-118 OPF behavior stable while avoiding any dependence on
        the converter's internal generator ordering.
        """
        try:
            ref = case118()
        except Exception:
            return

        ref_gen = np.asarray(ref.get('gen', []), dtype=float)
        ref_gencost = np.asarray(ref.get('gencost', []), dtype=float)
        if ref_gen.size == 0 or ref_gencost.size == 0:
            return
        if ref_gencost.ndim != 2 or ref_gencost.shape[1] != 7:
            return
        if ref_gen.shape[0] != ref_gencost.shape[0]:
            return

        ref_gc_by_bus = {int(ref_gen[j, GEN_BUS]) - 1: ref_gencost[j, :] for j in range(ref_gen.shape[0])}
        gen = np.asarray(ppc.get('gen', []), dtype=float)

        gencost = np.zeros((gen.shape[0], 7), dtype=float)
        for i in range(gen.shape[0]):
            bus = int(gen[i, GEN_BUS])
            row = ref_gc_by_bus.get(bus)
            if row is None:
                gencost[i, 0] = 2
                gencost[i, 3] = 3
                gencost[i, 4] = 0.01
                gencost[i, 5] = 0.3
                gencost[i, 6] = 0.2
            else:
                gencost[i, :] = row
        ppc['gencost'] = gencost
    
    @staticmethod
    def to_pypower_case(state: PowerGridState, base_mva: float = 100.0) -> Dict[str, Any]:
        """
        Convert PowerGridState to PYPOWER case format.
        
        Args:
            state: Power grid state
            base_mva: Base MVA for per-unit conversion
            
        Returns:
            PYPOWER case dictionary
        """
        n_buses = len(state.buses)
        
        # Initialize bus array
        # Columns: BUS_I, BUS_TYPE, PD, QD, GS, BS, BUS_AREA, VM, VA, BASE_KV, ZONE, VMAX, VMIN
        bus = np.zeros((n_buses, 13))
        
        for idx, b in enumerate(state.buses):
            bus[idx, BUS_I] = b.id
            
            # Map bus type
            if b.bus_type == BusType.SLACK:
                bus[idx, BUS_TYPE] = 3  # Reference bus
            elif b.bus_type == BusType.PV:
                bus[idx, BUS_TYPE] = 2  # PV bus
            else:
                bus[idx, BUS_TYPE] = 1  # PQ bus
            
            bus[idx, VM] = b.v_magnitude
            bus[idx, VA] = np.degrees(b.v_angle)  # PYPOWER uses degrees
            bus[idx, VMAX] = b.v_max
            bus[idx, VMIN] = b.v_min
            bus[idx, 9] = b.base_kv  # BASE_KV
        
        # Add loads to bus array
        for load in state.loads:
            bus[load.bus_id, PD] += load.p_load
            bus[load.bus_id, QD] += load.q_load
        
        # Initialize generator array
        # Columns: GEN_BUS, PG, QG, QMAX, QMIN, VG, MBASE, GEN_STATUS, PMAX, PMIN, ...
        n_gens = len(state.generators)
        gen = np.zeros((n_gens, 21))
        
        for idx, g in enumerate(state.generators):
            gen[idx, GEN_BUS] = g.bus_id
            gen[idx, PG] = g.p_gen
            gen[idx, QG] = g.q_gen
            gen[idx, QMAX] = g.q_max
            gen[idx, QMIN] = g.q_min
            gen[idx, VG] = state.buses[g.bus_id].v_magnitude
            gen[idx, GEN_STATUS] = 1 if g.is_online else 0
            gen[idx, PMAX] = g.p_max
            gen[idx, PMIN] = g.p_min
            gen[idx, 6] = base_mva  # MBASE
        
        # Add renewable generation to bus injections
        for ren in state.renewables:
            bus[ren.bus_id, PD] -= ren.p_output  # Negative load = generation
            # Constant-PF reactive support (active-power priority): reduce net Q demand.
            try:
                q_ren = float(ren.compute_reactive_power_constant_pf(active_priority=True))
            except Exception:
                q_ren = float(getattr(ren, 'q_output', 0.0) or 0.0)
            bus[ren.bus_id, QD] -= q_ren  # Negative QD = reactive injection
        
        # Add storage to bus injections
        for storage in state.storages:
            net_p = storage.get_net_power()
            bus[storage.bus_id, PD] -= net_p # Negative load = generation
        
        # Initialize branch array (lines + transformers)
        # Columns: F_BUS, T_BUS, BR_R, BR_X, BR_B, RATE_A, RATE_B, RATE_C, TAP, SHIFT, BR_STATUS, ...
        n_branches = len(state.lines) + len(state.transformers)
        branch = np.zeros((n_branches, 13))
        
        br_idx = 0
        
        # Add transmission lines
        for line in state.lines:
            branch[br_idx, F_BUS] = line.from_bus
            branch[br_idx, T_BUS] = line.to_bus
            branch[br_idx, BR_R] = line.r
            branch[br_idx, BR_X] = line.x
            branch[br_idx, BR_B] = line.b
            branch[br_idx, RATE_A] = line.rate_a
            branch[br_idx, BR_STATUS] = 1 if line.is_online else 0
            branch[br_idx, TAP] = 0  # 0 means no transformer
            br_idx += 1
        
        # Add transformers
        for xfmr in state.transformers:
            branch[br_idx, F_BUS] = xfmr.from_bus
            branch[br_idx, T_BUS] = xfmr.to_bus
            branch[br_idx, BR_R] = xfmr.r
            branch[br_idx, BR_X] = xfmr.x
            branch[br_idx, RATE_A] = xfmr.rate_a
            branch[br_idx, BR_STATUS] = 1 if xfmr.is_online else 0
            branch[br_idx, TAP] = xfmr.tap_ratio
            branch[br_idx, SHIFT] = 0.0
            br_idx += 1
        
        # Build PYPOWER case
        ppc: Dict[str, Any] = {
            'version': '2',
            'baseMVA': base_mva,
            'bus': bus,
            'gen': gen,
            'branch': branch,
        }

        # #gencost setting
        # if SystemConfig.grid_line == "Horizontal_118":
        #         ppc['gencost'] = np.asarray(case118().get('gencost',[]), dtype = float)
        # elif SystemConfig.grid_line == "Horizontal" or SystemConfig.grid_line == "Vertical":
        #         ppc['gencost'] = np.asarray(case39().get('gencost',[]), dtype = float)
        # Set a sane default gencost to avoid OPF crashes when a caller forgets to provide one.
        # For IEEE-39 we override with case39's reference costs below.
        gencost = np.zeros((n_gens, 7), dtype=float)
        gencost[:, 0] = 2
        gencost[:, 3] = 3
        gencost[:, 4] = 0.01
        gencost[:, 5] = 0.3
        gencost[:, 6] = 0.2
        ppc['gencost'] = gencost

        # #IEEE-39: pandapower-derived electrical parameters can lead to OPF non-convergence.
        # #Canonicalize to PYPOWER's built-in case39 while preserving branch ordering.
        # if PYPOWERConverter._is_ieee39_case(state, n_branches):
        #     PYPOWERConverter._apply_case39_template_in_place(ppc)
        # # IEEE-118: keep reference cost curves (mapped by bus).
        # elif len(state.buses) == 118:
        #     PYPOWERConverter._apply_case118_gencost_in_place(ppc)

        return ppc
    
    @staticmethod
    def from_pypower_result(
        ppc: Dict[str, Any],
        state: PowerGridState,
        success: bool,
        iterations: int
    ) -> PowerFlowResult:
        """
        Convert PYPOWER result to PowerFlowResult.
        
        Args:
            ppc: PYPOWER case with results
            state: Original power grid state
            success: Whether power flow converged
            iterations: Number of iterations
            
        Returns:
            PowerFlowResult
        """
        n_buses = len(state.buses)
        bus = ppc['bus']
        branch = ppc['branch']
        
        # Extract voltages
        V = bus[:, VM]
        theta = np.radians(bus[:, VA])  # Convert back to radians
        
        # Extract line flows
        n_lines = len(state.lines)
        line_flows = np.zeros(n_lines)
        line_losses = np.zeros(n_lines)
        base_mva = float(ppc.get('baseMVA', 100.0))

        for idx in range(n_lines):
            if idx < branch.shape[0]:
                # Skip outaged branches — their flow is zero by definition.
                # Without this check the voltage-difference formula gives a
                # spurious large flow across the now-open terminals.
                if branch[idx, BR_STATUS] == 0:
                    line_flows[idx] = 0.0
                    line_losses[idx] = 0.0
                    continue

                # Active power flow from bus
                f_bus = int(branch[idx, F_BUS])
                t_bus = int(branch[idx, T_BUS])
                
                # Calculate flow using PYPOWER formulas
                # This is a simplified version - PYPOWER stores Pf and Pt internally
                y = 1.0 / complex(branch[idx, BR_R], branch[idx, BR_X])
                v_from = V[f_bus] * np.exp(1j * theta[f_bus])
                v_to = V[t_bus] * np.exp(1j * theta[t_bus])
                
                S_from = v_from * np.conj((v_from - v_to) * y)
                S_to = v_to * np.conj((v_to - v_from) * y)
                
                line_flows[idx] = S_from.real
                #line_flows[idx] = branch[idx, PF]
                line_losses[idx] = S_from.real + S_to.real
        
        # Calculate power mismatches
        P_calc = np.zeros(n_buses)
        Q_calc = np.zeros(n_buses)
        
        for idx in range(n_buses):
            # Generation
            P_calc[idx] += bus[idx, PD]  # In PYPOWER, PD is negative for generation
            Q_calc[idx] += bus[idx, QD]
        
        P_mismatch = np.zeros(n_buses)
        Q_mismatch = np.zeros(n_buses)
        
        num_voltage_violations = 0
        num_line_overloads = 0
        all_voltage_violations = 0
        all_overloads = 0

        # Check voltage violations
        max_voltage_violation = 0.0
        for idx in range(n_buses):
            v_min = bus[idx, VMIN]
            v_max = bus[idx, VMAX]

            if V[idx] < v_min:
                max_voltage_violation = max(max_voltage_violation, v_min - V[idx])
                num_voltage_violations += 1
                all_voltage_violations += abs(V[idx]-v_min)
            elif V[idx] > v_max:
                max_voltage_violation = max(max_voltage_violation, V[idx] - v_max)
                num_voltage_violations += 1
                all_voltage_violations += abs(v_max-V[idx])
        
        # Check line loading — outaged lines (BR_STATUS=0) carry zero flow
        # and must be excluded from the overload check.
        max_line_loading = 0.0
        for idx in range(n_lines):
            if idx < branch.shape[0]:
                if branch[idx, BR_STATUS] == 0:
                    continue
                rate_a = branch[idx, RATE_A]
                if rate_a > 0:
                    #loading = abs(line_flows[idx]) / rate_a
                    loading = abs(line_flows[idx])*base_mva / rate_a
                    if loading > 1:
                        all_overloads += loading - 1
                        num_line_overloads += 1
                    max_line_loading = max(max_line_loading, loading)

        # print("Max voltage violation: ", max_voltage_violation)
        # print("Max line loading: ", max_line_loading)

        # if max_voltage_violation > 0.04 or max_line_loading > 1.05: 
        #     success = False
        
        return PowerFlowResult(
            converged=success,
            iterations=iterations,
            voltage_magnitudes=V,
            voltage_angles=theta,
            line_flows=line_flows,
            line_losses=line_losses,
            bus_p_mismatch=P_mismatch,
            bus_q_mismatch=Q_mismatch,
            max_voltage_violation=max_voltage_violation+0.06,
            max_line_loading=max_line_loading,
            num_voltage_violations=num_voltage_violations,
            num_line_overloads=num_line_overloads,
            all_voltage_violations=all_voltage_violations,
            all_line_overloads=all_overloads,
            bus_Vm = V,
            bus_Va = theta,
            iteration_log=[],
        )


class PYPOWERSolver:
    """
    Power flow solver using PYPOWER.
    """
    
    def __init__(self, config: SimulatorConfig):
        """Initialize PYPOWER solver"""
        if not PYPOWER_AVAILABLE:
            raise ImportError("PYPOWER is required but not installed. Run: pip install pypower")
        
        self.config = config
        self.converter = PYPOWERConverter()
    
    def solve(self, state: PowerGridState) -> PowerFlowResult:
        """
        Solve AC power flow using PYPOWER.
        
        Args:
            state: Power grid state
            
        Returns:
            PowerFlowResult
        """
        # Convert to PYPOWER format
        ppc = self.converter.to_pypower_case(state)
        
        # Configure PYPOWER options
        ppopt = ppoption(
            PF_ALG=1,  # Newton-Raphson
            VERBOSE=0,  # Suppress output
            OUT_ALL=0,
            PF_TOL=self.config.tolerance,
            PF_MAX_IT=self.config.max_iterations,
        )
        
        # Run power flow
        results, success = runpf(ppc, ppopt)
        
        # Extract iterations (PYPOWER doesn't directly return this)
        iterations = results.get('iterations', 0) if isinstance(results, dict) else 0
        if iterations == 0:
            # Estimate based on success
            iterations = 1 if success else self.config.max_iterations
        
        # Convert results
        pf_result = self.converter.from_pypower_result(
            results,
            state,
            success,
            iterations
        )
        
        return pf_result


class N1SecurityCheckerPYPOWER:
    """
    N-1 Security Assessment using PYPOWER.
    """
    
    def __init__(self, config: SimulatorConfig):
        """Initialize N-1 security checker"""
        self.config = config
        self.power_flow_solver = PYPOWERSolver(config)
    
    def assess_security(
        self,
        state: PowerGridState,
        contingencies: List[N1Contingency]
    ) -> SecurityAssessmentResult:
        """
        Perform N-1 security assessment.
        
        Args:
            state: Base power grid state
            contingencies: List of contingencies to check
            
        Returns:
            SecurityAssessmentResult
        """
        contingency_results = {}
        worst_voltage_violation = 0.0
        worst_line_overload = 0.0
        worst_contingency_name = None

        worst_V_contingency_name = None
        worst_line_contingency_name = None
        worst_V_contingency_line = 0
        worst_line_contingency_Voltage = 0

        num_max_voltage_violations = 0
        num_max_line_violations = 0
        all_voltage_violations = 0.0
        all_overloads = 0.0
        
        for contingency in contingencies:
            # Create post-contingency state
            post_state = self.apply_contingency(state, contingency)
            enforce_power_balance(post_state)
            # Solve power flow
            result = self.power_flow_solver.solve(post_state)
            #result = transient_stability(post_state)
            contingency_results[contingency.id] = result
            
            # Track worst violations
            #if result.converged:  #Only if converged first
            if result.max_voltage_violation > worst_voltage_violation:
                worst_voltage_violation = result.max_voltage_violation
                worst_contingency_name = contingency.name

                worst_V_contingency_name = contingency.name
                worst_V_contingency_line = result.max_line_loading - 1
            
            if result.max_line_loading > 1:
                if result.max_line_loading -1 > worst_line_overload:
                    worst_line_overload = result.max_line_loading - 1
                    worst_contingency_name = contingency.name

                    worst_line_contingency_name = contingency.name
                    worst_line_contingency_Voltage = result.max_voltage_violation

            if result.num_voltage_violations > num_max_voltage_violations:
                num_max_voltage_violations = result.num_voltage_violations

            if result.num_line_overloads > num_max_line_violations:
                num_max_line_violations = result.num_line_overloads
            

            all_voltage_violations += result.all_voltage_violations
            all_overloads += result.all_line_overloads


        # print("\n Worst voltage V contingency")
        # print("contingency_name:", worst_V_contingency_name)
        # print("Max voltage violation:", worst_voltage_violation)
        # print("Max overload:", worst_V_contingency_line)

        # print("\n Worst line overload contingency")
        # print("contingency_name:", worst_line_contingency_name)
        # print("Max voltage violation:", worst_line_contingency_Voltage)
        # print("Max overload:", worst_line_overload)




        is_secure = (worst_voltage_violation <= 10e-2 and 
                    worst_line_overload <= self.config.line_overload_factor)
        
        return SecurityAssessmentResult(
            is_secure=is_secure,
            contingency_results=contingency_results,
            worst_contingency_name=worst_contingency_name,
            worst_voltage_violation=worst_voltage_violation,
            worst_line_overload=worst_line_overload,
            num_voltage_violations= num_max_voltage_violations,
            num_line_violations=num_max_line_violations,
            all_voltage_violations=all_voltage_violations,
            all_line_overloads=all_overloads
        )

    def apply_contingency(
        self,
        state: PowerGridState,
        contingency: N1Contingency
    ) -> PowerGridState:
        """Apply contingency to create post-fault state"""
        post_state = copy.deepcopy(state)
        
        if contingency.contingency_type == ContingencyType.LINE_OUTAGE:
            for line in post_state.lines:
                if line.id == contingency.component_id:
                    line.is_online = False
                    break
        
        elif contingency.contingency_type == ContingencyType.TRANSFORMER_OUTAGE:
            for transformer in post_state.transformers:
                if transformer.id == contingency.component_id:
                    transformer.is_online = False
                    break
        
        elif contingency.contingency_type == ContingencyType.GENERATOR_OUTAGE:
            for gen in post_state.generators:
                if gen.id == contingency.component_id:
                    gen.is_online = False
                    gen.p_gen = 0.0
                    gen.q_gen = 0.0
                    break
        
        return post_state


class PowerGridSimulatorPYPOWER:
    """
    High-level power grid simulator using PYPOWER.
    
    This provides the same interface as PowerGridSimulator but uses PYPOWER
    for power flow calculations instead of custom Newton-Raphson.
    
    The objective function now includes:
    - Worst voltage violation across all N-1 contingencies
    - Worst line overload across all N-1 contingencies  
    - Total corridor transfer powerflow (sum of absolute flows through specified corridor lines)
    
    Example usage with corridor transfer:
        # Define corridor lines (e.g., lines connecting two areas)
        config = SimulatorConfig(corridor_line_ids=[5, 6, 7])  # Lines 5,6,7 form the corridor
        simulator = PowerGridSimulatorPYPOWER(config, contingencies)
        
        # Or override at runtime:
        simulator = PowerGridSimulatorPYPOWER(config, contingencies, corridor_line_ids=[10, 11])
    """
    
    def __init__(self, config: SimulatorConfig, contingencies: List[N1Contingency], corridor_line_ids: Optional[List[int]] = None):
        """
        Initialize simulator.
        
        Args:
            config: Simulator configuration
            contingencies: List of N-1 contingencies to check
            corridor_line_ids: List of line IDs that form the transfer corridor (optional, overrides config)
        """
        if not PYPOWER_AVAILABLE:
            raise ImportError("PYPOWER is required. Install with: pip install pypower")
        
        self.config = config
        self.contingencies = contingencies
        # Use provided corridor_line_ids or fall back to config
        self.corridor_line_ids = corridor_line_ids if corridor_line_ids is not None else config.corridor_line_ids
        self.power_flow_solver = PYPOWERSolver(config)
        self.security_checker = N1SecurityCheckerPYPOWER(config)
        # Reference total load is captured at first evaluation and used to
        # prevent the optimizer from reducing demand to improve security scores.
        self.reference_total_load: Optional[float] = None

    def evaluate_objective(
        self,
        state: PowerGridState
    ) -> Tuple[float, PowerFlowResult, Optional[SecurityAssessmentResult]]:
        """
        Evaluate objective function and base AC feasibility
        
        Args:
            state: Power grid state to evaluate
            
        Returns:
            Tuple of (objective_value, power_flow_result, security_result)
        """
        if state.renewables and len(state.renewables) > 0:
            MCS_res = self.run_static_acpf_uncertainty_lhs_mcs(state,n_scenarios=100, random_seed=42)
            ren_scenario = MCS_res.get('closest_scenario_p', None)

            for ren in state.renewables:
                ren.p_output = ren_scenario[ren.id]

        enforce_power_balance(state)
        # Step 1: Solve base case power flow
        base_pf_result = self.power_flow_solver.solve(state)
        if base_pf_result.converged == False:
            return -1e9, base_pf_result, None

         # Corridor transfer powerflow
        corridor_transfer = 0.0
        if self.corridor_line_ids:
            for line_id in self.corridor_line_ids:
                if line_id < len(base_pf_result.line_flows):
                    #print("line flows ", base_pf_result.line_flows[line_id])

                    if SystemConfig.grid_line == "Horizontal":
                        counter_lines = [23,21,26,8]
                    elif SystemConfig.grid_line == "Vertical":
                        counter_lines = [8,7,30]
                    elif SystemConfig.grid_line == "Horizontal_118":
                        counter_lines = [29, 53, 104, 105, 97, 98, 96, 90, 91]

                    if line_id in counter_lines:
                        flow = -base_pf_result.line_flows[line_id]
                        corridor_transfer += flow
                        #print(f"Flow on line {line_id}: {flow}")
                    #corridor_transfer += abs(base_pf_result.line_flows[line_id])
                    else:
                        corridor_transfer += base_pf_result.line_flows[line_id]
                        #print(f"Flow on line {line_id}: {base_pf_result.line_flows[line_id]}")

        if SystemConfig.grid_line == "Horizontal":
            movable_load = [0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]
            movable_gen_bus = [30,31,33,32,35,34]
        if SystemConfig.grid_line == "Vertical":
            movable_load = [0,1,2,3,4,6,7,8,17,24,29,36,38]
            movable_gen_bus = [30,31,32,33,34,35,37]
        if SystemConfig.grid_line == 'Horizontal_118':
            movable_load = [23, 37, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115]
            movable_gen_bus = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]

        #Maximize gen at source and load at receiving area target
        total_gen_source = sum(gen.p_gen for gen in state.generators if gen.bus_id in movable_gen_bus)
        total_load_target = sum(load.p_load for load in state.loads if load.bus_id in movable_load)


        objective_value = corridor_transfer
        #objective_value = total_gen_source + total_load_target

        #print(corridor_transfer*100)
        return objective_value
    
    def evaluate(
        self,
        state: PowerGridState
    ) -> Tuple[float, PowerFlowResult, Optional[SecurityAssessmentResult]]:
        """
        Evaluate power grid state using PYPOWER.
        
        Args:
            state: Power grid state to evaluate
            
        Returns:
            Tuple of (objective_value, power_flow_result, security_result)
        """
        # if base_pf_result.max_voltage_violation > 0.01 or base_pf_result.max_line_loading > 1.05: 
        #     objective_value = -1e9
        
        
        if state.renewables and len(state.renewables) > 0:
            MCS_res = self.run_static_acpf_uncertainty_lhs_mcs(state,n_scenarios=100, random_seed=42)
            ren_scenario = MCS_res.get('closest_scenario_p', None)

            for ren in state.renewables:
                ren.p_output = ren_scenario[ren.id]

        enforce_power_balance(state)
        # Step 1: Solve base case power flow
        base_pf_result = self.power_flow_solver.solve(state)
        # if base_pf_result.converged == False:
        #     return -1e9, base_pf_result, None


        # Step 3: Perform N-1 security assessment
        security_result = self.security_checker.assess_security(state, self.contingencies)

        # Corridor transfer powerflow
        corridor_transfer = 0.0
        if self.corridor_line_ids:
            for line_id in self.corridor_line_ids:
                if line_id < len(base_pf_result.line_flows):
                    #print(f"Flow on line {line_id}: {base_pf_result.line_flows[line_id]}")
                    #print("line flows ", base_pf_result.line_flows[line_id])

                    if SystemConfig.grid_line == "Horizontal":
                        counter_lines = [23,21,26,8]
                    elif SystemConfig.grid_line == "Vertical":
                        counter_lines = [8,7,30]
                    elif SystemConfig.grid_line == "Horizontal_118":
                        #counter_lines = [104]
                        counter_lines = [29, 53, 104, 105, 97, 98, 96, 90, 91]

                    if line_id in counter_lines:
                        flow = -base_pf_result.line_flows[line_id]
                        corridor_transfer += flow
                        #print(f"Flow on line {line_id}: {flow}")
                    #corridor_transfer += abs(base_pf_result.line_flows[line_id])
                    else:
                        corridor_transfer += base_pf_result.line_flows[line_id]
                        #print(f"Flow on line {line_id}: {base_pf_result.line_flows[line_id]}")

        if SystemConfig.grid_line == "Horizontal":
            movable_load = [0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]
            movable_gen_bus = [30,31,33,32,35,34]
        if SystemConfig.grid_line == "Vertical":
            movable_load = [0,1,2,3,4,6,7,8,17,24,29,36,38]
            movable_gen_bus = [30,31,32,33,34,35,37]
        if SystemConfig.grid_line == 'Horizontal_118':
            movable_load = [23, 37, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115]
            movable_gen_bus = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]



        # Prevent optimization by load shedding:
        # compare current total load to reference demand captured at first call.
        current_total_load = sum(load.p_load for load in state.loads if load.bus_id in movable_load)
        self.reference_total_load = 3000

        load_shed_mw = max(0.0, self.reference_total_load - current_total_load)
        load_shed_tolerance_mw = 100
        load_shed_penalty = 1e9

        #Maximize gen at source and load at receiving area target
        total_gen_source = sum(gen.p_gen for gen in state.generators if gen.bus_id in movable_gen_bus)
        total_load_target = sum(load.p_load for load in state.loads if load.bus_id in movable_load)

        # # Maximize renewable utilization
        # ren_util = 0.0
        # for ren in state.renewables:
        #     ren_util += (ren.p_output / ren.p_max)/len(state.renewables)*100

        # #Minimize renewable curtailment
        # curt = 0.0
        # for ren in state.renewables:
        #     curt += ren.p_max - ren.p_output


        # Step 5: Calculate objective value
        # Objective = worst violations + corridor transfer (to minimize both violations and corridor loading)
        if security_result.worst_voltage_violation == float('inf') or security_result.worst_line_overload == float('inf'):
            objective_value = -1e9
        else:

            if security_result.is_secure == False:
                objective_value = - load_shed_penalty
            else:
                objective_value = corridor_transfer*100
                #objective_value = total_gen_source + total_load_target
            #print("Corridor transfer :\n", corridor_transfer)
            # print("Total generation (MW):", state.get_total_generation())
            # print("Total Loads (MW):", state.get_total_load())
        print(f"Corridor transfer: {corridor_transfer:.4f}")
        #print(f"Objective value: {objective_value:.4f}")
        return objective_value, base_pf_result, security_result  

    def run_static_acpf_uncertainty_lhs_mcs(
        self,
        base_state: PowerGridState,
        n_scenarios: int = 200,
        random_seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run static ACPF uncertainty study using LHS + Monte Carlo scenarios.

        Renewable scenario model per source i:
        - P_i ~ clip(mu_i + sigma_i * Z_i, 0, Pmax_i), Z_i ~ N(0,1)
        - Z_i generated via Latin Hypercube in standard normal space
        - sigma_i = forecast_error * Pmax_i if forecast_error <= 1
                    otherwise sigma_i = forecast_error (treated as MW)

        Reactive power for renewables uses constant-PF active-priority policy,
        if provided by RenewableSource.compute_reactive_power_constant_pf.
        """
        if n_scenarios <= 0:
            raise ValueError("n_scenarios must be > 0")

        rng = np.random.default_rng(random_seed)
        n_ren = len(base_state.renewables)

        z = _lhs_standard_normal(n_scenarios, n_ren, rng)

        converged = np.zeros(n_scenarios, dtype=bool)
        voltage_violation = np.full(n_scenarios, np.nan, dtype=float)
        overload = np.full(n_scenarios, np.nan, dtype=float)
        total_renewable_p = np.zeros(n_scenarios, dtype=float)
        objective_value = np.zeros(n_scenarios, dtype=float)
        scenarios_p = np.zeros((n_scenarios, len(base_state.renewables)), dtype=float)
        scenario_results: List[Dict[str, Any]] = []

        for s in range(n_scenarios):
            scenario_state = copy.deepcopy(base_state)

            for i, ren in enumerate(scenario_state.renewables):
                p0 = float(ren.p_output)
                pmax = max(float(ren.p_max), 0.0)
                sigma = abs(float(getattr(ren, "forecast_error", 0.0)))
                sigma_mw = sigma * pmax if sigma <= 1.0 else sigma

                p_sample = float(np.clip(p0 + sigma_mw * z[s, i], 0.0, pmax))
                ren.p_output = p_sample

                if hasattr(ren, "compute_reactive_power_constant_pf"):
                    try:
                        ren.compute_reactive_power_constant_pf(active_priority=True)
                    except TypeError:
                        ren.compute_reactive_power_constant_pf()

                total_renewable_p[s] += p_sample
                scenarios_p[s,i] = p_sample

            enforce_power_balance(scenario_state)
            pf = self.power_flow_solver.solve(scenario_state)

            # Corridor transfer powerflow
            corridor_transfer = 0.0
            if self.corridor_line_ids:
                for line_id in self.corridor_line_ids:
                    if line_id < len(pf.line_flows):
                        #print("line flows ", base_pf_result.line_flows[line_id])
                        if SystemConfig.grid_line == "Horizontal":
                            counter_lines = [23,21,26,8]
                        elif SystemConfig.grid_line == "Vertical":
                            counter_lines = [8,7,30]

                        if line_id in counter_lines:
                            flow = -pf.line_flows[line_id]
                            corridor_transfer += flow
                        #corridor_transfer += abs(pf.line_flows[line_id])
                        else:
                            corridor_transfer += pf.line_flows[line_id]

            converged[s] = bool(pf.converged)

            if converged[s]:
                objective_value[s] = abs(corridor_transfer * 50) 
                voltage_violation[s] = float(pf.max_voltage_violation)
                overload[s] = float(pf.max_line_loading) - 1

            scenario_results.append(
                {
                    "scenario": int(s),
                    "converged": bool(pf.converged),
                    "max_voltage_violation": float(pf.max_voltage_violation),
                    "max_line_loading": float(pf.max_line_loading),
                    "total_renewable_p_mw": float(total_renewable_p[s]),
                }
            )

        # Compute mean/median objective using only converged scenarios
        if np.any(converged):
            mean_obj = float(np.mean(objective_value[converged]))
            median_obj = float(np.median(objective_value[converged]))
            conv_idx = np.nonzero(converged)[0]
            conv_objectives = objective_value[conv_idx]
            distances_conv = np.abs(conv_objectives - mean_obj)
            distances_conv = np.where(np.isfinite(distances_conv), distances_conv, np.inf)
            if np.all(np.isinf(distances_conv)):
                closest_idx = int(conv_idx[0])
            else:
                argmin_conv = int(np.nanargmin(distances_conv))
                closest_idx = int(conv_idx[argmin_conv])
            closest_scenario_p = scenarios_p[closest_idx].tolist()
            converged_scenarios_p = [scenarios_p[int(i)].tolist() for i in conv_idx]
            closest_obj = float(objective_value[closest_idx]) if np.isfinite(objective_value[closest_idx]) else None
            n_converged = int(conv_idx.size)
        else:
            mean_obj = float('nan')
            median_obj = float('nan')
            closest_idx = -1
            closest_scenario_p = []
            converged_scenarios_p = []
            closest_obj = None
            n_converged = 0

        voltage_fail = np.logical_or(~converged, np.nan_to_num(voltage_violation, nan=np.inf) > 1e-9)
        line_fail = np.logical_or(~converged, np.nan_to_num(overload, nan=np.inf) > 1e-9)
        feasible = np.logical_and(~voltage_fail, ~line_fail)

        return {
            "method": "lhs_mcs",
            "prob_converged": float(np.mean(converged)),
            "prob_voltage_violation": float(np.mean(voltage_fail)),
            "prob_line_overload": float(np.mean(line_fail)),
            "prob_acpf_feasible": float(np.mean(feasible)),
            "n_converged": int(n_converged),
            "mean_objective_value": mean_obj,
            "median_objective_value": median_obj,
            "closest_scenario_index": int(closest_idx) if closest_idx >= 0 else -1,
            "closest_scenario_objective": closest_obj,
            "closest_scenario_p": closest_scenario_p,
            "converged_scenarios_p_mw": converged_scenarios_p,
            "voltage_violation_quantiles": _safe_quantiles(voltage_violation),
            "line_loading_quantiles": _safe_quantiles(overload),
            "total_renewable_p_quantiles_mw": _safe_quantiles(total_renewable_p),
            "scenario_results": scenario_results,
        }
