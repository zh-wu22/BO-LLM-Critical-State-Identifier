"""
Utility Functions for ACOC-GAF Framework

Provides helper functions for:
- Creating sample power systems (IEEE test cases)
- Visualization of results
- Data export and import
- System validation
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple, Any
import json

from Dynamics_model.case118 import case118
from models import (
    PowerGridState,
    Bus,
    BusType,
    Generator,
    Load,
    TransmissionLine,
    Transformer,
    RenewableSource,
    EnergyStorage,
    N1Contingency,
    ContingencyType,
    OptimizationResult,
)


def _build_state_from_matpower(ppc: Dict[str, Any]) -> PowerGridState:
    """Convert a MATPOWER/PYPOWER case dict to PowerGridState."""
    state = PowerGridState()
    bus_data = np.asarray(ppc.get("bus", []), dtype=float)
    gen_data = np.asarray(ppc.get("gen", []), dtype=float)
    branch_data = np.asarray(ppc.get("branch", []), dtype=float)

    if bus_data.size == 0:
        return state

    # Map MATPOWER bus numbers -> internal 0-based indices
    bus_numbers = bus_data[:, 0].astype(int)
    bus_idx = {int(bus_num): idx for idx, bus_num in enumerate(bus_numbers)}

    # Buses
    for idx, row in enumerate(bus_data):
        bus_type = int(row[1])
        if bus_type == 3:
            mapped_type = BusType.SLACK
        elif bus_type == 2:
            mapped_type = BusType.PV
        else:
            mapped_type = BusType.PQ

        vm = float(row[7])
        va = np.radians(float(row[8]))
        base_kv = float(row[9])
        zone = int(row[10]) if len(row) > 10 else 1
        v_max = float(row[11]) if len(row) > 11 else 1.1
        v_min = float(row[12]) if len(row) > 12 else 0.9

        bus = Bus(
            id=idx,
            name=f"Bus_{int(row[0])}",
            bus_type=mapped_type,
            base_kv=base_kv,
            area=f"zone_{zone}",
            v_magnitude=vm,
            v_angle=va,
            v_min=v_min,
            v_max=v_max,
        )
        state.buses.append(bus)

        # Loads (PD/QD) + shunts (GS/BS)
        pd = float(row[2])
        qd = float(row[3])
        gs = float(row[4])
        bs = float(row[5])
        p_load = pd + gs
        q_load = qd - bs
        if abs(p_load) > 1e-9 or abs(q_load) > 1e-9:
            state.loads.append(
                Load(
                    id=len(state.loads),
                    bus_id=idx,
                    p_load=1*p_load,
                    q_load=1*q_load,
                    area=f"zone_{zone}",
                    is_critical=False,
                )
            )

    # Generators
    for gi, row in enumerate(gen_data):
        bus_num = int(row[0])
        bus_id = bus_idx[bus_num]
        #if float(row[1]) != 0:
        gen = Generator(
            id=gi,
            name=f"Gen_{bus_num}_{gi}",
            bus_id=bus_id,
            p_gen=float(row[1]),
            q_gen=float(row[2]),
            p_min=float(row[9]) if len(row) > 9 else 0.0,
            p_max=float(row[8]) if len(row) > 8 else 0.0,
            q_min=float(row[4]) if len(row) > 4 else 0.0,
            q_max=float(row[3]) if len(row) > 3 else 0.0,
            cost_coefficients=(0.01, 20.0, 0.0),
            is_online=bool(int(row[7])) if len(row) > 7 else True,
        )
        state.generators.append(gen)

    # Branches: treat non-zero tap as transformer
    for bi, row in enumerate(branch_data):
        f_bus = bus_idx[int(row[0])]
        t_bus = bus_idx[int(row[1])]
        r = float(row[2])
        x = float(row[3])
        b = float(row[4])
        rate_a = float(row[5]) if len(row) > 5 else 0.0
        status = bool(int(row[10])) if len(row) > 10 else True
        tap = float(row[8]) if len(row) > 8 else 0.0

        if abs(tap) > 1e-9:
            transformer = Transformer(
                id=bi,
                name=f"Trafo_{int(row[0])}_{int(row[1])}",
                from_bus=f_bus,
                to_bus=t_bus,
                r=r,
                x=x,
                tap_ratio=tap,
                rate_a=rate_a,
                is_online=status,
            )
            state.transformers.append(transformer)
        else:
            line = TransmissionLine(
                id=bi,
                name=f"Line_{int(row[0])}_{int(row[1])}",
                from_bus=f_bus,
                to_bus=t_bus,
                r=r,
                x=x,
                b=b,
                rate_a=rate_a,
                is_online=status,
            )
            state.lines.append(line)
    # for line in state.lines:
    #     print(f"line from {line.from_bus}, line to {line.to_bus})")
    #Balance power by adjusting slack generator
    total_gen = sum(g.p_gen for g in state.generators)
    total_load = sum(l.p_load for l in state.loads)
    total_renewable = sum(r.p_output for r in state.renewables) if state.renewables is not None else 0
    total_storage = sum(s.get_net_power() for s in state.storages) if state.storages is not None else 0

    imbalance = total_load - (total_gen + total_renewable + total_storage)
    if len(state.generators) > 0 and abs(imbalance) > 0.1:
        state.generators[0].p_gen += imbalance
        print(f"Adjusted slack generator by {imbalance:.2f} MW to balance power")

    return state


def create_ieee118_system() -> PowerGridState:
    """
    Create IEEE 118-bus test system from the MATPOWER case file.
    
    Returns:
        PowerGridState with IEEE 118-bus topology
    """
    ppc = case118()
    return _build_state_from_matpower(ppc)


def create_contingency_list(state: PowerGridState) -> List[N1Contingency]:
    """
    Create N-1 contingency list for all major components.
    
    Args:
        state: Power grid state
        
    Returns:
        List of N1Contingency objects
    """
    contingencies = []
    
    # Line outages
    for line in state.lines:
        cont = N1Contingency(
            id=len(contingencies),
            name=f"Outage_line_{line.from_bus}_{line.to_bus}",
            contingency_type=ContingencyType.LINE_OUTAGE,
            component_id=line.id
        )
        contingencies.append(cont)
    
    # # Generator outages
    # for gen in state.generators:
    #     if gen.id > 0:  # Don't outage slack bus generator
    #         cont = N1Contingency(
    #             id=len(contingencies),
    #             name=f"Outage_generator_{gen.bus_id}",
    #             contingency_type=ContingencyType.GENERATOR_OUTAGE,
    #             component_id=gen.id
    #         )
    #         contingencies.append(cont)
    
    return contingencies


def plot_optimization_history(result: OptimizationResult, save_path: Optional[str] = None) -> None:
    """
    Plot optimization convergence history.
    
    Args:
        result: Optimization result
        save_path: Path to save figure (optional)
    """
    iterations = list(range(len(result.optimization_history)))
    objectives = [obj for _, obj in result.optimization_history]
    
    # Compute best-so-far curve
    best_so_far = []
    current_best = -np.inf
    for obj in objectives:
        current_best = max(current_best, obj)
        best_so_far.append(current_best)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Raw objective values
    ax1.plot(iterations, objectives, 'o', alpha=0.3, label='Evaluations')
    ax1.plot(iterations, best_so_far, 'r-', linewidth=2, label='Best-so-far')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Objective Value')
    ax1.set_title('Optimization Convergence')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Improvement over iterations (log scale)
    improvements = np.diff(best_so_far)
    improvements = np.abs(improvements[improvements != 0])
    if len(improvements) > 0:
        ax2.semilogy(improvements, 'g-', linewidth=2)
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Absolute Improvement (log scale)')
        ax2.set_title('Rate of Improvement')
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def plot_voltage_profile(
    state: PowerGridState,
    voltage_magnitudes: np.ndarray,
    save_path: Optional[str] = None
) -> None:
    """
    Plot voltage profile across all buses.
    
    Args:
        state: Power grid state
        voltage_magnitudes: Voltage magnitudes at each bus
        save_path: Path to save figure
    """
    bus_ids = [bus.id for bus in state.buses]
    v_min = [bus.v_min for bus in state.buses]
    v_max = [bus.v_max for bus in state.buses]
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    ax.plot(bus_ids, voltage_magnitudes, 'bo-', linewidth=2, markersize=6, label='Voltage')
    ax.fill_between(bus_ids, v_min, v_max, alpha=0.2, color='green', label='Limits')
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='Nominal')
    
    ax.set_xlabel('Bus ID')
    ax.set_ylabel('Voltage Magnitude (p.u.)')
    ax.set_title('System Voltage Profile')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def plot_line_flows(
    state: PowerGridState,
    line_flows: np.ndarray,
    save_path: Optional[str] = None,
    base_mva: float = 100.0
) -> None:
    """
    Plot line power flows and loading percentages.
    
    Args:
        state: Power grid state
        line_flows: Active power flow in each line (p.u. on base_mva)
        save_path: Path to save figure
        base_mva: Base MVA used to convert p.u. flow to MW
    """
    line_ids = [line.id for line in state.lines]
    loadings = []
    line_flows_mw = []
    
    for idx, line in enumerate(state.lines):
        flow_mw = float(line_flows[idx]) * base_mva
        line_flows_mw.append(flow_mw)
        if line.rate_a > 0:
            loading = abs(flow_mw) / line.rate_a
        else:
            loading = 0
        loadings.append(loading)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Power flows
    ax1.bar(line_ids, line_flows_mw, color='steelblue', alpha=0.7)
    ax1.set_xlabel('Line ID')
    ax1.set_ylabel('Power Flow (MW)')
    ax1.set_title('Line Power Flows')
    ax1.grid(True, alpha=0.3)
    
    # Loading percentages
    colors = ['green' if l < 0.8 else 'orange' if l < 1 else 'red' for l in loadings]
    ax2.bar(line_ids, loadings, color=colors, alpha=0.7)
    ax2.axhline(y=1, color='r', linestyle='--', linewidth=2, label='1 p.u. Loading')
    ax2.set_xlabel('Line ID')
    ax2.set_ylabel('Loading (p.u.)')
    ax2.set_title('Line Loading')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.show()


def export_results(result: OptimizationResult, filepath: str) -> None:
    """
    Export optimization results to JSON file.
    
    Args:
        result: Optimization result
        filepath: Output file path
    """
    security_result = result.security_result
    data = {
        'best_objective_value': float(result.best_objective_value),
        'total_evaluations': result.total_evaluations,
        'convergence_iteration': result.convergence_iteration,
        'metadata': result.metadata,
        'hypotheses': [h.hypothesis_text for h in result.cognitive_hypotheses],
        'best_state': {
            'total_generation': result.best_state.get_total_generation(),
            'total_load': result.best_state.get_total_load(),
            'total_renewable': result.best_state.get_total_renewable(),
        },
        'Critical_State': result.best_x,
        'Worst Voltage Violation': security_result.worst_voltage_violation if security_result else None,
        'Worst Line Overload': security_result.worst_line_overload if security_result else None,
        'Maximum Voltage Violations (single contingency):': security_result.num_voltage_violations if security_result else None,
        'Maximum Line Overloads (single contingency):': security_result.num_line_violations if security_result else None,
        'optimization_history': [
            {'iteration': i, 'objective': float(obj)}
            for i, (_, obj) in enumerate(result.optimization_history)
        ]
    }
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def export_history(result: OptimizationResult, filepath: str) -> None:
    """
    Export optimization results to JSON file.
    
    Args:
        result: Optimization result
        filepath: Output file path
    """
    data = {
        'optimization_history': [
            {'iteration': i, 'objective': float(obj), 'variables': x_vec.tolist()}
            for i, (x_vec, obj) in enumerate(result.optimization_history)
        ]
    }
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def validate_system(state: PowerGridState) -> Tuple[bool, List[str]]:
    """
    Validate power grid state for basic consistency.
    
    Args:
        state: Power grid state
        
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    # Check power balance
    total_gen = state.get_total_generation()
    total_load = state.get_total_load()
    imbalance = abs(total_gen - total_load)
    
    if imbalance > 0.01 * total_load:  # 1% tolerance
        errors.append(f"Power imbalance: {imbalance:.2f} MW")
    
    # Check generator limits
    for gen in state.generators:
        if gen.is_online:
            if gen.p_gen < gen.p_min or gen.p_gen > gen.p_max:
                errors.append(f"Generator {gen.id} outside limits: {gen.p_gen:.2f} MW")
    
    # Check voltage limits
    for bus in state.buses:
        if bus.v_magnitude < bus.v_min or bus.v_magnitude > bus.v_max:
            errors.append(f"Bus {bus.id} voltage violation: {bus.v_magnitude:.3f} p.u.")
    
    # Check line ratings
    for line in state.lines:
        if not line.is_online and line.rate_a > 0:
            # Would need actual power flow to check this
            pass
    
    is_valid = len(errors) == 0
    return is_valid, errors


def print_system_summary(state: PowerGridState) -> None:
    """Print summary of power system state"""
    print("=" * 70)
    print("POWER SYSTEM SUMMARY")
    print("=" * 70)
    print(f"Number of Buses:         {len(state.buses)}")
    print(f"Number of Generators:    {len(state.generators)}")
    print(f"Number of Loads:         {len(state.loads)}")
    print(f"Number of Lines:         {len(state.lines)}")
    print(f"Number of Renewables:    {len(state.renewables)}")
    print(f"Number of Storages:      {len(state.storages)}")
    print(f"\nTotal Generation:        {state.get_total_generation():.2f} MW")
    print(f"Total Load:              {state.get_total_load():.2f} MW")
    print(f"Total Renewable Output:  {state.get_total_renewable():.2f} MW")
    print(f"Total Energy Storage Output:  {state.get_total_storage():.2f} MW")
    print("=" * 70)


def run_static_acpf_uncertainty_lhs_mcs(
    state: PowerGridState,
    n_scenarios: int = 200,
    random_seed: Optional[int] = 42,
    contingencies: Optional[List[N1Contingency]] = None,
) -> Dict[str, Any]:
    """Run static ACPF uncertainty simulation using LHS + Monte Carlo.

    This is a convenience wrapper around
    PowerGridSimulatorPYPOWER.run_static_acpf_uncertainty_lhs_mcs.
    """
    from config import SimulatorConfig
    from simulator_pypower import PowerGridSimulatorPYPOWER

    if contingencies is None:
        contingencies = []

    simulator = PowerGridSimulatorPYPOWER(SimulatorConfig(), contingencies)
    return simulator.run_static_acpf_uncertainty_lhs_mcs(
        base_state=state,
        n_scenarios=n_scenarios,
        random_seed=random_seed,
    )
