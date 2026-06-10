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

try:
    import pandapower as pp
    import pandapower.networks as pn
    PANDAPOWER_AVAILABLE = True
except ImportError:
    PANDAPOWER_AVAILABLE = False
    print("Warning: pandapower not installed. Run: pip install pandapower")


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


def create_ieee39_system() -> PowerGridState:
    """
    Create IEEE 39-bus test system (New England system) using pandapower.
    
    This is the standard IEEE 39-bus test case with 10 generators and 46 lines.
    Widely used benchmark for power system analysis.
    
    Returns:
        PowerGridState with IEEE 39-bus topology
    """
    if not PANDAPOWER_AVAILABLE:
        raise ImportError("pandapower is required. Install with: pip install pandapower")
    
    # Load IEEE case39 from pandapower
    pp_net = pn.case39()
    
    # Run initial power flow to get realistic operating point
    try:
        pp.runpp(pp_net, algorithm='nr', calculate_voltage_angles=True)
    except Exception as e:
        print(f"Warning: Initial power flow failed: {e}. Using flat start values.")
    
    state = PowerGridState()
    
    # Convert buses
    for idx, row in pp_net.bus.iterrows():
        # Determine bus type based on connected generators
        gens_at_bus = pp_net.gen[pp_net.gen.bus == idx]
        ext_grid_at_bus = pp_net.ext_grid[pp_net.ext_grid.bus == idx] if len(pp_net.ext_grid) > 0 else []
        
        if len(ext_grid_at_bus) > 0:
            bus_type = BusType.SLACK
        elif len(gens_at_bus) > 0:
            bus_type = BusType.PV
        else:
            bus_type = BusType.PQ
        
        # Get voltage from power flow results if available
        v_mag = row.get('vm_pu', 1.0) if 'vm_pu' in pp_net.res_bus.columns else 1.0
        v_ang = np.radians(row.get('va_degree', 0.0)) if 'va_degree' in pp_net.res_bus.columns else 0.0
        
        if idx in pp_net.res_bus.index:
            v_mag = pp_net.res_bus.at[idx, 'vm_pu']
            v_ang = np.radians(pp_net.res_bus.at[idx, 'va_degree'])
        
        bus = Bus(
            id=idx,
            name=row.get('name', f"Bus_{idx}"),
            bus_type=bus_type,
            base_kv=row['vn_kv'],
            area=f"zone_{row.get('zone', 1)}",
            v_magnitude=v_mag,
            v_angle=v_ang,
            v_min=row.get('min_vm_pu', 0.9),
            v_max=row.get('max_vm_pu', 1.1)
        )
        state.buses.append(bus)


    # Convert external grid (slack bus)
    for idx, row in pp_net.ext_grid.iterrows():
        gen = Generator(
            id=idx,
            name=f"ExtGrid_{idx}",
            bus_id=int(row['bus']),
            p_gen=row.get('p_mw', 0.0),
            q_gen=row.get('q_mvar', 0.0),
            p_min=0.0,
            p_max=1000.0,  # Large capacity for slack
            q_min=-500.0,
            q_max=500.0,
            cost_coefficients=(0.01, 20.0, 0.0)
        )
        state.generators.append(gen)
    
    # Convert generators
    gen_offset = len(state.generators)
    for idx, row in pp_net.gen.iterrows():
        # Get actual generation from results if available
        p_gen = row.get('p_mw', 0.0)
        q_gen = 0.0
        
        if idx in pp_net.res_gen.index:
            p_gen = pp_net.res_gen.at[idx, 'p_mw']
            q_gen = pp_net.res_gen.at[idx, 'q_mvar']
        
        gen = Generator(
            id=gen_offset + idx,
            name=row.get('name', f"Gen_{idx}"),
            bus_id=int(row['bus']),
            p_gen=p_gen,
            q_gen=q_gen,
            p_min=row.get('min_p_mw', 0.0),
            p_max=row.get('max_p_mw', 100.0),
            q_min=row.get('min_q_mvar', -50.0),
            q_max=row.get('max_q_mvar', 50.0),
            cost_coefficients=(0.01, 20.0, 0.0),
            is_online=bool(row.get('in_service', True))
        )
        state.generators.append(gen)
    
    # Convert loads
    for idx, row in pp_net.load.iterrows():
        load = Load(
            id=idx,
            bus_id=int(row['bus']),
            p_load= row['p_mw'],  
            q_load= row['q_mvar'],
            area=f"zone_{pp_net.bus.at[int(row['bus']), 'zone'] if 'zone' in pp_net.bus.columns else 1}",
            is_critical=False
        )
        state.loads.append(load)
    
    # Convert transmission lines
    for idx, row in pp_net.line.iterrows():
        # Get voltage level from the from_bus
        from_bus_idx = int(row['from_bus'])
        vn_kv = pp_net.bus.at[from_bus_idx, 'vn_kv']
        
        # Calculate per-unit values
        base_z = (vn_kv ** 2) / 100.0  # Base impedance for 100 MVA base
        
        r_pu = row['r_ohm_per_km'] * row['length_km'] / base_z
        x_pu = row['x_ohm_per_km'] * row['length_km'] / base_z
        b_pu = row['c_nf_per_km'] * row['length_km'] * base_z * 1e-9 * 2 * np.pi * 50  # 50 Hz
        
        line = TransmissionLine(
            id=idx,
            name=row.get('name', f"Line_{int(row['from_bus'])}_{int(row['to_bus'])}"),
            from_bus=int(row['from_bus']),
            to_bus=int(row['to_bus']),
            r=r_pu,
            x=x_pu,
            b=b_pu,
            rate_a=row.get('max_i_ka', 1.0) * vn_kv * np.sqrt(3),  # Convert to MVA
            rate_b=row.get('max_i_ka', 1.0) * vn_kv * np.sqrt(3) * 1.2,
            rate_c=row.get('max_i_ka', 1.0) * vn_kv * np.sqrt(3) * 1.5,
            is_online=bool(row.get('in_service', True))
        )
        state.lines.append(line)

    # for line in state.lines:
    #     if line.id == 12:
    #         print(f"From Bus: {line.from_bus}")
    #         print(f"To Bus: {line.to_bus}")

    # Convert transformers
    for idx, row in pp_net.trafo.iterrows():
        # Calculate per-unit impedance
        base_z = (row['vn_hv_kv'] ** 2) / row['sn_mva']
        
        z_percent = row['vk_percent'] / 100.0
        r_percent = row['vkr_percent'] / 100.0
        x_percent = np.sqrt(z_percent**2 - r_percent**2)
        
        r_pu = r_percent * base_z / base_z  # Already in pu
        x_pu = x_percent * base_z / base_z
        
        transformer = Transformer(
            id=idx,
            name=row.get('name', f"Trafo_{int(row['hv_bus'])}_{int(row['lv_bus'])}"),
            from_bus=int(row['hv_bus']),
            to_bus=int(row['lv_bus']),
            r=r_pu * 0.01,  # Scale to reasonable pu value
            x=x_pu * 0.01,
            tap_ratio=row.get('tap_pos', 0) * row.get('tap_step_percent', 1.25) / 100.0 + 1.0,
            tap_min=row.get('tap_min', -10) * row.get('tap_step_percent', 1.25) / 100.0 + 1.0,
            tap_max=row.get('tap_max', 10) * row.get('tap_step_percent', 1.25) / 100.0 + 1.0,
            rate_a=row['sn_mva'],
            is_online=bool(row.get('in_service', True))
        )
        state.transformers.append(transformer)
    
    # # Add some renewable sources for demonstration (e.g., wind at a few buses)
    # # Select buses with generators for renewables
    # renewable_buses = [0,3,7,15,25]
    # rng = np.random.default_rng()

    # print(renewable_buses)
    # for ren_id, bus_id in enumerate(renewable_buses):
    #     p_max = 100.0
    #     p_nominal = 50.0
    #     sigma = 0.25
    #         # sample around nominal using relative sigma (fraction of p_max)
    #     sigma = sigma * p_max
    #     p_out = float(np.clip(rng.normal(p_nominal, sigma), 0.0, p_max))

    #     ren = RenewableSource(
    #         id=ren_id,
    #         name=f"Wind_{bus_id}",
    #         bus_id=bus_id,
    #         type="wind",
    #         p_output=p_out,
    #         q_output= 0,
    #         p_max=p_max,
    #         forecast_error=0.15,
    #         curtailment_cost=1000.0
    #     )
    #     state.renewables.append(ren)
    
    
    # # Add energy storage at a couple of load buses
    # storage_buses = [load.bus_id for load in state.loads][:2]
    # print(storage_buses)
    # for stor_id, bus_id in enumerate(storage_buses):
    #     storage = EnergyStorage(
    #         id=stor_id,
    #         name=f"Battery_{bus_id}",
    #         bus_id=bus_id,
    #         p_charge=0.0,
    #         p_discharge=10.0,  # 10 MW discharge
    #         p_max=50.0,
    #         energy_capacity=200.0,
    #         soc=0.5,
    #         efficiency=0.9
    #     )
    #     state.storages.append(storage)
    
    # Balance power by adjusting slack generator
    total_gen = sum(g.p_gen for g in state.generators)
    total_load = sum(l.p_load for l in state.loads)
    total_renewable = sum(r.p_output for r in state.renewables) if state.renewables is not None else 0
    total_storage = sum(s.get_net_power() for s in state.storages) if state.storages is not None else 0
    
    # Adjust slack bus generator to balance
    imbalance = total_load - (total_gen + total_renewable + total_storage)
    if len(state.generators) > 0 and abs(imbalance) > 0.1:
        state.generators[0].p_gen += imbalance
        print(f"Adjusted slack generator by {imbalance:.2f} MW to balance power")
    
    return state


def create_ieee118_system() -> PowerGridState:
    """
    Legacy function - now redirects to IEEE 39-bus system.
    Kept for backward compatibility.
    
    Returns:
        PowerGridState with IEEE 39-bus topology
    """
    return create_ieee39_system()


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
        'Worst Voltage Violation': result.security_result.worst_voltage_violation,
        'Worst Line Overload': result.security_result.worst_line_overload,
        'Maximum Voltage Violations (single contingency):': result.security_result.num_voltage_violations,
        'Maximum Line Overloads (single contingency):': result.security_result.num_line_violations,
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
