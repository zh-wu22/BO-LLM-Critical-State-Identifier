"""
Data Models for ACOC-GAF Framework

This module defines all core data structures for power grid components,
operating conditions, simulation results, and optimization states.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
import numpy as np
import math


def _load_q_over_p(load: "Load") -> float:
    """Return Q/P ratio used to preserve load power factor during P updates."""
    if abs(load.p_load) > 1e-12:
        return float(load.q_load) / float(load.p_load)
    return 0.0


class BusType(Enum):
    """Bus type classification"""
    SLACK = 1  # Reference bus
    PV = 2     # Generator bus (voltage controlled)
    PQ = 3     # Load bus


class ContingencyType(Enum):
    """Type of N-1 contingency"""
    LINE_OUTAGE = 1
    TRANSFORMER_OUTAGE = 2
    GENERATOR_OUTAGE = 3


@dataclass
class Bus:
    """
    Bus (node) in the power grid.
    
    Attributes:
        id: Unique identifier
        name: Descriptive name
        bus_type: Type of bus (SLACK, PV, PQ)
        base_kv: Base voltage in kV
        area: Geographical area or zone
        v_magnitude: Voltage magnitude (p.u.)
        v_angle: Voltage angle (radians)
        v_min: Minimum voltage limit (p.u.)
        v_max: Maximum voltage limit (p.u.)
    """
    id: int
    name: str
    bus_type: BusType
    base_kv: float
    area: str = "default"
    v_magnitude: float = 1.0
    v_angle: float = 0.0
    v_min: float = 0.9
    v_max: float = 1.1


@dataclass
class Generator:
    """
    Conventional generator (thermal, hydro, nuclear).
    
    Mathematical model:
    P_G,i ∈ [P_min, P_max]
    Q_G,i ∈ [Q_min, Q_max]
    
    Attributes:
        id: Unique identifier
        name: Generator name
        bus_id: Connected bus ID
        p_gen: Active power output (MW)
        q_gen: Reactive power output (MVAr)
        p_min: Minimum active power (MW)
        p_max: Maximum active power (MW)
        q_min: Minimum reactive power (MVAr)
        q_max: Maximum reactive power (MVAr)
        cost_coefficients: [a, b, c] for cost = a*P^2 + b*P + c
        is_online: Generator availability status
    """
    id: int
    name: str
    bus_id: int
    p_gen: float
    q_gen: float
    p_min: float
    p_max: float
    q_min: float
    q_max: float
    cost_coefficients: Tuple[float, float, float] = (0.01, 20.0, 0.0)
    is_online: bool = True
    
    def get_utilization(self) -> float:
        """Calculate generator utilization ratio"""
        if self.p_max == 0:
            return 0.0
        return self.p_gen / self.p_max


@dataclass
class Load:
    """
    Load at a bus.
    
    Attributes:
        id: Unique identifier
        bus_id: Connected bus ID
        p_load: Active power consumption (MW)
        q_load: Reactive power consumption (MVAr)
        area: Load area/zone
        is_critical: Whether this is a critical load
    """
    id: int
    bus_id: int
    p_load: float
    q_load: float
    area: str = "default"
    is_critical: bool = False


@dataclass
class TransmissionLine:
    """
    Transmission line connecting two buses.
    
    AC Power Flow Equations:
    P_ij = V_i^2 * G_ij - V_i*V_j*(G_ij*cos(θ_ij) + B_ij*sin(θ_ij))
    Q_ij = -V_i^2 * B_ij - V_i*V_j*(G_ij*sin(θ_ij) - B_ij*cos(θ_ij))
    
    Attributes:
        id: Unique identifier
        name: Line name
        from_bus: Source bus ID
        to_bus: Destination bus ID
        r: Resistance (p.u.)
        x: Reactance (p.u.)
        b: Shunt susceptance (p.u.)
        rate_a: Long-term rating (MVA)
        rate_b: Short-term rating (MVA)
        rate_c: Emergency rating (MVA)
        is_online: Line status
    """
    id: int
    name: str
    from_bus: int
    to_bus: int
    r: float
    x: float
    b: float
    rate_a: float
    rate_b: float = 0.0
    rate_c: float = 0.0
    is_online: bool = True
    
    def get_impedance(self) -> complex:
        """Return complex impedance Z = R + jX"""
        return complex(self.r, self.x)
    
    def get_admittance(self) -> complex:
        """Return complex admittance Y = 1/Z"""
        z = self.get_impedance()
        if abs(z) < 1e-10:
            return complex(0, 0)
        return 1.0 / z


@dataclass
class Transformer:
    """
    Transformer connecting two buses.
    
    Similar to transmission line but with tap ratio.
    
    Attributes:
        id: Unique identifier
        name: Transformer name
        from_bus: Primary side bus ID
        to_bus: Secondary side bus ID
        r: Resistance (p.u.)
        x: Reactance (p.u.)
        tap_ratio: Transformer tap ratio
        tap_min: Minimum tap ratio
        tap_max: Maximum tap ratio
        rate_a: Rated capacity (MVA)
        is_online: Transformer status
    """
    id: int
    name: str
    from_bus: int
    to_bus: int
    r: float
    x: float
    tap_ratio: float = 1.0
    tap_min: float = 0.9
    tap_max: float = 1.1
    rate_a: float = 100.0
    is_online: bool = True


@dataclass
class RenewableSource:
    """
    Renewable energy source (wind, solar).
    
    Key characteristic: Output is uncertain and variable.
    
    Attributes:
        id: Unique identifier
        name: Source name
        bus_id: Connected bus ID
        type: 'wind' or 'solar'
        p_output: Current active power output (MW)
        q_output: Reactive power output (MVAr). Positive means reactive injection.
        p_max: Maximum capacity (MW)
        pf_target: Constant power-factor target (|pf| in (0, 1]; 1.0 => Q=0)
        q_sign: +1 for lagging/positive-Q injection, -1 for leading/negative-Q absorption
        s_rated: Apparent power rating (MVA). If None, derived from p_max and pf_target.
        forecast_error: Forecasting error std deviation
        curtailment_cost: Cost of curtailing renewable energy
    """
    id: int
    name: str
    bus_id: int
    type: str  # 'wind' or 'solar'
    p_output: float
    p_max: float
    forecast_error: float = 0.1
    curtailment_cost: float = 1000.0
    pf_target: float = 0.9
    q_sign: float = 1.0
    s_rated: Optional[float] = None
    q_output: float = 0.0
    
    def get_curtailment(self) -> float:
        """Calculate curtailed power"""
        return max(0, self.p_max - self.p_output)

    def compute_reactive_power_constant_pf(self, active_priority: bool = True) -> float:
        """Compute and store Q output (MVAr) for constant PF control.

        Policy:
        - Constant PF relative to the *actual* active power output `p_output`.
        - Active-power priority: if the requested Q exceeds capability, Q is saturated
          and P is left unchanged.

        Sign convention:
        - `q_output` > 0 means reactive injection (generator sign).
        """
        p = float(self.p_output)
        if not math.isfinite(p):
            p = 0.0
        p = max(0.0, min(p, float(self.p_max)))

        pf = float(self.pf_target)
        if not math.isfinite(pf):
            pf = 1.0
        pf_abs = min(max(abs(pf), 1e-6), 1.0)

        if p <= 0.0 or pf_abs >= 1.0 - 1e-12:
            q_cmd = 0.0
        else:
            q_cmd = p * math.tan(math.acos(pf_abs))

        q_cmd *= 1.0 if float(self.q_sign) >= 0.0 else -1.0

        s_rated = self.s_rated
        if s_rated is None or not math.isfinite(float(s_rated)):
            s_rated = float(self.p_max) / pf_abs
        s_rated = max(float(s_rated), 0.0)

        # Capability limit: P^2 + Q^2 <= S_rated^2.
        q_cap = math.sqrt(max(s_rated * s_rated - p * p, 0.0))
        if active_priority:
            q = max(-q_cap, min(q_cmd, q_cap))
        else:
            q = q_cmd

        self.q_output = float(q)
        return self.q_output


@dataclass
class EnergyStorage:
    """
    Energy storage system (battery).
    
    Attributes:
        id: Unique identifier
        name: Storage name
        bus_id: Connected bus ID
        p_charge: Charging power (MW, positive)
        p_discharge: Discharging power (MW, positive)
        p_max: Maximum charge/discharge power (MW)
        energy_capacity: Energy capacity (MWh)
        soc: State of charge (0-1)
        efficiency: Round-trip efficiency
    """
    id: int
    name: str
    bus_id: int
    p_charge: float
    p_discharge: float
    p_max: float
    energy_capacity: float
    soc: float = 0.5
    efficiency: float = 0.9
    
    def get_net_power(self) -> float:
        """Return net power injection (discharge - charge)"""
        return self.p_discharge - self.p_charge


@dataclass
class PowerGridState:
    """
    Complete state of the power grid at a given time.
    
    This is the parameter vector x in the optimization problem:
    x = [P_G, Q_G, P_L, Q_L, P_RES, P_ESS, ...] ∈ X
    
    Attributes:
        buses: List of all buses
        generators: List of all generators
        loads: List of all loads
        lines: List of all transmission lines
        transformers: List of all transformers
        renewables: List of renewable sources
        storages: List of energy storage systems
    """
    buses: List[Bus] = field(default_factory=list)
    generators: List[Generator] = field(default_factory=list)
    loads: List[Load] = field(default_factory=list)
    lines: List[TransmissionLine] = field(default_factory=list)
    transformers: List[Transformer] = field(default_factory=list)
    renewables: List[RenewableSource] = field(default_factory=list)
    storages: List[EnergyStorage] = field(default_factory=list)
    
    def to_vector(self) -> np.ndarray:
        """
        Convert state to parameter vector for optimization.
        
        Returns:
            1D numpy array containing all controllable parameters
        """
        params = []
        
        load_q_over_p = [_load_q_over_p(l) for l in self.loads]

        # Generator power
        params.extend([g.p_gen for g in self.generators])
        params.extend([g.q_gen for g in self.generators])
        # Load power (if adjustable)
        params.extend([l.p_load for l in self.loads])
        #params.extend([l.q_load for l in self.loads])
        params.extend([load_q_over_p[i] * l.p_load for i, l in enumerate(self.loads)])
        #Renewable output
        if self.renewables:
            params.extend([r.p_output for r in self.renewables])
            params.extend([r.q_output for r in self.renewables])

        # # Storage power
        # params.extend([s.get_net_power() for s in self.storages])
        
        # # Voltage setpoints for controllable buses (SLACK and PV)
        # controlled_buses = [b for b in self.buses if b.bus_type in (BusType.SLACK, BusType.PV)]
        # params.extend([b.v_magnitude for b in controlled_buses])

        return np.array(params)
    
    def from_vector(self, vector: np.ndarray, load_pf: Optional[List[float]] = None) -> None:
        """
        Update state from parameter vector.
        
        Args:
            vector: Parameter vector from optimization
        """
        idx = 0
        load_q_over_p = [_load_q_over_p(l) for l in self.loads]
        # Update generators: P then Q
        for g in self.generators:
            g.p_gen = float(vector[idx])
            idx += 1

        for g in self.generators:
            g.q_gen = float(vector[idx])
            idx += 1

        # Update loads: P then Q
        for l in self.loads:
            l.p_load = float(vector[idx])
            idx += 1

        i = 0
        for l in self.loads:
            l.q_load = load_q_over_p[i] * l.p_load
            # l.q_load entry is intentionally ignored to enforce constant PF.
            i += 1
            idx += 1

        if self.renewables:
            # Update renewables
            for r in self.renewables:
                r.p_output = float(vector[idx])
                idx += 1
            
            # Update renewables
            for r in self.renewables:
                r.q_output = float(vector[idx])
                idx += 1

        # # Update storages
        # for s in self.storages:
        #     net_power = float(vector[idx])
        #     if net_power >= 0:
        #         s.p_discharge = net_power
        #         s.p_charge = 0.0
        #     else:
        #         s.p_charge = -net_power
        #         s.p_discharge = 0.0
        #     idx += 1

        # # Update controllable bus voltage magnitudes (SLACK and PV only)
        # controlled_buses = [b for b in self.buses if b.bus_type in (BusType.SLACK, BusType.PV)]
        # for b in controlled_buses:
        #     b.v_magnitude = float(vector[idx])
        #     idx += 1

    def from_vector_base(self, vector: np.ndarray) -> None:
        """
        Update state from parameter vector.
        
        Args:
            vector: Parameter vector from optimization
        """
        idx = 0
        load_q_over_p = [_load_q_over_p(l) for l in self.loads]
        # Update generators: P then Q
        for g in self.generators:
            g.p_gen = float(vector[idx])
            idx += 1

        for g in self.generators:
            g.q_gen = float(vector[idx])
            idx += 1

        # Update loads: P then Q
        for l in self.loads:
            l.p_load = float(vector[idx])
            idx += 1

        i = 0
        for l in self.loads:
            l.q_load = load_q_over_p[i] * l.p_load
            # l.q_load entry is intentionally ignored to enforce constant PF.
            i += 1
            idx += 1

        if self.renewables:
            # Update renewables
            for r in self.renewables:
                r.p_output = float(vector[idx])
                idx += 1

            for r in self.renewables:
                r.q_output = float(vector[idx])
                idx += 1

        # # Update storages
        # for s in self.storages:
        #     net_power = float(vector[idx])
        #     if net_power >= 0:
        #         s.p_discharge = net_power
        #         s.p_charge = 0.0
        #     else:
        #         s.p_charge = -net_power
        #         s.p_discharge = 0.0
        #     idx += 1

        # # Update controllable bus voltage magnitudes (SLACK and PV only)
        # controlled_buses = [b for b in self.buses if b.bus_type in (BusType.SLACK, BusType.PV)]
        # for b in controlled_buses:
        #     b.v_magnitude = float(vector[idx])
        #     idx += 1
    
    def get_total_generation(self) -> float:
        """Calculate total active power generation"""
        return sum(g.p_gen for g in self.generators if g.is_online)
    
    def get_total_load(self) -> float:
        """Calculate total active power load"""
        return sum(l.p_load for l in self.loads)
    
    def get_total_renewable(self) -> float:
        """Calculate total renewable power output"""
        return sum(r.p_output for r in self.renewables) if self.renewables is not None else 0

    def get_total_storage(self) -> float:
        """Calculate total energy storage output"""
        return sum(s.get_net_power() for s in self.storages) if self.storages is not None else 0

@dataclass
class N1Contingency:
    """
    N-1 contingency scenario (single component outage).
    
    Attributes:
        id: Unique identifier
        name: Contingency description
        contingency_type: Type of outage
        component_id: ID of component that fails
        probability: Probability of occurrence (optional)
    """
    id: int
    name: str
    contingency_type: ContingencyType
    component_id: int
    probability: float = 0.001


@dataclass
class PowerFlowResult:
    """
    Result of AC power flow calculation.
    
    Power Flow Equations (Newton-Raphson):
    g(V, θ, x) = 0
    
    Where:
    P_i = V_i * Σ_j [V_j * (G_ij*cos(θ_ij) + B_ij*sin(θ_ij))]
    Q_i = V_i * Σ_j [V_j * (G_ij*sin(θ_ij) - B_ij*cos(θ_ij))]
    
    Attributes:
        converged: Whether power flow converged
        iterations: Number of iterations
        voltage_magnitudes: Voltage magnitude at each bus (p.u.)
        voltage_angles: Voltage angle at each bus (radians)
        line_flows: Active power flow in each line (MW)
        line_losses: Active power loss in each line (MW)
        bus_p_mismatch: Active power mismatch at each bus
        bus_q_mismatch: Reactive power mismatch at each bus
        max_voltage_violation: Maximum voltage limit violation
        max_line_loading: Maximum line loading ratio
    """
    converged: bool
    iterations: int
    voltage_magnitudes: np.ndarray
    voltage_angles: np.ndarray
    line_flows: np.ndarray
    line_losses: np.ndarray
    bus_p_mismatch: np.ndarray
    bus_q_mismatch: np.ndarray
    max_voltage_violation: float
    max_line_loading: float
    num_voltage_violations: int
    num_line_overloads: int
    all_voltage_violations: float
    all_line_overloads: float
    bus_Vm: np.ndarray
    bus_Va: np.ndarray
    iteration_log: List[Dict[str, Any]] = field(default_factory=list)

@dataclass
class TransientResult:
    """
    Result of AC power flow calculation.
    
    Power Flow Equations (Newton-Raphson):
    g(V, θ, x) = 0
    
    Where:
    P_i = V_i * Σ_j [V_j * (G_ij*cos(θ_ij) + B_ij*sin(θ_ij))]
    Q_i = V_i * Σ_j [V_j * (G_ij*sin(θ_ij) - B_ij*cos(θ_ij))]
    
    Attributes:
        converged: Whether power flow converged
        iterations: Number of iterations
        voltage_magnitudes: Voltage magnitude at each bus (p.u.)
        voltage_angles: Voltage angle at each bus (radians)
        line_flows: Active power flow in each line (MW)
        line_losses: Active power loss in each line (MW)
        bus_p_mismatch: Active power mismatch at each bus
        bus_q_mismatch: Reactive power mismatch at each bus
        max_voltage_violation: Maximum voltage limit violation
        max_line_loading: Maximum line loading ratio
    """
    converged: bool
    max_delta_dev : float
    max_omega_dev : float
    max_voltage_violation: float


@dataclass
class SecurityAssessmentResult:
    """
    Result of N-1 security assessment.
    
    Checks constraints after each contingency:
    h_c(V_c, θ_c, x) ≤ 0, ∀c ∈ C
    
    Attributes:
        is_secure: Overall security status
        contingency_results: Dict mapping contingency_id to PowerFlowResult
        worst_contingency_id: ID of contingency causing worst violation
        worst_voltage_violation: Worst voltage violation across all contingencies
        worst_line_overload: Worst line overload across all contingencies
        num_voltage_violations: Number of contingencies with voltage violations
        num_line_violations: Number of contingencies with line overloads
    """
    is_secure: bool
    contingency_results: Dict[int, PowerFlowResult]
    worst_contingency_name: Optional[str]
    worst_voltage_violation: float
    worst_line_overload: float
    num_voltage_violations: int
    num_line_violations: int
    all_voltage_violations: float
    all_line_overloads: float


@dataclass
class StrategicGoal:
    """
    High-level strategic exploration goal (natural language input).
    
    Example:
    "Maximize power transfer on the West-to-East corridor while accommodating
     high solar power output in the West region."
    
    Attributes:
        description: Natural language description
        objective_type: 'maximize_corridor', 'voltage_stability', 'renewable_integration', etc.
        target_region: Geographical area of focus
        constraints: Additional constraints or preferences
    """
    description: str
    objective_type: str
    target_region: Optional[str] = None
    constraints: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CognitiveHypothesis:
    """
    Cognitive agent's hypothesis about the operating condition.
    
    This is the agent's "thought" about what kind of scenario to explore,
    translated into structured parameters.
    
    Attributes:
        hypothesis_text: Natural language hypothesis
        generation_pattern: Preferred generation distribution
        load_pattern: Preferred load distribution
        renewable_pattern: Preferred renewable output pattern
        focus_contingency: Specific contingency of interest
        search_space_prior: JSON-like structure defining parameter ranges
        confidence: Agent's confidence in this hypothesis (0-1)
    """
    hypothesis_text: str
    generation_pattern: Dict[str, (Tuple[float, float],float)]  # {region: (min, max) or value}
    load_pattern: Dict[str, (Tuple[float, float],float)]  
    renewable_pattern: Dict[str, (Tuple[float, float],float)]
    storage_pattern: Dict[str, (Tuple[float, float],float)]
    voltage_pattern: Dict[str, (Tuple[float, float],float)]
    focus_contingency: Optional[str] = None
    search_space_prior: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.8


@dataclass
class OptimizationResult:
    """
    Final result of the optimization process.
    
    Attributes:
        best_state: Best power grid state found
        best_objective_value: Value of objective function at best state
        power_flow_result: Power flow result for best state
        security_result: Security assessment for best state
        optimization_history: List of (state, objective_value) tuples
        total_evaluations: Total number of evaluations performed
        convergence_iteration: Iteration when best solution was found
        cognitive_hypotheses: List of hypotheses explored
        metadata: Additional information
    """
    best_x: Dict[str, float]
    best_state: PowerGridState
    best_objective_value: float
    power_flow_result: PowerFlowResult
    security_result: SecurityAssessmentResult
    optimization_history: List[Tuple[np.ndarray, float]]
    total_evaluations: int
    convergence_iteration: int
    cognitive_hypotheses: List[CognitiveHypothesis]
    metadata: Dict[str, Any] = field(default_factory=dict)
