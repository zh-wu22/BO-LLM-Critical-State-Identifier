"""
MATLAB/PSAT transient stability bridge.

This module screens BO candidate operating points using a PSAT model.
By default, a candidate is considered transient-stable if post-fault signals
remain within configured limits for all samples with

    t >= fault_clearing_time + post_fault_assessment_delay

The MATLAB bridge can evaluate voltage, frequency, and bus-angle spread
criteria depending on which signals PSAT exposes for the chosen model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import subprocess
import time
import numpy as np

from config import TransientStabilityConfig, SystemConfig
from models import PowerGridState


@dataclass
class TransientCheckResult:
    passed: bool
    details: Dict[str, Any]


class PSATTransientStabilityChecker:
    """Run transient stability checks in MATLAB/PSAT for candidate states."""

    def __init__(
        self,
        config: TransientStabilityConfig,
        result_root: str,
        verbose: int = 0,
    ) -> None:
        self.config = config
        self.verbose = verbose
        self.model_path = Path(config.matlab_model_path)
        self.output_dir = Path(result_root) / config.output_subdir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._bridge_file = Path(__file__).resolve().parent / "acoc_psat_bridge_run.m"
        self._ensure_bridge_script()

        self.stats: Dict[str, int] = {
            "checked": 0,
            "failed": 0,
            "passed": 0,
            "errors": 0,
        }

    def evaluate_candidate(
        self,
        x_next: np.ndarray,
        state_template: PowerGridState,
        param_names: List[str],
        iteration: int,
    ) -> TransientCheckResult:
        """
        Evaluate one candidate with MATLAB/PSAT transient simulation.

        Returns:
            TransientCheckResult with pass/fail and details.
        """
        self.stats["checked"] += 1
        run_tag = f"iter_{iteration + 1:04d}_{int(time.time() * 1000)}"
        in_file = self.output_dir / f"{run_tag}_input.json"
        out_file = self.output_dir / f"{run_tag}_output.json"
        log_file = self.output_dir / f"{run_tag}_matlab.log"

        payload = self._build_payload(x_next, state_template, param_names, iteration) #Same with restructuring state from new operating state x_next
        in_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if not self.model_path.exists():
            self.stats["errors"] += 1
            return TransientCheckResult(
                passed=False,
                details={
                    "error": f"MATLAB model path not found: {self.model_path}",
                    "checked": False,
                    "run_tag": run_tag,
                },
            )

        command = self._build_matlab_command(in_file, out_file)
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.config.timeout_sec,
                check=False,
            )
            log_file.write_text(
                (proc.stdout or "") + "\n\n--- STDERR ---\n" + (proc.stderr or ""),
                encoding="utf-8",
            )
        except subprocess.TimeoutExpired:
            self.stats["errors"] += 1
            self.stats["failed"] += 1
            return TransientCheckResult(
                passed=False,
                details={
                    "error": f"MATLAB transient run timed out after {self.config.timeout_sec}s",
                    "checked": True,
                    "run_tag": run_tag,
                    "matlab_log": str(log_file),
                },
            )
        except FileNotFoundError:
            self.stats["errors"] += 1
            self.stats["failed"] += 1
            return TransientCheckResult(
                passed=False,
                details={
                    "error": (
                        "MATLAB executable was not found. "
                        f"Configured executable: {self.config.matlab_executable}"
                    ),
                    "checked": True,
                    "run_tag": run_tag,
                },
            )

        if not out_file.exists():
            self.stats["errors"] += 1
            self.stats["failed"] += 1
            return TransientCheckResult(
                passed=False,
                details={
                    "error": (
                        "MATLAB run completed without producing transient output JSON. "
                        f"Exit code: {proc.returncode}"
                    ),
                    "checked": True,
                    "run_tag": run_tag,
                    "matlab_log": str(log_file),
                },
            )

        try:
            result = json.loads(out_file.read_text(encoding="utf-8"))
        except Exception as exc:
            self.stats["errors"] += 1
            self.stats["failed"] += 1
            return TransientCheckResult(
                passed=False,
                details={
                    "error": f"Failed to parse MATLAB transient output JSON: {exc}",
                    "checked": True,
                    "run_tag": run_tag,
                    "matlab_log": str(log_file),
                },
            )

        result["matlab_exit_code"] = proc.returncode
        result["matlab_log"] = str(log_file)
        result["run_tag"] = run_tag

        passed = bool(result.get("passed", False))
        if passed:
            self.stats["passed"] += 1
        else:
            self.stats["failed"] += 1

        return TransientCheckResult(passed=passed, details=result)

    def _build_payload(
        self,
        x_next: np.ndarray,
        state_template: PowerGridState,
        param_names: List[str],
        iteration: int,
    ) -> Dict[str, Any]:
        import copy

        state = copy.deepcopy(state_template)
        state.from_vector(x_next)
        enforce_power_balance(state)

        payload: Dict[str, Any] = {
            "iteration": int(iteration),
            "param_names": list(param_names),
            "x_next": [float(v) for v in np.asarray(x_next).reshape(-1)],
            "transient_config": {
                "fault_apply_time": float(self.config.fault_apply_time),
                "fault_clearing_time": float(self.config.fault_clearing_time),
                "fault_bus_id": int(self.config.fault_bus_id),
                "line_trip_from_bus": int(self.config.line_trip_from_bus),
                "line_trip_to_bus": int(self.config.line_trip_to_bus),
                "voltage_deviation_limit": float(self.config.voltage_deviation_limit),
                "frequency_deviation_limit": float(self.config.frequency_deviation_limit),
                "phase_angle_diff_limit_deg": float(self.config.phase_angle_diff_limit_deg),
                "post_fault_assessment_delay": float(self.config.post_fault_assessment_delay),
                "run_eigen_analysis": bool(self.config.run_eigen_analysis)
            },
            "buses": [
                {
                    "id": int(b.id),
                    "type": str(b.bus_type.name),
                    "v_magnitude": float(b.v_magnitude),
                    "v_angle": float(b.v_angle),
                }
                for b in state.buses
            ],
            "generators": [
                {
                    "id": int(g.id),
                    "bus_id": int(g.bus_id),
                    "p_gen": float(g.p_gen),
                    "q_gen": float(g.q_gen),
                }
                for g in state.generators
            ],
            "loads": [
                {
                    "id": int(l.id),
                    "bus_id": int(l.bus_id),
                    "p_load": float(l.p_load),
                    "q_load": float(l.q_load),
                }
                for l in state.loads
            ],
            "renewables": [
                {
                    "id": int(r.id),
                    "bus_id": int(r.bus_id),
                    "p_output": float(r.p_output),
                    "q_output": float(r.compute_reactive_power_constant_pf(active_priority=True)),
                    "pf_target": float(getattr(r, "pf_target", 1.0)),
                }
                for r in state.renewables
            ],
            "storages": [
                {
                    "id": int(s.id),
                    "bus_id": int(s.bus_id),
                    "p_charge": float(s.p_charge),
                    "p_discharge": float(s.p_discharge),
                    "net_power": float(s.get_net_power()),
                }
                for s in state.storages
            ],
        }
        return payload

    def _build_matlab_command(self, in_file: Path, out_file: Path) -> List[str]:
        bridge_dir = self._bridge_file.parent
        bridge_fn = self._bridge_file.stem

        stop_time_literal = "[]"
        if self.config.simulation_stop_time is not None:
            stop_time_literal = f"{float(self.config.simulation_stop_time):.10g}"

        in_path = self._matlab_escape(str(in_file))
        model_path = self._matlab_escape(str(self.model_path))
        out_path = self._matlab_escape(str(out_file))
        expr = (
            f"addpath('{self._matlab_escape(str(bridge_dir))}');"
            f"{bridge_fn}('{in_path}','{model_path}','{out_path}',"
            f"{float(self.config.fault_apply_time):.10g},"
            f"{float(self.config.fault_clearing_time):.10g},"
            f"{float(self.config.breaker_trip_time):.10g},"
            f"{float(self.config.voltage_deviation_limit):.10g},"
            f"{float(self.config.frequency_deviation_limit):.10g},"
            f"{float(self.config.phase_angle_diff_limit_deg):.10g},"
            f"{float(self.config.post_fault_assessment_delay):.10g},"
            f"{int(self.config.fault_bus_id)},"
            f"{int(self.config.line_trip_from_bus)},"
            f"{int(self.config.line_trip_to_bus)},"
            f"{stop_time_literal});"
        )

        return [self.config.matlab_executable, "-batch", expr]

    @staticmethod
    def _matlab_escape(path_like: str) -> str:
        return path_like.replace("\\", "/").replace("'", "''")

    def _ensure_bridge_script(self) -> None:
        if self._bridge_file.exists():
            return
        raise FileNotFoundError(
            "Required MATLAB bridge script was not found: "
            f"{self._bridge_file}. "
            "This project expects acoc_psat_bridge_run.m to be present in the repository."
        )

def enforce_power_balance(state: PowerGridState, tol: float = 1e-3) -> None:
    """Match orchestrator_2 load-scaling balance behavior for reproducibility."""
    # total_gen = state.get_total_generation()
    # total_load = state.get_total_load()
    # total_ren = state.get_total_renewable()
    # storage_net = sum(s.get_net_power() for s in state.storages)

    # imbalance = (total_gen + total_ren + storage_net) - total_load
    # if abs(imbalance) <= tol:
    #     return
    # if not state.loads or total_load <= tol:
    #     return

    # target_total_load = max(0.0, total_gen + total_ren + storage_net)
    # scale = target_total_load / total_load if total_load > tol else 1.0
    # for load in state.loads:
    #     load.p_load = max(0.0, load.p_load * scale)
    #     load.q_load = load.q_load * scale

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
    for ren in state.renewables:
        q_supply += ren.q_output
    for load in state.loads:
        q_demand += load.q_load
    
    q_imbalance = q_supply - q_demand*1.08
    q_frac = []

    for gen in state.generators:
        q_frac.append(gen.q_gen / q_supply)
    
    for gen in state.generators:
        gen.q_gen = gen.q_gen - q_imbalance * q_frac[gen.id]

    # # Try to correct imbalance by adjusting generators proportionally
    # # Enforcing P imbalances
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