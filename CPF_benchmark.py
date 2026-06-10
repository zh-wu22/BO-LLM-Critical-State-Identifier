from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
from base_state_io import load_base_state
import matplotlib.pyplot as plt
import numpy as np
from pypower.api import ppoption, runcpf, runopf
import pandapower.networks as pn 
from Transient_stability_pypower_Dyn import transient_stability
from run_ac_n1_from_results import extract_cpf_indicators
from deterministic_base_finder import generate_param_names
from transient_stability_psat import PSATTransientStabilityChecker
from config import SystemConfig, SimulatorConfig, TransientStabilityConfig
from models import BusType, PowerGridState
from simulator_pypower import PYPOWER_AVAILABLE, N1SecurityCheckerPYPOWER, PYPOWERSolver, PYPOWERConverter,PowerGridSimulatorPYPOWER
from utils import create_contingency_list, create_ieee118_system
from pypower.api import ppoption, runpf, makeYbus, runcpf
from pypower.idx_bus import PD, QD, VM, VA, BUS_I, BUS_TYPE, VMAX, VMIN, GS, BS
from pypower.idx_gen import PG, QG, GEN_BUS, GEN_STATUS, PMAX, PMIN, QMAX, QMIN, VG
from pypower.idx_brch import F_BUS, T_BUS, BR_R, BR_X, BR_B, RATE_A, BR_STATUS, TAP, SHIFT


def _bus_row_index_by_bus_i(bus: np.ndarray) -> Dict[int, int]:
    bus_arr = np.asarray(bus, dtype=float)
    if bus_arr.size == 0:
        return {}
    bus_ids = bus_arr[:, BUS_I].astype(int)
    return {int(b): int(i) for i, b in enumerate(bus_ids)}


def _extract_cpf_trace(cpf_results: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    cpf_block = cpf_results.get("cpf", {}) if isinstance(cpf_results, dict) else {}
    lam_c = np.asarray(cpf_block.get("lam_c", []), dtype=float).reshape(-1)
    V_c = np.asarray(cpf_block.get("V_c", []))
    if lam_c.size == 0 or V_c.size == 0:
        return lam_c, V_c

    # Ensure V_c shape is (nbus, nsteps)
    if V_c.ndim == 2 and V_c.shape[1] != lam_c.size and V_c.shape[0] == lam_c.size:
        V_c = V_c.T
    return lam_c, V_c


def _build_ppc_at_lambda(base_ppc: Dict[str, Any], target_ppc: Dict[str, Any], lam: float) -> Dict[str, Any]:
    out = copy.deepcopy(base_ppc)
    lam_f = float(lam)

    base_bus = np.asarray(base_ppc.get("bus", []), dtype=float)
    base_gen = np.asarray(base_ppc.get("gen", []), dtype=float)
    targ_bus = np.asarray(target_ppc.get("bus", []), dtype=float)
    targ_gen = np.asarray(target_ppc.get("gen", []), dtype=float)

    bus = np.asarray(out.get("bus", []), dtype=float)
    gen = np.asarray(out.get("gen", []), dtype=float)

    if bus.size and base_bus.shape == bus.shape and targ_bus.shape == bus.shape:
        bus[:, PD] = base_bus[:, PD] + lam_f * (targ_bus[:, PD] - base_bus[:, PD])
        bus[:, QD] = base_bus[:, QD] + lam_f * (targ_bus[:, QD] - base_bus[:, QD])

    if gen.size and base_gen.shape == gen.shape and targ_gen.shape == gen.shape:
        gen[:, PG] = base_gen[:, PG] + lam_f * (targ_gen[:, PG] - base_gen[:, PG])

    out["bus"] = bus
    out["gen"] = gen
    return out


def _set_voltage_guess_from_V(ppc: Dict[str, Any], V: np.ndarray) -> None:
    bus = np.asarray(ppc.get("bus", []), dtype=float)
    if bus.size == 0:
        return
    Vv = np.asarray(V)
    if Vv.ndim != 1 or Vv.size != bus.shape[0]:
        return
    bus[:, VM] = np.abs(Vv)
    bus[:, VA] = np.degrees(np.angle(Vv))
    ppc["bus"] = bus


def _apply_case_demands_to_state(ppc_case: Dict[str, Any], state: PowerGridState) -> None:
    """Update state loads from ppc bus PD/QD by bus id.

    Keeps each load's original constant power factor (Q/P) by scaling Q with P.
    """
    bus = np.asarray(ppc_case.get("bus", []), dtype=float)
    if bus.size == 0:
        return

    row_by_bus = _bus_row_index_by_bus_i(bus)
    # Precompute per-load constant PF ratio.
    load_q_over_p: Dict[int, float] = {}
    for ld in state.loads:
        if abs(ld.p_load) > 1e-12:
            load_q_over_p[int(ld.id)] = float(ld.q_load) / float(ld.p_load)
        else:
            load_q_over_p[int(ld.id)] = 0.0

    # Compute total base P load per bus to split PD among multiple loads.
    base_p_by_bus: Dict[int, float] = {}
    loads_by_bus: Dict[int, List[Any]] = {}
    for ld in state.loads:
        b = int(ld.bus_id)
        loads_by_bus.setdefault(b, []).append(ld)
        base_p_by_bus[b] = base_p_by_bus.get(b, 0.0) + float(ld.p_load)

    for bus_id, loads in loads_by_bus.items():
        r = row_by_bus.get(int(bus_id))
        if r is None:
            continue

        Pd_bus = float(bus[r, PD])
        base_total = float(base_p_by_bus.get(bus_id, 0.0))

        if base_total > 1e-12:
            for ld in loads:
                w = float(ld.p_load) / base_total
                ld.p_load = Pd_bus * w
                ld.q_load = load_q_over_p.get(int(ld.id), 0.0) * ld.p_load
        else:
            # If there was no base load on this bus, split evenly.
            w = 1.0 / float(len(loads))
            for ld in loads:
                ld.p_load = Pd_bus * w
                ld.q_load = load_q_over_p.get(int(ld.id), 0.0) * ld.p_load


def _apply_pf_solution_to_state(pf_results: Dict[str, Any], state: PowerGridState) -> None:
    gen = np.asarray(pf_results.get("gen", []), dtype=float)
    bus = np.asarray(pf_results.get("bus", []), dtype=float)
    if bus.size:
        row_by_bus = _bus_row_index_by_bus_i(bus)
        for b in state.buses:
            r = row_by_bus.get(int(b.id))
            if r is None:
                continue
            b.v_magnitude = float(bus[r, VM])
            b.v_angle = float(np.radians(bus[r, VA]))

    if gen.size:
        # For IEEE-39 there is one generator per bus. Map by bus id.
        gen_by_bus: Dict[int, List[int]] = {}
        for i in range(gen.shape[0]):
            gen_by_bus.setdefault(int(gen[i, GEN_BUS]), []).append(i)

        for g in state.generators:
            idxs = gen_by_bus.get(int(g.bus_id), [])
            if not idxs:
                continue
            i = idxs[0]
            g.p_gen = float(gen[i, PG])
            g.q_gen = float(gen[i, QG])

def _corridor_definition(grid_line: str) -> Tuple[List[int], List[int], List[int]]:
    if grid_line == "Horizontal":
        area_1_buses = [6, 5, 30, 10, 11, 12, 9, 31, 19, 33, 32, 18, 23, 22, 35, 21, 34]
        corridor_fr = [6, 4, 12, 15, 15, 20]
        corridor_to = [7, 5, 13, 18, 23, 21]
    elif grid_line == "Vertical":
        area_1_buses = [0, 1, 2, 3, 4, 6, 7, 8, 17, 24, 29, 36, 38]
        corridor_fr = [5, 4, 3, 16, 24]
        corridor_to = [6, 5, 13, 17, 25]
    elif grid_line == "Horizontal_118":
        area_1_buses = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 38,
            39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
            56, 57, 58, 59, 60, 63, 112, 116,
        ]
        corridor_fr = [22, 29, 46, 48, 48, 63, 59, 60]
        corridor_to = [23, 37, 68, 68, 65, 64, 61, 61]
    else:
        raise ValueError(f"Unsupported grid_line: {grid_line}")

    return corridor_fr, corridor_to, area_1_buses


def _apply_corridor_transfer_target(
    ppc: Dict[str, Any],
    region_1: set[int],
    region_2: set[int],
    transfer_ratio: float = 0.05,
) -> Dict[str, Any]:
    """Shift generator dispatch to push transfer from region 2 to region 1."""
    target_ppc = copy.deepcopy(ppc)
    gen = np.asarray(target_ppc.get("gen", []), dtype=float)
    bus = np.asarray(target_ppc.get("bus", []), dtype=float)
    if gen.size == 0:
        return target_ppc

    gen_bus = gen[:, GEN_BUS].astype(int)
    idx_r2 = np.array([i for i, b in enumerate(gen_bus) if b in region_2], dtype=int)
    idx_r1 = np.array([i for i, b in enumerate(gen_bus) if b in region_1], dtype=int)

    if idx_r2.size == 0 or idx_r1.size == 0:
        return target_ppc

    total_gen = float(np.sum(gen[:, PG]))
    delta = max(0.0, transfer_ratio * total_gen)

    up_headroom = float(np.sum(gen[idx_r2, PMAX] - gen[idx_r2, PG]))
    down_headroom = float(np.sum(gen[idx_r1, PG] - gen[idx_r1, PMIN]))

    # Apply additional load to existing load buses in region_1 to keep the
    # modification representable in the repo's state model.
    # IMPORTANT: Keep constant PF by scaling QD with PD.
    bus_ids = bus[:, BUS_I].astype(int)
    idx_load_r1 = np.array(
        [i for i in range(bus.shape[0]) if (int(bus_ids[i]) in region_1) and (float(bus[i, PD]) > 1e-9)],
        dtype=int,
    )
    if idx_load_r1.size == 0:
        return target_ppc
    pd_r1 = bus[idx_load_r1, PD].astype(float)
    load_weight = pd_r1 / float(np.sum(pd_r1))

    delta = min(delta, up_headroom)
    if delta <= 0.0:
        return target_ppc

    if up_headroom > 0:
        up_weights = (gen[idx_r2, PMAX] - gen[idx_r2, PG]) / up_headroom
        gen[idx_r2, PG] += delta * up_weights
        # Increase P and Q demand at region_1 load buses with constant PF.
        q_over_p = np.zeros_like(pd_r1)
        nonzero = pd_r1 > 1e-9
        q_over_p[nonzero] = (bus[idx_load_r1[nonzero], QD].astype(float) / pd_r1[nonzero])
        bus[idx_load_r1, PD] += delta * load_weight
        bus[idx_load_r1, QD] += delta * load_weight * q_over_p

    # if down_headroom > 0:
    #     down_weights = (gen[idx_r1, PG] - gen[idx_r1, PMIN]) / down_headroom
    #     gen[idx_r1, PG] -= delta * down_weights

    target_ppc["gen"] = gen
    target_ppc["bus"] = bus
    return target_ppc

def load_operating_point(results_json: Path, state_key: str) -> Dict[str, float]:
    with results_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if state_key in data and isinstance(data[state_key], dict):
        return {str(k): float(v) for k, v in data[state_key].items()}

    # Fallback for older/newer exports.
    if "best_x" in data and isinstance(data["best_x"], dict):
        return {str(k): float(v) for k, v in data["best_x"].items()}

    raise KeyError(
        f"Could not find a valid operating state dictionary under '{state_key}' or 'best_x'."
    )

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

def _apply_opf_results(results: Dict[str, Any], state: PowerGridState) -> None:
    # Deprecated in this script: CPF returns the *nose point* as the top-level
    # result, which is not the same as the lambda=1.0 target. Also, mapping
    # loads by row index corrupts the state when loads are not 1-per-bus.
    _apply_pf_solution_to_state(results, state)


def _first_by_bus(items: List[Any], bus_id: int) -> Any | None:
    for item in items:
        if getattr(item, "bus_id", None) == bus_id:
            return item
    return None


def _first_by_id(items: List[Any], item_id: int) -> Any | None:
    for item in items:
        if getattr(item, "id", None) == item_id:
            return item
    return None

def apply_operating_point(state: PowerGridState, op: Dict[str, float]) -> Tuple[int, List[str]]:
    """Apply `Critical_State` style parameters to a `PowerGridState`."""
    applied = 0
    skipped: List[str] = []
    load_q_over_p_by_bus: Dict[int, float] = {}
    for ld in state.loads:
        if abs(ld.p_load) > 1e-12:
            load_q_over_p_by_bus[int(ld.bus_id)] = float(ld.q_load) / float(ld.p_load)
        else:
            load_q_over_p_by_bus[int(ld.bus_id)] = 0.0

    for key, value in op.items():
        try:
            if key.startswith("P_gen_"):
                bus_id = int(key.split("_")[-1])
                gen = _first_by_bus(state.generators, bus_id)
                if gen is None:
                    skipped.append(key)
                    continue
                gen.p_gen = value
                applied += 1

            elif key.startswith("Q_gen_"):
                bus_id = int(key.split("_")[-1])
                gen = _first_by_bus(state.generators, bus_id)
                if gen is None:
                    skipped.append(key)
                    continue
                gen.q_gen = value
                applied += 1

            elif key.startswith("P_load_"):
                bus_id = int(key.split("_")[-1])
                load = _first_by_bus(state.loads, bus_id)
                if load is None:
                    skipped.append(key)
                    continue
                load.p_load = value
                load.q_load = load_q_over_p_by_bus.get(bus_id, 0.0) * value
                applied += 1

            elif key.startswith("Q_load_"):
                # Enforce constant PF for all loads: Q is derived from P.
                skipped.append(key)
                continue

            elif key.startswith("P_ren_"):
                ren_id = int(key.split("_")[-1])
                # ren = _first_by_id(state.renewables, ren_id)
                # if ren is None:
                #     skipped.append(key)
                #     continue
                if state.renewables:
                    for ren in state.renewables:
                        if ren.id == ren_id:
                            ren.p_output = value
                            ren.q_output = ren.compute_reactive_power_constant_pf(active_priority=True)
                applied += 1

            elif key.startswith("P_storage_"):
                stor_id = int(key.split("_")[-1])
                storage = _first_by_id(state.storages, stor_id)
                if storage is None:
                    skipped.append(key)
                    continue
                if value >= 0:
                    storage.p_discharge = value
                    storage.p_charge = 0.0
                else:
                    storage.p_charge = -value
                    storage.p_discharge = 0.0
                applied += 1

            # elif key.startswith("V_bus_"):
            #     bus_id = int(key.split("_")[-1])
            #     bus = _first_by_id(state.buses, bus_id)
            #     if bus is None or bus.bus_type not in (BusType.SLACK, BusType.PV):
            #         skipped.append(key)
            #         continue
            #     bus.v_magnitude = value
            #     applied += 1

            else:
                skipped.append(key)
        except Exception:
            skipped.append(key)

    return applied, skipped

def _total_PQ_from_ppc(ppc: Dict[str, Any]) -> Tuple[float, float]:
    """Return total active (MW) and reactive (MVar) injection for a PYPOWER case dict.

    Uses ppc['gen'] PG column and ppc['bus'] PD/QD columns. If data missing, returns (0.0, 0.0).
    """
    try:
        gen = np.asarray(ppc.get("gen", []), dtype=float)
        bus = np.asarray(ppc.get("bus", []), dtype=float)
        if gen.size == 0 or bus.size == 0:
            return 0.0, 0.0

        # PYPOWER indices: GEN: PG=1, QG=2 ; BUS: PD=2, QD=3 (0-based indexing)
        PG = gen[:, 1].astype(float)
        QG = gen[:, 2].astype(float)
        PD = bus[:, 2].astype(float)
        QD = bus[:, 3].astype(float)

        total_P = float(np.sum(PG) - np.sum(PD))
        total_Q = float(np.sum(QG) - np.sum(QD))
        return total_P, total_Q
    except Exception:
        return 0.0, 0.0


def plot_pv_curve(
    state: PowerGridState,
    cpf_run_results: Dict[str, Any],
    cpf_indicators: Dict[str, Any],
    save_path: Path,
    base_ppc: Dict[str, Any] | None = None,
    target_ppc: Dict[str, Any] | None = None,
) -> Tuple[Path | None, Path | None, Path | None]:
    """Plot PV curve (lambda vs V) and two additional plots P-V and Q-V.

    Returns tuple of saved PNG paths (pv_lambda_path, pv_P_path, pv_Q_path).
    """
    cpf_block = cpf_run_results.get("cpf", {}) if isinstance(cpf_run_results, dict) else {}
    lam_c = np.asarray(cpf_block.get("lam_c", []), dtype=float).reshape(-1)
    V_c = np.asarray(cpf_block.get("V_c", []))

    if lam_c.size == 0 or V_c.size == 0:
        return None, None, None

    # Determine bus id list
    bus_ids = None
    if "bus" in cpf_run_results and isinstance(cpf_run_results["bus"], np.ndarray):
        bus_ids = cpf_run_results["bus"][:, 0].astype(int)
    else:
        bus_ids = np.array([b.id for b in state.buses], dtype=int)

    # Choose bus to plot (prefer weakest bus reported by indicators)
    bus_to_plot = None
    try:
        if cpf_indicators and "nose_point" in cpf_indicators and cpf_indicators["nose_point"].get("weakest_bus_id") is not None:
            bus_to_plot = int(cpf_indicators["nose_point"]["weakest_bus_id"])
    except Exception:
        bus_to_plot = None

    if bus_to_plot is None:
        bus_to_plot = int(bus_ids[0]) if bus_ids.size > 0 else None
    if bus_to_plot is None:
        return None, None, None

    # locate bus index
    try:
        idx = int(np.where(bus_ids == bus_to_plot)[0][0])
    except Exception:
        idx = 0

    # Ensure V_c shape is (nbuses, nsteps). If transposed, fix it.
    if V_c.ndim != 2:
        return None, None, None
    if V_c.shape[1] != lam_c.size and V_c.shape[0] == lam_c.size:
        V_c = V_c.T

    if idx >= V_c.shape[0]:
        idx = max(0, V_c.shape[0] - 1)

    v_series = np.abs(V_c[idx, :])

    # determine index closest to target lambda = 1.0
    idx_target = 0
    try:
        if lam_c.size > 0:
            idx_target = int(np.nanargmin(np.abs(lam_c - 1.0)))
    except Exception:
        idx_target = 0

    # Lambda vs V plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(lam_c, v_series, "-o", linewidth=2, markersize=4, label="PV Curve")
    ax.set_xlabel("Lambda")
    ax.set_ylabel("Voltage Magnitude (p.u.)")
    ax.set_title(f"PV Curve - Bus {bus_to_plot} (Lambda)")
    ax.grid(True, alpha=0.3)

    # Mark nose point if present
    if cpf_indicators and "nose_point" in cpf_indicators:
        nose = cpf_indicators["nose_point"]
        nose_lambda = nose.get("lambda")
        nose_v = nose.get("weakest_bus_voltage_pu")
        if nose_lambda is not None and nose_v is not None:
            ax.plot([nose_lambda], [nose_v], "ro", label="Nose Point")

    # Mark target operating point (nearest lambda=1.0)
    try:
        lam_target = float(lam_c[idx_target])
        v_target = float(v_series[idx_target])
        ax.plot([lam_target], [v_target], marker="s", color="C3", markersize=8, label="Target State")
        ax.annotate("Target", xy=(lam_target, v_target), xytext=(5, -15), textcoords="offset points", color="C3")
    except Exception:
        pass

    ax.legend()
    fig.tight_layout()
    lambda_path = save_path
    fig.savefig(lambda_path, dpi=250, bbox_inches="tight")
    plt.close(fig)

    p_path = None
    q_path = None

    # If base/target PYPOWER cases provided, compute system P/Q series and plot
    if base_ppc is not None and target_ppc is not None:
        P_base, Q_base = _total_PQ_from_ppc(base_ppc)
        P_target, Q_target = _total_PQ_from_ppc(target_ppc)

        P_series = P_base + lam_c * (P_target - P_base)
        Q_series = Q_base + lam_c * (Q_target - Q_base)

        # P-V plot
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(P_series, v_series, "-o", linewidth=2, markersize=4)
        ax.set_xlabel("Active Power (MW)")
        ax.set_ylabel("Voltage Magnitude (p.u.)")
        ax.set_title(f"PV Curve - Bus {bus_to_plot} (P-V)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p_path = save_path.with_name(save_path.stem + "_P_vs_V.png")
        fig.savefig(p_path, dpi=250, bbox_inches="tight")
        plt.close(fig)

        # Q-V plot
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(Q_series, v_series, "-o", linewidth=2, markersize=4)
        ax.set_xlabel("Reactive Power (MVar)")
        ax.set_ylabel("Voltage Magnitude (p.u.)")
        ax.set_title(f"PV Curve - Bus {bus_to_plot} (Q-V)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        q_path = save_path.with_name(save_path.stem + "_Q_vs_V.png")
        fig.savefig(q_path, dpi=250, bbox_inches="tight")
        plt.close(fig)

        # mark target operating point on P-V and Q-V plots (nearest lambda index)
        try:
            P_target_val = float(P_series[idx_target])
            Q_target_val = float(Q_series[idx_target])
            v_target = float(v_series[idx_target])

            # annotate P-V
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(P_series, v_series, "-o", linewidth=2, markersize=4, label="PV Curve")
            ax.plot([P_target_val], [v_target], marker="s", color="C3", markersize=8, label="Target State")
            ax.set_xlabel("Active Power (MW)")
            ax.set_ylabel("Voltage Magnitude (p.u.)")
            ax.set_title(f"PV Curve - Bus {bus_to_plot} (P-V)")
            ax.grid(True, alpha=0.3)
            ax.annotate("Target", xy=(P_target_val, v_target), xytext=(5, -15), textcoords="offset points", color="C3")
            ax.legend()
            fig.tight_layout()
            p_path = save_path.with_name(save_path.stem + "_P_vs_V.png")
            fig.savefig(p_path, dpi=250, bbox_inches="tight")
            plt.close(fig)

            # annotate Q-V
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(Q_series, v_series, "-o", linewidth=2, markersize=4, label="QV Curve")
            ax.plot([Q_target_val], [v_target], marker="s", color="C3", markersize=8, label="Target State")
            ax.set_xlabel("Reactive Power (MVar)")
            ax.set_ylabel("Voltage Magnitude (p.u.)")
            ax.set_title(f"PV Curve - Bus {bus_to_plot} (Q-V)")
            ax.grid(True, alpha=0.3)
            ax.annotate("Target", xy=(Q_target_val, v_target), xytext=(5, -15), textcoords="offset points", color="C3")
            ax.legend()
            fig.tight_layout()
            q_path = save_path.with_name(save_path.stem + "_Q_vs_V.png")
            fig.savefig(q_path, dpi=250, bbox_inches="tight")
            plt.close(fig)
        except Exception:
            pass

    return lambda_path, p_path, q_path




def main() -> None:
    parser = argparse.ArgumentParser(description="CPF benchmark with optional N-1 based early stopping")
    parser.add_argument(
        "--cpf_stop_on_n1_vdev",
        action="store_true",
        help="Stop CPF early when N-1 worst voltage violation exceeds threshold",
    )
    parser.add_argument(
        "--cpf_n1_vdev_threshold",
        type=float,
        default=0.1,
        help="Threshold (p.u.) for N-1 worst voltage violation to trigger CPF stop (default: 0.1)",
    )
    parser.add_argument(
        "--cpf_n1_check_stride",
        type=int,
        default=10,
        help="Check N-1 criterion every N CPF steps (default: 10). Use 1 for exact but slow.",
    )
    args = parser.parse_args()

    config = SystemConfig()

    # Template system must match the system used to generate the saved operating state.
    template_state = create_ieee118_system()
    base_state, param_names = load_base_state('base_state_results/base_state_ori_cpf.npz', template_state)

    working_state = copy.deepcopy(template_state)
    contingencies = create_contingency_list(working_state)
    pf_solver = PYPOWERSolver(config.simulator)
    n1_checker = N1SecurityCheckerPYPOWER(config.simulator)

    # Load operating point from Decision Variables json
    op = load_operating_point(Path("results_39/results.json"), "Critical_State")
    applied_count, skipped_keys = apply_operating_point(working_state, op)

    security = n1_checker.assess_security(working_state, contingencies)
    x_next = PowerGridState.to_vector(working_state)

    print(f"Max gen : {sum(g.p_max for g in base_state.generators)}")

    # CPF base case should match the operating point you care about.
    base_ppc = PYPOWERConverter.to_pypower_case(base_state)

    corridor_fr, corridor_to, area_1_buses = _corridor_definition(SystemConfig.grid_line)
    region_1 = set(area_1_buses)
    region_2 = {b.id for b in working_state.buses if b.id not in region_1}

    target_ppc = _apply_corridor_transfer_target(
        base_ppc,
        region_2,
        region_1,
        transfer_ratio=0.1,
    )

    # Keep copies of the original base/target cases for plotting P/Q series
    base_ppc_orig = copy.deepcopy(base_ppc)
    target_ppc_orig = copy.deepcopy(target_ppc)

    ppopt = ppoption(
        PF_ALG=1,  # Newton-Raphson
        VERBOSE=1,
        OUT_ALL=0,
        PF_TOL=SimulatorConfig.tolerance,
        PF_MAX_IT=SimulatorConfig.max_iterations,
    )

    # ------------------------------------------------------------------
    # Optional: stop CPF early based on N-1 voltage deviation
    #
    # Notes:
    # - Metric used is N1SecurityCheckerPYPOWER.worst_voltage_violation
    #   (which is derived from the PF voltage-limit violation metric).
    # - Checking N-1 at every CPF step is expensive; use a stride.
    # ------------------------------------------------------------------
    enable_cpf_n1_stop = bool(args.cpf_stop_on_n1_vdev)
    n1_stop_threshold_pu = float(args.cpf_n1_vdev_threshold)
    n1_check_stride = int(args.cpf_n1_check_stride)

    if enable_cpf_n1_stop:
        import pypower.cpf_callbacks as _cpf_callbacks_mod

        def cpf_n1_voltage_stop_callback(
            k: int,
            V_c: np.ndarray,
            lam_c: float,
            V_p: np.ndarray,
            lam_p: float,
            cb_data: Dict[str, Any],
            cb_state: Dict[str, Any],
            cb_args: Any,
            results: Dict[str, Any] | None = None,
            is_final: bool = False,
        ) -> Tuple[Dict[str, Any], Dict[str, Any] | None]:
            if is_final:
                if results is not None and isinstance(results, dict):
                    if "n1_last_safe_lambda" in cb_state:
                        results["n1_last_safe_lambda"] = cb_state["n1_last_safe_lambda"]
                    if "n1_stop_at_lambda" in cb_state:
                        results["n1_stop_at_lambda"] = cb_state["n1_stop_at_lambda"]
                        results["n1_stop_worst_voltage_violation"] = cb_state.get(
                            "n1_stop_worst_voltage_violation"
                        )
                return cb_state, results

            if k == 0:
                cb_state["n1_last_safe_lambda"] = 0.0
                return cb_state, results

            args = cb_args if isinstance(cb_args, dict) else {}
            stride = int(args.get("stride", 10))
            if stride > 1 and (k % stride) != 0:
                return cb_state, results

            threshold = float(args.get("threshold", 0.1))
            base_ppc_cb = args.get("base_ppc")
            target_ppc_cb = args.get("target_ppc")
            working_state_cb = args.get("working_state")
            contingencies_cb = args.get("contingencies")
            n1_checker_cb = args.get("n1_checker")

            if base_ppc_cb is None or target_ppc_cb is None:
                return cb_state, results
            if working_state_cb is None or contingencies_cb is None or n1_checker_cb is None:
                return cb_state, results

            ppc_at_lam_cb = _build_ppc_at_lambda(base_ppc_cb, target_ppc_cb, lam=float(lam_c))
            _set_voltage_guess_from_V(ppc_at_lam_cb, np.asarray(V_c))

            pf_ppopt_cb = ppoption(
                cb_data.get("ppopt", {}),
                PF_ALG=1,
                VERBOSE=0,
                OUT_ALL=0,
                PF_TOL=SimulatorConfig.tolerance,
                PF_MAX_IT=SimulatorConfig.max_iterations,
            )
            pf_res_cb, pf_success_cb = runpf(ppc_at_lam_cb, pf_ppopt_cb)
            if not pf_success_cb:
                cb_state["n1_stop_reason"] = "base_pf_failed"
                cb_data["ppopt"]["CPF_STOP_AT"] = float(lam_c)
                cb_state["n1_stop_at_lambda"] = float(lam_c)
                return cb_state, results

            state_cb = copy.deepcopy(working_state_cb)
            _apply_case_demands_to_state(ppc_at_lam_cb, state_cb)
            _apply_pf_solution_to_state(pf_res_cb, state_cb)

            sec_cb = n1_checker_cb.assess_security(state_cb, contingencies_cb)
            worst_v_cb = float(sec_cb.worst_voltage_violation)
            cb_state["n1_last_checked_lambda"] = float(lam_c)
            cb_state["n1_last_worst_voltage_violation"] = worst_v_cb

            if worst_v_cb <= threshold:
                cb_state["n1_last_safe_lambda"] = float(lam_c)
                return cb_state, results

            cb_state["n1_stop_at_lambda"] = float(lam_c)
            cb_state["n1_stop_worst_voltage_violation"] = worst_v_cb
            cb_data["ppopt"]["CPF_STOP_AT"] = float(lam_c)
            print(
                f"[CPF early-stop] N-1 worst_voltage_violation={worst_v_cb:.4f} exceeded {threshold:.4f} at lambda={float(lam_c):.4f}"
            )
            return cb_state, results

        _cpf_callbacks_mod.cpf_n1_voltage_stop_callback = cpf_n1_voltage_stop_callback
        ppopt["CPF_USER_CALLBACK"] = "cpf_n1_voltage_stop_callback"
        ppopt["CPF_USER_CALLBACK_ARGS"] = {
            "threshold": float(n1_stop_threshold_pu),
            "stride": int(n1_check_stride),
            "base_ppc": base_ppc_orig,
            "target_ppc": target_ppc_orig,
            "working_state": working_state,
            "contingencies": contingencies,
            "n1_checker": n1_checker,
        }

    cpf_results, cpf_success = runcpf(basecasedata=base_ppc, targetcasedata=target_ppc, ppopt=ppopt)
    if not cpf_success:
        raise RuntimeError("CPF did not succeed; refusing to continue with PF/N-1.")

    lam_c, V_c = _extract_cpf_trace(cpf_results)
    if lam_c.size == 0 or V_c.size == 0:
        raise RuntimeError("CPF returned no lam_c/V_c trace.")

    # IMPORTANT:
    # - runcpf() returns results at the *last continuation point* (often the nose).
    # - For a statically stable stressed case, you typically want lambda=1.0.
    lam_target = 0.55 #0.55 39 0.73 118
    idx_target = int(np.nanargmin(np.abs(lam_c - lam_target)))

    # Build a case at the chosen lambda and warm-start PF from CPF voltages.
    ppc_at_lam = _build_ppc_at_lambda(base_ppc_orig, target_ppc_orig, lam=float(lam_c[idx_target]))
    _set_voltage_guess_from_V(ppc_at_lam, V_c[:, idx_target])

    pf_results, pf_success = runpf(copy.deepcopy(ppc_at_lam), ppoption(PF_ALG=1, VERBOSE=0, OUT_ALL=0, PF_TOL=SimulatorConfig.tolerance, PF_MAX_IT=SimulatorConfig.max_iterations))
    if not pf_success:
        raise RuntimeError(f"PF failed to converge at lambda≈{float(lam_c[idx_target]):.4f}. Try a smaller lambda.")

    cpf_state = copy.deepcopy(base_state)
    _apply_case_demands_to_state(ppc_at_lam, cpf_state)
    _apply_pf_solution_to_state(pf_results, cpf_state)

    print("Total Generation", sum(g.p_gen for g in cpf_state.generators))
    print("Total Load", sum(l.p_load for l in cpf_state.loads))

    #Save CPF state vector
    enforce_power_balance(cpf_state)
    cpf_x_next = cpf_state.to_vector()
    cpf_vec = cpf_state.to_vector()

    param_names = generate_param_names(cpf_state)
    # Map vector -> dict using the effective param names (zip truncates to shortest)
    cpf_x = {name: float(val) for name, val in zip(param_names, cpf_vec)}

    base_pf = pf_solver.solve(cpf_state)
    security = n1_checker.assess_security(cpf_state, contingencies)
    print(f"N-1 Security: {security.is_secure}")

    # ------------------------------------------------------------------
    # Corridor transfer powerflow
    # ------------------------------------------------------------------
    corridor_ids: List[int] = []

    if SystemConfig.grid_line == 'Horizontal':
        corridor_fr = (6, 4, 12, 15, 15, 20)
        corridor_to = (7, 5, 13, 18, 23, 21)
    elif SystemConfig.grid_line == 'Vertical':
        corridor_fr = (5, 4, 3, 16, 24)
        corridor_to = (6, 5, 13, 17, 25)
    elif SystemConfig.grid_line == 'Horizontal_118':
        corridor_fr = (22, 29, 46, 48, 48, 63, 59, 60)
        corridor_to = (23, 37, 68, 68, 65, 64, 61, 61)
    else:
        raise ValueError(f"Unsupported grid_line: {SystemConfig.grid_line}")

    for i in range(len(corridor_to)):
        for ln in cpf_state.lines:
            if ln.from_bus == corridor_fr[i] and ln.to_bus == corridor_to[i]:
                corridor_ids.append(ln.id)
    print(corridor_ids)

    corridor_transfer = 0.0
    for line_id in corridor_ids:
        if line_id >= len(base_pf.line_flows):
            continue

        if SystemConfig.grid_line == "Horizontal":
            counter_lines = [23, 21, 26, 8]
        elif SystemConfig.grid_line == "Vertical":
            counter_lines = [8, 7, 30]
        elif SystemConfig.grid_line == "Horizontal_118":
            counter_lines = [29, 53, 104, 105, 97, 98, 96, 89, 90, 91]
        else:
            counter_lines = []

        flow = -base_pf.line_flows[line_id] if line_id in counter_lines else base_pf.line_flows[line_id]
        corridor_transfer += float(flow)

    print(f"Total corridor transfer (MW): {corridor_transfer:.4f}")

    # ------------------------------------------------------------------
    # Transient stability check (PSAT)
    # ------------------------------------------------------------------
    ts_cfg = TransientStabilityConfig()
    checker = PSATTransientStabilityChecker(
        config=ts_cfg,
        result_root="results_39/CPF",
        verbose=1,
    )

    outcome = checker.evaluate_candidate(
        x_next=cpf_x_next,
        state_template=template_state,
        param_names=param_names,
        iteration=0,
    )

    out_path = Path("results_39/CPF") / "transient_psat_check_result_cpf.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(outcome.details, indent=2), encoding="utf-8")

    print(json.dumps({
        "passed": bool(outcome.passed),
        "result_json": str(out_path),
        "details": outcome.details,
    }, indent=2))

    # ------------------------------------------------------------------
    # PV curve plots
    # ------------------------------------------------------------------
    pv_plot = Path("results_39/CPF") / "pv_curve_cpf.png"
    cpf_indicators = extract_cpf_indicators(cpf_results, cpf_success)

    try:
        pv_lambda_path, pv_p_path, pv_q_path = plot_pv_curve(
            working_state,
            cpf_results,
            cpf_indicators,
            pv_plot,
            base_ppc=base_ppc_orig,
            target_ppc=target_ppc_orig,
        )
    except Exception:
        pv_lambda_path, pv_p_path, pv_q_path = (None, None, None)

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------
    top_loaded = []
    for idx, line in enumerate(working_state.lines):
        rate = line.rate_a if line.rate_a > 0 else np.nan
        mw = float(base_pf.line_flows[idx]) * 100.0
        loading = float(abs(mw) / rate) if np.isfinite(rate) else 0.0
        top_loaded.append(
            {
                "line_id": int(line.id),
                "from_bus": int(line.from_bus),
                "to_bus": int(line.to_bus),
                "flow_mw": mw,
                "loading_pu": loading,
            }
        )
    top_loaded.sort(key=lambda x: x["loading_pu"], reverse=True)

    bus_voltages = []
    for idx, bus_obj in enumerate(working_state.buses):
        bus_voltages.append({
            "bus_id": int(bus_obj.id) + 1,
            "v_magnitude_pu": base_pf.voltage_magnitudes[idx],
            "v_angle_rad": base_pf.voltage_angles[idx],
        })

    summary = {
        "mapping": {
            "applied_parameter_count": applied_count,
            "skipped_parameter_count": len(skipped_keys),
            "skipped_parameters": skipped_keys,
        },
        "base_ac": {
            "TTC": float(corridor_transfer),
            "converged": bool(base_pf.converged),
            "iterations": int(base_pf.iterations),
            "max_voltage_violation": float(base_pf.max_voltage_violation),
            "max_line_loading": float(base_pf.max_line_loading),
            "num_voltage_violations": int(base_pf.num_voltage_violations),
            "num_line_overloads": int(base_pf.num_line_overloads),
            "Critical_State": cpf_x
        },
        "n_minus_1": {
            "is_secure": bool(security.is_secure),
            "worst_contingency_name": security.worst_contingency_name,
            "worst_voltage_violation": float(security.worst_voltage_violation),
            "worst_line_overload": float(security.worst_line_overload),
            "max_voltage_violations_single_contingency": int(security.num_voltage_violations),
            "max_line_overloads_single_contingency": int(security.num_line_violations),
            "total_voltage_violation_sum": float(security.all_voltage_violations),
            "total_line_overload_sum": float(security.all_line_overloads),
            "contingency_count": len(contingencies),
        },
        "base_pf_bus_voltages": {
            "bus_voltages": bus_voltages,
        },
    }

    out_path = Path("results_39/CPF") / "ac_n1_summary_cpf.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 72)
    print(f"AC + N-1 simulation completed from CPF lambda={float(lam_c[idx_target]):.4f} state")
    print("=" * 72)
    print(f"Applied parameters: {applied_count} | Skipped: {len(skipped_keys)}")
    print(f"Base AC converged: {base_pf.converged} (iterations={base_pf.iterations})")
    print(f"N-1 secure: {security.is_secure}")
    print(f"Summary JSON: {out_path}")
if __name__ == "__main__":
    main()