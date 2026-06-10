"""
Visualize Critical_State generators/loads by area with a corridor flow arrow.

Outputs two PNGs:
- generator_area_viz.png
- load_area_viz.png
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
import numpy as np
from base_state_io import load_base_state, load_base_vector
import matplotlib

from config import SystemConfig
from models import PowerGridState

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.patches import Rectangle, Ellipse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize Critical_State generator/load levels by area."
    )
    parser.add_argument(
        "--results-json",
        type=str,
        default="results_118/results_best.json",
        help="Path to results JSON containing Critical_State.",
    )
    parser.add_argument(
        "--state-key",
        type=str,
        default="Critical_State",
        help="Top-level key holding the operating point map.",
    )
    parser.add_argument(
        "--vector-json",
        type=str,
        default=None,
        help="Optional JSON file containing a numeric 'variables' vector.",
    )
    parser.add_argument(
        "--grid-line",
        type=str,
        default="Horizontal_118",
        choices=["Horizontal", "Vertical", "Horizontal_118"],
        help="Area definition preset to use.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results_118/check/BOLLM/area_viz",
        help="Directory to save the visualization PNGs.",
    )
    parser.add_argument(
        "--base-state-npz",
        type=str,
        default=None,
        help="Optional base_state .npz for comparison plots.",
    )
    parser.add_argument(
        "--ttc",
        type=float,
        default=None,
        help="Override TTC label value (defaults to best_objective_value if present).",
    )
    parser.add_argument(
        "--title-prefix",
        type=str,
        default="",
        help="Optional title prefix for both plots.",
    )
    parser.add_argument(
        "--export-excel",
        default= True,
        help="Export generator/load P/Q and generator Pmax grouped by area to an Excel file.",
    )
    parser.add_argument(
        "--excel-path",
        type=str,
        default="results_118/check/BOLLM/area_viz",
        help="Optional path to the output Excel file (defaults under output-dir).",
    )
    parser.add_argument(
        "--export-cylinders",
        default=True,
        help="Export 3D cylinder plots for generator/load P and Q values.",
    )
    parser.add_argument(
        "--cylinder-elev",
        type=float,
        default=25.0,
        help="Elevation angle for 3D cylinder plots.",
    )
    parser.add_argument(
        "--cylinder-azim",
        type=float,
        default=-60.0,
        help="Azimuth angle for 3D cylinder plots.",
    )
    parser.add_argument(
        "--cylinder-style",
        type=str,
        default="infographic",
        choices=["infographic", "3d"],
        help="Cylinder rendering style (infographic or 3d).",
    )
    return parser.parse_args()


def load_results(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_critical_state(data: Dict[str, object], key: str) -> Dict[str, float]:
    raw = data.get(key)
    if isinstance(raw, dict):
        return {str(k): float(v) for k, v in raw.items()}
    raise KeyError(f"Missing Critical_State dictionary at key '{key}'.")


def get_vector_state(data: Dict[str, object], key: str) -> Optional[List[float]]:
    raw = data.get(key)
    if isinstance(raw, (list, tuple)):
        try:
            return [float(v) for v in raw]
        except Exception:
            return None
    raw = data.get("variables")
    if isinstance(raw, (list, tuple)):
        try:
            return [float(v) for v in raw]
        except Exception:
            return None
    return None


def extract_series(state: Dict[str, float], prefix: str) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for key, value in state.items():
        low = key.lower()
        if not low.startswith(prefix):
            continue
        try:
            bus_id = int(low.split("_")[-1])
        except Exception:
            continue
        out[bus_id] = float(value)
    return out


def merge_pq(p_map: Dict[int, float], q_map: Dict[int, float]) -> List[Dict[str, float]]:
    buses = sorted(set(p_map) | set(q_map))
    rows: List[Dict[str, float]] = []
    for bus in buses:
        rows.append(
            {
                "bus": float(bus),
                "p": float(p_map.get(bus, 0.0)),
                "q": float(q_map.get(bus, 0.0)),
            }
        )
    return rows


def get_area_1_buses(grid_line: str) -> List[int]:
    if grid_line == "Horizontal":
        return [6, 5, 30, 10, 11, 12, 9, 31, 19, 33, 32, 18, 23, 22, 35, 21, 34]
    if grid_line == "Vertical":
        return [0, 1, 2, 3, 4, 6, 7, 8, 17, 24, 29, 36, 38]
    if grid_line == "Horizontal_118":
        return [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 38, 39,
            40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
            58, 59, 60, 63, 112, 116,
        ]
    raise ValueError(f"Unsupported grid_line: {grid_line}")


def get_corridor_pairs(grid_line: str) -> Tuple[List[int], List[int]]:
    if grid_line == "Horizontal":
        return [6, 4, 12, 15, 15, 20], [7, 5, 13, 18, 23, 21]
    if grid_line == "Vertical":
        return [5, 4, 3, 16, 24], [6, 5, 13, 17, 25]
    if grid_line == "Horizontal_118":
        return [22, 29, 46, 48, 48, 63, 59, 60], [23, 37, 68, 68, 65, 64, 61, 61]
    raise ValueError(f"Unsupported grid_line: {grid_line}")


def load_generator_capacities(grid_line: str) -> Dict[int, float]:
    try:
        if grid_line == "Horizontal_118":
            from utils_118 import create_ieee118_system

            state = create_ieee118_system()
        else:
            from utils import create_ieee39_system

            state = create_ieee39_system()
    except Exception:
        return {}

    pmax_by_bus: Dict[int, float] = {}
    qmax_by_bus: Dict[int, float] = {}
    qmin_by_bus: Dict[int, float] = {}
    for gen in state.generators:
        bus_id = int(gen.bus_id)
        pmax_by_bus[bus_id] = pmax_by_bus.get(bus_id, 0.0) + float(gen.p_max)
        qmax_by_bus[bus_id] = qmax_by_bus.get(bus_id, 0.0) + float(gen.q_max)
        qmin_by_bus[bus_id] = qmin_by_bus.get(bus_id, 0.0) + float(gen.q_min)
    return pmax_by_bus, qmax_by_bus, qmin_by_bus


def build_template_state(grid_line: str):
    if grid_line == "Horizontal_118":
        from utils_118 import create_ieee118_system

        return create_ieee118_system()
    from utils import create_ieee39_system

    return create_ieee39_system()


def build_corridor_ids(state, grid_line: str) -> List[int]:
    corridor_fr, corridor_to = get_corridor_pairs(grid_line)
    corridor_ids: List[int] = []
    for fr, to in zip(corridor_fr, corridor_to):
        # Important: do NOT stop at the first match.
        # IEEE-118 can contain parallel circuits between the same bus pair.
        # `run_ac_n1_from_results.py` includes *all* matching line IDs, and
        # the simulator objective sums flows over all corridor lines.
        for ln in state.lines:
            if ln.from_bus == fr and ln.to_bus == to:
                corridor_ids.append(int(ln.id))
    return corridor_ids


def serialize_state_flat(state) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for gen in state.generators:
        out[f"P_gen_{gen.bus_id}"] = float(getattr(gen, "p_gen", 0.0))
        out[f"Q_gen_{gen.bus_id}"] = float(getattr(gen, "q_gen", 0.0))
    for load in state.loads:
        out[f"P_load_{load.bus_id}"] = float(getattr(load, "p_load", 0.0))
        out[f"Q_load_{load.bus_id}"] = float(getattr(load, "q_load", 0.0))
    return out


def apply_operating_point_to_state(state, op: Dict[str, float]) -> None:
    load_q_over_p_by_bus: Dict[int, float] = {}
    for ld in state.loads:
        if abs(ld.p_load) > 1e-12:
            load_q_over_p_by_bus[int(ld.bus_id)] = float(ld.q_load) / float(ld.p_load)
        else:
            load_q_over_p_by_bus[int(ld.bus_id)] = 0.0

    for key, value in op.items():
        low = key.lower()
        if low.startswith("p_gen_"):
            bus_id = int(low.split("_")[-1])
            for gen in state.generators:
                if gen.bus_id == bus_id:
                    gen.p_gen = float(value)
                    break
        elif low.startswith("q_gen_"):
            bus_id = int(low.split("_")[-1])
            for gen in state.generators:
                if gen.bus_id == bus_id:
                    gen.q_gen = float(value)
                    break
        elif low.startswith("p_load_"):
            bus_id = int(low.split("_")[-1])
            for load in state.loads:
                if load.bus_id == bus_id:
                    load.p_load = float(value)
                    load.q_load = load_q_over_p_by_bus.get(bus_id, 0.0) * load.p_load
                    break
        elif low.startswith("p_ren_"):
            ren_id = int(low.split("_")[-1])
            for ren in state.renewables:
                if ren.id == ren_id:
                    ren.p_output = float(value)
                    if hasattr(ren, "compute_reactive_power_constant_pf"):
                        try:
                            ren.compute_reactive_power_constant_pf(active_priority=True)
                        except TypeError:
                            ren.compute_reactive_power_constant_pf()
                    break
        elif low.startswith("p_storage_"):
            stor_id = int(low.split("_")[-1])
            for stor in state.storages:
                if stor.id == stor_id:
                    if float(value) >= 0:
                        stor.p_discharge = float(value)
                        stor.p_charge = 0.0
                    else:
                        stor.p_charge = -float(value)
                        stor.p_discharge = 0.0
                    break


def compute_ttc_from_simulator(state, grid_line: str) -> Optional[float]:
    try:
        if grid_line == "Horizontal_118":
            from utils_118 import create_contingency_list
        else:
            from utils import create_contingency_list
        from simulator_pypower import PowerGridSimulatorPYPOWER
        from config import SimulatorConfig
    except Exception:
        return None

    enforce_power_balance_gen(state)
    try:
        contingencies = create_contingency_list(state)
        corridor_ids = build_corridor_ids(state, grid_line)
        simulator = PowerGridSimulatorPYPOWER(SimulatorConfig(), contingencies, corridor_ids)
        objective_value, _, _ = simulator.evaluate(state)
        return float(objective_value)
    except Exception:
        return None


def split_by_area(rows: List[Dict[str, float]], area_1: set[int]) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    left: List[Dict[str, float]] = []
    right: List[Dict[str, float]] = []
    for row in rows:
        bus = int(row["bus"])
        if bus in area_1:
            left.append(row)
        else:
            right.append(row)
    return left, right


def _format_total(rows: List[Dict[str, float]]) -> Tuple[float, float]:
    total_p = sum(r["p"] for r in rows)
    total_q = sum(r["q"] for r in rows)
    return total_p, total_q


def _choose_fontsize(n_lines: int) -> int:
    if n_lines > 22:
        return 7
    if n_lines > 16:
        return 8
    return 9

def enforce_power_balance_gen(state: PowerGridState, tol: float = 1e-3) -> None:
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

def format_generator_lines(rows: List[Dict[str, float]], pmax_by_bus: Dict[int, float]) -> List[str]:
    lines: List[str] = []
    for row in rows:
        bus = int(row["bus"])
        p_val = float(row["p"])
        q_val = float(row["q"])
        pmax = pmax_by_bus.get(bus)
        if pmax is not None and pmax > 0:
            util = 100.0 * p_val / pmax
            util_str = f"{util:.1f}%"
        else:
            util_str = "n/a"
        lines.append(f"G@{bus}: P={p_val:.1f}, Q={q_val:.1f}, Util={util_str}")
    return lines


def format_load_lines(rows: List[Dict[str, float]]) -> List[str]:
    lines: List[str] = []
    for row in rows:
        bus = int(row["bus"])
        p_val = float(row["p"])
        q_val = float(row["q"])
        lines.append(f"L@{bus}: P={p_val:.1f}, Q={q_val:.1f}")
    return lines


def export_area_excel(
    gen_rows: List[Dict[str, float]],
    load_rows: List[Dict[str, float]],
    pmax_by_bus: Dict[int, float],
    qmax_by_bus: Dict[int, float],
    qmin_by_bus: Dict[int, float],
    area_1: set[int],
    output_path: Path,
) -> None:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "Excel export requires pandas. Install with: pip install pandas openpyxl"
        ) from exc

    def area_label(bus_id: int) -> str:
        return "Area 1" if bus_id in area_1 else "Area 2"

    gen_records = []
    for row in gen_rows:
        bus = int(row["bus"])
        p_val = float(row["p"])
        q_val = float(row["q"])
        p_max = pmax_by_bus.get(bus)
        q_max = qmax_by_bus.get(bus)
        q_min = qmin_by_bus.get(bus)
        util = None
        if p_max is not None and p_max > 0:
            util = 100.0 * p_val / p_max
        gen_records.append(
            {
                "area": area_label(bus),
                "bus_id": bus,
                "p": p_val,
                "q": q_val,
                "p_max": p_max,
                "q_max": q_max,
                "q_min": q_min,
                "util_pct": util,
            }
        )

    load_records = []
    for row in load_rows:
        bus = int(row["bus"])
        p_val = float(row["p"])
        q_val = float(row["q"])
        load_records.append(
            {
                "area": area_label(bus),
                "bus_id": bus,
                "p_load": p_val,
                "q_load": q_val,
            }
        )

    df_gen = pd.DataFrame(gen_records).sort_values(["area", "bus_id"])
    df_load = pd.DataFrame(load_records).sort_values(["area", "bus_id"])

    # Normalize output path: if it's a directory, create a default filename.
    excel_file = output_path
    if excel_file.exists() and excel_file.is_dir():
        excel_file = excel_file
    else:
        # If user passed a path without an Excel extension, assume .xlsx
        if excel_file.suffix.lower() not in (".xlsx", ".xls", ".xlsm"):
            excel_file = excel_file.with_suffix(".xlsx")

    excel_file.parent.mkdir(parents=True, exist_ok=True)

    # Try writing an Excel file using openpyxl; fall back to CSV if openpyxl isn't installed.
    try:
        with pd.ExcelWriter(str(excel_file), engine="openpyxl") as writer:
            df_gen.to_excel(writer, index=False, sheet_name="Generators")
            df_load.to_excel(writer, index=False, sheet_name="Loads")
        print(f"Saved: {excel_file}")
    except ModuleNotFoundError:
        # openpyxl not available; write two CSV files instead.
        gen_csv = excel_file.with_name(excel_file.stem + "_generators.csv")
        load_csv = excel_file.with_name(excel_file.stem + "_loads.csv")
        df_gen.to_csv(gen_csv, index=False)
        df_load.to_csv(load_csv, index=False)
        print(f"openpyxl not installed; saved CSVs: {gen_csv}, {load_csv}")
    except Exception as exc:
        # Final fallback: attempt CSV write, then re-raise if that fails.
        gen_csv = excel_file.with_name(excel_file.stem + "_generators.csv")
        load_csv = excel_file.with_name(excel_file.stem + "_loads.csv")
        try:
            df_gen.to_csv(gen_csv, index=False)
            df_load.to_csv(load_csv, index=False)
            print(f"Failed to write Excel ({exc}); saved CSVs: {gen_csv}, {load_csv}")
        except Exception:
            raise RuntimeError(f"Failed to export area data: {exc}") from exc


def build_generator_entries(state: PowerGridState) -> List[Dict[str, float]]:
    entries: List[Dict[str, float]] = []
    for gen in state.generators:
        entries.append(
            {
                "id": int(gen.id),
                "bus_id": int(gen.bus_id),
                "p": float(gen.p_gen),
                "q": float(gen.q_gen),
                "p_min": float(gen.p_min),
                "p_max": float(gen.p_max),
                "q_min": float(gen.q_min),
                "q_max": float(gen.q_max),
            }
        )
    return entries


def build_load_entries(state: PowerGridState) -> List[Dict[str, float]]:
    entries: List[Dict[str, float]] = []
    for load in state.loads:
        entries.append(
            {
                "id": int(load.id),
                "bus_id": int(load.bus_id),
                "p": float(load.p_load),
                "q": float(load.q_load),
            }
        )
    return entries


def _adjust_color(color: str, lighten: float) -> Tuple[float, float, float]:
    rgb = np.array(mcolors.to_rgb(color))
    lighten = max(0.0, min(1.0, lighten))
    return tuple(rgb + (1.0 - rgb) * lighten)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _util_ratio(value: float, vmin: Optional[float], vmax: Optional[float]) -> float:
    if vmin is None or vmax is None:
        return 0.0
    if vmax <= vmin:
        return 0.0
    return _clamp((value - vmin) / (vmax - vmin), 0.0, 1.0)


def _capacity_span(vmin: Optional[float], vmax: Optional[float], fallback: float) -> float:
    if vmin is None or vmax is None:
        return max(0.0, fallback)
    span = vmax - vmin
    if span <= 0:
        return max(0.0, fallback)
    return span


def _plot_cylinder(
    ax: plt.Axes,
    center_x: float,
    center_y: float,
    height: float,
    radius: float,
    color: Tuple[float, float, float],
    alpha: float = 1.0,
    z0: float = 0.0,
    resolution: int = 18,
) -> None:
    if height <= 0:
        return
    theta = np.linspace(0.0, 2.0 * math.pi, resolution)
    z = np.array([z0, z0 + height])
    theta_grid, z_grid = np.meshgrid(theta, z)
    x_grid = center_x + radius * np.cos(theta_grid)
    y_grid = center_y + radius * np.sin(theta_grid)
    ax.plot_surface(
        x_grid,
        y_grid,
        z_grid,
        color=color,
        alpha=alpha,
        linewidth=0,
        antialiased=True,
        shade=True,
    )


def _style_3d_axes(ax: plt.Axes, elev: float, azim: float) -> None:
    ax.view_init(elev=elev, azim=azim)
    ax.set_facecolor("#f7f7fb")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.97, 0.97, 0.98, 1.0))
    ax.grid(True, linestyle="-", linewidth=0.4, alpha=0.25)


def _blend_color(color: str, target: str, alpha: float) -> Tuple[float, float, float]:
    rgb = np.array(mcolors.to_rgb(color))
    tgt = np.array(mcolors.to_rgb(target))
    alpha = max(0.0, min(1.0, alpha))
    return tuple(rgb * (1.0 - alpha) + tgt * alpha)


def _draw_infographic_cylinder(
    ax: plt.Axes,
    center_x: float,
    base_y: float,
    height: float,
    radius: float,
    fill_ratio: float,
    base_color: str,
) -> None:
    if height <= 0:
        return
    fill_ratio = _clamp(fill_ratio, 0.0, 1.0)
    cap_h = radius * 0.45
    light_color = _blend_color(base_color, "white", 0.55)
    dark_color = _blend_color(base_color, "black", 0.2)
    shadow_color = _blend_color(base_color, "black", 0.75)

    # Shadow ellipse
    ax.add_patch(
        Ellipse(
            (center_x + radius * 0.12, base_y - cap_h * 0.25),
            2 * radius * 1.05,
            cap_h * 0.9,
            color=shadow_color,
            alpha=0.25,
            zorder=1,
        )
    )

    # Full (capacity) cylinder
    ax.add_patch(
        Rectangle(
            (center_x - radius, base_y),
            2 * radius,
            height,
            facecolor=light_color,
            edgecolor="none",
            zorder=2,
        )
    )
    ax.add_patch(
        Ellipse(
            (center_x, base_y + height),
            2 * radius,
            cap_h,
            facecolor=light_color,
            edgecolor=_blend_color(base_color, "black", 0.3),
            linewidth=0.6,
            zorder=3,
        )
    )
    ax.add_patch(
        Ellipse(
            (center_x, base_y),
            2 * radius,
            cap_h,
            facecolor=_blend_color(base_color, "black", 0.35),
            edgecolor="none",
            alpha=0.35,
            zorder=1,
        )
    )

    # Highlight stripe
    ax.add_patch(
        Rectangle(
            (center_x - radius * 0.65, base_y + height * 0.05),
            radius * 0.35,
            height * 0.9,
            facecolor=_blend_color(base_color, "white", 0.75),
            edgecolor="none",
            alpha=0.35,
            zorder=4,
        )
    )

    # Filled portion
    filled_h = height * fill_ratio
    if filled_h > 0:
        ax.add_patch(
            Rectangle(
                (center_x - radius, base_y),
                2 * radius,
                filled_h,
                facecolor=dark_color,
                edgecolor="none",
                zorder=5,
            )
        )
        ax.add_patch(
            Ellipse(
                (center_x, base_y + filled_h),
                2 * radius,
                cap_h,
                facecolor=dark_color,
                edgecolor=_blend_color(base_color, "black", 0.35),
                linewidth=0.6,
                zorder=6,
            )
        )
        ax.add_patch(
            Rectangle(
                (center_x - radius * 0.6, base_y + filled_h * 0.05),
                radius * 0.3,
                filled_h * 0.9,
                facecolor=_blend_color(base_color, "white", 0.6),
                edgecolor="none",
                alpha=0.35,
                zorder=7,
            )
        )


def _render_infographic_area(
    ax: plt.Axes,
    entries: List[Dict[str, float]],
    area_label: str,
    is_generator: bool,
    base_p: str,
    base_q: str,
) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor("#3b4365")

    panel = plt.Rectangle((0.02, 0.05), 0.96, 0.9, facecolor="#3f486b", edgecolor="#7c87a5", linewidth=1.0, alpha=0.6)
    ax.add_patch(panel)
    ax.text(0.06, 0.92, area_label, color="#f4f4f6", fontsize=12, fontweight="bold", ha="left", va="center")

    entries_sorted = sorted(entries, key=lambda e: (e["bus_id"], e.get("id", 0)))
    n_items = len(entries_sorted)
    if n_items == 0:
        ax.text(0.5, 0.5, "No data", color="#f4f4f6", ha="center", va="center")
        return

    left_bound = 0.08
    right_bound = 0.94
    lane_height = 0.32
    lane_gap = 0.12
    p_lane_y0 = 0.12
    q_lane_y0 = p_lane_y0 + lane_height + lane_gap

    slot = (right_bound - left_bound) / max(1, n_items)
    radius = min(0.018, slot * 0.38)

    if is_generator:
        p_fill = [
            _util_ratio(e["p"], e.get("p_min"), e.get("p_max")) for e in entries_sorted
        ]
        q_fill = [
            _util_ratio(e["q"], e.get("q_min"), e.get("q_max")) for e in entries_sorted
        ]
    else:
        max_p = max(abs(e["p"]) for e in entries_sorted) or 1.0
        max_q = max(abs(e["q"]) for e in entries_sorted) or 1.0
        p_fill = [abs(e["p"]) / max_p for e in entries_sorted]
        q_fill = [abs(e["q"]) / max_q for e in entries_sorted]

    for idx, entry in enumerate(entries_sorted):
        cx = left_bound + slot * (idx + 0.5)
        _draw_infographic_cylinder(
            ax,
            cx,
            p_lane_y0,
            lane_height,
            radius,
            p_fill[idx],
            base_p,
        )
        _draw_infographic_cylinder(
            ax,
            cx,
            q_lane_y0,
            lane_height,
            radius,
            q_fill[idx],
            base_q,
        )

        label_every = max(1, int(math.ceil(n_items / 12)))
        if is_generator:
            ax.text(
                cx,
                0.06,
                str(int(entry["bus_id"]) + 1),
                color="#d7dbe7",
                fontsize=5,
                ha="center",
                va="center",
            )
            ax.text(
                cx,
                p_lane_y0 + lane_height + 0.015,
                f"{p_fill[idx] * 100:.0f}%",
                color="#f4f4f6",
                fontsize=5,
                ha="center",
                va="bottom",
            )
            ax.text(
                cx,
                q_lane_y0 + lane_height + 0.015,
                f"{q_fill[idx] * 100:.0f}%",
                color="#f4f4f6",
                fontsize=5,
                ha="center",
                va="bottom",
            )
        elif idx % label_every == 0:
            ax.text(
                cx,
                0.06,
                str(entry["bus_id"]),
                color="#d7dbe7",
                fontsize=5,
                ha="center",
                va="center",
            )

    ax.text(0.03, p_lane_y0 + lane_height * 0.5, "P", color="#f4f4f6", fontsize=10, fontweight="bold", va="center")
    ax.text(0.03, q_lane_y0 + lane_height * 0.5, "Q", color="#f4f4f6", fontsize=10, fontweight="bold", va="center")


def render_infographic_cylinders(
    entries: List[Dict[str, float]],
    area_1: set[int],
    output_path: Path,
    title: str,
    is_generator: bool,
) -> None:
    left_entries = [e for e in entries if int(e["bus_id"]) in area_1]
    right_entries = [e for e in entries if int(e["bus_id"]) not in area_1]

    fig, axes = plt.subplots(1, 2, figsize=(16, 9), facecolor="#3b4365")
    fig.patch.set_facecolor("#3b4365")

    base_p = "#4aa3ff"
    base_q = "#ff9f1c"

    _render_infographic_area(axes[0], left_entries, "Area 1", is_generator, base_p, base_q)
    _render_infographic_area(axes[1], right_entries, "Area 2", is_generator, base_p, base_q)

    fig.suptitle(title, fontsize=20, fontweight="bold", color="#f4f4f6", y=0.98)
    fig.text(0.5, 0.93, "Utilization rate (filled vs capacity)", ha="center", color="#d7dbe7", fontsize=11)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=250, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_area_cylinders(
    ax: plt.Axes,
    entries: List[Dict[str, float]],
    area_label: str,
    is_generator: bool,
    elev: float,
    azim: float,
) -> None:
    entries_sorted = sorted(entries, key=lambda e: (e["bus_id"], e.get("id", 0)))
    n_items = len(entries_sorted)
    if n_items == 0:
        ax.text2D(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
        return

    x_positions = np.arange(n_items)
    y_p = 0.0
    y_q = 1.0
    radius = 0.28

    base_p = "#1f77b4"
    base_q = "#ff7f0e"
    empty_p = _adjust_color(base_p, 0.65)
    empty_q = _adjust_color(base_q, 0.65)

    max_height = 1.0
    if is_generator:
        p_caps = []
        q_caps = []
        for entry in entries_sorted:
            p_caps.append(_capacity_span(entry.get("p_min"), entry.get("p_max"), abs(entry["p"])) )
            q_caps.append(_capacity_span(entry.get("q_min"), entry.get("q_max"), abs(entry["q"])) )
        max_height = max(max(p_caps or [1.0]), max(q_caps or [1.0]))
    else:
        max_height = max(max(abs(e["p"]) for e in entries_sorted), max(abs(e["q"]) for e in entries_sorted), 1.0)

    for idx, entry in enumerate(entries_sorted):
        x = float(x_positions[idx])
        if is_generator:
            p_cap = _capacity_span(entry.get("p_min"), entry.get("p_max"), abs(entry["p"]))
            q_cap = _capacity_span(entry.get("q_min"), entry.get("q_max"), abs(entry["q"]))
            p_ratio = _util_ratio(entry["p"], entry.get("p_min"), entry.get("p_max"))
            q_ratio = _util_ratio(entry["q"], entry.get("q_min"), entry.get("q_max"))
            _plot_cylinder(ax, x, y_p, p_cap, radius, empty_p, alpha=0.9)
            _plot_cylinder(ax, x, y_p, p_cap * p_ratio, radius, mcolors.to_rgb(base_p), alpha=0.95)
            _plot_cylinder(ax, x, y_q, q_cap, radius, empty_q, alpha=0.9)
            _plot_cylinder(ax, x, y_q, q_cap * q_ratio, radius, mcolors.to_rgb(base_q), alpha=0.95)
        else:
            _plot_cylinder(ax, x, y_p, abs(entry["p"]), radius, mcolors.to_rgb(base_p), alpha=0.95)
            _plot_cylinder(ax, x, y_q, abs(entry["q"]), radius, mcolors.to_rgb(base_q), alpha=0.95)

    step = max(1, int(math.ceil(n_items / 12)))
    xticks = x_positions[::step]
    xticklabels = [str(entries_sorted[i]["bus_id"]) for i in range(0, n_items, step)]

    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=8)
    ax.set_yticks([y_p, y_q])
    ax.set_yticklabels(["P", "Q"], fontsize=9)
    ax.set_zlim(0, max_height * 1.1)
    ax.set_zlabel("Power (MW/MVAr)", labelpad=6)
    ax.set_title(f"{area_label} (n={n_items})", fontsize=11, pad=10, fontweight="bold")
    _style_3d_axes(ax, elev, azim)


def render_cylinder_plot(
    entries: List[Dict[str, float]],
    entries_2: List[Dict[str, float]],
    area_1: set[int],
    output_path: Path,
    title: str,
    is_generator: bool,
    elev: float,
    azim: float,
    style: str,
) -> None:
    if style == "infographic":
        render_infographic_cylinders(entries, area_1, output_path, title, is_generator)
        return
    
    if SystemConfig.grid_line == "Horizontal":
        left_entries = [e for e in entries if int(e["bus_id"]) in area_1]
        right_entries = [e for e in entries if int(e["bus_id"]) not in area_1]
    if SystemConfig.grid_line == "Horizontal_118" or SystemConfig.grid_line == "Vertical":
        left_entries = [e for e in entries if int(e["bus_id"]) not in area_1]
        right_entries = [e for e in entries if int(e["bus_id"]) in area_1]

    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#f7f7fb")

    ax_left = fig.add_subplot(1, 2, 1, projection="3d")
    ax_right = fig.add_subplot(1, 2, 2, projection="3d")

    _plot_area_cylinders(ax_left, left_entries, "Source Area", is_generator, elev, azim)
    _plot_area_cylinders(ax_right, right_entries, "Receiving Area", is_generator, elev, azim)

    base_p = mcolors.to_rgb("#1f77b4")
    base_q = mcolors.to_rgb("#ff7f0e")
    empty_p = _adjust_color("#1f77b4", 0.65)
    empty_q = _adjust_color("#ff7f0e", 0.65)

    if is_generator:
        legend_handles = [
            plt.Line2D([0], [0], color=base_p, lw=8, label="Active (filled)"),
            plt.Line2D([0], [0], color=empty_p, lw=8, label="Active (capacity)"),
            plt.Line2D([0], [0], color=base_q, lw=8, label="Reactive (filled)"),
            plt.Line2D([0], [0], color=empty_q, lw=8, label="Reactive (capacity)"),
        ]
    else:
        legend_handles = [
            plt.Line2D([0], [0], color=base_p, lw=8, label="Active"),
            plt.Line2D([0], [0], color=base_q, lw=8, label="Reactive"),
        ]

    fig.legend(handles=legend_handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.97))
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.99)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=250)
    plt.close(fig)


def render_two_area_plot(
    left_title: str,
    left_lines: List[str],
    right_title: str,
    right_lines: List[str],
    output_path: Path,
    ttc_value: Optional[float],
    plot_title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Default rectangle positions (axes coordinates)
    left_x0, left_y0 = 0.05, 0.08
    left_w, left_h = 0.4, 0.84
    right_x0, right_y0 = 0.55, 0.08
    right_w, right_h = 0.4, 0.84

    left_rect = Rectangle((left_x0, left_y0), left_w, left_h, facecolor="#2ca02c", alpha=0.25, edgecolor="black", linewidth=1.2)
    right_rect = Rectangle((right_x0, right_y0), right_w, right_h, facecolor="#1f77b4", alpha=0.25, edgecolor="black", linewidth=1.2)
    ax.add_patch(left_rect)
    ax.add_patch(right_rect)

    if ttc_value is None:
        ttc_label = "TTC: n/a"
    else:
        ttc_label = f"TTC: {ttc_value:.2f}"

    ax.text(0.5, 0.56, ttc_label, ha="center", va="bottom", fontsize= 9, fontweight="bold", transform=ax.transAxes)

    left_text = "\n".join([left_title] + left_lines)
    right_text = "\n".join([right_title] + right_lines)

    left_font = _choose_fontsize(len(left_lines) + 1)
    right_font = _choose_fontsize(len(right_lines) + 1)

    # Place texts in axes coords so we can measure extents and resize rectangles.
    left_txt_obj = ax.text(0.07, 0.9, left_text, ha="left", va="top", fontsize=left_font, family="monospace", transform=ax.transAxes)
    right_txt_obj = ax.text(0.57, 0.9, right_text, ha="left", va="top", fontsize=right_font, family="monospace", transform=ax.transAxes)

    # Draw to populate renderer and get text bounding boxes
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # Margin and layout constraints (axes coordinates)
    margin_x = 0.02
    margin_y = 0.02
    gap = 0.03
    right_margin = 0.02
    rect_top = 0.95
    rect_bottom = 0.01
    left_max_w = max(0.05, (right_x0 - gap) - left_x0)
    right_max_w = max(0.05, (1.0 - right_margin) - right_x0)
    max_h = max(0.05, rect_top - rect_bottom)

    def _shrink_to_fit(text_obj, max_width: float, max_height: float, min_font: int = 6):
        nonlocal renderer
        font_size = int(text_obj.get_fontsize())
        while font_size > min_font:
            bbox_ax = text_obj.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted())
            if bbox_ax.width <= max_width and bbox_ax.height <= max_height:
                return bbox_ax
            font_size -= 1
            text_obj.set_fontsize(font_size)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
        bbox_ax = text_obj.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted())
        return bbox_ax

    # Ensure text fits within the available width/height by shrinking font if needed
    left_bbox_ax = _shrink_to_fit(left_txt_obj, left_max_w, max_h - 2 * margin_y)
    right_bbox_ax = _shrink_to_fit(right_txt_obj, right_max_w, max_h - 2 * margin_y)

    # Determine required heights for each text block
    desired_left_h = max(0.05, left_bbox_ax.height + 2 * margin_y)
    desired_right_h = max(0.05, right_bbox_ax.height + 2 * margin_y)

    # Desired widths to cover text (clamped to available space)
    desired_left_w = max(left_w, min(left_max_w, (left_bbox_ax.x1 + margin_x) - left_x0))
    desired_right_w = max(right_w, min(right_max_w, (right_bbox_ax.x1 + margin_x) - right_x0))

    # Helper: attempt multicolumn layout that fits within (max_w, max_h)
    def _attempt_multicolumn(all_lines, x0, max_w, max_h, start_font, min_font=6, max_cols=6):
        n_lines = len(all_lines)
        for font in range(start_font, min_font - 1, -1):
            for cols in range(1, max_cols + 1):
                lines_per_col = int(math.ceil(n_lines / cols))
                temp_objs: List[plt.Text] = []
                # Evenly space initial column x positions across available width
                col_x_base = x0 + margin_x
                if cols > 0:
                    segment_width = max(0.001, (max_w - 2 * margin_x) / cols)
                else:
                    segment_width = max(0.001, max_w - 2 * margin_x)
                for i in range(cols):
                    start = i * lines_per_col
                    end = min(n_lines, (i + 1) * lines_per_col)
                    col_lines = all_lines[start:end]
                    col_text = "\n".join(col_lines)
                    x_pos = col_x_base + i * segment_width
                    obj = ax.text(x_pos, rect_top - margin_y, col_text, ha="left", va="top", fontsize=font, family="monospace", transform=ax.transAxes)
                    temp_objs.append(obj)
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                col_bboxes = [o.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted()) for o in temp_objs]
                heights = [b.height for b in col_bboxes]
                widths = [b.width for b in col_bboxes]
                total_width = sum(widths) + (cols - 1) * margin_x + 2 * margin_x
                if max(heights) <= max_h and total_width <= max_w:
                    return {"objs": temp_objs, "heights": heights, "widths": widths, "font": font, "cols": cols}
                for o in temp_objs:
                    o.remove()
        return None

    # Prepare data lists with title lines first
    left_all = left_title.splitlines() + left_lines
    right_all = right_title.splitlines() + right_lines

    left_layout = None
    if left_bbox_ax.height > (max_h - 2 * margin_y):
        left_layout = _attempt_multicolumn(left_all, left_x0, left_max_w, max_h - 2 * margin_y, int(left_txt_obj.get_fontsize()))
        if left_layout is not None:
            left_txt_obj.set_visible(False)
            left_col_objs = left_layout["objs"]
            desired_left_h = max(0.05, max(left_layout["heights"]) + 2 * margin_y)
            total_cols_width = sum(left_layout["widths"]) + (left_layout["cols"] - 1) * margin_x + 2 * margin_x
            desired_left_w = max(left_w, min(left_max_w, total_cols_width))
            new_left_y0 = max(rect_bottom, rect_top - desired_left_h)
            # Reposition columns using measured widths
            cur_x = left_x0 + margin_x
            for i, obj in enumerate(left_col_objs):
                obj.set_position((cur_x, new_left_y0 + desired_left_h - margin_y))
                cur_x += left_layout["widths"][i] + margin_x
        else:
            # fallback: cap desired height to available max_h
            desired_left_h = max(0.05, min(desired_left_h, max_h))
            new_left_y0 = max(rect_bottom, rect_top - desired_left_h)
    else:
        new_left_y0 = max(rect_bottom, rect_top - desired_left_h)

    right_layout = None
    if right_bbox_ax.height > (max_h - 2 * margin_y):
        right_layout = _attempt_multicolumn(right_all, right_x0, right_max_w, max_h - 2 * margin_y, int(right_txt_obj.get_fontsize()))
        if right_layout is not None:
            right_txt_obj.set_visible(False)
            right_col_objs = right_layout["objs"]
            desired_right_h = max(0.05, max(right_layout["heights"]) + 2 * margin_y)
            total_cols_width_r = sum(right_layout["widths"]) + (right_layout["cols"] - 1) * margin_x + 2 * margin_x
            desired_right_w = max(right_w, min(right_max_w, total_cols_width_r))
            new_right_y0 = max(rect_bottom, rect_top - desired_right_h)
            cur_x = right_x0 + margin_x
            for i, obj in enumerate(right_col_objs):
                obj.set_position((cur_x, new_right_y0 + desired_right_h - margin_y))
                cur_x += right_layout["widths"][i] + margin_x
        else:
            desired_right_h = max(0.05, min(desired_right_h, max_h))
            new_right_y0 = max(rect_bottom, rect_top - desired_right_h)
    else:
        new_right_y0 = max(rect_bottom, rect_top - desired_right_h)

    # Update rectangle sizes (final)
    left_rect.set_y(new_left_y0)
    left_rect.set_height(desired_left_h)
    left_rect.set_width(desired_left_w)
    right_rect.set_y(new_right_y0)
    right_rect.set_height(desired_right_h)
    right_rect.set_width(desired_right_w)

    # Reposition single-column text objects to sit inside rectangles
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    if 'left_layout' in locals() and left_layout is not None:
        # columns already positioned
        left_objs = left_layout["objs"]
    else:
        left_objs = None

    if 'right_layout' in locals() and right_layout is not None:
        right_objs = right_layout["objs"]
    else:
        right_objs = None

    if left_objs is None:
        left_txt_obj.set_position((left_x0 + margin_x, new_left_y0 + desired_left_h - margin_y))
        left_txt_obj.set_transform(ax.transAxes)

    if right_objs is None:
        right_txt_obj.set_position((right_x0 + margin_x, new_right_y0 + desired_right_h - margin_y))
        right_txt_obj.set_transform(ax.transAxes)

    # Redraw and re-measure to detect any remaining overflow
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    def _bbox_union(objs):
        bboxes = [o.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted()) for o in objs]
        y0 = min(b.y0 for b in bboxes)
        y1 = max(b.y1 for b in bboxes)
        x0 = min(b.x0 for b in bboxes)
        x1 = max(b.x1 for b in bboxes)
        return x0, y0, x1, y1

    # Left final bbox
    if left_objs is None:
        lb = left_txt_obj.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted())
        left_y0_f = lb.y0
        left_y1_f = lb.y1
    else:
        _, left_y0_f, _, left_y1_f = _bbox_union(left_objs)

    # Right final bbox
    if right_objs is None:
        rb = right_txt_obj.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted())
        right_y0_f = rb.y0
        right_y1_f = rb.y1
    else:
        _, right_y0_f, _, right_y1_f = _bbox_union(right_objs)

    # If any text still overflows vertically, try multicolumn fallback or final shrink
    overflow_left = left_y0_f < (new_left_y0 + margin_y) - 1e-6 or left_y1_f > (new_left_y0 + desired_left_h) + 1e-6
    overflow_right = right_y0_f < (new_right_y0 + margin_y) - 1e-6 or right_y1_f > (new_right_y0 + desired_right_h) + 1e-6

    if overflow_left:
        fallback = _attempt_multicolumn(left_all, left_x0, left_max_w, max_h - 2 * margin_y, int(left_txt_obj.get_fontsize()), min_font=4, max_cols=8)
        if fallback:
            # remove previous single/col objs
            if left_objs is not None:
                for o in left_objs:
                    o.remove()
            left_txt_obj.set_visible(False)
            left_objs = fallback["objs"]
            desired_left_h = max(0.05, max(fallback["heights"]) + 2 * margin_y)
            desired_left_w = max(left_w, min(left_max_w, sum(fallback["widths"]) + (fallback["cols"] - 1) * margin_x + 2 * margin_x))
            new_left_y0 = max(rect_bottom, rect_top - desired_left_h)
            left_rect.set_y(new_left_y0)
            left_rect.set_height(desired_left_h)
            left_rect.set_width(desired_left_w)
            cur_x = left_x0 + margin_x
            for i, obj in enumerate(left_objs):
                obj.set_position((cur_x, new_left_y0 + desired_left_h - margin_y))
                cur_x += fallback["widths"][i] + margin_x

    if overflow_right:
        fallback_r = _attempt_multicolumn(right_all, right_x0, right_max_w, max_h - 2 * margin_y, int(right_txt_obj.get_fontsize()), min_font=4, max_cols=8)
        if fallback_r:
            if right_objs is not None:
                for o in right_objs:
                    o.remove()
            right_txt_obj.set_visible(False)
            right_objs = fallback_r["objs"]
            desired_right_h = max(0.05, max(fallback_r["heights"]) + 2 * margin_y)
            desired_right_w = max(right_w, min(right_max_w, sum(fallback_r["widths"]) + (fallback_r["cols"] - 1) * margin_x + 2 * margin_x))
            new_right_y0 = max(rect_bottom, rect_top - desired_right_h)
            right_rect.set_y(new_right_y0)
            right_rect.set_height(desired_right_h)
            right_rect.set_width(desired_right_w)
            cur_x = right_x0 + margin_x
            for i, obj in enumerate(right_objs):
                obj.set_position((cur_x, new_right_y0 + desired_right_h - margin_y))
                cur_x += fallback_r["widths"][i] + margin_x

    # Draw corridor arrow after rectangles are resized
    ax.annotate(
        "",
        xy=(right_x0, 0.5),
        xytext=(left_x0 + left_rect.get_width(), 0.5),
        arrowprops=dict(arrowstyle="->", lw=2.0, color="#444444"),
    )

    fig.suptitle(plot_title, fontsize=14, fontweight="bold")
    # Final draw and save
    fig.canvas.draw()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=250)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    # Keep global grid_line-dependent logic consistent across helpers and
    # simulator objective sign conventions.
    SystemConfig.grid_line = args.grid_line
    results_path = Path(args.results_json)
    output_dir = Path(args.output_dir)

    if not results_path.exists():
        raise FileNotFoundError(f"Results JSON not found: {results_path}")

    data = load_results(results_path)
    vector_state = get_vector_state(data, args.state_key)
    vector_path = Path(args.vector_json) if args.vector_json else None
    if vector_path is not None:
        if not vector_path.exists():
            raise FileNotFoundError(f"Vector JSON not found: {vector_path}")
        vector_data = load_results(vector_path)
        vector_state = get_vector_state(vector_data, args.state_key)

    template = build_template_state(args.grid_line)

    if args.grid_line == 'Horizontal_118':
        base_state_file = Path("base_state_results/base_state_118.npz")
    elif args.grid_line in {'Horizontal', 'Vertical'}:
        base_state_file = Path("base_state_results/base_state_ori.npz")
    else:
        raise ValueError(f"Unsupported grid_line: {args.grid_line}")

    if not base_state_file.is_absolute():
        base_state_file = Path(__file__).resolve().parent / base_state_file
    base_state, param_names = load_base_state(str(base_state_file), template)

    working_state = deepcopy(base_state)
    if vector_state is not None:
        try:
            working_state.from_vector_base(vector_state)
        except Exception as exc:
            raise ValueError(f"Failed to apply vector operating point: {exc}") from exc
    else:
        op = get_critical_state(data, args.state_key)
        apply_operating_point_to_state(working_state, op)

    state = serialize_state_flat(working_state)

    area_1 = set(get_area_1_buses(args.grid_line))

    p_gen = extract_series(state, "p_gen_")
    q_gen = extract_series(state, "q_gen_")
    p_load = extract_series(state, "p_load_")
    q_load = extract_series(state, "q_load_")

    gen_rows = merge_pq(p_gen, q_gen)
    load_rows = merge_pq(p_load, q_load)

    if args.grid_line == "Horizontal":
        gen_left, gen_right = split_by_area(gen_rows, area_1)
        load_left, load_right = split_by_area(load_rows, area_1)

    if args.grid_line == "Vertical" or args.grid_line == "Horizontal_118":
        gen_right, gen_left = split_by_area(gen_rows, area_1)
        load_right, load_left = split_by_area(load_rows, area_1)

    pmax_by_bus, qmax_by_bus, qmin_by_bus = load_generator_capacities(args.grid_line)

    left_total_p, left_total_q = _format_total(gen_left)
    right_total_p, right_total_q = _format_total(gen_right)

    gen_left_lines = format_generator_lines(gen_left, pmax_by_bus)
    gen_right_lines = format_generator_lines(gen_right, pmax_by_bus)

    gen_left_title = f"Source Generators (n={len(gen_left)})\nTotal P={left_total_p:.1f}, Q={left_total_q:.1f}"
    gen_right_title = f"Receiving Generators (n={len(gen_right)})\nTotal P={right_total_p:.1f}, Q={right_total_q:.1f}"

    load_left_total_p, load_left_total_q = _format_total(load_left)
    load_right_total_p, load_right_total_q = _format_total(load_right)

    load_left_lines = format_load_lines(load_left)
    load_right_lines = format_load_lines(load_right)

    load_left_title = f"Source Loads (n={len(load_left)})\nTotal P={load_left_total_p:.1f}, Q={load_left_total_q:.1f}"
    load_right_title = f"Receiving Loads (n={len(load_right)})\nTotal P={load_right_total_p:.1f}, Q={load_right_total_q:.1f}"

    ttc_value = args.ttc
    if ttc_value is None:
        ttc_value = compute_ttc_from_simulator(working_state, args.grid_line)

    title_prefix = args.title_prefix.strip()
    if title_prefix:
        title_prefix = f"{title_prefix} - "

    grid_tag = args.grid_line.lower()
    gen_output = output_dir / f"generator_area_viz_{grid_tag}.png"
    load_output = output_dir / f"load_area_viz_{grid_tag}.png"

    render_two_area_plot(
        gen_left_title,
        gen_left_lines,
        gen_right_title,
        gen_right_lines,
        gen_output,
        ttc_value,
        plot_title=f"{title_prefix}Generator Outputs by Area",
    )

    render_two_area_plot(
        load_left_title,
        load_left_lines,
        load_right_title,
        load_right_lines,
        load_output,
        ttc_value,
        plot_title=f"{title_prefix}Load Levels by Area",
    )

    if args.export_excel:
        excel_path = output_dir / f"area_power_{grid_tag}.xlsx"
        export_area_excel(gen_rows, load_rows, pmax_by_bus, qmax_by_bus, qmin_by_bus, area_1, excel_path)
        print(f"Saved: {excel_path}")

    if args.export_cylinders:
        gen_entries = build_generator_entries(working_state)
        load_entries = build_load_entries(working_state)
        gen_cyl_output = output_dir / f"generator_cylinders_{grid_tag}.png"
        load_cyl_output = output_dir / f"load_cylinders_{grid_tag}.png"

        render_cylinder_plot(
            gen_entries,
            load_entries,
            area_1,
            gen_cyl_output,
            title=f"{title_prefix} Critical State Active (P) and Reactive (Q) Power Levels by Area",
            is_generator=True,
            elev=args.cylinder_elev,
            azim=args.cylinder_azim,
            style=args.cylinder_style,
        )

        # render_cylinder_plot(
        #     load_entries,
        #     area_1,
        #     load_cyl_output,
        #     title=f"{title_prefix}Load Active (P) and Reactive (Q) Power by Area",
        #     is_generator=False,
        #     elev=args.cylinder_elev,
        #     azim=args.cylinder_azim,
        #     style=args.cylinder_style,
        # )

        print(f"Saved: {gen_cyl_output}")
        print(f"Saved: {load_cyl_output}")

    base_state_path = args.base_state_npz
    if base_state_path is None:
        if args.grid_line == "Horizontal_118":
            base_state_path = "base_state_results/base_state_118_cpf_2.npz"
        else:
            print("base state provided")
            base_state_path = "base_state_results/base_state_ori_cpf.npz"

    base_state_file = Path(base_state_path)
    if not base_state_file.is_absolute():
        base_state_file = Path(__file__).resolve().parent / base_state_file
    if base_state_file.exists():
        try:
            base_state, _ = load_base_state(str(base_state_file), build_template_state(args.grid_line))
            #print(base_state)
            base_flat = serialize_state_flat(base_state)

            base_p_gen = extract_series(base_flat, "p_gen_")
            base_q_gen = extract_series(base_flat, "q_gen_")
            base_p_load = extract_series(base_flat, "p_load_")
            base_q_load = extract_series(base_flat, "q_load_")

            base_gen_rows = merge_pq(base_p_gen, base_q_gen)
            base_load_rows = merge_pq(base_p_load, base_q_load)

            base_gen_left, base_gen_right = split_by_area(base_gen_rows, area_1)
            base_load_left, base_load_right = split_by_area(base_load_rows, area_1)

            if args.grid_line == "Horizontal":
                base_gen_left, base_gen_right = split_by_area(base_gen_rows, area_1)
                base_load_left, base_load_right = split_by_area(base_load_rows, area_1)
            if args.grid_line == "Vertical" or args.grid_line == "Horizontal_118":
                # Flip left/right for vertical split to match expected flow direction.
                base_gen_right, base_gen_left = split_by_area(base_gen_rows, area_1)
                base_load_right, base_load_left = split_by_area(base_load_rows, area_1)

            base_left_total_p, base_left_total_q = _format_total(base_gen_left)
            base_right_total_p, base_right_total_q = _format_total(base_gen_right)

            base_gen_left_lines = format_generator_lines(base_gen_left, pmax_by_bus)
            base_gen_right_lines = format_generator_lines(base_gen_right, pmax_by_bus)

            base_gen_left_title = (
                f"Base Generators (Area 1, n={len(base_gen_left)})\n"
                f"Total P={base_left_total_p:.1f}, Q={base_left_total_q:.1f}"
            )
            base_gen_right_title = (
                f"Base Generators (Area 2, n={len(base_gen_right)})\n"
                f"Total P={base_right_total_p:.1f}, Q={base_right_total_q:.1f}"
            )

            base_load_left_total_p, base_load_left_total_q = _format_total(base_load_left)
            base_load_right_total_p, base_load_right_total_q = _format_total(base_load_right)

            base_load_left_lines = format_load_lines(base_load_left)
            base_load_right_lines = format_load_lines(base_load_right)

            base_load_left_title = (
                f"Base Loads (Area 1, n={len(base_load_left)})\n"
                f"Total P={base_load_left_total_p:.1f}, Q={base_load_left_total_q:.1f}"
            )
            base_load_right_title = (
                f"Base Loads (Area 2, n={len(base_load_right)})\n"
                f"Total P={base_load_right_total_p:.1f}, Q={base_load_right_total_q:.1f}"
            )

            base_gen_output = output_dir / f"generator_area_viz_base_{grid_tag}.png"
            base_load_output = output_dir / f"load_area_viz_base_{grid_tag}.png"



            ttc_value = compute_ttc_from_simulator(base_state, args.grid_line)

            render_two_area_plot(
                base_gen_left_title,
                base_gen_left_lines,
                base_gen_right_title,
                base_gen_right_lines,
                base_gen_output,
                ttc_value,
                plot_title=f"{title_prefix}Initial State Generator Outputs by Area",
            )

            render_two_area_plot(
                base_load_left_title,
                base_load_left_lines,
                base_load_right_title,
                base_load_right_lines,
                base_load_output,
                ttc_value,
                plot_title=f"{title_prefix}Initial State Load Levels by Area",
            )

            print(f"Saved: {base_gen_output}")
            print(f"Saved: {base_load_output}")
            
            if args.export_excel:
                excel_path = output_dir / f"area_power_base_{grid_tag}.xlsx"
                export_area_excel(base_gen_rows, base_load_rows, pmax_by_bus, qmax_by_bus, qmin_by_bus, area_1, excel_path)
                print(f"Saved: {excel_path}")

            if args.export_cylinders:
                gen_entries = build_generator_entries(base_state)
                load_entries = build_load_entries(base_state)
                gen_cyl_output = output_dir / f"generator_cylinders_base_{grid_tag}.png"
                load_cyl_output = output_dir / f"load_cylinders_base_{grid_tag}.png"

                render_cylinder_plot(
                    gen_entries,
                    load_entries,
                    area_1,
                    gen_cyl_output,
                    title=f"{title_prefix}Initial State Active (P) and Reactive (Q) Power Levels by Area",
                    is_generator=True,
                    elev=args.cylinder_elev,
                    azim=args.cylinder_azim,
                    style=args.cylinder_style,
                )

                # render_cylinder_plot(
                #     load_entries,
                #     area_1,
                #     load_cyl_output,
                #     title=f"{title_prefix}Initial State Load Active (P) and Reactive (Q) Power by Area",
                #     is_generator=False,
                #     elev=args.cylinder_elev,
                #     azim=args.cylinder_azim,
                #     style=args.cylinder_style,
                # )

        except Exception as exc:
            print(f"Warning: failed to build base_state comparison plots: {exc}")

        print(f"Saved: {gen_cyl_output}")
        print(f"Saved: {load_cyl_output}")
    print(f"Saved: {gen_output}")
    print(f"Saved: {load_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
