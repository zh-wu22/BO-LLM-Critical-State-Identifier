"""
Deterministic Base-Point Finder
================================
Finds a feasible power-system operating state that satisfies:
  1. DC power-flow feasibility (fast pre-filter)
  2. AC power-flow convergence
  3. Full N-1 contingency security (no overloads, voltages within limits)

No LLM is used.  The search is purely numeric (Latin-Hypercube Sampling
over generator / renewable / storage / voltage variables while keeping
loads fixed at their current values).

Usage
-----
Run as a script::

    python deterministic_base_finder.py

or import and call::

    from deterministic_base_finder import find_feasible_base_state
    base_state = find_feasible_base_state(config, initial_state, contingencies)
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
import shutil
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from models import (
    BusType,
    N1Contingency,
    PowerGridState,
)
from transient_stability_psat import PSATTransientStabilityChecker
from config import SystemConfig, TransientStabilityConfig
from utils_118 import create_contingency_list, create_ieee118_system
#from utils_118 import create_contingency_list, create_ieee118_system
import json


def _bus_id_to_index(state: PowerGridState) -> dict[int, int]:
    """Map external bus IDs to internal 0..n-1 indices.

    pandapower-derived cases typically use 0-based contiguous IDs, but
    MATPOWER/PYPOWER cases are often 1-based (and sometimes non-contiguous).
    Several DC/PTDF routines require matrix indices 0..n-1; this mapping
    makes them robust to the bus numbering scheme.
    """
    return {int(b.id): idx for idx, b in enumerate(state.buses)}


# ---------------------------------------------------------------------------
# PTDF matrix
# ---------------------------------------------------------------------------

def _compute_ptdf_matrix(state: PowerGridState) -> np.ndarray:
    """
    Compute the DC Power Transfer Distribution Factor (PTDF) matrix.

    Returns a 2-D array of shape (n_lines, n_buses) such that:
        Δflow_line = PTDF[line, :] @ ΔP_injection
    where ΔP_injection is the vector of net bus-injection changes (MW).

    The slack bus column is always zero (reference bus property).
    """
    n_bus = len(state.buses)
    n_lin = len(state.lines)

    bus_idx = _bus_id_to_index(state)

    # Build full nodal susceptance matrix B
    B = np.zeros((n_bus, n_bus))
    for line in state.lines:
        if not line.is_online or abs(getattr(line, 'x', 0.0)) < 1e-10:
            continue
        i, j = bus_idx[int(line.from_bus)], bus_idx[int(line.to_bus)]
        b_ij = 1.0 / line.x
        B[i, j] -= b_ij
        B[j, i] -= b_ij
        B[i, i] += b_ij
        B[j, j] += b_ij

    # Identify slack bus and reduced-system mask
    slack_id = next(
        (b.id for b in state.buses if b.bus_type == BusType.SLACK),
        state.buses[0].id if state.buses else 0,
    )
    slack = bus_idx[int(slack_id)] if state.buses else 0
    mask = [i for i in range(n_bus) if i != slack]
    if not mask:
        return np.zeros((n_lin, n_bus))

    B_red = B[np.ix_(mask, mask)]
    try:
        Binv = np.linalg.inv(B_red + 1e-9 * np.eye(B_red.shape[0]))
    except np.linalg.LinAlgError:
        Binv = np.linalg.pinv(B_red)

    # Map full-bus index → reduced-system index
    bus_to_red = {bus: idx for idx, bus in enumerate(mask)}

    # Build PTDF row by row (one row per line)
    PTDF = np.zeros((n_lin, n_bus))
    for k, line in enumerate(state.lines):
        if not line.is_online or abs(getattr(line, 'x', 0.0)) < 1e-10:
            continue
        i_bus, j_bus = bus_idx[int(line.from_bus)], bus_idx[int(line.to_bus)]

        # Incidence vector in reduced space: +1 at from-bus, -1 at to-bus
        e_ij = np.zeros(len(mask))
        if i_bus != slack:
            e_ij[bus_to_red[i_bus]] = 1.0
        if j_bus != slack:
            e_ij[bus_to_red[j_bus]] -= 1.0

        # PTDF for this line w.r.t. all reduced buses = e_ij^T * Binv / x_line
        row_red = (e_ij @ Binv) / line.x          # shape (len(mask),)

        # Expand back to full bus dimension
        for b_full, b_red in bus_to_red.items():
            PTDF[k, b_full] = row_red[b_red]
        # slack column stays 0 (reference)

    return PTDF


# ---------------------------------------------------------------------------
# LODF matrix
# ---------------------------------------------------------------------------

def _compute_lodf_matrix(state: PowerGridState, PTDF: np.ndarray) -> np.ndarray:
    """
    Compute the Line Outage Distribution Factor (LODF) matrix.

    ``LODF[k, l]`` is the fraction of line l's pre-contingency flow that
    redistributes onto line k when line l is tripped::

        post-contingency flow_k = f_k_pre + LODF[k, l] * f_l_pre

    DC-approximation formula::

        LODF[k, l] = (PTDF[k, i_l] - PTDF[k, j_l])
                     / (1 - (PTDF[l, i_l] - PTDF[l, j_l]))

    where ``i_l``, ``j_l`` are the from/to buses of line ``l``.
    By definition ``LODF[l, l] = -1`` (the tripped line carries no flow).

    Parameters
    ----------
    state : PowerGridState
    PTDF  : np.ndarray, shape (n_lines, n_buses)
        Pre-computed PTDF matrix from :func:`_compute_ptdf_matrix`.

    Returns
    -------
    np.ndarray, shape (n_lines, n_lines)
    """
    n_lin = len(state.lines)
    LODF  = np.zeros((n_lin, n_lin))

    bus_idx = _bus_id_to_index(state)

    for l_idx, line_l in enumerate(state.lines):
        if not line_l.is_online or abs(getattr(line_l, 'x', 0.0)) < 1e-10:
            continue
        i_l, j_l = bus_idx[int(line_l.from_bus)], bus_idx[int(line_l.to_bus)]

        # Self-sensitivity: PTDF of line l w.r.t. its own from-to power shift
        diag  = PTDF[l_idx, i_l] - PTDF[l_idx, j_l]
        denom = 1.0 - diag

        # Radial / islanding line — skip to avoid divide-by-zero
        if abs(denom) < 1e-8:
            LODF[l_idx, l_idx] = -1.0
            continue

        for k in range(n_lin):
            LODF[k, l_idx] = -1.0 if k == l_idx else (
                (PTDF[k, i_l] - PTDF[k, j_l]) / denom
            )

    return LODF


# ---------------------------------------------------------------------------
# Corrective OPF  (DC-linearised Security-Constrained OPF)
# ---------------------------------------------------------------------------

def _corrective_opf(
    state: PowerGridState,
    pf_result,
    security_result,
    contingencies: list,
    emergency_rating_factor: float = 1.05,
) -> Tuple[bool, Optional[PowerGridState]]:
    """
    DC-linearised Security-Constrained corrective OPF (SCOPF).

    Minimises ``||ΔP||₁`` (sum of absolute generator MW changes) subject to:

    * **Base-case** thermal limits on every line (normal rating):

        ``|f_k_base  + PTDF[k, gen_buses] @ ΔP|  ≤  rate_k``

    * **N-1 post-contingency** thermal limits for every evaluated contingency
      (emergency rating = ``emergency_rating_factor × rate_k``):

        ``|f_k_c  + PTDF_c[k, gen_buses] @ ΔP|  ≤  rate_k × factor``

      where ``PTDF_c`` is the contingency-network PTDF derived from the base
      PTDF via LODF correction for **line-outage** contingencies::

          PTDF_c[k, :] = PTDF[k, :] + LODF[k, l] * PTDF[l, :]

      and equals the base PTDF for generator-outage or unknown contingencies.

    * Generator active-power headroom:

        ``p_min_i  ≤  p_gen_i + ΔP_i  ≤  p_max_i``

    * Global power balance:  ``Σ ΔP_i = 0``

    The LP is solved by **cvxpy** (CLARABEL → OSQP → ECOS → SCS).  If cvxpy
    is unavailable or the problem is infeasible, ``(False, None)`` is returned
    so the caller can fall back to :func:`_attempt_remedial_dispatch`.

    Parameters
    ----------
    state : PowerGridState
        Current operating state — AC-PF converged but N-1 insecure.
    pf_result : PowerFlowResult
        Base-case AC result; provides the starting line flows used as
        the linearisation point.
    security_result : SecurityAssessmentResult
        N-1 assessment; provides post-contingency flows for each scenario.
    contingencies : list[N1Contingency]
        Full contingency list — needed to map contingency id → outaged line index
        for the LODF correction.
    emergency_rating_factor : float
        Post-contingency thermal rating multiplier (default 1.05 = 105 %).

    Returns
    -------
    (success : bool, new_state : PowerGridState | None)
        *new_state* has the corrected generator dispatches applied;
        ``None`` on failure.
    """
    from models import ContingencyType

    n_lin = len(state.lines)

    # ------------------------------------------------------------------ #
    # 1. Online generator data                                            #
    # ------------------------------------------------------------------ #
    online_idx = [i for i, g in enumerate(state.generators) if g.is_online]
    if not online_idx:
        return False, None

    p_gen   = np.array([state.generators[i].p_gen for i in online_idx])
    p_min   = np.array([state.generators[i].p_min for i in online_idx])
    p_max   = np.array([state.generators[i].p_max for i in online_idx])
    bus_idx = _bus_id_to_index(state)
    gen_bus = [bus_idx[int(state.generators[i].bus_id)] for i in online_idx]
    n_g     = len(online_idx)

    dP_lo = p_min - p_gen   # maximum reduction (≤ 0)
    dP_hi = p_max - p_gen   # maximum increase  (≥ 0)

    # ------------------------------------------------------------------ #
    # 2. Line ratings and base-case flows                                 #
    # ------------------------------------------------------------------ #
    ratings    = np.array([getattr(ln, 'rate_a', 0.0) for ln in state.lines])
    # NOTE: In this repo, PowerFlowResult.line_flows are stored in MW
    # (taken from PYPOWER's branch PF column). Keep all quantities in MW.
    base_flows = (
        np.asarray(pf_result.line_flows, dtype=float)
        if pf_result.line_flows is not None
        else np.zeros(n_lin)
    )

    # ------------------------------------------------------------------ #
    # 3. PTDF and LODF matrices                                           #
    # ------------------------------------------------------------------ #
    PTDF   = _compute_ptdf_matrix(state)          # (n_lin, n_bus)
    LODF   = _compute_lodf_matrix(state, PTDF)    # (n_lin, n_lin)
    PTDF_g = PTDF[:, gen_bus]                     # (n_lin, n_g)

    # ------------------------------------------------------------------ #
    # 4. Map contingency id → outaged line index (for line outages only)  #
    # ------------------------------------------------------------------ #
    cid_to_lidx: dict = {}
    for cont in contingencies:
        if getattr(cont, 'contingency_type', None) == ContingencyType.LINE_OUTAGE:
            for lidx, ln in enumerate(state.lines):
                if ln.id == cont.component_id:
                    cid_to_lidx[cont.id] = lidx
                    break

    # ------------------------------------------------------------------ #
    # 5. Build constraint matrix  A @ ΔP ≤ b                             #
    # ------------------------------------------------------------------ #
    A_list: List[np.ndarray] = []
    b_list: List[float]      = []

    def _bilateral(row: np.ndarray, flow: float, limit: float) -> None:
        """Append both inequality rows for |flow + row @ ΔP| ≤ limit."""
        A_list.append(row)
        b_list.append(limit - flow)
        A_list.append(-row)
        b_list.append(limit + flow)

    # --- 5a. Base-case thermal constraints (normal rating) ---------------
    for k in range(n_lin):
        if ratings[k] <= 0:
            continue
        _bilateral(PTDF_g[k], float(base_flows[k]), float(ratings[k]))

    # --- 5b. N-1 post-contingency constraints (emergency rating) ---------
    cont_results = getattr(security_result, 'contingency_results', {}) or {}
    for cid, pf_c in cont_results.items():
        if pf_c is None:
            continue
        c_flows_raw = getattr(pf_c, 'line_flows', None)
        if c_flows_raw is None:
            continue
        # line_flows are MW in this codebase
        c_flows = np.asarray(c_flows_raw, dtype=float)
        nc      = len(c_flows)

        # Contingency-network PTDF: apply LODF correction for line outages
        l_out = cid_to_lidx.get(cid)
        if l_out is not None:
            # PTDF_c[k, :] = PTDF[k, :] + LODF[k, l_out] * PTDF[l_out, :]
            LODF_col  = LODF[:, l_out].reshape(-1, 1)          # (n_lin, 1)
            PTDF_c_g  = PTDF_g + LODF_col * PTDF_g[l_out, :]  # (n_lin, n_g)
        else:
            # Generator outage or unknown type → use base-case PTDF
            PTDF_c_g = PTDF_g

        emerg_lim = ratings * emergency_rating_factor
        for k in range(min(n_lin, nc)):
            if ratings[k] <= 0:
                continue
            _bilateral(PTDF_c_g[k],
                       float(c_flows[k]),
                       float(emerg_lim[k]))

    if not A_list:
        return False, None

    A = np.vstack(A_list)   # (n_constraints, n_g)
    b = np.array(b_list)    # (n_constraints,)

    # ------------------------------------------------------------------ #
    # 6. Solve LP via cvxpy                                               #
    # ------------------------------------------------------------------ #
    try:
        import cvxpy as cp

        dP   = cp.Variable(n_g)
        obj  = cp.Minimize(cp.norm1(dP))
        cons = [
            A @ dP <= b,
            dP >= dP_lo,
            dP <= dP_hi,
            cp.sum(dP) == 0,
        ]
        prob = cp.Problem(obj, cons)

        solved = False
        for solver in [cp.CLARABEL, cp.OSQP, cp.ECOS, cp.SCS]:
            try:
                prob.solve(solver=solver, warm_start=True)
                status = prob.status or ''
                if dP.value is not None and 'infeasible' not in status.lower():
                    solved = True
                    break
            except Exception:
                continue

        if not solved or dP.value is None:
            return False, None

        delta = np.array(dP.value).ravel()

    except ImportError:
        # cvxpy not available — caller falls back to greedy remedial dispatch
        return False, None

    # ------------------------------------------------------------------ #
    # 7. Apply corrected dispatch                                         #
    # ------------------------------------------------------------------ #
    new_state = copy.deepcopy(state)
    for li, gi in enumerate(online_idx):
        raw = float(p_gen[li] + delta[li])
        new_state.generators[gi].p_gen = float(
            np.clip(raw, state.generators[gi].p_min, state.generators[gi].p_max)
        )

    return True, new_state


# ---------------------------------------------------------------------------
# Contingency analyzer
# ---------------------------------------------------------------------------

def _analyze_and_log_contingency(
    state: PowerGridState,
    security_result,
    out_path: str = "results/contingency_log.json",
) -> dict:
    """
    Analyse a SecurityAssessmentResult, log failing contingencies with:
      - overloaded lines (flow, rating, % overload)
      - top generator injection sensitivities via PTDF

    The JSON log is written to *out_path* and the dict is returned so callers
    can inspect it without re-reading the file.

    Parameters
    ----------
    state : PowerGridState
        Current operating state (used to build PTDF and label lines/gens).
    security_result : SecurityAssessmentResult
        Returned by simulator.evaluate().
    out_path : str
        Destination path for the JSON log.

    Returns
    -------
    dict  {'timestamp': float, 'failures': [ContingencyFailureEntry, ...]}
    """
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)

    PTDF = _compute_ptdf_matrix(state)
    log = {'timestamp': time.time(), 'failures': []}

    contingency_results = getattr(security_result, 'contingency_results', {}) or {}

    for cid, pf_res in contingency_results.items():
        if pf_res is None:
            continue
        n_ol  = getattr(pf_res, 'num_line_overloads', 0)
        n_vv  = getattr(pf_res, 'num_voltage_violations', 0)
        if n_ol == 0 and n_vv == 0:
            continue

        # ---- overloaded lines ------------------------------------------------
        line_flows   = getattr(pf_res, 'line_flows', None)
        overloads    = []
        worst_lidx   = None
        worst_ratio  = 0.0

        if line_flows is not None:
            for lidx, lf in enumerate(line_flows):
                if lidx >= len(state.lines):
                    break
                rate = getattr(state.lines[lidx], 'rate_a', 0.0)
                if rate <= 0.0:
                    continue
                lf_mw = float(abs(lf))  # line_flows are stored in MW
                ratio = lf_mw / float(rate)
                if ratio > 1.0:
                    overloads.append({
                        'line_idx': lidx,
                        'from_bus': state.lines[lidx].from_bus,
                        'to_bus':   state.lines[lidx].to_bus,
                        'flow_mw':  round(lf_mw, 2),
                        'rate_mw':  float(rate),
                        'overload_pct': round((ratio - 1.0) * 100.0, 2),
                    })
                    if ratio > worst_ratio:
                        worst_ratio = ratio
                        worst_lidx  = lidx

        # ---- generator PTDF sensitivities on the worst overloaded line ------
        contrib = []
        if worst_lidx is not None:
            ptdf_row = PTDF[worst_lidx, :]
            for g in state.generators:
                if not g.is_online:
                    continue
                sens = float(ptdf_row[g.bus_id])
                contrib.append({
                    'gen_id':      g.id,
                    'bus_id':      g.bus_id,
                    'p_gen_mw':    g.p_gen,
                    'ptdf':        round(sens, 6),
                    'abs_ptdf':    round(abs(sens), 6),
                })
            contrib.sort(key=lambda x: x['abs_ptdf'], reverse=True)

        # ---- voltage violations -----------------------------------------------
        v_mags = getattr(pf_res, 'voltage_magnitudes', None)
        v_viols = []
        if v_mags is not None:
            for bidx, vm in enumerate(v_mags):
                if bidx >= len(state.buses):
                    break
                b = state.buses[bidx]
                if vm < b.v_min or vm > b.v_max:
                    v_viols.append({
                        'bus_id':    b.id,
                        'v_mag_pu':  round(float(vm), 5),
                        'v_min_pu':  b.v_min,
                        'v_max_pu':  b.v_max,
                    })

        log['failures'].append({
            'contingency_id':           cid,
            'num_line_overloads':       int(n_ol),
            'num_voltage_violations':   int(n_vv),
            'overloaded_lines':         overloads,
            'voltage_violations':       v_viols,
            'top10_gen_sensitivities':  contrib[:10],
        })

    with open(out_path, 'w') as f:
        json.dump(log, f, indent=2)

    return log


# ---------------------------------------------------------------------------
# PTDF-based remedial dispatch
# ---------------------------------------------------------------------------

def _attempt_remedial_dispatch(
    state: PowerGridState,
    security_result,
    max_gen_shift_frac: float = 0.15,
    max_remedial_rounds: int = 3,
) -> tuple:
    """
    Attempt to relieve N-1 overloads via a PTDF-based corrective redispatch.

    Strategy
    --------
    1.  Identify the top-N overloaded (line, contingency) pairs.
    2.  For each pair build a linearised constraint:
            PTDF[line, gen_buses] @ ΔP ≤ (rate - flow_in_contingency)
        i.e. the injection change must reduce the overloaded flow to within
        thermal rating.
    3.  Solve an LP (via cvxpy if available, otherwise a greedy heuristic)
        that minimises ||ΔP||₁ subject to:
            - all overload constraints
            - generator P headroom  [p_min - p_gen, p_max - p_gen]
            - power balance  sum(ΔP) = 0
    4.  Apply the solution, return (True, new_state) on success.

    Parameters
    ----------
    state : PowerGridState
        Current base-case state whose N-1 failed.
    security_result : SecurityAssessmentResult
    max_gen_shift_frac : float
        Maximum fraction of (p_max - p_min) that any single generator may be
        shifted in one remedial call (greedy fallback only).
    max_remedial_rounds : int
        Number of greedy correction rounds when cvxpy is unavailable.

    Returns
    -------
    (success: bool, new_state: PowerGridState | None)
    """
    # ------------------------------------------------------------------
    # 1. Collect overloaded-line constraints from ALL failing contingencies
    # ------------------------------------------------------------------
    PTDF = _compute_ptdf_matrix(state) 
    contingency_results = getattr(security_result, 'contingency_results', {}) or {}
    overload_rows  = []   # PTDF row vectors for overloaded lines
    overload_slack = []   # allowed flow change (MW), = rate_MW - |current_flow_MW|

    for cid, pf_res in contingency_results.items():
        if pf_res is None:
            continue
        line_flows = getattr(pf_res, 'line_flows', None)
        if line_flows is None:
            continue
        for lidx, lf in enumerate(line_flows):
            if lidx >= len(state.lines):
                break
            rate = getattr(state.lines[lidx], 'rate_a', 0.0)
            lf_mw = float(abs(lf))  # line_flows are stored in MW
            if rate <= 0.0 or lf_mw <= rate:
                continue
            # Build a signed constraint (all quantities in MW):
            #   sign(lf) * PTDF[line, gen_buses] @ ΔP_MW ≤ rate_MW - |lf_MW|
            # This follows from: Δflow_MW = PTDF @ Δinjection_MW
            sign = 1.0 if lf >= 0 else -1.0
            overload_rows.append(sign * PTDF[lidx, :])
            overload_slack.append(rate - lf_mw)   # ≤ 0 currently; both in MW

    if not overload_rows:
        # Nothing to fix (voltage-only violations cannot be handled here)
        return False, None

    # ------------------------------------------------------------------
    # 2. Generator index map and headroom
    # ------------------------------------------------------------------
    online_idx  = [i for i, g in enumerate(state.generators) if g.is_online]
    if not online_idx:
        return False, None

    p_gen = np.array([state.generators[i].p_gen for i in online_idx])
    p_min = np.array([state.generators[i].p_min for i in online_idx])
    p_max = np.array([state.generators[i].p_max for i in online_idx])
    bus_idx = _bus_id_to_index(state)
    gen_bus = [bus_idx[int(state.generators[i].bus_id)] for i in online_idx]
    n_g = len(online_idx)

    # Sub-select PTDF columns for online generator buses
    A = np.vstack(overload_rows)[:, gen_bus]   # shape (n_constraints, n_g)
    b = np.array(overload_slack)                # shape (n_constraints,)

    dP_lo = p_min - p_gen                      # headroom down (≤ 0)
    dP_hi = p_max - p_gen                      # headroom up   (≥ 0)

    # ------------------------------------------------------------------
    # 3a. LP via cvxpy
    # ------------------------------------------------------------------
    try:
        import cvxpy as cp

        dP  = cp.Variable(n_g)
        obj = cp.Minimize(cp.norm1(dP))
        cons = [
            A @ dP <= b,
            dP >= dP_lo,
            dP <= dP_hi,
            cp.sum(dP) == 0,          # global power balance
        ]
        prob = cp.Problem(obj, cons)

        # Try a sequence of solvers
        solved = False
        for solver in [cp.CLARABEL, cp.OSQP, cp.ECOS, cp.SCS]:
            try:
                prob.solve(solver=solver, warm_start=True)
                if dP.value is not None and prob.status in ('optimal', 'optimal_inaccurate'):
                    solved = True
                    break
            except Exception:
                continue

        if not solved or dP.value is None:
            raise RuntimeError("cvxpy could not find a feasible solution")

        delta = np.array(dP.value).ravel()

    # ------------------------------------------------------------------
    # 3b. Greedy heuristic fallback (no cvxpy)
    # ------------------------------------------------------------------
    except Exception:
        delta = np.zeros(n_g)

        for _round in range(max_remedial_rounds):
            residual = b - A @ delta          # positive → constraint met
            if np.all(residual >= -1e-6):
                break

            # Pick the most violated constraint
            worst_c = int(np.argmin(residual))
            a_row   = A[worst_c, :]

            # For each generator, compute the maximum feasible single-step move
            # that reduces the overload (move in the direction -sign(a_row[i]))
            max_shift = max_gen_shift_frac * (p_max - p_min)
            best_relief, best_i, best_dP_i = 0.0, -1, 0.0

            for gi in range(n_g):
                if abs(a_row[gi]) < 1e-8:
                    continue
                # Direction that reduces flow on this constraint
                move_dir = -np.sign(a_row[gi])
                if move_dir > 0:
                    step = min(dP_hi[gi] - delta[gi], max_shift[gi])
                else:
                    step = max(dP_lo[gi] - delta[gi], -max_shift[gi])

                step = move_dir * abs(step)
                relief = -a_row[gi] * step    # positive = relief

                if relief > best_relief:
                    best_relief = relief
                    best_i      = gi
                    best_dP_i   = step

            if best_i < 0:
                break   # no generator can help

            delta[best_i] += best_dP_i
            # Re-balance: compensate with remaining generators proportionally
            others = [gi for gi in range(n_g) if gi != best_i]
            if others:
                comp = -best_dP_i / len(others)
                for gi in others:
                    clamped = np.clip(delta[gi] + comp,
                                      dP_lo[gi], dP_hi[gi])
                    delta[gi] = clamped

    # ------------------------------------------------------------------
    # 4. Apply delta and return
    # ------------------------------------------------------------------
    new_state = copy.deepcopy(state)
    for list_idx, gen_idx in enumerate(online_idx):
        new_p = float(p_gen[list_idx] + delta[list_idx])
        new_state.generators[gen_idx].p_gen = float(
            np.clip(new_p,
                    state.generators[gen_idx].p_min,
                    state.generators[gen_idx].p_max)
        )

    return True, new_state


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class BaseFinderConfig:
    """Configuration for the deterministic base-point finder."""

    # ---- sampling -----------------------------------------------------------
    n_candidates: int = 50000
    """Total number of candidate vectors to try (LHS + random fallback)."""

    lhs_fraction: float = 0.7
    """Fraction of candidates generated with Latin-Hypercube Sampling; the
    rest use plain uniform random sampling for diversity."""

    max_ac_evaluations: int = 50000
    """Maximum number of AC power-flow + N-1 evaluations (expensive calls).
    Pre-filter with DC reduces the number that reach this stage."""

    random_seed: int = 42

    # ---- voltage perturbation range (p.u.) ---------------------------------
    v_delta: float = 0.01
    """Uniform half-width for voltage magnitude perturbation around the
    initial value of each controlled bus."""

    # ---- generator headroom fraction used in sampling ----------------------
    gen_p_min_fraction: float = 0
    """Minimum dispatch as a fraction of p_max when the initial p_min is 0."""

    gen_p_max_fraction: float = 0.9
    """Maximum dispatch as a fraction of p_max."""

    # ---- DC feasibility threshold ------------------------------------------
    dc_loading_threshold: float = 0.9
    """Reject a candidate if any line DC-flow exceeds this fraction of its
    thermal rating (rate_a).  Conservative to account for AC vs DC
    differences."""

    # ---- corrective OPF (SCOPF) ---------------------------------------------
    emergency_rating_factor: float = 1.25
    """Post-contingency thermal rating multiplier used in the corrective OPF.
    E.g. 1.05 allows 105 % of the normal rating in emergency operation."""

    # ---- power balance tolerance (MW) --------------------------------------
    balance_tol: float = 1.0

    # ---- output -------------------------------------------------------------
    verbose: bool = True


@dataclass
class BaseFinderResult:
    """Returned by :func:`find_feasible_base_state`."""

    success: bool
    base_state: Optional[PowerGridState]
    n_dc_passed: int = 0
    n_ac_evaluated: int = 0
    n_iterations: int = 0
    elapsed_sec: float = 0.0
    message: str = ""


# ---------------------------------------------------------------------------
# Decision-variable bounds
# ---------------------------------------------------------------------------

def _build_bounds(
    state: PowerGridState,
    cfg: BaseFinderConfig,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Build lower/upper bound arrays and param_names for the controllable
    variables.

    Decision variables (loads are FIXED):
      - P_gen  for each online generator
      - Q_gen  for each online generator  (within Q_min/Q_max)
      - P_out  for each renewable source  (0 … p_max_available)
      - P_net  for each storage unit      (−p_charge_max … p_discharge_max)
      - V_mag  for each SLACK/PV bus      (v_min … v_max, clipped to ±v_delta)

    Returns
    -------
    lb, ub : ndarray of shape (n_params,)
    param_names : list of str (same length)
    """
    lb_list: List[float] = []
    ub_list: List[float] = []
    names: List[str] = []

    # ------------------------------------------------------------------ #
    # The order here MUST match PowerGridState.to_vector() / from_vector() #
    # ------------------------------------------------------------------ #

    # 1) All P_gen (online: sample within [p_min, p_max]; offline: fixed at 0)
    for g in state.generators:
        if not g.is_online:
            lb_list.append(0.0)
            ub_list.append(0.0)
        else:
            p_lo = g.p_min if g.p_min > 0 else cfg.gen_p_min_fraction * g.p_max
            p_hi = min(g.p_max, cfg.gen_p_max_fraction * g.p_max)
            lb_list.append(p_lo)
            ub_list.append(max(p_lo, p_hi))
        names.append(f"p_gen_{g.id}")

    # 2) All Q_gen
    for g in state.generators:
        if not g.is_online:
            print("Generator is offline, fixing Q_gen to 0")
            lb_list.append(0.0)
            ub_list.append(0.0)
        else:
            lb_list.append(g.q_min)
            ub_list.append(g.q_max)
        names.append(f"q_gen_{g.id}")

    # 3) All P_load — FIXED at current values
    for l in state.loads:
        margin = SystemConfig().boundary_generator.boundary_margin * l.p_load
        lb_list.append(max(0,l.p_load - margin))
        ub_list.append(l.p_load+margin)
        names.append(f"p_load_{l.id}")

    # 4) All Q_load — FIXED at current values
    for l in state.loads:
        lb_list.append(l.q_load)
        ub_list.append(l.q_load)
        names.append(f"q_load_{l.id}")

    # 5) All P_renewable (0 … current output as available cap)
    for r in state.renewables:
        # Allow renewables to vary between 0 and their available capacity
        lb_list.append(0.0)
        ub_list.append(getattr(r, 'p_max', max(r.p_output, 0.0)))
        names.append(f"p_ren_{r.id}")

    # 6) All Q_renewable (0 … current output as available cap)
    for r in state.renewables:
        # Allow renewables to vary between 0 and their available capacity
        lb_list.append(0.0)
        ub_list.append(getattr(r, 'p_max', max(r.p_output, 0.0)))
        names.append(f"p_ren_{r.id}")

    # # 6) All P_storage (−p_charge_max … p_discharge_max)
    # for s in state.storages:
    #     # Compute instantaneous storage headroom from SOC and nameplate p_max.
    #     # Assume a 1-hour snapshot when converting SOC (MWh) → MW.
    #     p_max = getattr(s, 'p_max', max(getattr(s, 'p_discharge', 0.0), getattr(s, 'p_charge', 0.0)))
    #     soc = getattr(s, 'soc', 0.5)
    #     energy = getattr(s, 'energy_capacity', 0.0)
    #     dt = 1.0

    #     p_disch = min(p_max, max(0.0, soc * energy / dt))
    #     p_chr = min(p_max, max(0.0, (1.0 - soc) * energy / dt))

    #     # net power = discharge - charge → bounds are [-p_chr, p_disch]
    #     lb_list.append(-p_chr)
    #     ub_list.append(p_disch)
    #     names.append(f"p_stor_{s.id}")

    # # 7) Controlled bus voltage magnitudes (SLACK and PV, same bus order)
    # for b in state.buses:
    #     if b.bus_type not in (BusType.SLACK, BusType.PV):
    #         continue
    #     v_lo = max(b.v_min, b.v_magnitude - cfg.v_delta)
    #     v_hi = min(b.v_max, b.v_magnitude + cfg.v_delta)
    #     #v_lo = b.v_magnitude
    #     #v_hi = b.v_magnitude
    #     lb_list.append(v_lo)
    #     ub_list.append(v_hi)
    #     names.append(f"v_bus_{b.id}")

    return np.array(lb_list), np.array(ub_list), names


# ---------------------------------------------------------------------------
# Latin-Hypercube Sampling
# ---------------------------------------------------------------------------

def _lhs_samples(n: int, lb: np.ndarray, ub: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return n samples in [lb, ub] using Latin-Hypercube Sampling."""
    d = len(lb)
    # Build LHS in [0, 1]^d
    samples = np.zeros((n, d))
    for j in range(d):
        perm = rng.permutation(n)
        u = (perm + rng.random(n)) / n          # stratum midpoint + jitter
        samples[:, j] = u
    return lb + samples * (ub - lb)


def _uniform_samples(n: int, lb: np.ndarray, ub: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return lb + rng.random((n, len(lb))) * (ub - lb)


# ---------------------------------------------------------------------------
# DC feasibility filter
# ---------------------------------------------------------------------------

def _dc_feasible(
    vec: np.ndarray,
    template: PowerGridState,
    threshold: float,
) -> bool:
    """
    Apply DC power-flow to `vec` (reconstructed from `template`) and return
    True if every line loading is below `threshold`.
    """
    state = copy.deepcopy(template)
    state.from_vector_base(vec)

    bus_idx = _bus_id_to_index(state)

    n = len(state.buses)
    B = np.zeros((n, n))
    for line in state.lines:
        if not line.is_online or abs(getattr(line, 'x', 0.0)) < 1e-10:
            continue
        i, j = bus_idx[int(line.from_bus)], bus_idx[int(line.to_bus)]
        b_ij = 1.0 / line.x
        B[i, j] -= b_ij
        B[j, i] -= b_ij
        B[i, i] += b_ij
        B[j, j] += b_ij

    P_inj = np.zeros(n)
    for g in state.generators:
        if g.is_online:
            P_inj[bus_idx[int(g.bus_id)]] += g.p_gen
    for r in state.renewables:
        P_inj[bus_idx[int(r.bus_id)]] += r.p_output
    for s in state.storages:
        P_inj[bus_idx[int(s.bus_id)]] += s.get_net_power()
    for l in state.loads:
        P_inj[bus_idx[int(l.bus_id)]] -= l.p_load

    # Identify slack bus index
    slack_id = next(
        (b.id for b in state.buses if b.bus_type == BusType.SLACK),
        state.buses[0].id if state.buses else 0,
    )
    slack = bus_idx[int(slack_id)] if state.buses else 0
    mask = [i for i in range(n) if i != slack]
    if not mask:
        return True

    try:
        B_red = B[np.ix_(mask, mask)]
        theta_red = np.linalg.solve(
            B_red + 1e-6 * np.eye(len(mask)), P_inj[mask]
        )
    except np.linalg.LinAlgError:
        return False

    theta = np.zeros(n)
    for k, idx in enumerate(mask):
        theta[idx] = theta_red[k]

    for line in state.lines:
        if not line.is_online:
            continue
        rate = getattr(line, 'rate_a', 0.0)
        if rate <= 0:
            continue
        i, j = bus_idx[int(line.from_bus)], bus_idx[int(line.to_bus)]
        x = getattr(line, 'x', None)
        if not x or abs(x) < 1e-10:
            continue
        flow = (theta[i] - theta[j]) / x
        if abs(flow) / rate > threshold:
            return False
    return True


# ---------------------------------------------------------------------------
# Power-balance enforcement (proportional redispatch)
# ---------------------------------------------------------------------------

def _enforce_power_balance(state: PowerGridState, tol: float = 1.0) -> None:
    """Proportionally redispatch generators to close active-power imbalance."""
    total_gen = state.get_total_generation()
    total_load = state.get_total_load()
    total_ren = state.get_total_renewable()
    storage_net = sum(s.get_net_power() for s in state.storages)

    # imbalance = (total_gen + total_ren + storage_net) - total_load
    # if abs(imbalance) <= tol:
    #     return

    # online_gens = [g for g in state.generators if g.is_online]
    # if not online_gens:
    #     return

    # if imbalance > 0:          # too much generation → reduce
    #     headroom = [g.p_gen - g.p_min for g in online_gens]
    #     total_h = sum(headroom)
    #     if total_h <= 0:
    #         return
    #     for g, h in zip(online_gens, headroom):
    #         g.p_gen = max(g.p_min, g.p_gen - (h / total_h) * imbalance)
    # else:                       # too little generation → increase
    #     headroom = [g.p_max - g.p_gen for g in online_gens]
    #     total_h = sum(headroom)
    #     if total_h <= 0:
    #         return
    #     for g, h in zip(online_gens, headroom):
    #         g.p_gen = min(g.p_max, g.p_gen + (h / total_h) * (-imbalance))

    # imbalance = (total_gen + total_ren + storage_net) - total_load
    # if abs(imbalance) <= tol:
    #     return
    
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
        q_frac.append(gen.q_gen / q_supply) if q_supply >0 else q_frac.append(1/len(state.generators))
    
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


# ---------------------------------------------------------------------------
# Main finder function
# ---------------------------------------------------------------------------

def find_feasible_base_state(
    simulator,               # PowerGridSimulatorPYPOWER (or compatible)
    initial_state: PowerGridState,
    cfg: Optional[BaseFinderConfig] = None,
) -> BaseFinderResult:
    """
    Search for a feasible base operating state by:

    1. Building controllable-variable bounds (loads fixed).
    2. Generating candidate vectors via LHS + uniform random sampling.
    3. Filtering with a fast DC power-flow feasibility check.
    4. Running full AC-PF + N-1 security on DC-passing candidates.
    5. If a candidate is AC-converged but N-1 insecure:

       a. Run a DC-linearised **corrective OPF** (SCOPF) via
          :func:`_corrective_opf` — minimises ``||ΔP||₁`` subject to
          base-case and post-contingency thermal limits simultaneously
          (all contingencies, PTDF + LODF linearisation).
       b. Fall back to greedy PTDF remedial dispatch
          (:func:`_attempt_remedial_dispatch`) if cvxpy is unavailable
          or the corrective OPF is infeasible.

    6. Re-evaluate the corrected state; accept if AC-converged and N-1 secure.

    Parameters
    ----------
    simulator :
        An object with an ``evaluate(state) -> (objective, pf_result, security_result)``
        method (e.g. :class:`PowerGridSimulatorPYPOWER`).  The simulator's
        ``.contingencies`` attribute (if present) is used by the corrective OPF.
    initial_state :
        Template :class:`PowerGridState`.  Loads and topology are taken from
        this object and held fixed throughout the search.
    cfg :
        Finder configuration.  ``None`` uses default values.

    Returns
    -------
    BaseFinderResult
    """
    
    if cfg is None:
        cfg = BaseFinderConfig()

    # Contingency list — required by the corrective OPF for LODF line mapping
    contingencies = list(getattr(simulator, 'contingencies', None) or [])

    rng = np.random.default_rng(cfg.random_seed)
    t0  = time.time()

    lb, ub, param_names = _build_bounds(initial_state, cfg)
    n_free = int(np.sum(ub > lb))          # number of truly free parameters

    if cfg.verbose:
        print("=" * 65)
        print("Deterministic Base-Point Finder")
        print(f"  Decision variables : {len(param_names)}  ({n_free} free)")
        print(f"  Candidates to try  : {cfg.n_candidates}")
        print(f"  Max AC evaluations : {cfg.max_ac_evaluations}")
        print("=" * 65)

    # ---- Step 1: Always include the initial state as first candidate ----
    init_vec = initial_state.to_vector()
    # Clip to bounds in case the initial state violates them
    init_vec = np.clip(init_vec, lb, ub)
    candidates: List[np.ndarray] = [init_vec]

    # ---- Step 2: Sample candidates ----
    n_lhs = max(1, int(cfg.lhs_fraction * (cfg.n_candidates - 1)))
    n_rnd = cfg.n_candidates - 1 - n_lhs

    lhs = _lhs_samples(n_lhs, lb, ub, rng)
    rnd = _uniform_samples(n_rnd, lb, ub, rng) if n_rnd > 0 else np.empty((0, len(lb)))

    for row in lhs:
        candidates.append(row)
    for row in rnd:
        candidates.append(row)

    # ---- Step 3 & 4: DC filter → AC + N-1 ----
    n_dc_passed = 0
    n_ac_evaluated = 0

    # Create one transient checker (MATLAB/PSAT) instead of re-creating it per-candidate.
    system_cfg = SystemConfig()
    run_transient = bool(getattr(system_cfg, "transient_stability", None) and system_cfg.transient_stability.enabled)
    transient_checker = None
    if run_transient:
        model_path = Path(system_cfg.transient_stability.matlab_model_path)
        matlab_exe = str(getattr(system_cfg.transient_stability, "matlab_executable", "matlab"))
        if not model_path.exists():
            if cfg.verbose:
                print(f"  [Transient] Disabled: model path not found: {model_path}")
            run_transient = False
        elif shutil.which(matlab_exe) is None:
            if cfg.verbose:
                print(f"  [Transient] Disabled: MATLAB executable not found on PATH: {matlab_exe}")
            run_transient = False

    if run_transient:
        transient_checker = PSATTransientStabilityChecker(
            system_cfg.transient_stability,
            result_root="base_state_results",
            verbose=system_cfg.verbose,
        )

    for i, vec in enumerate(candidates):
        # -- DC filter --
        dc_ok = _dc_feasible(vec, initial_state, cfg.dc_loading_threshold)
        if not dc_ok:
            continue
        n_dc_passed += 1

        if cfg.verbose and n_dc_passed % 10 == 0:
            print(
                f"  [DC passed: {n_dc_passed:4d} | AC evaluated: {n_ac_evaluated:3d} "
                f"| tried: {i+1:4d}/{len(candidates)}]"
            )

        # -- Reconstruct state --
        state = copy.deepcopy(initial_state)
        state.from_vector_base(vec)

        _enforce_power_balance(state, tol=cfg.balance_tol)
        x_next = state.to_vector()

        # -- AC power-flow + N-1 security --
        try:
            _, pf_result, security_result = simulator.evaluate(state)
        except Exception as exc:
            if cfg.verbose:
                print(f"  Simulator error at candidate {i}: {exc}")
            n_ac_evaluated += 1
            continue

        n_ac_evaluated += 1
        pf_conv = bool(getattr(pf_result, "converged", False))
        sec_secure = bool(getattr(security_result, "is_secure", False))
        v_viol = float(getattr(security_result, "worst_voltage_violation", 0.0))
        ol_viol = float(getattr(security_result, "worst_line_overload", 0.0))

        # Non-converged/NaN AC states are expected for many random candidates.
        # Skip them early to avoid cascading errors and meaningless corrections.
        vm = getattr(pf_result, "voltage_magnitudes", None)
        if (not pf_conv) or (vm is not None and np.isnan(np.asarray(vm, dtype=float)).any()):
            if cfg.verbose:
                print(f"  Candidate {i+1:4d}: AC-PF ✗ (non-converged or NaN state)")
            continue

        if cfg.verbose:
            conv_str = "✓" if pf_conv else "✗"
            sec_str = "✓" if sec_secure else "✗"
            print(
                f"  Candidate {i+1:4d}: AC-PF {conv_str}  N-1 {sec_str}  "
                f"V_viol={v_viol:.4f}  "
                f"OL_viol={ol_viol:.4f}"
            )
    
        # If AC converged but N-1 failed: corrective OPF → greedy fallback
        if pf_conv and not sec_secure:
            if security_result is None:
                if cfg.verbose:
                    print(f"  Candidate {i+1:4d}: security assessment unavailable, skipping correction")
                continue

            # Log the contingency details
            try:
                _analyze_and_log_contingency(state, security_result)
            except Exception as e:
                if cfg.verbose:
                    print("  Contingency analysis failed:", e)

            # ---- Step 5a: Corrective OPF (DC SCOPF via PTDF + LODF) ----------
            corrected_state = None
            if cfg.verbose:
                print("  -> Corrective OPF (SCOPF)...")
            try:
                opf_ok, corrected_state = _corrective_opf(
                    state, pf_result, security_result,
                    contingencies,
                    emergency_rating_factor=cfg.emergency_rating_factor,
                )
            except Exception as e:
                opf_ok, corrected_state = False, None
                if cfg.verbose:
                    print(f"  Corrective OPF error: {e}")

            # ---- Step 5b: Greedy PTDF fallback (no cvxpy / infeasible LP) ----
            if not opf_ok or corrected_state is None:
                if cfg.verbose:
                    print("  -> Corrective OPF failed; trying greedy remedial dispatch...")
                try:
                    opf_ok, corrected_state = _attempt_remedial_dispatch(
                        state, security_result
                    )
                except Exception as e:
                    opf_ok, corrected_state = False, None
                    if cfg.verbose:
                        print("  Greedy remedial dispatch failed:", e)

            # ---- Re-evaluate corrected state ---------------------------------
            if opf_ok and corrected_state is not None:
                _enforce_power_balance(corrected_state, tol=cfg.balance_tol)
                try:
                    _, pf2, sec2 = simulator.evaluate(corrected_state)
                except Exception as exc:
                    if cfg.verbose:
                        print(f"  Simulator error after correction: {exc}")
                    n_ac_evaluated += 1
                    continue

                n_ac_evaluated += 1
                pf2_conv = bool(getattr(pf2, "converged", False))
                sec2_secure = bool(getattr(sec2, "is_secure", False))

                # Optional transient stability screening (only meaningful if AC+N-1 passed).
                transient_passed = True
                if run_transient and pf2_conv and sec2_secure and transient_checker is not None:
                    x_corrected = corrected_state.to_vector()
                    print(x_corrected)
                    transient_outcome = transient_checker.evaluate_candidate(
                        x_next=x_corrected,
                        state_template=initial_state,
                        param_names=param_names,
                        iteration=i,
                    )
                    transient_passed = bool(transient_outcome.passed)
                    if not transient_passed:
                        sec2.is_secure = False
                        sec2_secure = False

                if cfg.verbose:
                    conv2 = "✓" if pf2_conv else "✗"
                    sec2_str = "✓" if sec2_secure else "✗"
                    extra = "" if not run_transient else (" (transient ✓)" if transient_passed else " (transient ✗)")
                    print(f"  After correction: AC-PF {conv2}  N-1 {sec2_str}{extra}")

                if pf2_conv and sec2_secure:
                    elapsed = time.time() - t0
                    if cfg.verbose:
                        print(f"\n✅  Feasible base state found after corrective OPF!")
                        print(f"   Tried {i+1} candidates, {n_dc_passed} passed DC, "
                              f"{n_ac_evaluated} AC evaluations in {elapsed:.1f}s")
                    return BaseFinderResult(
                        success=True,
                        base_state=corrected_state,
                        n_dc_passed=n_dc_passed,
                        n_ac_evaluated=n_ac_evaluated,
                        n_iterations=i + 1,
                        elapsed_sec=elapsed,
                        message="Converged and N-1 secure after corrective OPF.",
                    )

        if pf_conv and sec_secure:
            print(x_next)
            # Optional transient stability screening for a direct hit (no correction needed).
            if run_transient and transient_checker is not None:
                transient_outcome = transient_checker.evaluate_candidate(
                    x_next=x_next,
                    state_template=initial_state,
                    param_names=param_names,
                    iteration=i,
                )
                if not transient_outcome.passed:
                    security_result.is_secure = False
                    sec_secure = False
                    if cfg.verbose:
                        print("  -> Transient check failed; continuing search")

        if pf_conv and sec_secure:
            elapsed = time.time() - t0
            if cfg.verbose:
                print(f"\n✅  Feasible base state found!")
                print(f"   Tried {i+1} candidates, {n_dc_passed} passed DC, "
                      f"{n_ac_evaluated} AC evaluations in {elapsed:.1f}s")
            return BaseFinderResult(
                success=True,
                base_state=state,
                n_dc_passed=n_dc_passed,
                n_ac_evaluated=n_ac_evaluated,
                n_iterations=i + 1,
                elapsed_sec=elapsed,
                message="Converged and N-1 secure.",
            )

        if n_ac_evaluated >= cfg.max_ac_evaluations:
            break

    elapsed = time.time() - t0
    msg = (
        f"No feasible base state found after {len(candidates)} candidates "
        f"({n_dc_passed} passed DC, {n_ac_evaluated} AC evals) in {elapsed:.1f}s. "
        "Consider relaxing cfg.dc_loading_threshold, increasing n_candidates, "
        "or adjusting generator bounds."
    )
    if cfg.verbose:
        print(f"\n❌  {msg}")
    return BaseFinderResult(
        success=False,
        base_state=None,
        n_dc_passed=n_dc_passed,
        n_ac_evaluated=n_ac_evaluated,
        n_iterations=len(candidates),
        elapsed_sec=elapsed,
        message=msg,
    )


# ---------------------------------------------------------------------------
# Save / load helpers (delegates to base_state_io if available)
# ---------------------------------------------------------------------------

def save_base_state(path: str, state: PowerGridState, param_names: Optional[List[str]] = None) -> None:
    """Save *state* as a ``.npz`` file (vector representation)."""
    try:
        from base_state_io import save_base_state as _save
        _save(path, state, param_names)
    except ImportError:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, vector=state.to_vector())
    print(f"  Base state saved → {path}")


# ---------------------------------------------------------------------------
# Convenience wrapper: find + save in one call
# ---------------------------------------------------------------------------

def find_and_save_base_state(
    simulator,
    initial_state: PowerGridState,
    cfg: Optional[BaseFinderConfig] = None,
    save_path: Optional[str] = None,
) -> BaseFinderResult:
    """
    Run :func:`find_feasible_base_state` and persist the result if successful.

    Parameters
    ----------
    save_path : str, optional
        Override the path from ``cfg.save_path``.  The file is saved only
        when a feasible state is found.

    Returns
    -------
    BaseFinderResult
    """
    print("initial states:", len(initial_state.to_vector()))
    result = find_feasible_base_state(simulator, initial_state, cfg)
    if result.success and result.base_state is not None:
        path = save_path or (cfg.save_path if cfg else "./base_state_results/base_state.npz")
        param_names = generate_param_names(result.base_state)
        save_base_state(path, result.base_state, param_names)
    return result

def generate_param_names(
        state: PowerGridState
    ) -> List[str]:
    """Generate ordered names that match ``PowerGridState.to_vector()``.
    The ordering matches :meth:`PowerGridState.to_vector`:
      - P_gen for each generator
      - Q_gen for each generator
      - P_load for each load
      - Q_load for each load (kept as constant PF scaling in from_vector)
      - P_renewable (if present)
      - Q_renewable (if present)
    If you add other controllable quantities to ``to_vector()``, update this
    helper accordingly.
    """

    names: List[str] = []
    # Generators: P then Q
    for gen in state.generators:
        names.append(f"p_gen_{gen.bus_id}")
    for gen in state.generators:
        names.append(f"q_gen_{gen.bus_id}")

    # Loads: P then Q (Q stored as pf*P in the vector representation)
    for ld in state.loads:
        names.append(f"p_load_{ld.bus_id}")
    for ld in state.loads:
        names.append(f"q_load_{ld.bus_id}")

    # Renewables (if present): P then Q
    if getattr(state, 'renewables', None):
        for r in state.renewables:
            names.append(f"p_ren_{r.bus_id}")
        for r in state.renewables:
            names.append(f"q_ren_{r.bus_id}")

    return names



# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Quick standalone test using the project's main.py configuration.
    Run from workspace root::

        python deterministic_base_finder.py
    """
    import sys
    sys.path.insert(0, os.path.dirname(__file__))

    from ptdf_corridor_analysis import get_candidate_corridor_ids
    from simulator_pypower import PowerGridSimulatorPYPOWER
    from config import SystemConfig
    initial_state = create_ieee118_system()
    config = SystemConfig()
    contingencies = create_contingency_list(initial_state)

    #corridor_ids = get_candidate_corridor_ids(initial_state, n_top=7, verbose=True)

    corridor_ids = []
    if SystemConfig.grid_line == 'Horizontal':
        corridor_fr = (6,4,12,15,15,20)
        corridor_to = (7,5,13,18,23,21)

    if SystemConfig.grid_line == 'Vertical':
        corridor_fr = (5,4,3,16,24)
        corridor_to = (6,5,13,17,25)

    # Case9
    # corridor_fr = (4,7)
    # corridor_to = (5,8)

    # Case30
    # corridor_fr = (11,11,11,8,5,5,7)
    # corridor_to = (13,14,15,9,9,27,27)

    if SystemConfig.grid_line == 'Horizontal_118':
        corridor_fr = (22,29,37,46,48,48,63,59,59)
        corridor_to = (23,37,39,68,68,65,64,60,61)

    for i in range(len(corridor_fr)):
        for ln in initial_state.lines:
            if ln.from_bus == corridor_fr[i] and ln.to_bus == corridor_to[i]:
                corridor_ids.append(ln.id)
    print(corridor_ids)
    simulator = PowerGridSimulatorPYPOWER(config.simulator, contingencies, corridor_ids)
    save_dir = os.path.join(os.getcwd(), 'base_state_results')
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'base_state_118_cpf_2.npz')

    result = find_and_save_base_state(simulator, initial_state, save_path=save_path)

    if result.success:
        print(f"\nBase state located in {result.elapsed_sec:.1f}s — "
              f"saved to {save_path}")
    else:
        print("\nSearch exhausted without a feasible solution. "
              "Increase n_candidates or relax constraints.")
        sys.exit(1)
