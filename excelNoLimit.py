# -*- coding: utf-8 -*-
"""
EE6332 Project Phase 1: GP-based Gate Sizing (CVXPY + MOSEK + Discretization + Append Excel)

Uses CVXPY with MOSEK solver for continuous gate sizing.
Adds discretization analysis (nearest integer rounding).
Includes SCIPY canonicalization backend option for CVXPY.
MODIFIED: Saves results to a single Excel file across multiple script runs,
          adding/replacing sheets for each circuit processed.

- Solves for T_wall (continuous).
- Solves for Minimum Area under T_spec constraints (continuous), using T_wall sizes as minimum bounds.
- Analyzes critical path for T_wall continuous solution.
- Performs Nearest Integer Rounding and calculates discrete area/delay.
- Appends/replaces sheets in a single Excel file for each circuit run.
- Requires CVXPY, Mosek (installed/licensed), pandas, openpyxl, and xlsxwriter (optional fallback).
"""

import re
from collections import defaultdict, deque
import cvxpy as cp
import numpy as np
import math
import sys
import os
import pandas as pd
# import traceback # Keep commented unless debugging unexpected errors

# --- Constants ---
TOLERANCE = 1e-3
P_INV = 1.0
C_unit = 1.0
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0
MAX_INPUT_CAP = 50.0
MIN_GATE_SIZE = 1.0 # Global minimum size
MAX_GATE_SIZE = 64.0
SOLVER = cp.MOSEK
SOLVER_VERBOSE = False
CANON_BACKEND = cp.SCIPY_CANON_BACKEND

# --- Ensure required libraries for Excel writing are present ---
try:
    import openpyxl # Required for mode='a'
except ImportError:
    print("Error: This script requires 'openpyxl' for appending to Excel files.")
    print("Please install it: pip install openpyxl")
    sys.exit(1)
try:
    import xlsxwriter # Default engine if creating new file without openpyxl
except ImportError:
    # Allow fallback if only creating new file, but prefer openpyxl overall
    pass


# -----------------------------------------------------------------------------
# Verilog Netlist Parser (DAG Class) - Unchanged
# -----------------------------------------------------------------------------
class DAG:
    def __init__(self):
        self.graph = defaultdict(list)
        self.reverse_graph = defaultdict(list)
        self.gates = {}
        self.wire_to_gate = {}
        self.wire_fanout_gates = defaultdict(list)
        self.primary_inputs = []
        self.primary_outputs = []
        self.wire_nodes = set()
        self.pi_fanout_gates = defaultdict(list)

    def add_gate(self, gate_type, inst_name, output, inputs):
        gate_type_lower = gate_type.lower()
        if gate_type_lower in ["inverter", "not"]: gate_type_lower = "inv"
        elif gate_type_lower == "buffer": gate_type_lower = "buf"
        num_inputs = len(inputs)
        self.gates[inst_name] = {'type': gate_type_lower, 'num_inputs': num_inputs, 'output': output, 'inputs': inputs}
        self.wire_nodes.add(output); self.wire_nodes.update(inputs)
        self.wire_to_gate[output] = inst_name
        for inp_wire in inputs:
            self.wire_fanout_gates[inp_wire].append(inst_name)
            if inp_wire in self.wire_to_gate:
                source_gate_inst = self.wire_to_gate[inp_wire]
                self.graph[source_gate_inst].append(inst_name)
                self.reverse_graph[inst_name].append(source_gate_inst)
            elif inp_wire in self.primary_inputs:
                self.pi_fanout_gates[inp_wire].append(inst_name)

def parse_verilog_netlist(file_path):
    dag = DAG()
    try:
        with open(file_path, 'r') as file: lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]; content = "\n".join(lines)
    except FileNotFoundError: print(f"Error: File not found at {file_path}"); return None
    input_match = re.search(r'input\s+(.*?);', content, re.DOTALL)
    if input_match: input_str = input_match.group(1).replace('\n', '').replace(' ', ''); dag.primary_inputs = [inp.strip() for inp in input_str.split(',') if inp.strip()]; dag.wire_nodes.update(dag.primary_inputs)
    output_match = re.search(r'output\s+(.*?);', content, re.DOTALL)
    if output_match: output_str = output_match.group(1).replace('\n', '').replace(' ', ''); dag.primary_outputs = [out.strip() for out in output_str.split(',') if out.strip()]; dag.wire_nodes.update(dag.primary_outputs)
    wire_match = re.search(r'wire\s+(.*?);', content, re.DOTALL)
    if wire_match: wire_str = wire_match.group(1).replace('\n', '').replace(' ', ''); declared_wires = {w.strip() for w in wire_str.split(',') if w.strip()}; dag.wire_nodes.update(declared_wires)
    gate_pattern = re.compile(r'^\s*(\w+)\s+(\w+)\s*\((.*?)\);', re.IGNORECASE | re.MULTILINE)
    for match in gate_pattern.finditer(content):
        gate_type = match.group(1).lower(); inst_name = match.group(2)
        if gate_type in ['module', 'input', 'output', 'wire', 'endmodule']: continue
        ports_str = match.group(3).replace('\n', '').strip(); ports = [p.strip() for p in ports_str.split(',') if p.strip()]
        if not ports: continue
        output_wire = ports[0]; input_wires = ports[1:]
        if gate_type in ['inv', 'buf'] and len(ports) == 2: output_wire = ports[0]; input_wires = [ports[1]]
        elif not input_wires and gate_type not in ['inv', 'buf']: continue
        dag.add_gate(gate_type, inst_name, output_wire, input_wires)
    dag.wire_nodes.update(dag.primary_inputs); dag.wire_nodes.update(dag.primary_outputs)
    if not dag.gates: print(f"Warning: No gates parsed from {file_path}.")
    return dag

# -----------------------------------------------------------------------------
# Gate Delay and Capacitance Models - Unchanged
# -----------------------------------------------------------------------------
def get_gate_parasitic_delay(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower();
    if gate_type in ["inv", "buf"]: return 1.0 * P_INV
    elif gate_type == "nand": return num_inputs * P_INV
    elif gate_type == "nor": return num_inputs * P_INV
    elif gate_type in ["xor", "xnor"]: return 4.0 * P_INV
    elif gate_type == "and": return (num_inputs + 1) * P_INV
    elif gate_type == "or": return (num_inputs + 1) * P_INV
    else: return 1.0 * P_INV

def get_gate_logical_effort(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower();
    if num_inputs <= 0: return 1.0
    if gate_type in ["inv", "buf"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type in ["xor", "xnor"]: return 4.0
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0
    else: return 1.0

def get_gate_input_capacitance_factor(gate_type: str, num_inputs: int) -> float: return get_gate_logical_effort(gate_type, num_inputs)

# -----------------------------------------------------------------------------
# Helper Functions for Post-Optimization Analysis - Unchanged
# -----------------------------------------------------------------------------
def calculate_gate_delay(gate_name, current_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    gate_info = dag.gates.get(gate_name);
    if not gate_info: return float('inf')
    output_wire = gate_info['output']; s_g = current_sizes.get(gate_name); p_g = p_params.get(gate_name)
    if s_g is None or p_g is None or s_g <= 0: return float('inf')
    C_load_eff_rel_val = 0.0; fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fname in fanout_gate_names:
        s_fanout = current_sizes.get(fname); g_fanout_factor = cap_factors.get(fname)
        if s_fanout is not None and g_fanout_factor is not None and s_fanout > 0: C_load_eff_rel_val += g_fanout_factor * s_fanout
    if output_wire in dag.primary_outputs: C_load_eff_rel_val += C_load_fixed_rel
    if C_load_eff_rel_val < TOLERANCE * C_unit: C_load_eff_rel_val = C_unit
    gate_delay = p_g + C_load_eff_rel_val / s_g
    return gate_delay

def find_critical_path_for_twall(dag, solved_arrival_times, solved_sizes, max_delay, p_params, cap_factors, C_load_fixed_rel):
    critical_path_gates = []; critical_po_wire = None; critical_candidates = []
    if not solved_arrival_times: return []
    for po_wire in dag.primary_outputs:
        arrival_time = solved_arrival_times.get(po_wire)
        if arrival_time is not None and abs(arrival_time - max_delay) < TOLERANCE * 10: critical_candidates.append(po_wire)
    if not critical_candidates:
        max_at_found = -1.0; max_at_wire = None
        for wire, at in solved_arrival_times.items():
            if at is not None and wire not in dag.primary_inputs and at > max_at_found: max_at_found = at; max_at_wire = wire
        if max_at_wire and abs(max_at_found - max_delay) < TOLERANCE * 100: critical_po_wire = max_at_wire
        else: return []
    else: critical_po_wire = critical_candidates[0]
    current_wire = critical_po_wire; visited_gates = set(); path_depth = 0; MAX_PATH_DEPTH = len(dag.gates) + len(dag.primary_inputs)
    while current_wire is not None and current_wire not in dag.primary_inputs and path_depth < MAX_PATH_DEPTH:
        path_depth += 1; driver_gate = dag.wire_to_gate.get(current_wire)
        if driver_gate is None or driver_gate in visited_gates or driver_gate not in dag.gates: return critical_path_gates[::-1]
        visited_gates.add(driver_gate); critical_path_gates.append(driver_gate); gate_info = dag.gates[driver_gate]
        current_arrival_time = solved_arrival_times.get(current_wire)
        if current_arrival_time is None: return critical_path_gates[::-1]
        try: gate_delay = calculate_gate_delay(driver_gate, solved_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        except Exception as e: print(f"CritPath Error: {e}"); return critical_path_gates[::-1]
        if math.isinf(gate_delay): return critical_path_gates[::-1]
        latest_input_wire = None; max_input_arrival_time = -1.0; found_critical_input = False
        for input_wire in gate_info['inputs']:
            input_arrival_time = 0.0 if input_wire in dag.primary_inputs else (solved_arrival_times.get(input_wire, 0.0) or 0.0)
            if abs(current_arrival_time - (input_arrival_time + gate_delay)) < TOLERANCE:
                 if input_arrival_time >= max_input_arrival_time - TOLERANCE: latest_input_wire = input_wire; max_input_arrival_time = input_arrival_time; found_critical_input = True
        if not found_critical_input:
            latest_arrival_time_fallback = -1.0; fallback_input_wire = None
            for input_wire in gate_info['inputs']:
                input_at = 0.0 if input_wire in dag.primary_inputs else (solved_arrival_times.get(input_wire) or 0.0)
                if input_at > latest_arrival_time_fallback: latest_arrival_time_fallback = input_at; fallback_input_wire = input_wire
            if fallback_input_wire: latest_input_wire = fallback_input_wire
            else: return critical_path_gates[::-1]
        current_wire = latest_input_wire
    if current_wire in dag.primary_inputs: critical_path_gates.append(f"PI:{current_wire}")
    elif path_depth >= MAX_PATH_DEPTH: print("Warning: Crit path trace hit max depth.")
    critical_path_gates.reverse()
    return critical_path_gates

# -----------------------------------------------------------------------------
# Discretization and Analysis Functions - Unchanged
# -----------------------------------------------------------------------------
def discretize_sizes(continuous_sizes, min_size, max_size):
    discrete_sizes = {};
    if not continuous_sizes: return {}
    for name, cont_size in continuous_sizes.items():
        if cont_size is None or math.isnan(cont_size): discrete_sizes[name] = min_size; continue
        rounded_size = round(cont_size); discrete_sizes[name] = max(min_size, min(max_size, rounded_size))
    return discrete_sizes

def topological_sort(dag):
    in_degree = {name: 0 for name in dag.gates}
    for name in dag.gates: in_degree[name] = len([up for up in dag.reverse_graph.get(name, []) if up in dag.gates])
    queue = deque([name for name, degree in in_degree.items() if degree == 0]); sorted_gates = []
    while queue:
        u = queue.popleft(); sorted_gates.append(u)
        for v in dag.graph.get(u, []):
            if v in in_degree: in_degree[v] -= 1;
            if in_degree[v] == 0: queue.append(v)
    if len(sorted_gates) != len(dag.gates): print("Warning: Cycle/disconnected graph in topo sort.")
    return sorted_gates

def calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    if not discrete_sizes or not dag or not dag.gates: return 0.0, {}
    try:
        sorted_gate_names = topological_sort(dag)
        if len(sorted_gate_names) != len(dag.gates): print("Error: Topo sort incomplete."); return float('inf'), {}
    except Exception as e: print(f"Error during topo sort: {e}"); return float('inf'), {}
    arrival_times = {pi: 0.0 for pi in dag.primary_inputs}; max_circuit_delay = 0.0
    for gate_name in sorted_gate_names:
        gate_info = dag.gates.get(gate_name);
        if not gate_info: continue
        max_input_at = 0.0
        for input_wire in gate_info['inputs']: max_input_at = max(max_input_at, arrival_times.get(input_wire, 0.0))
        try:
            gate_delay = calculate_gate_delay(gate_name, discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
            if math.isinf(gate_delay): output_at = float('inf'); max_circuit_delay = float('inf'); arrival_times[gate_info['output']] = output_at; continue
            output_at = max_input_at + gate_delay; arrival_times[gate_info['output']] = output_at
            if gate_info['output'] in dag.primary_outputs: max_circuit_delay = max(max_circuit_delay, output_at)
        except Exception as e: print(f"Error calc discrete delay for {gate_name}: {e}"); arrival_times[gate_info['output']] = float('inf'); max_circuit_delay = float('inf'); continue
    for po_wire in dag.primary_outputs:
        if po_wire not in arrival_times:
             if po_wire in dag.primary_inputs: max_circuit_delay = max(max_circuit_delay, 0.0)
             else: print(f"Warning: PO {po_wire} has no calculated arrival time."); max_circuit_delay = max(max_circuit_delay, 0.0)
        else: max_circuit_delay = max(max_circuit_delay, arrival_times[po_wire])
    if math.isinf(max_circuit_delay): print("Warning: Resulting discrete circuit delay is infinite.")
    return max_circuit_delay, arrival_times

# -----------------------------------------------------------------------------
# GP Formulation Functions - Modified `setup_gp_parameters_and_constraints` - Unchanged from previous
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None, twall_sizes_map=None):
    if not dag or not dag.gates: return None
    gate_sizes = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    arrival_times_vars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in dag.wire_nodes if wire not in dag.primary_inputs}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')
    p_params = {}; cap_factors = {}
    for name, info in dag.gates.items():
        p_params[name] = get_gate_parasitic_delay(info['type'], info['num_inputs'])
        cap_factors[name] = get_gate_input_capacitance_factor(info['type'], info['num_inputs'])
    constraints = []
    # 1. Arrival time propagation
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output'];
        if output_wire not in arrival_times_vars: continue
        s_g = gate_sizes[gate_name]; p_g = p_params[gate_name]; output_at_var = arrival_times_vars[output_wire]
        load_terms = []; fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
        for fname in fanout_gate_names:
            if fname in gate_sizes: s_f = gate_sizes[fname]; g_f = cap_factors.get(fname);
            if g_f is not None: load_terms.append(g_f * s_f)
        if output_wire in dag.primary_outputs: load_terms.append(C_load_fixed_rel)
        C_load_eff_rel = cp.sum(load_terms) if load_terms else C_unit
        gate_delay = p_g + C_load_eff_rel / s_g
        has_pi_input = False; input_arrival_vars_list = []
        for iw in gate_info['inputs']:
            if iw in dag.primary_inputs: has_pi_input = True
            elif iw in arrival_times_vars: input_arrival_vars_list.append(arrival_times_vars[iw])
        if not input_arrival_vars_list: constraints.append(0 + gate_delay <= output_at_var)
        else:
             for at_in in input_arrival_vars_list: constraints.append(at_in + gate_delay <= output_at_var)
             if has_pi_input: constraints.append(0 + gate_delay <= output_at_var)
    # 2. Circuit Delay Capture
    po_added = False
    for po in dag.primary_outputs:
        if po in arrival_times_vars: constraints.append(arrival_times_vars[po] <= T_max_delay_var); po_added = True
    if not po_added and dag.primary_outputs: print("Warning: No POs driven by gates.")
    # 3. T_spec Constraint
    if T_spec_value is not None and po_added: constraints.append(T_max_delay_var <= T_spec_value)
    # 4. Gate size limits - Uses twall_sizes_map if provided
    for gate_name, s_g in gate_sizes.items():
        lower_bound = MIN_GATE_SIZE
        if twall_sizes_map:
            twall_size = twall_sizes_map.get(gate_name)
            if twall_size is not None and not math.isnan(twall_size): lower_bound = max(MIN_GATE_SIZE, twall_size)
        constraints.append(s_g >= lower_bound); constraints.append(s_g <= MAX_GATE_SIZE)
    # 5. Max Input Capacitance Constraint
    for pi in dag.primary_inputs:
        pi_loads = []; gates_dr = dag.pi_fanout_gates.get(pi, [])
        for gname in gates_dr:
            if gname in gate_sizes: s_inst = gate_sizes[gname]; g_inst = cap_factors.get(gname);
            if g_inst is not None: pi_loads.append(s_inst * g_inst)
        if pi_loads: total_pi_cap = cp.sum(pi_loads); constraints.append(total_pi_cap <= MAX_INPUT_CAP)
    if not constraints: return None
    return gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors

# -----------------------------------------------------------------------------
# Solver Function (using MOSEK + Canon Backend) - Unchanged
# -----------------------------------------------------------------------------
def solve_gp_problem(problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=None, verbose=False):
    solved_sizes = None; solved_arrival_times = None
    final_delay = None; solved_area = None; status = "Solver Error"
    try:
        problem.solve(gp=True, solver=SOLVER, verbose=verbose, canon_backend=CANON_BACKEND)
        status = problem.status
        if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            final_delay = T_max_delay_var.value
            if final_delay is None or math.isnan(final_delay): status = f"{status}_INVALID_DELAY"; return status, None, None, None, None
            temp_sizes = {name: var.value for name, var in gate_sizes.items()}
            if any(s is None or math.isnan(s) or s <= 0 for s in temp_sizes.values()): status = f"{status}_INVALID_SIZES"; solved_sizes = temp_sizes
            else: solved_sizes = temp_sizes
            solved_ats_raw = {wire: var.value for wire, var in arrival_times_vars.items()}
            solved_arrival_times = {wire: (val if val is not None and not math.isnan(val) else 0.0) for wire, val in solved_ats_raw.items()}
            for pi in dag.primary_inputs: solved_arrival_times[pi] = 0.0
            if any(at is None or math.isnan(at) for wire, at in solved_arrival_times.items() if wire not in dag.primary_inputs): status = f"{status}_NAN_ATS"
            if total_area_var is not None:
                solved_area = total_area_var.value
                if solved_area is None or math.isnan(solved_area): solved_area = None; status = f"{status}_INVALID_AREA"
            return status, final_delay, solved_area, solved_sizes, solved_arrival_times
        else: print(f"Optimization failed with status: {status}"); return status, None, None, None, None
    except cp.error.SolverError as e: print(f"CVXPY Solver Error: {e} (Check MOSEK Install/License)"); return "SolverError", None, None, None, None
    except Exception as e: print(f"Unexpected error during CVXPY solve: {e}"); return "Unexpected Solve Error", None, None, None, None

# -----------------------------------------------------------------------------
# GP Solving Wrappers - Unchanged (pass twall_sizes in main loop)
# -----------------------------------------------------------------------------
def solve_gp_for_twall(dag, C_load_fixed_rel, verbose_solver=False):
    setup_result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, twall_sizes_map=None)
    if setup_result is None: return "Setup Error", None, None, None, None, None
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors = setup_result
    objective = cp.Minimize(T_max_delay_var); problem = cp.Problem(objective, constraints)
    print(f"Solving for T_wall using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND})...")
    status, final_delay, _, solved_sizes, solved_arrival_times = solve_gp_problem(problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, verbose=verbose_solver)
    return status, final_delay, solved_sizes, solved_arrival_times, p_params, cap_factors

def solve_gp_for_min_area(dag, C_load_fixed_rel, T_spec_value, twall_sizes_for_bounds, verbose_solver=False):
    setup_result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=T_spec_value, twall_sizes_map=twall_sizes_for_bounds)
    if setup_result is None: return "Setup Error", None, None, None, None, None, None
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors = setup_result
    area_terms = [s for s in gate_sizes.values()]; total_area_var = cp.sum(area_terms)
    objective = cp.Minimize(total_area_var); problem = cp.Problem(objective, constraints)
    print(f"Solving for Min Area* (T_spec = {T_spec_value:.4f}) using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND})...")
    print(" (* Using T_wall sizes as lower bounds)")
    status, final_delay, solved_area, solved_sizes, solved_arrival_times = solve_gp_problem(problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=total_area_var, verbose=verbose_solver)
    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay is not None:
        if final_delay > T_spec_value * (1 + TOLERANCE * 10): status = f"{status}_TSPEC_VIOLATED"
    return status, solved_area, final_delay, solved_sizes, solved_arrival_times, p_params, cap_factors

# -----------------------------------------------------------------------------
# Excel Output Helper Function - Modified to take writer object
# -----------------------------------------------------------------------------
def write_circuit_results_to_excel(writer, circuit_name, circuit_results):
    """ Writes the results for a single circuit to the provided ExcelWriter object. """
    try:
        # --- T_wall Sheet ---
        twall_data = circuit_results.get('twall_summary', {})
        if twall_data:
            df_twall = pd.DataFrame({
                'Metric': ['Continuous Area', 'Continuous Delay (Twall)', 'Discrete Area (Rounded)', 'Discrete Delay (Recalculated)'],
                'Value': [ twall_data.get('cont_area'), twall_data.get('cont_delay'), twall_data.get('disc_area'), twall_data.get('disc_delay') ]
            })
            # Handle potential NaN/None before formatting
            df_twall['Value'] = df_twall['Value'].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
            twall_sheet_name = f"{circuit_name}_Twall"
            df_twall.to_excel(writer, sheet_name=twall_sheet_name, index=False)
            print(f"  T_wall summary written to sheet: {twall_sheet_name}")

        # --- Min Area Sheet ---
        min_area_list = circuit_results.get('min_area_runs', [])
        if min_area_list:
            df_min_area = pd.DataFrame(min_area_list)
            output_cols = ['Ratio', 'Target T_spec', 'Continuous Area', 'Continuous Delay', 'Discrete Area', 'Discrete Delay', 'Disc_Meets_Tspec', 'Continuous Status']
            # Ensure columns exist and format numerics
            for col in output_cols:
                if col not in df_min_area.columns: df_min_area[col] = None
            numeric_cols = ['Ratio', 'Target T_spec', 'Continuous Area', 'Continuous Delay', 'Discrete Area', 'Discrete Delay']
            for col in numeric_cols:
                 # Apply formatting carefully, handling potential errors
                 try: df_min_area[col] = df_min_area[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
                 except (TypeError, ValueError): pass # Ignore formatting errors if column isn't numeric as expected
            df_min_area = df_min_area[output_cols] # Reorder
            min_area_sheet_name = f"{circuit_name}_MinArea"
            df_min_area.to_excel(writer, sheet_name=min_area_sheet_name, index=False)
            print(f"  Min Area summary written to sheet: {min_area_sheet_name}")

    except Exception as e:
        print(f"\nError writing sheets for circuit '{circuit_name}' to Excel: {e}")
        # Optionally re-raise or log more details

# -----------------------------------------------------------------------------
# Main Execution Logic - Modified to use append mode for ExcelWriter
# -----------------------------------------------------------------------------
if __name__ == "__main__":

    # --- Get List of Netlist Files ---
    if len(sys.argv) > 1: netlist_files = sys.argv[1:]
    else:
        try: file_list_str = input("Enter comma-separated paths to Verilog netlist files: "); netlist_files = [f.strip() for f in file_list_str.split(',') if f.strip()]
        except EOFError: print("\nNo input files provided. Exiting."); sys.exit(1)
    if not netlist_files: print("No netlist files specified. Exiting."); sys.exit(1)

    # --- Define Output File & Config ---
    output_excel_file = "all_circuits_combined_results_mod_bounds.xlsx"
    fixed_output_load_rel = DEFAULT_FIXED_OUTPUT_LOAD; max_input_cap_rel = MAX_INPUT_CAP
    print(f"\n--- Processing Configuration ---"); print(f"Output File: {output_excel_file}"); print(f"Circuits: {', '.join(netlist_files)}"); print(f"PO Load: {fixed_output_load_rel:.1f}"); print(f"PI Max Cap: {max_input_cap_rel:.1f}"); print(f"Size Range: [{MIN_GATE_SIZE:.1f}, {MAX_GATE_SIZE:.1f}]"); print(f"Solver: CVXPY/{str(SOLVER)}"); print(f"Backend: {CANON_BACKEND}"); print(f"------------------------------\n")

    # --- Determine ExcelWriter Mode ---
    file_exists = os.path.exists(output_excel_file)
    excel_mode = 'a' if file_exists else 'w'
    excel_if_sheet_exists = 'replace' if file_exists else None # Only relevant for mode 'a' [8]

    print(f"Excel file '{output_excel_file}' {'exists' if file_exists else 'does not exist'}.")
    print(f"Using ExcelWriter mode: '{excel_mode}'" + (f", if_sheet_exists='{excel_if_sheet_exists}'" if file_exists else ""))

    # --- Data Structure for All Results ---
    all_circuit_run_results = {} # Store results from THIS run only

    # --- Create Excel Writer (Append Mode Aware) ---
    try:
        # Use 'with' statement for automatic closing
        # Specify engine='openpyxl' for append mode [7, 8]
        with pd.ExcelWriter(output_excel_file,
                            mode=excel_mode,
                            engine='openpyxl',
                            if_sheet_exists=excel_if_sheet_exists) as writer:

            # --- Loop Through Each Netlist File ---
            for netlist_file in netlist_files:
                print(f"\n\n===== Processing Circuit: {netlist_file} =====")
                circuit_name = os.path.splitext(os.path.basename(netlist_file))[0]
                # Initialize results structure for THIS circuit in THIS run
                current_circuit_results = {'twall_summary': {}, 'min_area_runs': []}

                # --- Parsing ---
                print(f"Parsing {netlist_file}...")
                circuit_dag = parse_verilog_netlist(netlist_file)
                if not (circuit_dag and circuit_dag.gates): print(f"Parsing failed/no gates. Skipping."); continue
                print(f"Parsed {len(circuit_dag.gates)} gates.")

                # --- T_wall Solve ---
                print(f"\n--- Running T_wall Optimization for {circuit_name} ---")
                status_twall, T_wall, sizes_twall, ats_twall, p_params_twall, cap_factors_twall = solve_gp_for_twall(circuit_dag, fixed_output_load_rel, verbose_solver=SOLVER_VERBOSE)
                is_twall_valid = ( status_twall not in ["Setup Error", "SolverError", "Unexpected Solve Error"] and T_wall is not None and sizes_twall is not None and p_params_twall is not None and cap_factors_twall is not None )

                if is_twall_valid:
                    print(f"Cont. Status: {status_twall}"); print(f"===> Cont. T_wall: {T_wall:.6f}\n")
                    cont_area_twall = sum(s for s in sizes_twall.values() if s is not None)
                    current_circuit_results['twall_summary']['cont_delay'] = T_wall
                    current_circuit_results['twall_summary']['cont_area'] = cont_area_twall

                    # Discretization Analysis (T_wall)
                    print("--- Discretization Analysis for T_wall ---")
                    discrete_sizes_twall = discretize_sizes(sizes_twall, MIN_GATE_SIZE, MAX_GATE_SIZE)
                    discrete_area_twall = sum(s for s in discrete_sizes_twall.values())
                    discrete_delay_twall, _ = calculate_circuit_delay_discrete(discrete_sizes_twall, circuit_dag, p_params_twall, cap_factors_twall, fixed_output_load_rel)
                    print(f"  Cont. Area : {cont_area_twall:.4f}"); print(f"  Disc. Area : {discrete_area_twall:.4f}")
                    print(f"  Cont. Delay: {T_wall:.6f}"); print(f"  Disc. Delay: {discrete_delay_twall:.6f}")
                    current_circuit_results['twall_summary']['disc_area'] = discrete_area_twall
                    current_circuit_results['twall_summary']['disc_delay'] = discrete_delay_twall
                    print("-" * 30 + "\n")

                    # Solve for Min Area Ratios
                    Tspec_ratios = [1.05, 1.1, 1.2, 1.3, 1.4, 1.5]
                    print(f"\n--- Running Modified Minimum Area Optimizations for {circuit_name} ---")
                    for ratio in Tspec_ratios:
                        T_spec = T_wall * ratio; print(f"-- Ratio {ratio:.2f} (Target T_spec = {T_spec:.6f}) --")
                        status_cont, cont_area, cont_delay, cont_sizes, _, p_params, cap_factors = solve_gp_for_min_area(
                             circuit_dag, fixed_output_load_rel, T_spec, twall_sizes_for_bounds=sizes_twall, verbose_solver=SOLVER_VERBOSE)
                        row_data = {'Ratio': ratio, 'Target T_spec': T_spec, 'Continuous Status': status_cont, 'Continuous Area': cont_area, 'Continuous Delay': cont_delay, 'Discrete Area': None, 'Discrete Delay': None, 'Disc_Meets_Tspec': "N/A"}
                        if status_cont in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and cont_area is not None:
                             print(f"  Continuous*: Area={cont_area:.4f}, Delay={cont_delay:.6f}")
                             discrete_sizes = discretize_sizes(cont_sizes, MIN_GATE_SIZE, MAX_GATE_SIZE)
                             discrete_area = sum(s for s in discrete_sizes.values())
                             discrete_delay, _ = calculate_circuit_delay_discrete(discrete_sizes, circuit_dag, p_params, cap_factors, fixed_output_load_rel)
                             row_data['Discrete Area'] = discrete_area; row_data['Discrete Delay'] = discrete_delay
                             print(f"  Discretized: Area={discrete_area:.4f}, Delay={discrete_delay:.6f}")
                             meets_tspec = "NO (Violates)"
                             if discrete_delay <= T_spec * (1 + TOLERANCE): meets_tspec = "Yes"; print(f"    -> Discrete meets T_spec.")
                             else: print(f"    -> WARNING: Discrete VIOLATES T_spec!")
                             row_data['Disc_Meets_Tspec'] = meets_tspec
                        else: print(f"  Continuous optimization failed or infeasible ({status_cont}).")
                        current_circuit_results['min_area_runs'].append(row_data)
                        print("")

                    # --- Write results for THIS circuit to the open Excel writer ---
                    write_circuit_results_to_excel(writer, circuit_name, current_circuit_results)

                else: # T_wall optimization failed
                    print(f"\nOptimization for T_wall failed for {circuit_name} (Status: {status_twall}). Skipping Min Area runs and Excel output.")

            # --- End of loop ---
            # 'with' statement ensures writer.save() / writer.close() is handled
            print(f"\n\n===== Finished processing all circuits. Excel file '{output_excel_file}' updated. =====")

    except FileNotFoundError as e:
         # This might happen if mode='a' is used and openpyxl engine fails to create the file
         print(f"\nError: Could not open or create Excel file '{output_excel_file}'.")
         print(f"Check permissions and if the directory exists. Original error: {e}")
    except Exception as e:
        print(f"\nAn unexpected error occurred during Excel file operations: {e}")
        # traceback.print_exc()

    print("\nScript finished.")

