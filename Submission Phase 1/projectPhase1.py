# -*- coding: utf-8 -*-
"""
EE6332 Project Phase 1: GP-based Gate Sizing (CVXPY + MOSEK + Discretization + Canon Backend)

Uses CVXPY with MOSEK solver for continuous gate sizing (T_wall and Min Area).
Adds analysis of discretization by rounding the continuous solutions to the nearest integer.
Includes specification of the SCIPY canonicalization backend in CVXPY to potentially
speed up compilation time for large circuits.

- Solves for T_wall (minimum delay) - continuous.
- Solves for Minimum Area under T_spec constraints - continuous.
- Analyzes critical path for T_wall continuous solution.
- Performs Nearest Integer Rounding on continuous solutions.
- Calculates circuit delay and area for the discretized solutions.
- Compares continuous vs. discretized results.
- Requires CVXPY and a working Mosek installation/license.
"""

import re
from collections import defaultdict, deque # Added deque for topological sort
import cvxpy as cp
import numpy as np
import math
import sys
import os
# import traceback # Keep commented unless debugging unexpected errors

# --- Constants ---

# Tolerances
TOLERANCE = 1e-3 # Tolerance for floating point comparisons

# Logical Effort Parameters
P_INV = 1.0 # Parasitic delay of a unit inverter

# Technology / Constraint Parameters
C_unit = 1.0 # Reference capacitance unit (e.g., min inverter input cap)
# Note: Loads/Caps below are relative multiples of C_unit
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0 # Fixed load at each Primary Output [2]
MAX_INPUT_CAP = 50.0 # Max allowed capacitance driven by a Primary Input [2]
MIN_GATE_SIZE = 1.0 # Minimum relative size for any gate
MAX_GATE_SIZE = 64.0 # Maximum relative size for any gate

# CVXPY Solver Selection
# IMPORTANT: Requires MOSEK to be installed and licensed correctly. [6]
SOLVER = cp.MOSEK # Use MOSEK [3, 4, 7]
SOLVER_VERBOSE = False # Set True for detailed solver logs [7]

# CVXPY Canonicalization Backend Setting (for potential speedup on large problems) [5]
# Options: cp.CPP_CANON_BACKEND (default), cp.SCIPY_CANON_BACKEND, cp.NUMPY_CANON_BACKEND
CANON_BACKEND = cp.SCIPY_CANON_BACKEND # Try SCIPY backend to mitigate subexpression warnings

# -----------------------------------------------------------------------------
# Verilog Netlist Parser (DAG Class)
# -----------------------------------------------------------------------------
class DAG:
    """ Directed Acyclic Graph representation of the circuit netlist. """
    def __init__(self):
        self.graph = defaultdict(list) # gate_inst -> [downstream_gate_insts]
        self.reverse_graph = defaultdict(list) # gate_inst -> [upstream_gate_insts]
        self.gates = {} # gate_inst -> {'type', 'num_inputs', 'output', 'inputs'}
        self.wire_to_gate = {} # output_wire -> gate_inst driving it
        self.wire_fanout_gates = defaultdict(list) # wire -> [gate_insts it drives]
        self.primary_inputs = [] # List of PI names
        self.primary_outputs = [] # List of PO names
        self.wire_nodes = set() # Set of all wire names
        self.pi_fanout_gates = defaultdict(list) # PI_wire -> [gate_insts it drives]

    def add_gate(self, gate_type, inst_name, output, inputs):
        gate_type_lower = gate_type.lower()
        if gate_type_lower in ["inverter", "not"]: gate_type_lower = "inv"
        elif gate_type_lower == "buffer": gate_type_lower = "buf"
        num_inputs = len(inputs)
        self.gates[inst_name] = {
            'type': gate_type_lower, 'num_inputs': num_inputs,
            'output': output, 'inputs': inputs
        }
        self.wire_nodes.add(output)
        self.wire_nodes.update(inputs)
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
    """ Parses a simple Verilog netlist into a DAG object. """
    # Simplified parsing logic, assuming correct format - Unchanged
    dag = DAG()
    with open(file_path, 'r') as file:
        lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]
        content = "\n".join(lines)
    module_match = re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL)
    input_match = re.search(r'input\s+(.*?);', content, re.DOTALL)
    if input_match:
        input_str = input_match.group(1).replace('\n', '').replace(' ', '')
        dag.primary_inputs = [inp.strip() for inp in input_str.split(',') if inp.strip()]
        dag.wire_nodes.update(dag.primary_inputs)
    output_match = re.search(r'output\s+(.*?);', content, re.DOTALL)
    if output_match:
        output_str = output_match.group(1).replace('\n', '').replace(' ', '')
        dag.primary_outputs = [out.strip() for out in output_str.split(',') if out.strip()]
        dag.wire_nodes.update(dag.primary_outputs)
    wire_match = re.search(r'wire\s+(.*?);', content, re.DOTALL)
    if wire_match:
        wire_str = wire_match.group(1).replace('\n', '').replace(' ', '')
        declared_wires = {w.strip() for w in wire_str.split(',') if w.strip()}
        dag.wire_nodes.update(declared_wires)
    gate_pattern = re.compile(r'^\s*(\w+)\s+(\w+)\s*\((.*?)\);', re.IGNORECASE | re.MULTILINE)
    for match in gate_pattern.finditer(content):
        gate_type = match.group(1).lower()
        if gate_type in ['module', 'input', 'output', 'wire', 'endmodule']: continue
        inst_name = match.group(2)
        ports_str = match.group(3).replace('\n', '').strip()
        ports = [p.strip() for p in ports_str.split(',') if p.strip()]
        if not ports: continue
        output_wire = ports[0]; input_wires = ports[1:]
        if gate_type in ['inv', 'buf'] and len(ports) == 2:
             output_wire = ports[0]; input_wires = [ports[1]]
        elif not input_wires and gate_type not in ['inv', 'buf']: continue
        dag.add_gate(gate_type, inst_name, output_wire, input_wires)
    dag.wire_nodes.update(dag.primary_inputs); dag.wire_nodes.update(dag.primary_outputs)
    if not dag.gates: print("Warning: No gates parsed.")
    return dag

# -----------------------------------------------------------------------------
# Gate Delay and Capacitance Models (Logical Effort)
# -----------------------------------------------------------------------------
def get_gate_parasitic_delay(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf"]: return 1.0 * P_INV
    elif gate_type == "nand": return num_inputs * P_INV
    elif gate_type == "nor": return num_inputs * P_INV
    elif gate_type in ["xor", "xnor"]: return 4.0 * P_INV
    elif gate_type == "and": return (num_inputs + 1) * P_INV
    elif gate_type == "or": return (num_inputs + 1) * P_INV
    else: return 1.0 * P_INV

def get_gate_logical_effort(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower()
    if num_inputs <= 0: return 1.0
    if gate_type in ["inv", "buf"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type in ["xor", "xnor"]: return 4.0
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0
    else: return 1.0

def get_gate_input_capacitance_factor(gate_type: str, num_inputs: int) -> float:
    # Input cap relative to unit inverter = g * s. This factor is g.
    return get_gate_logical_effort(gate_type, num_inputs)

# -----------------------------------------------------------------------------
# Helper Functions for Post-Optimization Analysi
# -----------------------------------------------------------------------------
def calculate_gate_delay(gate_name, current_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    """ Calculates the numerical delay of a single gate using specified sizes. """
    gate_info = dag.gates[gate_name] # Assumes gate exists
    output_wire = gate_info['output']
    s_g = current_sizes.get(gate_name) # Use get for safety if sizes are partial
    p_g = p_params.get(gate_name)
    if s_g is None or p_g is None or s_g <= 0:
        return float('inf') # Indicate invalid delay

    C_load_eff_rel_val = 0.0
    fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gate_names:
        s_fanout = current_sizes.get(fanout_gate_name)
        g_fanout_factor = cap_factors.get(fanout_gate_name) # Use precomputed cap_factors map
        if s_fanout is not None and g_fanout_factor is not None and s_fanout > 0:
            C_load_eff_rel_val += g_fanout_factor * s_fanout # Relative capacitance

    if output_wire in dag.primary_outputs:
        C_load_eff_rel_val += C_load_fixed_rel # Add relative fixed load

    # Use relative C_unit (1.0) if load is near zero
    if C_load_eff_rel_val < TOLERANCE * C_unit:
        C_load_eff_rel_val = C_unit

    # Delay = p + C_load_eff_rel / s_g
    gate_delay = p_g + C_load_eff_rel_val / s_g
    return gate_delay

def find_critical_path_for_twall(dag, solved_arrival_times, solved_sizes, max_delay, p_params, cap_factors, C_load_fixed_rel):
    """ Finds one critical path using solved arrival times and sizes. """
    critical_path_gates = []
    critical_po_wire = None; critical_candidates = []
    for po_wire in dag.primary_outputs:
        arrival_time = solved_arrival_times.get(po_wire)
        if arrival_time is not None and abs(arrival_time - max_delay) < TOLERANCE * 10: # Relaxed tolerance
            critical_candidates.append(po_wire)

    if not critical_candidates: # Fallback
        max_at_found = -1.0; max_at_wire = None
        for wire, at in solved_arrival_times.items():
            if at is not None and wire not in dag.primary_inputs and at > max_at_found: max_at_found = at; max_at_wire = wire
        if max_at_wire and abs(max_at_found - max_delay) < TOLERANCE * 100: critical_po_wire = max_at_wire
        else: return []
    else: critical_po_wire = critical_candidates[0]

    current_wire = critical_po_wire
    visited_gates = set(); path_depth = 0; MAX_PATH_DEPTH = len(dag.gates) + len(dag.primary_inputs)
    while current_wire is not None and current_wire not in dag.primary_inputs and path_depth < MAX_PATH_DEPTH:
        path_depth += 1
        driver_gate = dag.wire_to_gate.get(current_wire)
        if driver_gate is None or driver_gate in visited_gates or driver_gate not in dag.gates: return critical_path_gates[::-1]
        visited_gates.add(driver_gate); critical_path_gates.append(driver_gate)
        gate_info = dag.gates[driver_gate]
        current_arrival_time = solved_arrival_times.get(current_wire)
        if current_arrival_time is None: return critical_path_gates[::-1]

        try: # Use cap_factors instead of g_params map directly
            gate_delay = calculate_gate_delay(driver_gate, solved_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        except Exception as e: print(f"CritPath Error: {e}"); return critical_path_gates[::-1]
        if math.isinf(gate_delay): return critical_path_gates[::-1] # Invalid delay calculated

        latest_input_wire = None; max_input_arrival_time = -1.0; found_critical_input = False
        for input_wire in gate_info['inputs']:
            input_arrival_time = 0.0 if input_wire in dag.primary_inputs else (solved_arrival_times.get(input_wire, 0.0) or 0.0)
            if abs(current_arrival_time - (input_arrival_time + gate_delay)) < TOLERANCE: # Use main tolerance
                 if input_arrival_time >= max_input_arrival_time - TOLERANCE:
                      latest_input_wire = input_wire; max_input_arrival_time = input_arrival_time; found_critical_input = True

        if not found_critical_input: # Fallback: latest arrival
            latest_arrival_time_fallback = -1.0; fallback_input_wire = None
            for input_wire in gate_info['inputs']:
                input_at = 0.0 if input_wire in dag.primary_inputs else (solved_arrival_times.get(input_wire) or 0.0)
                if input_at > latest_arrival_time_fallback: latest_arrival_time_fallback = input_at; fallback_input_wire = input_wire
            if fallback_input_wire: latest_input_wire = fallback_input_wire
            else: return critical_path_gates[::-1] # Cannot determine input

        current_wire = latest_input_wire

    if current_wire in dag.primary_inputs: critical_path_gates.append(f"PI:{current_wire}")
    elif path_depth >= MAX_PATH_DEPTH: print("Warning: Crit path trace hit max depth.")
    critical_path_gates.reverse()
    return critical_path_gates

# -----------------------------------------------------------------------------
# Discretization and Analysis Functions
# -----------------------------------------------------------------------------

def discretize_sizes(continuous_sizes, min_size, max_size):
    """ Rounds continuous sizes to nearest integer, clamping within bounds. """
    discrete_sizes = {}
    if not continuous_sizes: return {}
    for name, cont_size in continuous_sizes.items():
        if cont_size is None or math.isnan(cont_size):
            discrete_sizes[name] = min_size # Default if continuous is invalid
            continue
        rounded_size = round(cont_size)
        discrete_sizes[name] = max(min_size, min(max_size, rounded_size)) # Clamp
    return discrete_sizes

def topological_sort(dag):
    """ Performs a topological sort of the gates in the DAG. Returns list of gate names. """
    in_degree = {name: 0 for name in dag.gates}
    for name in dag.gates:
        in_degree[name] = len([up_gate for up_gate in dag.reverse_graph.get(name, []) if up_gate in dag.gates])
    queue = deque([name for name, degree in in_degree.items() if degree == 0])
    sorted_gates = []
    while queue:
        u = queue.popleft(); sorted_gates.append(u)
        for v in dag.graph.get(u, []):
            if v in in_degree:
                in_degree[v] -= 1
                if in_degree[v] == 0: queue.append(v)
    if len(sorted_gates) != len(dag.gates):
        print("Warning: Cycle detected or disconnected graph during topological sort.")
    return sorted_gates


def calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    """ Calculates the circuit delay using fixed, discrete gate sizes via static timing analysis. """
    if not discrete_sizes or not dag.gates: return 0.0, {}
    try:
        sorted_gate_names = topological_sort(dag)
        if len(sorted_gate_names) != len(dag.gates):
             print("Error: Topological sort incomplete. Cannot calculate discrete delay.")
             return float('inf'), {}
    except Exception as e: print(f"Error during topological sort: {e}"); return float('inf'), {}

    arrival_times = {pi: 0.0 for pi in dag.primary_inputs}
    for gate_name in sorted_gate_names:
        gate_info = dag.gates.get(gate_name);
        if not gate_info: continue
        max_input_at = 0.0
        for input_wire in gate_info['inputs']:
            input_at = arrival_times.get(input_wire, 0.0)
            max_input_at = max(max_input_at, input_at)
        try:
            gate_delay = calculate_gate_delay(gate_name, discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
            if math.isinf(gate_delay):
                arrival_times[gate_info['output']] = float('inf'); continue
        except Exception as e:
            print(f"Error calculating discrete delay for {gate_name}: {e}")
            arrival_times[gate_info['output']] = float('inf'); continue
        arrival_times[gate_info['output']] = max_input_at + gate_delay

    max_circuit_delay = 0.0
    for po_wire in dag.primary_outputs:
        po_at = arrival_times.get(po_wire, 0.0)
        max_circuit_delay = max(max_circuit_delay, po_at)
    if math.isinf(max_circuit_delay): print("Warning: Resulting discrete circuit delay is infinite.")
    return max_circuit_delay, arrival_times

# -----------------------------------------------------------------------------
# GP Formulation Functions
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None):
    """ Sets up common CVXPY elements. Uses relative loads/caps. """
    if not dag or not dag.gates: return None
    gate_sizes = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    arrival_times_vars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in dag.wire_nodes if wire not in dag.primary_inputs}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')

    p_params = {}; cap_factors = {} # Use cap_factors for g
    for name, info in dag.gates.items():
        gate_type = info['type']; num_inputs = info['num_inputs']
        p_params[name] = get_gate_parasitic_delay(gate_type, num_inputs)
        cap_factors[name] = get_gate_input_capacitance_factor(gate_type, num_inputs)

    constraints = []
    # 1. Arrival time propagation
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        if output_wire not in arrival_times_vars: continue
        s_g = gate_sizes[gate_name]; p_g = p_params[gate_name]
        output_at_var = arrival_times_vars[output_wire]
        load_terms = []
        fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
        for fanout_gate_name in fanout_gate_names:
            if fanout_gate_name in gate_sizes:
                s_fanout = gate_sizes[fanout_gate_name]
                g_fanout = cap_factors.get(fanout_gate_name) # Use cap_factors
                if g_fanout is not None: load_terms.append(g_fanout * s_fanout)
        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed_rel) # Use relative load

        C_load_eff_rel = cp.sum(load_terms) if load_terms else C_unit # Use C_unit=1.0 as min relative load

        gate_delay = p_g + C_load_eff_rel / s_g # d = p + C_load_rel / s

        has_pi_input = False; input_arrival_vars_list = []
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs: has_pi_input = True
            elif input_wire in arrival_times_vars: input_arrival_vars_list.append(arrival_times_vars[input_wire])
        if not input_arrival_vars_list: constraints.append(0 + gate_delay <= output_at_var) # Only PI inputs
        else:
             for at_in_var in input_arrival_vars_list: constraints.append(at_in_var + gate_delay <= output_at_var)
             if has_pi_input: constraints.append(0 + gate_delay <= output_at_var) # Also from PI path

    # 2. Circuit Delay Capture
    po_constraints_added = False
    for po_wire in dag.primary_outputs:
        if po_wire in arrival_times_vars:
            constraints.append(arrival_times_vars[po_wire] <= T_max_delay_var)
            po_constraints_added = True
    if not po_constraints_added and dag.primary_outputs: print("Warning: No POs seem driven by gates.")

    # 3. T_spec Constraint
    if T_spec_value is not None and po_constraints_added:
        constraints.append(T_max_delay_var <= T_spec_value)

    # 4. Gate size limits
    for s_g in gate_sizes.values():
        constraints.append(s_g >= MIN_GATE_SIZE); constraints.append(s_g <= MAX_GATE_SIZE)

    # 5. Max Input Capacitance Constraint
    for pi_wire in dag.primary_inputs:
        pi_load_terms = []
        gates_driven_by_pi = dag.pi_fanout_gates.get(pi_wire, [])
        for gate_inst_name in gates_driven_by_pi:
            if gate_inst_name in gate_sizes:
                s_inst = gate_sizes[gate_inst_name]
                g_inst = cap_factors.get(gate_inst_name) # Use cap_factors
                if g_inst is not None: pi_load_terms.append(s_inst * g_inst)
        if pi_load_terms:
            total_pi_cap_rel = cp.sum(pi_load_terms)
            constraints.append(total_pi_cap_rel <= MAX_INPUT_CAP) # Use relative max cap

    if not constraints: return None
    return gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors

# -----------------------------------------------------------------------------
# Solver Function (using MOSEK) - Modified to use CANON_BACKEND
# -----------------------------------------------------------------------------
def solve_gp_problem(problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=None, verbose=False):
    """ Solves the defined CVXPY GP problem using MOSEK and specified canonicalization backend. """
    solved_sizes = None; solved_arrival_times = None
    final_delay = None; solved_area = None; status = "Solver Error"
    try:
        # Solve using MOSEK and the specified canonicalization backend [5]
        problem.solve(gp=True,
                      solver=SOLVER,
                      verbose=verbose,
                      canon_backend=CANON_BACKEND) # <-- Specify backend here
        status = problem.status

        # Result processing remains the same
        if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            final_delay = T_max_delay_var.value
            if final_delay is None or math.isnan(final_delay): status = f"{status}_INVALID_DELAY"; return status, None, None, None, None
            temp_sizes = {name: var.value for name, var in gate_sizes.items()}
            if any(s is None or math.isnan(s) or s <= 0 for s in temp_sizes.values()): status = f"{status}_INVALID_SIZES"; solved_sizes = temp_sizes # Keep partial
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
# GP Solving Wrappers (Twall, MinArea) 
# -----------------------------------------------------------------------------
def solve_gp_for_twall(dag, C_load_fixed_rel, verbose_solver=False):
    """ Solves for T_wall using CVXPY with MOSEK. """
    setup_result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel)
    if setup_result is None: return "Setup Error", None, None, None, None, None
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors = setup_result
    objective = cp.Minimize(T_max_delay_var)
    problem = cp.Problem(objective, constraints)
    print(f"Solving for T_wall (Minimum Delay) using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND})...")
    status, final_delay, _, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, verbose=verbose_solver
    )
    return status, final_delay, solved_sizes, solved_arrival_times, p_params, cap_factors

def solve_gp_for_min_area(dag, C_load_fixed_rel, T_spec_value, verbose_solver=False):
    """ Solves for minimum area using CVXPY with MOSEK. """
    setup_result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=T_spec_value)
    if setup_result is None: return "Setup Error", None, None, None, None, None, None
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors = setup_result
    area_terms = [s_var for s_var in gate_sizes.values()]
    total_area_var = cp.sum(area_terms)
    objective = cp.Minimize(total_area_var)
    problem = cp.Problem(objective, constraints)
    print(f"Solving for Min Area (T_spec = {T_spec_value:.4f}) using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND})...")
    status, final_delay, solved_area, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=total_area_var, verbose=verbose_solver
    )
    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay is not None:
        if final_delay > T_spec_value * (1 + TOLERANCE * 10): status = f"{status}_TSPEC_VIOLATED"
    return status, solved_area, final_delay, solved_sizes, solved_arrival_times, p_params, cap_factors

# -----------------------------------------------------------------------------
# Main Execution Logic - Unchanged (backend setting handled in solve calls)
# -----------------------------------------------------------------------------
if __name__ == "__main__":

    netlist_file = ""
    if len(sys.argv) > 1: netlist_file = sys.argv[1]
    if not netlist_file:
        try: netlist_file = input("Enter the path to the Verilog netlist file: ")
        except EOFError: print("\nNo input file provided. Exiting."); sys.exit(1)

    if not os.path.isfile(netlist_file):
         print(f"Error: Netlist file not found at '{netlist_file}'"); sys.exit(1)

    fixed_output_load_rel = DEFAULT_FIXED_OUTPUT_LOAD
    max_input_cap_rel = MAX_INPUT_CAP

    print(f"\n--- Configuration ---")
    print(f"Netlist: {netlist_file}")
    print(f"Fixed PO Load (relative to C_unit={C_unit}): {fixed_output_load_rel:.1f}")
    print(f"Max PI Load Constraint (relative): {max_input_cap_rel:.1f}")
    print(f"Gate Size Range (Continuous/Discrete): [{MIN_GATE_SIZE:.1f}, {MAX_GATE_SIZE:.1f}]")
    print(f"Solver Backend: CVXPY with {str(SOLVER)}")
    print(f"CVXPY Canonicalization Backend: {CANON_BACKEND}") # Show selected backend
    print(f"--------------------\n")

    print(f"Parsing Verilog netlist: {netlist_file}...")
    circuit_dag = parse_verilog_netlist(netlist_file)

    if circuit_dag and circuit_dag.gates:
        print(f"Parsing successful: {len(circuit_dag.gates)} gates found.")

        # --- Phase 1: Solve for T_wall (Minimum Delay) ---
        print(f"\n--- Running T_wall (Minimum Delay) Optimization ---")
        status_twall, T_wall, sizes_twall, ats_twall, p_params_twall, cap_factors_twall = solve_gp_for_twall(
            circuit_dag, fixed_output_load_rel, verbose_solver=SOLVER_VERBOSE
        )

        # Check if T_wall CONTINUOUS solution is valid
        if status_twall not in ["Setup Error", "SolverError", "Unexpected Solve Error"] and \
           T_wall is not None and sizes_twall is not None and ats_twall is not None and \
           p_params_twall is not None and cap_factors_twall is not None:

            print(f"Continuous Optimization Status: {status_twall}")
            print(f"===> Continuous Minimum Delay (T_wall): {T_wall:.6f}\n")
            cont_area_twall = sum(s for s in sizes_twall.values() if s is not None)

            # --- Phase 1: Analyze Critical Path for T_wall (Continuous) ---
            print("--- Critical Path Analysis for Continuous T_wall Solution ---")
            critical_path_twall = find_critical_path_for_twall(
                circuit_dag, ats_twall, sizes_twall, T_wall, p_params_twall, cap_factors_twall, fixed_output_load_rel
            )
            if critical_path_twall: print(" -> ".join(critical_path_twall))
            else: print("Could not determine critical path.")
            print("-" * 30 + "\n")

            # --- Phase 1: Discretization Analysis for T_wall Solution ---
            print("--- Discretization Analysis (Nearest Integer Rounding) for T_wall ---")
            discrete_sizes_twall = discretize_sizes(sizes_twall, MIN_GATE_SIZE, MAX_GATE_SIZE)
            discrete_area_twall = sum(s for s in discrete_sizes_twall.values())
            discrete_delay_twall, _ = calculate_circuit_delay_discrete(
                discrete_sizes_twall, circuit_dag, p_params_twall, cap_factors_twall, fixed_output_load_rel
            )
            print(f"Continuous T_wall Area : {cont_area_twall:.4f}")
            print(f"Discrete T_wall Area   : {discrete_area_twall:.4f}")
            print(f"Continuous T_wall Delay: {T_wall:.6f}")
            print(f"Discrete T_wall Delay  : {discrete_delay_twall:.6f}")
            if discrete_delay_twall > T_wall * 1.001:
                 increase_perc = ((discrete_delay_twall / T_wall) - 1) * 100 if T_wall > 0 else float('inf')
                 print(f"  -> Delay increased by {increase_perc:.2f}%")
            print("-" * 30 + "\n")

            # --- Phase 1: Solve for Minimum Area for T_spec Ratios ---
            Tspec_ratios = [1.05, 1.1, 1.2, 1.3, 1.4, 1.5] # Phase 1 Ratios [2]
            results_min_area = {}
            print(f"\n--- Running Minimum Area Optimizations (Continuous + Discrete Analysis) ---")
            for ratio in Tspec_ratios:
                T_spec = T_wall * ratio
                print(f"-- Ratio {ratio:.2f} (Target T_spec = {T_spec:.6f}) --")
                status_cont, cont_area, cont_delay, cont_sizes, cont_ats, p_params, cap_factors = solve_gp_for_min_area(
                     circuit_dag, fixed_output_load_rel, T_spec, verbose_solver=SOLVER_VERBOSE
                )
                results_min_area[ratio] = {
                    'status_cont': status_cont, 'T_spec': T_spec,
                    'cont_area': cont_area, 'cont_delay': cont_delay,
                    'disc_area': None, 'disc_delay': None
                }
                if status_cont in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and cont_area is not None and cont_delay is not None and cont_sizes is not None:
                     print(f" Continuous: Status={status_cont}, Area={cont_area:.4f}, Delay={cont_delay:.6f}")
                     discrete_sizes = discretize_sizes(cont_sizes, MIN_GATE_SIZE, MAX_GATE_SIZE)
                     discrete_area = sum(s for s in discrete_sizes.values())
                     discrete_delay, _ = calculate_circuit_delay_discrete(
                         discrete_sizes, circuit_dag, p_params, cap_factors, fixed_output_load_rel
                     )
                     results_min_area[ratio]['disc_area'] = discrete_area
                     results_min_area[ratio]['disc_delay'] = discrete_delay
                     print(f" Discretized: Area={discrete_area:.4f}, Delay={discrete_delay:.6f}")
                     if discrete_delay > T_spec * (1 + TOLERANCE): print(f"  -> WARNING: Discrete VIOLATES T_spec!")
                     else: print(f"  -> Discrete meets T_spec.")
                     print("")
                elif status_cont == cp.INFEASIBLE or status_cont == cp.INFEASIBLE_INACCURATE:
                     print(f" Continuous optimization Infeasible. No discretization.\n")
                else: print(f" Continuous optimization Failed ({status_cont}). No discretization.\n")

            # --- Final Summary Table (Including Discrete Results) ---
            print("\n\n--- Summary of Minimum Area Results (Continuous vs. Discretized) ---")
            h = ["Ratio", "T_spec", "Cont. Area", "Cont. Delay", "Disc. Area", "Disc. Delay", "Disc Meets Tspec?", "Cont. Status"]
            w = [6, 10, 11, 15, 11, 15, 18, 20] # Widths
            header = " | ".join([f"{h[i]:<{w[i]}}" for i in range(len(h))])
            separator = "-+-".join(["-" * w[i] for i in range(len(h))])
            print(header); print(separator)
            for ratio in Tspec_ratios:
                data = results_min_area.get(ratio, {})
                t_spec_str = f"{data.get('T_spec', 0.0):.{w[1]-4}f}" # Adjust precision based on width
                c_area_str = f"{data.get('cont_area'):.{w[2]-4}f}" if data.get('cont_area') is not None else "N/A"
                c_delay_str = f"{data.get('cont_delay'):.{w[3]-6}f}" if data.get('cont_delay') is not None else "N/A"
                c_status_str = str(data.get('status_cont', 'Not Run'))
                d_area_str = f"{data.get('disc_area'):.{w[4]-4}f}" if data.get('disc_area') is not None else "N/A"
                d_delay_str = f"{data.get('disc_delay'):.{w[5]-6}f}" if data.get('disc_delay') is not None else "N/A"
                d_met_str = "N/A"
                if data.get('disc_delay') is not None and data.get('T_spec') is not None:
                    d_met_str = "Yes" if data['disc_delay'] <= data['T_spec'] * (1 + TOLERANCE) else "NO (Violates)"

                row = [f"{ratio:<{w[0]}.2f}", f"{t_spec_str:<{w[1]}}", f"{c_area_str:<{w[2]}}", f"{c_delay_str:<{w[3]}}",
                       f"{d_area_str:<{w[4]}}", f"{d_delay_str:<{w[5]}}", f"{d_met_str:<{w[6]}}", f"{c_status_str:<{w[7]}}"]
                print(" | ".join(row))

        else:
            print(f"\nOptimization for continuous T_wall failed or invalid results (Status: {status_twall}). Cannot proceed.")

    else:
        print(f"\nCould not proceed: Netlist parsing failed or yielded no gates.")

    print("\nScript finished.")
