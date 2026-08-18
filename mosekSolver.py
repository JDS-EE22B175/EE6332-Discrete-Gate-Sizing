# -*- coding: utf-8 -*-
"""
EE6332 Project Phase 1: GP-based Gate Sizing (CVXPY + MOSEK)

Uses CVXPY to implement Geometric Programming (GP) based gate sizing,
specifically directing CVXPY to use the MOSEK solver backend.

- Solves for T_wall (minimum circuit delay).
- Solves for Minimum Area under T_spec constraints.
- Identifies and analyzes the critical path for the T_wall solution.
- Uses specified load and input capacitance constraints.
- Requires CVXPY and a working Mosek installation/license.
- Maintains the 'No Error Handling' approach of the original script.
"""

import re
from collections import defaultdict
import cvxpy as cp
import numpy as np
import math
import sys
import os

# --- Constants ---

# Tolerances
TOLERANCE = 1e-3 # Adjusted tolerance for floating point comparisons

# Logical Effort Parameters
P_INV = 1.0 # Parasitic delay of a unit inverter

# Technology / Constraint Parameters
C_unit = 1.0 # Define capacitance relative to this unit (e.g., min inverter input cap)
# Note: Loads/Caps below are relative to C_unit.
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0 # Fixed load at each Primary Output [2]
MAX_INPUT_CAP = 50.0 # Max allowed capacitance driven by a Primary Input [2]
MIN_GATE_SIZE = 1.0 # Minimum relative size for any gate
MAX_GATE_SIZE = 64.0 # Maximum relative size for any gate

# CVXPY Solver Selection
# IMPORTANT: Requires MOSEK to be installed and licensed correctly for CVXPY to find it. [6]
SOLVER = cp.MOSEK # Explicitly select MOSEK [3, 4, 7]
SOLVER_VERBOSE = False # Set to True to see solver logs [7]

# -----------------------------------------------------------------------------
# Verilog Netlist Parser (Handles Positional Ports) - Unchanged from previous CVXPY version
# -----------------------------------------------------------------------------
class DAG:
    """ Directed Acyclic Graph representation of the circuit netlist. """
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
        output_wire = ports[0]
        input_wires = ports[1:]
        if gate_type in ['inv', 'buf'] and len(ports) == 2:
             output_wire = ports[0]; input_wires = [ports[1]]
        elif not input_wires and gate_type not in ['inv', 'buf']: continue
        dag.add_gate(gate_type, inst_name, output_wire, input_wires)

    dag.wire_nodes.update(dag.primary_inputs)
    dag.wire_nodes.update(dag.primary_outputs)
    if not dag.gates: print("Warning: No gates parsed.")
    return dag

# -----------------------------------------------------------------------------
# Gate Delay and Capacitance Models (Logical Effort) - Unchanged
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
    return get_gate_logical_effort(gate_type, num_inputs)

# -----------------------------------------------------------------------------
# Helper Functions for Post-Optimization Analysis - Unchanged
# -----------------------------------------------------------------------------
def calculate_gate_delay(gate_name, solved_sizes, dag, p_params, g_params, C_load_fixed):
    """ Calculates the numerical delay of a single gate using solved sizes. """
    gate_info = dag.gates[gate_name]
    output_wire = gate_info['output']
    s_g = solved_sizes[gate_name]
    p_g = p_params[gate_name]
    if s_g <= 0: return float('inf') # Avoid division by zero

    C_load_eff_val = 0.0
    fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gate_names:
        s_fanout = solved_sizes.get(fanout_gate_name)
        # Need input cap factor (g) for fanout gates
        fanout_gate_info = dag.gates.get(fanout_gate_name)
        if fanout_gate_info and s_fanout is not None and s_fanout > 0:
            g_fanout_factor = get_gate_input_capacitance_factor(
                fanout_gate_info['type'], fanout_gate_info['num_inputs']
            )
            # Relative load = g_fanout * s_fanout
            C_load_eff_val += g_fanout_factor * s_fanout * C_unit

    if output_wire in dag.primary_outputs:
        C_load_eff_val += C_load_fixed * C_unit

    if C_load_eff_val < TOLERANCE * C_unit:
        C_load_eff_val = C_unit

    # Delay formula: d = p + C_load_eff / C_in = p + (C_load_eff_val) / (s_g * C_unit)
    gate_delay = p_g + (C_load_eff_val / C_unit) / s_g # Use relative load / size
    return gate_delay

def find_critical_path_for_twall(dag, solved_arrival_times, solved_sizes, max_delay, p_params, g_params, C_load_fixed):
    """ Finds one critical path using solved arrival times and sizes. """
    critical_path_gates = []
    critical_po_wire = None

    critical_candidates = []
    for po_wire in dag.primary_outputs:
        arrival_time = solved_arrival_times.get(po_wire)
        if arrival_time is not None and abs(arrival_time - max_delay) < TOLERANCE * 10:
            critical_candidates.append(po_wire)

    if not critical_candidates:
        # Fallback logic remains unchanged
        max_at_found = -1.0; max_at_wire = None
        for wire, at in solved_arrival_times.items():
            if at is not None and wire not in dag.primary_inputs and at > max_at_found:
                 max_at_found = at; max_at_wire = wire
        if max_at_wire and abs(max_at_found - max_delay) < TOLERANCE * 100: critical_po_wire = max_at_wire
        else: return [] # Failed to find start point
    else: critical_po_wire = critical_candidates[0]

    # Path tracing logic remains unchanged
    current_wire = critical_po_wire
    visited_gates = set(); path_depth = 0; MAX_PATH_DEPTH = len(dag.gates) + len(dag.primary_inputs)
    while current_wire is not None and current_wire not in dag.primary_inputs and path_depth < MAX_PATH_DEPTH:
        path_depth += 1
        driver_gate = dag.wire_to_gate.get(current_wire)
        if driver_gate is None or driver_gate in visited_gates or driver_gate not in dag.gates: return critical_path_gates[::-1] # Error or cycle
        visited_gates.add(driver_gate); critical_path_gates.append(driver_gate)
        gate_info = dag.gates[driver_gate]
        current_arrival_time = solved_arrival_times.get(current_wire)
        if current_arrival_time is None: return critical_path_gates[::-1] # Missing AT

        try: gate_delay = calculate_gate_delay(driver_gate, solved_sizes, dag, p_params, g_params, C_load_fixed)
        except KeyError as e: print(f"CritPath Error: {e}"); return critical_path_gates[::-1]

        latest_input_wire = None; max_input_arrival_time = -1.0; found_critical_input = False
        for input_wire in gate_info['inputs']:
            input_arrival_time = 0.0 if input_wire in dag.primary_inputs else (solved_arrival_times.get(input_wire, 0.0) or 0.0)
            if abs(current_arrival_time - (input_arrival_time + gate_delay)) < TOLERANCE:
                 if input_arrival_time >= max_input_arrival_time - TOLERANCE:
                      latest_input_wire = input_wire; max_input_arrival_time = input_arrival_time; found_critical_input = True

        if not found_critical_input: # Fallback if tolerance check fails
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
# GP Formulation Functions - Unchanged (solver specified during solve call)
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None):
    """ Sets up CVXPY variables, parameters, and constraints. """
    if not dag or not dag.gates: return None

    gate_sizes = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    arrival_times_vars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in dag.wire_nodes if wire not in dag.primary_inputs}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')

    p_params = {}; g_params = {}; cap_factors = {}
    for name, info in dag.gates.items():
        gate_type = info['type']; num_inputs = info['num_inputs']
        p_params[name] = get_gate_parasitic_delay(gate_type, num_inputs)
        g_params[name] = get_gate_logical_effort(gate_type, num_inputs)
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
                g_fanout = cap_factors[fanout_gate_name]
                load_terms.append(g_fanout * s_fanout) # Relative cap = g * s
        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed_rel) # Add relative fixed load

        C_load_eff_rel = cp.sum(load_terms) if load_terms else 1.0 # Use 1.0 if no load

        # Gate delay expression: d_g = p_g + C_load_eff_rel / s_g
        gate_delay = p_g + C_load_eff_rel / s_g

        has_at_least_one_input_constraint = False
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs:
                constraints.append(0 + gate_delay <= output_at_var)
                has_at_least_one_input_constraint = True
            elif input_wire in arrival_times_vars:
                input_at_var = arrival_times_vars[input_wire]
                constraints.append(input_at_var + gate_delay <= output_at_var)
                has_at_least_one_input_constraint = True
        if not has_at_least_one_input_constraint and gate_info['inputs']:
             constraints.append(0 + gate_delay <= output_at_var) # Fallback if inputs not found

    # 2. Circuit Delay Capture
    po_constraints_added = False
    for po_wire in dag.primary_outputs:
        if po_wire in arrival_times_vars:
            constraints.append(arrival_times_vars[po_wire] <= T_max_delay_var)
            po_constraints_added = True
    if not po_constraints_added and dag.primary_outputs:
         print("Warning: No POs seem driven by gates.")

    # 3. T_spec Constraint
    if T_spec_value is not None and po_constraints_added:
        constraints.append(T_max_delay_var <= T_spec_value)

    # 4. Gate size limits
    for s_g in gate_sizes.values():
        constraints.append(s_g >= MIN_GATE_SIZE)
        constraints.append(s_g <= MAX_GATE_SIZE)

    # 5. Max Input Capacitance Constraint
    for pi_wire in dag.primary_inputs:
        pi_load_terms = []
        gates_driven_by_pi = dag.pi_fanout_gates.get(pi_wire, [])
        for gate_inst_name in gates_driven_by_pi:
            if gate_inst_name in gate_sizes:
                s_inst = gate_sizes[gate_inst_name]
                g_inst = cap_factors[gate_inst_name]
                pi_load_terms.append(s_inst * g_inst) # Relative cap = g * s
        if pi_load_terms:
            total_pi_cap_rel = cp.sum(pi_load_terms)
            constraints.append(total_pi_cap_rel <= MAX_INPUT_CAP) # Use relative max cap

    if not constraints: return None
    return gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params, cap_factors


def solve_gp_problem(problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=None, verbose=False):
    """ Solves the defined CVXPY GP problem using the specified SOLVER (MOSEK). """
    solved_sizes = None; solved_arrival_times = None
    final_delay = None; solved_area = None
    status = "Solver Error" # Default status

    try:
        # Solve the problem using MOSEK via CVXPY interface
        # Removed max_iters, kept verbose
        problem.solve(gp=True, solver=SOLVER, verbose=verbose) # SOLVER is cp.MOSEK [3, 7]
        status = problem.status

        # Check status and extract results
        if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            final_delay = T_max_delay_var.value
            if final_delay is None or math.isnan(final_delay):
                status = f"{status}_INVALID_DELAY" # Append note
                return status, None, None, None, None # Cannot proceed

            temp_sizes = {name: var.value for name, var in gate_sizes.items()}
            if any(s is None or math.isnan(s) or s <= 0 for s in temp_sizes.values()):
                status = f"{status}_INVALID_SIZES"
                solved_sizes = temp_sizes # Keep partial for debug
            else:
                solved_sizes = temp_sizes

            solved_ats_raw = {wire: var.value for wire, var in arrival_times_vars.items()}
            solved_arrival_times = {wire: (val if val is not None and not math.isnan(val) else 0.0) for wire, val in solved_ats_raw.items()}
            for pi in dag.primary_inputs: solved_arrival_times[pi] = 0.0
            if any(at is None or math.isnan(at) for wire, at in solved_arrival_times.items() if wire not in dag.primary_inputs):
                 status = f"{status}_NAN_ATS" # Add note, but keep results

            if total_area_var is not None:
                solved_area = total_area_var.value
                if solved_area is None or math.isnan(solved_area):
                    solved_area = None; status = f"{status}_INVALID_AREA"

            return status, final_delay, solved_area, solved_sizes, solved_arrival_times

        else: # Handle non-optimal statuses (infeasible, unbounded, solver_error)
            print(f"Optimization failed with status: {status}")
            return status, None, None, None, None

    except cp.error.SolverError as e:
        # Specifically catch CVXPY SolverError, often related to installation issues [5]
        print(f"\nCVXPY Solver Error: {e}")
        print("Ensure MOSEK is correctly installed, licensed, and accessible by CVXPY.")
        print("You can check available solvers with: print(cp.installed_solvers())")
        return "SolverError", None, None, None, None
    except Exception as e:
        # Catch other potential errors during solve
        print(f"An unexpected error occurred during CVXPY solve: {e}")
        # traceback.print_exc() # Uncomment for detailed debugging if needed
        return "Unexpected Solve Error", None, None, None, None


def solve_gp_for_twall(dag, C_load_fixed_rel, verbose_solver=False):
    """ Solves for T_wall using CVXPY with MOSEK. """
    setup_result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel)
    if setup_result is None: return "Setup Error", None, None, None, None, None, None
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params, cap_factors = setup_result

    objective = cp.Minimize(T_max_delay_var)
    problem = cp.Problem(objective, constraints)

    print(f"Solving for T_wall (Minimum Delay) using CVXPY/{str(SOLVER)}...")
    status, final_delay, _, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, verbose=verbose_solver
    )
    return status, final_delay, solved_sizes, solved_arrival_times, p_params, g_params, cap_factors


def solve_gp_for_min_area(dag, C_load_fixed_rel, T_spec_value, verbose_solver=False):
    """ Solves for minimum area using CVXPY with MOSEK. """
    setup_result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=T_spec_value)
    if setup_result is None: return "Setup Error", None, None, None, None, None, None, None
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params, cap_factors = setup_result

    area_terms = [s_var for s_var in gate_sizes.values()]
    total_area_var = cp.sum(area_terms)
    objective = cp.Minimize(total_area_var)
    problem = cp.Problem(objective, constraints)

    print(f"Solving for Min Area (T_spec = {T_spec_value:.4f}) using CVXPY/{str(SOLVER)}...")
    status, final_delay, solved_area, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=total_area_var, verbose=verbose_solver
    )

    # Optional: Check Tspec violation remains the same
    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay is not None:
        if final_delay > T_spec_value * (1 + TOLERANCE * 10):
             status = f"{status}_TSPEC_VIOLATED"

    return status, solved_area, final_delay, solved_sizes, solved_arrival_times, p_params, g_params, cap_factors

# -----------------------------------------------------------------------------
# Main Execution Logic - Modified slightly to use SOLVER constant name
# -----------------------------------------------------------------------------
if __name__ == "__main__":

    netlist_file = ""
    if len(sys.argv) > 1: netlist_file = sys.argv[1]
    if not netlist_file:
        try: netlist_file = input("Enter the path to the Verilog netlist file: ")
        except EOFError: print("\nNo input file provided. Exiting."); sys.exit(1)

    if not os.path.isfile(netlist_file):
         print(f"Error: Netlist file not found at '{netlist_file}'"); sys.exit(1)

    # Use relative values for loads/caps consistent with setup function
    fixed_output_load_rel = DEFAULT_FIXED_OUTPUT_LOAD
    max_input_cap_rel = MAX_INPUT_CAP

    print(f"\n--- Configuration ---")
    print(f"Netlist: {netlist_file}")
    print(f"Fixed PO Load (relative to C_unit={C_unit}): {fixed_output_load_rel:.1f}")
    print(f"Max PI Load Constraint (relative): {max_input_cap_rel:.1f}")
    print(f"Gate Size Range: [{MIN_GATE_SIZE:.1f}, {MAX_GATE_SIZE:.1f}]")
    print(f"Solver Backend: CVXPY with {str(SOLVER)}") # Display selected solver
    print(f"--------------------\n")

    print(f"Parsing Verilog netlist: {netlist_file}...")
    circuit_dag = parse_verilog_netlist(netlist_file)

    if circuit_dag and circuit_dag.gates:
        print(f"Parsing successful: {len(circuit_dag.gates)} gates found.")

        # --- Phase 1: Solve for T_wall (Minimum Delay) ---
        print(f"\n--- Running T_wall (Minimum Delay) Optimization ---")
        # Pass verbose flag to solver function
        status_twall, T_wall, sizes_twall, ats_twall, p_params, g_params, cap_factors = solve_gp_for_twall(
            circuit_dag, fixed_output_load_rel, verbose_solver=SOLVER_VERBOSE
        )

        # Check if T_wall solution is valid before proceeding
        # Check status AND ensure results are not None
        if status_twall not in ["Setup Error", "SolverError", "Unexpected Solve Error"] and \
           T_wall is not None and sizes_twall is not None and ats_twall is not None:

            print(f"Optimization Status: {status_twall}")
            print(f"===> Minimum Possible Delay (T_wall): {T_wall:.6f}\n")

            # --- Phase 1: Analyze Critical Path for T_wall ---
            print("--- Critical Path Analysis for T_wall ---")
            critical_path_twall = find_critical_path_for_twall(
                circuit_dag, ats_twall, sizes_twall, T_wall, p_params, g_params, fixed_output_load_rel # Use relative load here
            )
            # Critical path printing logic remains unchanged
            if critical_path_twall:
                print("Critical Path Sequence (PI -> PO):")
                print(" -> ".join(critical_path_twall))
                print("\nGate Sizes (s) and Types on Critical Path:")
                total_path_delay_check = 0; current_at = 0.0
                for i, item in enumerate(critical_path_twall):
                    if item.startswith("PI:"): print(f" {item}"); current_at = 0.0
                    else:
                        gate_name = item; size = sizes_twall.get(gate_name); gate_info = circuit_dag.gates.get(gate_name)
                        if size is not None and gate_info is not None:
                             gate_type = gate_info['type']; num_inputs = gate_info['num_inputs']
                             try:
                                 gate_delay = calculate_gate_delay(gate_name, sizes_twall, circuit_dag, p_params, g_params, fixed_output_load_rel)
                                 total_path_delay_check += gate_delay
                                 output_wire = gate_info['output']; output_at = ats_twall.get(output_wire, float('nan'))
                                 input_at_for_this = current_at; current_at = output_at if not math.isnan(output_at) else current_at
                                 print(f" -> {gate_name} (Type: {gate_type}-{num_inputs}, Size: {size:.4f})")
                                 print(f"      Delay: {gate_delay:.4f} | Input AT: {input_at_for_this:.4f} | Output AT: {output_at:.4f}")
                             except KeyError as e: print(f" -> {gate_name}: Error calc delay - {e}")
                             except Exception as e: print(f" -> {gate_name}: Unexpected analysis error - {e}")
                        else: print(f" -> {gate_name}: Size/info missing!")
                print(f"\n Check: Sum of critical path gate delays: {total_path_delay_check:.4f} (Should approx. match T_wall)")
            else:
                print("Could not determine critical path for T_wall.")
                print("\n--- All Gate Sizes for T_wall (fallback) ---")
                if sizes_twall:
                     for name, size in sorted(sizes_twall.items()): print(f" {name}: {size:.4f}")
                else: print(" No sizes available.")

            print("-" * 30 + "\n")

            # --- Phase 1: Solve for Minimum Area for T_spec Ratios ---
            Tspec_ratios = [1.05, 1.1, 1.2, 1.3, 1.4, 1.5] # Phase 1 Ratios [2]
            results_min_area = {}
            print(f"\n--- Running Minimum Area Optimizations for T_spec = T_wall * Ratio ---")
            for ratio in Tspec_ratios:
                T_spec = T_wall * ratio
                print(f"-- Ratio {ratio:.2f} (T_spec = {T_spec:.6f}) --")
                # Pass verbose flag to solver function
                status_area, min_area, final_delay, final_sizes, _, _, _, _ = solve_gp_for_min_area(
                     circuit_dag, fixed_output_load_rel, T_spec, verbose_solver=SOLVER_VERBOSE
                )
                results_min_area[ratio] = {'status': status_area, 'T_spec': T_spec, 'min_area': min_area, 'final_delay': final_delay, 'sizes': final_sizes}

                # Result printing logic remains unchanged
                if status_area not in ["Setup Error", "SolverError", "Unexpected Solve Error"] and \
                   min_area is not None and final_delay is not None:
                     print(f" Status: {status_area}, Min Area: {min_area:.4f}, Achieved Delay: {final_delay:.6f}\n")
                elif status_area == cp.INFEASIBLE or status_area == cp.INFEASIBLE_INACCURATE:
                     print(f" Status: {status_area} (Constraint likely too tight for T_spec={T_spec:.6f})\n")
                else: print(f" Optimization Failed or Incomplete. Status: {status_area}\n")

            # --- Final Summary Table (Min Area Results) ---
            print("\n\n--- Summary of Minimum Area Results ---")
            print(f"{'Ratio':<6} | {'T_spec':<10} | {'Min Area':<10} | {'Achieved Delay':<15} | {'Status':<25}")
            print("-" * 6 + "-+-" + "-" * 10 + "-+-" + "-" * 10 + "-+-" + "-" * 15 + "-+-" + "-" * 25)
            for ratio in Tspec_ratios:
                data = results_min_area.get(ratio, {})
                t_spec_str = f"{data.get('T_spec', 0.0):.6f}"
                area_str = f"{data.get('min_area'):.4f}" if data.get('min_area') is not None and not math.isnan(data['min_area']) else "N/A"
                delay_str = f"{data.get('final_delay'):.6f}" if data.get('final_delay') is not None and not math.isnan(data['final_delay']) else "N/A"
                status_str = str(data.get('status', 'Not Run'))
                print(f"{ratio:<6.2f} | {t_spec_str:<10} | {area_str:<10} | {delay_str:<15} | {status_str:<25}")

            # Placeholder for Bonus Part (Slack-based optimization) - Not implemented here
            # bonus_active = False # Toggle
            # if bonus_active: print("\nBonus slack-based optimization not activated.")

        else:
            # T_wall optimization failed or returned non-optimal/invalid status/error
            print(f"\nOptimization for T_wall failed or did not yield a valid solution.")
            print(f"Final Status: {status_twall}")
            if T_wall is not None: print(f" Objective Value (possibly inaccurate): {T_wall}")
            # Fallback printing if sizes exist but were invalid or solve failed partially
            if sizes_twall:
                print(" Gate Sizes obtained (results might be invalid/partial):")
                for name, size in sorted(sizes_twall.items()):
                    size_val = f"{size:.4f}" if size is not None and not math.isnan(size) else "Invalid"
                    print(f" {name}: {size_val}")

    else:
        print(f"\nCould not proceed: Netlist parsing failed or yielded no gates.")

    print("\nScript finished.")

