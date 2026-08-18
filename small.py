# -*- coding: utf-8 -*-
"""
EE6332 Project Phase 1: GP-based Gate Sizing (v7 - No Error Handling)

Combines Verilog netlist parsing with GP formulation using CVXPY.
Uses Logical Effort (g, p) model.
Adds Max Input Capacitance Constraint.
Updates Gate Size definition (relative to unit gate of same type).
Updates Area definition (Sum of size).
Updates Delay formula (d = p + C_load_rel / s).
Adds function to find critical path for the T_wall result and print its gate sizes.
REMOVED ALL try...except BLOCKS and most explicit error handling returns/prints.
"""

import re
from collections import defaultdict
import cvxpy as cp
import numpy as np
import math
import sys
import os
# from contextlib import contextmanager # No longer needed without suppression
# import traceback # No longer needed without explicit except blocks

# --- Constants ---
# Tolerance for floating point comparisons in critical path finding
TOLERANCE = 1e-2 # Adjusted to 1e-2 as it might be too loose

# -----------------------------------------------------------------------------
# Verilog Netlist Parser (Handles Positional Ports)
# -----------------------------------------------------------------------------
class DAG:
    def __init__(self):
        self.graph = defaultdict(list)
        self.reverse_graph = defaultdict(list)
        self.gates = {} # {'type': gate_type, 'num_inputs': n, 'output': output_wire, 'inputs': [input_wires]}
        self.wire_to_gate = {} # Maps output wire -> gate instance driving it
        self.wire_fanout_gates = defaultdict(list) # Maps wire -> list of gates it fans out to
        self.primary_inputs = []
        self.primary_outputs = []
        self.wire_nodes = set()
        self.pi_fanout_gates = defaultdict(list) # Maps PI wire -> list of gates it fans out to

    def add_gate(self, gate_type, inst_name, output, inputs):
        # Simplified: Assume no redefinition or handle implicitly (last one wins)
        gate_type_lower = gate_type.lower()
        if gate_type_lower == "inverter": gate_type_lower = "inv"
        elif gate_type_lower == "buffer": gate_type_lower = "buf"

        num_inputs = len(inputs)

        self.gates[inst_name] = {
            'type': gate_type_lower, 'num_inputs': num_inputs,
            'output': output, 'inputs': inputs
        }
        self.wire_nodes.add(output)
        self.wire_nodes.update(inputs)

        # Simplified: Assume no multiple drivers or handle implicitly
        self.wire_to_gate[output] = inst_name

        for inp_wire in inputs:
            if inp_wire in self.wire_to_gate:
                source_gate_inst = self.wire_to_gate[inp_wire]
                self.graph[source_gate_inst].append(inst_name)
                self.reverse_graph[inst_name].append(source_gate_inst)
            elif inp_wire in self.primary_inputs:
                 self.pi_fanout_gates[inp_wire].append(inst_name)

            self.wire_fanout_gates[inp_wire].append(inst_name)


def parse_verilog_netlist(file_path):
    # NO try...except block here - FileNotFoundError or other parsing errors will propagate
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
    # Removed 'else' block printing warning

    output_match = re.search(r'output\s+(.*?);', content, re.DOTALL)
    if output_match:
        output_str = output_match.group(1).replace('\n', '').replace(' ', '')
        dag.primary_outputs = [out.strip() for out in output_str.split(',') if out.strip()]
        dag.wire_nodes.update(dag.primary_outputs)
    # Removed 'else' block printing warning

    wire_match = re.search(r'wire\s+(.*?);', content, re.DOTALL)
    if wire_match:
         wire_str = wire_match.group(1).replace('\n', '').replace(' ', '')
         declared_wires = {w.strip() for w in wire_str.split(',') if w.strip()}
         dag.wire_nodes.update(declared_wires)

    gate_pattern = re.compile(
        r'^\s*(\w+)\s+(\w+)\s*\((.*?)\);',
        re.IGNORECASE | re.MULTILINE
    )

    gates_found = 0
    for match in gate_pattern.finditer(content):
        gate_type = match.group(1).lower()
        if gate_type in ['module', 'input', 'output', 'wire', 'endmodule']: continue

        inst_name = match.group(2)
        ports_str = match.group(3).replace('\n', '').strip()
        ports = [p.strip() for p in ports_str.split(',') if p.strip()]

        if not ports: continue

        output_wire = ports[0]
        input_wires = ports[1:]

        # Simplified handling of buffer/inverter ports
        if not input_wires and gate_type in ['inv', 'buf', 'not', 'buffer']:
            if len(ports) == 2:
                 output_wire = ports[0]; input_wires = [ports[1]]
            else:
                 continue # Skip malformed inv/buf
        elif not input_wires:
             continue # Skip gates with no inputs if not inv/buf

        dag.add_gate(gate_type, inst_name, output_wire, input_wires)
        gates_found += 1

    dag.wire_nodes.update(dag.primary_inputs)
    dag.wire_nodes.update(dag.primary_outputs)

    # Removed check for gates_found == 0 returning None
    # If no gates found, dag.gates will be empty, later checks should handle this or fail naturally

    return dag # Returns DAG object, will raise exception if file not found or during processing

# -----------------------------------------------------------------------------
# Gate Delay and Capacitance Models (Logical Effort)
# -----------------------------------------------------------------------------
P_INV = 1.0

def get_gate_parasitic_delay(gate_type, num_inputs):
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf", "not", "buffer"]: return 1.0 * P_INV
    elif gate_type == "nand": return num_inputs * P_INV
    elif gate_type == "nor": return num_inputs * P_INV
    elif gate_type == "xor": return 4.0 * P_INV
    elif gate_type == "xnor": return 4.0 * P_INV
    elif gate_type == "and": return (num_inputs + 1) * P_INV
    elif gate_type == "or": return (num_inputs + 1) * P_INV
    else: return 1.0 * P_INV # Default for unknown

def get_gate_logical_effort(gate_type, num_inputs):
    gate_type = gate_type.lower()
    if num_inputs <= 0: return 1.0 # Should not happen
    if gate_type in ["inv", "buf", "not", "buffer"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type == "xor": return 4.0 # Simplified
    elif gate_type == "xnor": return 4.0 # Simplified
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0 # NAND + INV
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0 # NOR + INV
    else: return 1.0 # Default for unknown

def get_gate_input_capacitance_factor(gate_type, num_inputs):
    return get_gate_logical_effort(gate_type, num_inputs)

# --- Technology / Constraint Parameters ---
C_unit = 3.0
MAX_INPUT_CAP = 50.0
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0
MIN_GATE_SIZE = 1.0
MAX_GATE_SIZE = 64.0

# -----------------------------------------------------------------------------
# Helper Functions for Post-Optimization Analysis
# -----------------------------------------------------------------------------

def calculate_gate_delay(gate_name, solved_sizes, dag, p_params, g_params, C_load_fixed):
    """ Calculates the numerical delay of a single gate using the solved sizes. """
    # Rely on KeyError or TypeError if inputs are invalid, removed explicit checks/returns
    gate_info = dag.gates[gate_name]
    output_wire = gate_info['output']
    s_g = solved_sizes[gate_name] # Direct access, will raise KeyError if missing
    p_g = p_params[gate_name]    # Direct access, will raise KeyError if missing

    # Removed check for s_g <= 0, assuming solver respects pos=True constraint

    C_load_eff_val = 0.0
    fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gate_names:
        # Use get with default None to avoid KeyError inside loop, check for None
        s_fanout = solved_sizes.get(fanout_gate_name)
        g_fanout = g_params.get(fanout_gate_name)
        if s_fanout is not None and g_fanout is not None and s_fanout > 0: # Keep this check
            C_load_eff_val += g_fanout * s_fanout

    if output_wire in dag.primary_outputs:
        C_load_eff_val += C_load_fixed

    if C_load_eff_val < TOLERANCE:
        C_load_eff_val = C_unit

    # Will raise ZeroDivisionError if s_g is somehow zero
    gate_delay = p_g + C_load_eff_val / s_g
    return gate_delay

def find_critical_path_for_twall(dag, solved_arrival_times, solved_sizes, max_delay, p_params, g_params, C_load_fixed):
    """ Finds one critical path for T_wall results. Keeps internal logic checks. """
    critical_path_gates = []
    critical_po_wire = None
    critical_candidates = []

    for po_wire in dag.primary_outputs:
        arrival_time = solved_arrival_times.get(po_wire)
        if arrival_time is not None and abs(arrival_time - max_delay) < TOLERANCE:
             critical_candidates.append(po_wire)

    if not critical_candidates:
         # Removed print/warning, just return empty list on failure
         # Attempt fallback (simplified)
         max_at_found = -1.0
         max_at_wire = None
         for wire, at in solved_arrival_times.items():
              if at is not None and wire not in dag.primary_inputs and at > max_at_found:
                   max_at_found = at
                   max_at_wire = wire
         if max_at_wire and abs(max_at_found - max_delay) < TOLERANCE * 10:
              critical_po_wire = max_at_wire
         else:
              return [] # Failed to find start point
    else:
        critical_po_wire = critical_candidates[0]

    current_wire = critical_po_wire
    visited_gates = set()

    while current_wire is not None and current_wire not in dag.primary_inputs:
        # Use .get() and check for None to avoid KeyError, return [] on logic failure
        driver_gate = dag.wire_to_gate.get(current_wire)
        if driver_gate is None: return [] # Logical error: wire not driven
        if driver_gate in visited_gates: return critical_path_gates[::-1] # Cycle detected
        if driver_gate not in dag.gates: return [] # Logical error: gate not in DAG

        visited_gates.add(driver_gate)
        critical_path_gates.append(driver_gate)

        gate_info = dag.gates[driver_gate]
        current_arrival_time = solved_arrival_times.get(current_wire)
        if current_arrival_time is None: return [] # Logical error: arrival time missing

        gate_delay = calculate_gate_delay(driver_gate, solved_sizes, dag, p_params, g_params, C_load_fixed)

        latest_input_wire = None
        max_input_arrival_time = -1.0
        found_critical_input = False

        for input_wire in gate_info['inputs']:
            input_arrival_time = 0.0
            if input_wire not in dag.primary_inputs:
                input_arrival_time = solved_arrival_times.get(input_wire, 0.0) or 0.0

            if abs(current_arrival_time - (input_arrival_time + gate_delay)) < TOLERANCE:
                if input_arrival_time >= max_input_arrival_time - TOLERANCE:
                    latest_input_wire = input_wire
                    max_input_arrival_time = input_arrival_time
                    found_critical_input = True

        if not found_critical_input:
            # Fallback: latest arrival time
            latest_arrival_time_fallback = -1.0
            fallback_input_wire = None
            for input_wire in gate_info['inputs']:
                 input_at = 0.0 if input_wire in dag.primary_inputs else (solved_arrival_times.get(input_wire) or 0.0)
                 if input_at > latest_arrival_time_fallback:
                     latest_arrival_time_fallback = input_at
                     fallback_input_wire = input_wire
            if fallback_input_wire:
                 latest_input_wire = fallback_input_wire
            else:
                 return critical_path_gates[::-1] # Cannot determine input

        current_wire = latest_input_wire

    if current_wire in dag.primary_inputs:
        critical_path_gates.append(f"PI:{current_wire}")

    critical_path_gates.reverse()
    return critical_path_gates

# -----------------------------------------------------------------------------
# GP Formulation Functions
# -----------------------------------------------------------------------------

def setup_gp_parameters_and_constraints(dag, C_load_fixed, T_spec_value=None):
    """ Sets up common CVXPY elements. Assumes valid DAG. """
    # Removed initial checks for dag/dag.gates - rely on caller or later failures

    gate_sizes = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    arrival_times_vars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in dag.wire_nodes if wire not in dag.primary_inputs}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')

    p_params = {}
    g_params = {}
    for name, info in dag.gates.items():
         p_params[name] = get_gate_parasitic_delay(info['type'], info['num_inputs'])
         g_params[name] = get_gate_logical_effort(info['type'], info['num_inputs'])

    constraints = []

    # 1. Arrival time propagation constraints
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        if output_wire not in arrival_times_vars: continue

        s_g = gate_sizes[gate_name]
        load_terms = []
        fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
        for fanout_gate_name in fanout_gate_names:
             if fanout_gate_name in gate_sizes: # Keep this check
                 s_fanout = gate_sizes[fanout_gate_name]
                 g_fanout = g_params[fanout_gate_name]
                 load_terms.append(g_fanout * s_fanout)

        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed)

        C_load_eff = cp.sum(load_terms) if load_terms else C_unit
        gate_delay = p_params[gate_name] + (1/s_g) * C_load_eff # Can fail if s_g is 0

        input_arrival_vars_list = []
        has_pi_input = False
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs:
                has_pi_input = True
            elif input_wire in arrival_times_vars:
                input_arrival_vars_list.append(arrival_times_vars[input_wire])
            # else: implicitly assumes AT=0 if wire not found

        output_at_var = arrival_times_vars[output_wire]
        if not input_arrival_vars_list:
            constraints.append(gate_delay <= output_at_var)
        else:
            for at_in_var in input_arrival_vars_list:
                constraints.append(at_in_var + gate_delay <= output_at_var)
            if has_pi_input:
                 constraints.append(gate_delay <= output_at_var)

    # 2. Circuit Delay Capture constraint
    # Removed checks for dag.primary_outputs / po_constraints_added - assume valid inputs
    for po_wire in dag.primary_outputs:
         if po_wire in arrival_times_vars: # Keep this check
             constraints.append(arrival_times_vars[po_wire] <= T_max_delay_var)

    # 3. T_spec Constraint
    if T_spec_value is not None:
        constraints.append(T_max_delay_var <= T_spec_value)

    # 4. Gate size limits
    # Removed check for gate_sizes - assume gates exist
    for s_g in gate_sizes.values():
        constraints.append(s_g >= MIN_GATE_SIZE)
        constraints.append(s_g <= MAX_GATE_SIZE)

    # 5. Max Input Capacitance Constraint
    for pi_wire in dag.primary_inputs:
        pi_load_terms = []
        gates_driven_by_pi = dag.pi_fanout_gates.get(pi_wire, [])
        for gate_inst_name in gates_driven_by_pi:
            if gate_inst_name in gate_sizes: # Keep check
                s_inst = gate_sizes[gate_inst_name]
                g_inst = g_params[gate_inst_name]
                pi_load_terms.append(s_inst * g_inst)

        if pi_load_terms:
            total_pi_cap = cp.sum(pi_load_terms)
            constraints.append(total_pi_cap <= MAX_INPUT_CAP)

    # Removed check for empty constraints

    return gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params


def solve_gp_problem(problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=None):
    """ Common GP solver function. NO try...except. """
    solved_sizes = None
    solved_arrival_times = None
    final_delay = None
    solved_area = None

    # NO try...except block - Solver errors (like DcpError, SolverError) will propagate
    problem.solve(gp=True, solver=cp.SCS, verbose=False, max_iters=10000)

    # Keep basic checks on results, but don't treat as handled errors
    if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        final_delay = T_max_delay_var.value
        # Keep check for valid number, return None if invalid
        if final_delay is None or math.isnan(final_delay):
            return problem.status, None, None, None, None

        solved_sizes = {name: var.value for name, var in gate_sizes.items()}
        solved_arrival_times = {wire: var.value for wire, var in arrival_times_vars.items() if var.value is not None}
        for pi in dag.primary_inputs:
             solved_arrival_times[pi] = 0.0

        # Keep validation, return None if invalid
        if any(s is None or math.isnan(s) or s <= 0 for s in solved_sizes.values()):
            return problem.status, final_delay, None, None, None

        # Check for NaN arrival times, but don't prevent return
        # if any(at is None or math.isnan(at) for wire, at in solved_arrival_times.items() if wire not in dag.primary_inputs):
             # pass # Allow continuation

        if total_area_var is not None:
            solved_area = total_area_var.value
            if solved_area is None or math.isnan(solved_area):
                solved_area = None # Keep area as None if invalid

        return problem.status, final_delay, solved_area, solved_sizes, solved_arrival_times

    else:
        # Optimization failed (e.g., infeasible, unbounded) - return status and None
        # Removed print statement
        return problem.status, None, None, None, None

    # The 'except Exception as e:' block and its return are removed.


def solve_gp_for_twall(dag, C_load_fixed):
    """ Solves for T_wall. Assumes setup succeeds. """
    # Removed check for setup_result being None
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params = \
        setup_gp_parameters_and_constraints(dag, C_load_fixed)

    objective = cp.Minimize(T_max_delay_var)
    problem = cp.Problem(objective, constraints)

    # print("Solving for T_wall...") # Keep minimal progress print
    status, final_delay, _, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag
    )

    # Removed return "Setup Error" path
    return status, final_delay, solved_sizes, solved_arrival_times, p_params, g_params


def solve_gp_for_min_area(dag, C_load_fixed, T_spec_value):
    """ Solves for minimum area. Assumes setup succeeds. """
    # Removed check for setup_result being None
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params = \
        setup_gp_parameters_and_constraints(dag, C_load_fixed, T_spec_value=T_spec_value)

    area_terms = [s_var for s_var in gate_sizes.values()]
    total_area_var = cp.sum(area_terms)
    objective = cp.Minimize(total_area_var)

    problem = cp.Problem(objective, constraints)

    status, final_delay, solved_area, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=total_area_var
    )

    # Removed check for delay violation warning/status modification
    # if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay is not None:
    #     if final_delay > T_spec_value * (1 + TOLERANCE * 10):
    #         pass

    # Removed return "Setup Error" path
    return status, solved_area, final_delay, solved_sizes, solved_arrival_times, p_params, g_params

# -----------------------------------------------------------------------------
# Main Execution Logic
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    netlist_file = ""
    # Removed try...except EOFError around input
    # netlist_file = "path/to/your/c17.v" # Example: Pre-set file for testing
    if not netlist_file:
        netlist_file = input("Enter the path to the Verilog netlist file: ")
    # If input fails, EOFError will propagate. Removed sys.exit(1)

    fixed_output_load = DEFAULT_FIXED_OUTPUT_LOAD
    max_input_cap_constr = MAX_INPUT_CAP

    print(f"--- Configuration ---")
    print(f"Netlist: {netlist_file}")
    print(f"Fixed PO Load (relative to C_unit): {fixed_output_load:.1f}")
    print(f"Max PI Load Constraint (relative to C_unit): {max_input_cap_constr:.1f}")
    print(f"Gate Size Range: [{MIN_GATE_SIZE:.1f}, {MAX_GATE_SIZE:.1f}]")
    print(f"C_unit: {C_unit}")
    print(f"--------------------\n")

    # If parsing fails, exception will propagate here
    circuit_dag = parse_verilog_netlist(netlist_file)

    # Keep basic check: proceed only if DAG has gates
    if circuit_dag and circuit_dag.gates:
        print(f"\n--- Running T_wall (Minimum Delay) Optimization ---")
        # If solve_gp_for_twall fails internally (e.g., solver error), exception propagates
        status_twall, T_wall, sizes_twall, ats_twall, p_params, g_params = solve_gp_for_twall(
            circuit_dag, fixed_output_load
        )

        # Keep check for valid results (not None) before proceeding
        if T_wall is not None and sizes_twall is not None and ats_twall is not None:
            print(f"Optimization Status: {status_twall}")
            print(f"===> Minimum Possible Delay (T_wall): {T_wall:.6f}\n")

            print("--- Critical Path Analysis for T_wall ---")
            critical_path_twall = find_critical_path_for_twall(
                circuit_dag, ats_twall, sizes_twall, T_wall, p_params, g_params, fixed_output_load
            )

            if critical_path_twall:
                print("Critical Path Sequence:")
                print(" -> ".join(critical_path_twall))
                print("\nGate Sizes on Critical Path:")
                for gate_name in critical_path_twall:
                    if gate_name.startswith("PI:"): continue
                    size = sizes_twall.get(gate_name)
                    if size is not None:
                        print(f"  {gate_name}: {size:.4f}")
                    else:
                        print(f"  {gate_name}: Size not found!") # Keep logical check print
            else:
                # Path finding failed logically
                print("Could not determine critical path for T_wall.")
                print("\n--- All Gate Sizes for T_wall ---") # Print all sizes as fallback
                for name, size in sorted(sizes_twall.items()):
                     print(f"  {name}: {size:.4f}")

            print("-" * 20 + "\n")

            # --- Run Minimum Area Optimizations ---
            Tspec_ratios = [1.05, 1.1, 1.2, 1.3, 1.4, 1.5]
            results_min_area = {}

            print(f"\n--- Running Minimum Area Optimizations for T_spec = T_wall * Ratio ---")
            for ratio in Tspec_ratios:
                T_spec = T_wall * ratio
                print(f"-- Ratio {ratio:.2f} (T_spec = {T_spec:.6f}) --")

                # If solve_gp_for_min_area fails, exception propagates
                status_area, min_area, final_delay, final_sizes, _, _, _ = solve_gp_for_min_area(
                    circuit_dag, fixed_output_load, T_spec
                )

                results_min_area[ratio] = {
                    'status': status_area, 'T_spec': T_spec,
                    'min_area': min_area, 'final_delay': final_delay,
                }

                # Keep summary print based on whether results are None
                if min_area is not None and final_delay is not None:
                    print(f"  Status: {status_area}, Min Area: {min_area:.4f}, Achieved Delay: {final_delay:.6f}\n")
                else: # Handles INFEASIBLE or other non-optimal statuses from solver
                     print(f"  Failed or Incomplete. Status: {status_area}\n")


            # --- Final Summary Table ---
            print("\n\n--- Summary of Minimum Area Results ---")
            print("Ratio | T_spec   | Min Area | Achieved Delay | Status")
            print("------|----------|----------|----------------|---------------------")
            for ratio in Tspec_ratios:
                 data = results_min_area.get(ratio, {})
                 area_str = f"{data.get('min_area'):.4f}" if data.get('min_area') is not None else "N/A"
                 delay_str = f"{data.get('final_delay'):.6f}" if data.get('final_delay') is not None else "N/A"
                 status_str = str(data.get('status', 'Not Run'))
                 print(f"{ratio:<5.2f} | {data.get('T_spec', 0.0):<8.6f} | {area_str:<8} | {delay_str:<14} | {status_str}")

        else:
            # This block now primarily catches cases where the solver finishes but returns None/invalid results
            # It will NOT be reached if an exception occurred during solving.
            print(f"\nOptimization for T_wall finished with status {status_twall}, but results are invalid.")
            if T_wall is not None: print(f"  Achieved Delay (possibly inaccurate): {T_wall}")
            if sizes_twall:
                 print("  Partial Gate Sizes (Results Invalid):")
                 for name, size in sorted(sizes_twall.items()):
                      size_val = f"{size:.4f}" if size is not None and not math.isnan(size) else "Invalid"
                      print(f"    {name}: {size_val}")

    # Removed final elif/else blocks for parsing failure/no gates, as exceptions handle this now.

    print("\nScript finished.")