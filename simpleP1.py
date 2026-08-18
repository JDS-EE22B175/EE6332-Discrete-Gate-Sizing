# -*- coding: utf-8 -*-
"""
EE6332 Project Phase 1: GP-based Gate Sizing (v5 - Critical Path for Twall)

Combines Verilog netlist parsing with GP formulation using CVXPY.
Uses Logical Effort (g, p) model.
Adds Max Input Capacitance Constraint.
Updates Gate Size definition (relative to unit gate of same type).
Updates Area definition (Sum of size).
Updates Delay formula (d = p + C_load_rel / s).
Adds function to find critical path specifically for the T_wall result.
"""

import re
from collections import defaultdict
import cvxpy as cp
import numpy as np
import math
import sys
import os
from contextlib import contextmanager
import traceback

# --- Constants ---
# Tolerance for floating point comparisons in critical path finding
TOLERANCE = 1e-6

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
        if inst_name in self.gates:
            pass # Allow redefinition, last one wins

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

        if output in self.wire_to_gate:
             pass # Allow multiple drivers (though unusual in standard cells)
        self.wire_to_gate[output] = inst_name

        for inp_wire in inputs:
            # Build forward/reverse graph edges based on *driving gate*
            if inp_wire in self.wire_to_gate:
                source_gate_inst = self.wire_to_gate[inp_wire]
                self.graph[source_gate_inst].append(inst_name)
                self.reverse_graph[inst_name].append(source_gate_inst)
            # Track PI fanout for input cap constraint
            elif inp_wire in self.primary_inputs:
                 self.pi_fanout_gates[inp_wire].append(inst_name)

            # Track fanout gates for each wire (needed for load calculation)
            self.wire_fanout_gates[inp_wire].append(inst_name)


def parse_verilog_netlist(file_path):
    dag = DAG()
    try:
        with open(file_path, 'r') as file:
            lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]
        content = "\n".join(lines)

        module_match = re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL)

        input_match = re.search(r'input\s+(.*?);', content, re.DOTALL)
        if input_match:
            input_str = input_match.group(1).replace('\n', '').replace(' ', '')
            dag.primary_inputs = [inp.strip() for inp in input_str.split(',') if inp.strip()]
            dag.wire_nodes.update(dag.primary_inputs)
        else:
            print("Warning: Could not find primary input declarations.")

        output_match = re.search(r'output\s+(.*?);', content, re.DOTALL)
        if output_match:
            output_str = output_match.group(1).replace('\n', '').replace(' ', '')
            dag.primary_outputs = [out.strip() for out in output_str.split(',') if out.strip()]
            dag.wire_nodes.update(dag.primary_outputs)
        else:
            print("Warning: Could not find primary output declarations.")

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

            if not input_wires and gate_type in ['inv', 'buf', 'not', 'buffer'] and len(ports) == 2:
                 output_wire = ports[0]; input_wires = [ports[1]]
            elif not input_wires and gate_type in ['inv', 'buf', 'not', 'buffer']:
                 continue
            elif not input_wires:
                 continue

            dag.add_gate(gate_type, inst_name, output_wire, input_wires)
            gates_found += 1

        dag.wire_nodes.update(dag.primary_inputs)
        dag.wire_nodes.update(dag.primary_outputs)

        if gates_found == 0 and not dag.gates:
            print("Error: No valid gate instances found in the netlist.")
            return None
        return dag

    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return None
    except Exception as e:
        print(f"Error parsing Verilog file: {e}")
        traceback.print_exc()
        return None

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
    else: return 1.0 * P_INV

def get_gate_logical_effort(gate_type, num_inputs):
    gate_type = gate_type.lower()
    if num_inputs <= 0: return 1.0
    if gate_type in ["inv", "buf", "not", "buffer"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type == "xor": return 4.0
    elif gate_type == "xnor": return 4.0
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0
    else: return 1.0

def get_gate_input_capacitance_factor(gate_type, num_inputs):
    return get_gate_logical_effort(gate_type, num_inputs)

# --- Technology / Constraint Parameters ---
# Values from the provided script
C_unit = 3.0
MAX_INPUT_CAP = 50.0
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0
MIN_GATE_SIZE = 1.0
MAX_GATE_SIZE = 64.0

# -----------------------------------------------------------------------------
# Helper Functions for Post-Optimization Analysis
# -----------------------------------------------------------------------------

def calculate_gate_delay(gate_name, solved_sizes, dag, p_params, g_params, C_load_fixed):
    """
    Calculates the numerical delay of a single gate using the solved sizes.

    Args:
        gate_name (str): The instance name of the gate.
        solved_sizes (dict): Dictionary mapping gate names to their solved sizes.
        dag (DAG): The circuit DAG object.
        p_params (dict): Dictionary of parasitic delays for each gate instance.
        g_params (dict): Dictionary of logical efforts for each gate instance.
        C_load_fixed (float): Fixed load capacitance at primary outputs.

    Returns:
        float: The calculated delay of the gate. Returns 0.0 if calculation fails.
    """
    if gate_name not in solved_sizes or gate_name not in dag.gates:
        # print(f"Warning: Cannot calculate delay for gate '{gate_name}', missing size or gate info.")
        return 0.0

    gate_info = dag.gates[gate_name]
    output_wire = gate_info['output']
    s_g = solved_sizes.get(gate_name) # Use .get for safety, though check already done
    p_g = p_params.get(gate_name)

    if s_g is None or p_g is None or s_g <= 0: # Added check for invalid size/params
         print(f"Warning: Invalid size ({s_g}) or parasitic delay ({p_g}) for gate '{gate_name}'. Cannot calculate delay.")
         return 0.0


    # Calculate effective load capacitance using solved sizes
    C_load_eff_val = 0.0
    fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gate_names:
        s_fanout = solved_sizes.get(fanout_gate_name)
        g_fanout = g_params.get(fanout_gate_name)
        if s_fanout is not None and g_fanout is not None and s_fanout > 0: # Check fanout validity
            C_load_eff_val += g_fanout * s_fanout # C_in = s * g
        # else: print(f"Warning: Fanout gate '{fanout_gate_name}' for load calculation has invalid size/g or not found.")

    # Add fixed PO load if applicable
    if output_wire in dag.primary_outputs:
        C_load_eff_val += C_load_fixed

    # Handle case of zero load (assign minimal load to prevent division by zero)
    if C_load_eff_val < TOLERANCE:
        C_load_eff_val = C_unit # Use C_unit as a minimal load

    # Gate delay: d = p + C_load_eff / s
    gate_delay = p_g + C_load_eff_val / s_g
    return gate_delay

def find_critical_path_for_twall(dag, solved_arrival_times, solved_sizes, max_delay, p_params, g_params, C_load_fixed):
    """
    Finds one critical path corresponding to the T_wall result by tracing back
    from a critical primary output.

    Args:
        dag (DAG): The circuit DAG object.
        solved_arrival_times (dict): Wire name -> solved arrival time.
        solved_sizes (dict): Gate name -> solved size.
        max_delay (float): The calculated T_wall (max circuit delay).
        p_params (dict): Parasitic delays for each gate instance.
        g_params (dict): Logical efforts for each gate instance.
        C_load_fixed (float): Fixed load capacitance at primary outputs.

    Returns:
        list: A list of gate instance names representing one critical path
              from PI to PO, or an empty list if path cannot be found.
              Primary inputs are marked as "PI:<wire_name>".
    """
    critical_path_gates = []
    critical_po_wire = None

    # 1. Find a primary output wire with arrival time close to max_delay
    critical_candidates = []
    for po_wire in dag.primary_outputs:
        arrival_time = solved_arrival_times.get(po_wire)
        if arrival_time is not None and abs(arrival_time - max_delay) < TOLERANCE:
             critical_candidates.append(po_wire) # Collect all critical POs

    if not critical_candidates:
         print(f"Warning: Could not find a primary output matching T_wall ({max_delay:.6f}) within tolerance.")
         # Fallback: Find the wire (PO or internal) with the absolute max arrival time
         max_at_found = -1.0
         max_at_wire = None
         for wire, at in solved_arrival_times.items():
              # Check if wire is driven by a gate (i.e., not a PI)
              if at is not None and wire not in dag.primary_inputs and at > max_at_found:
                   max_at_found = at
                   max_at_wire = wire
         if max_at_wire and abs(max_at_found - max_delay) < TOLERANCE * 10: # Looser tolerance for fallback
              print(f"  -> Using wire '{max_at_wire}' (AT: {max_at_found:.6f}) as fallback start point.")
              critical_po_wire = max_at_wire
         else:
              print(f"  -> Could not identify a starting wire. Max delay reported: {max_delay:.6f}, Max AT found in results: {max_at_found:.6f}")
              return []
    else:
        # If multiple POs are critical, just pick the first one found
        critical_po_wire = critical_candidates[0]
        if len(critical_candidates) > 1:
             print(f"Note: Multiple critical primary outputs found ({critical_candidates}). Tracing path from '{critical_po_wire}'.")


    # 2. Trace back from the critical wire
    current_wire = critical_po_wire
    visited_gates = set() # To prevent infinite loops if structure is unexpected

    while current_wire is not None and current_wire not in dag.primary_inputs:
        # Find the gate driving this wire
        driver_gate = dag.wire_to_gate.get(current_wire)

        if driver_gate is None:
            print(f"Error during trace: Wire '{current_wire}' has no driver gate in map.")
            return [] # Cannot continue trace

        if driver_gate in visited_gates:
            print(f"Error during trace: Cycle detected or gate '{driver_gate}' visited twice. Aborting trace.")
            return critical_path_gates[::-1] # Return partial path found so far

        if driver_gate not in dag.gates:
             print(f"Error during trace: Driver gate '{driver_gate}' for wire '{current_wire}' not found in DAG gates.")
             return []

        visited_gates.add(driver_gate)
        critical_path_gates.append(driver_gate)

        gate_info = dag.gates[driver_gate]
        current_arrival_time = solved_arrival_times.get(current_wire)
        # Recalculate gate delay using solved sizes for accuracy check
        gate_delay = calculate_gate_delay(driver_gate, solved_sizes, dag, p_params, g_params, C_load_fixed)

        if current_arrival_time is None:
             print(f"Error during trace: Arrival time for critical wire '{current_wire}' is missing.")
             return []

        # Find the input wire that determined the arrival time at the current wire
        latest_input_wire = None
        max_input_arrival_time = -1.0 # Track the actual arrival time of the critical input
        found_critical_input = False

        for input_wire in gate_info['inputs']:
            input_arrival_time = 0.0 # Assume 0 for primary inputs
            if input_wire not in dag.primary_inputs:
                input_arrival_time = solved_arrival_times.get(input_wire, 0.0)
                if input_arrival_time is None: input_arrival_time = 0.0 # Handle potential None

            # Check if arrival_time[current] approx equals arrival_time[input] + gate_delay
            if abs(current_arrival_time - (input_arrival_time + gate_delay)) < TOLERANCE:
                # This input is potentially critical. Pick the one with the latest arrival time among matching ones.
                if input_arrival_time >= max_input_arrival_time - TOLERANCE: # Use >= to prefer actual signal path
                    latest_input_wire = input_wire
                    max_input_arrival_time = input_arrival_time
                    found_critical_input = True

        if not found_critical_input:
            # If no input matches perfectly (e.g., tolerance issue, or GP solver inaccuracy slightly violates constraint)
            # Fallback: Pick the input with the absolutely latest arrival time numerically.
            latest_arrival_time_fallback = -1.0
            fallback_input_wire = None
            for input_wire in gate_info['inputs']:
                 input_at = 0.0 if input_wire in dag.primary_inputs else solved_arrival_times.get(input_wire, 0.0)
                 if input_at is None: input_at = 0.0
                 if input_at > latest_arrival_time_fallback:
                     latest_arrival_time_fallback = input_at
                     fallback_input_wire = input_wire
            if fallback_input_wire:
                 print(f"Warning: Could not find exact critical input for {driver_gate} via delay calculation. Using latest arrival input '{fallback_input_wire}' (AT: {latest_arrival_time_fallback:.6f}) as fallback.")
                 latest_input_wire = fallback_input_wire
            else:
                 print(f"Error during trace: Cannot determine critical input for gate '{driver_gate}'. Inputs: {gate_info['inputs']}.")
                 return critical_path_gates[::-1] # Return partial path

        current_wire = latest_input_wire # Move to the critical input wire for next iteration

    # 3. Add the final Primary Input if trace ended there
    if current_wire in dag.primary_inputs:
        critical_path_gates.append(f"PI:{current_wire}") # Mark PIs clearly

    # 4. The path is built backwards, so reverse it for PI -> PO order
    critical_path_gates.reverse()
    return critical_path_gates

# -----------------------------------------------------------------------------
# GP Formulation Functions
# -----------------------------------------------------------------------------

def setup_gp_parameters_and_constraints(dag, C_load_fixed, T_spec_value=None):
    """
    Sets up common CVXPY elements, returning necessary items for solving & analysis.
    Returns tuple: (gate_sizes, arrival_times, T_max_delay_var, constraints, p_params, g_params)
    or Nones on error.
    """
    if not dag or not dag.gates:
         print("Error: Cannot set up GP problem - DAG is empty or contains no gates.")
         return None, None, None, None, None, None

    gate_sizes = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    # Ensure arrival times cover PIs too, although their values are implicitly 0.
    # The critical path trace logic assumes AT=0 for PIs.
    arrival_times = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in dag.wire_nodes if wire not in dag.primary_inputs}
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
        if output_wire not in arrival_times: # Skip if output wire somehow isn't in the AT map (e.g., only drives PIs? Should not happen)
             print(f"Warning: Output wire '{output_wire}' of gate '{gate_name}' not found in arrival time variables. Skipping constraints for it.")
             continue
        s_g = gate_sizes[gate_name]

        load_terms = []
        fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
        for fanout_gate_name in fanout_gate_names:
             if fanout_gate_name in gate_sizes:
                 s_fanout = gate_sizes[fanout_gate_name]
                 g_fanout = g_params[fanout_gate_name]
                 load_terms.append(g_fanout * s_fanout)

        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed)

        C_load_eff = cp.sum(load_terms) if load_terms else C_unit # Use C_unit if no load
        # Check for division by zero potential if s_g could be non-positive (shouldn't happen with pos=True)
        gate_delay = p_params[gate_name] + (1/s_g) * C_load_eff

        # Arrival time constraint: a_out >= max(a_in) + d_gate
        input_arrival_vars = []
        has_non_pi_input = False
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs:
                continue # Arrival time is 0, handled below
            elif input_wire in arrival_times:
                input_arrival_vars.append(arrival_times[input_wire])
                has_non_pi_input = True
            else:
                 # This case means an input wire is not a PI and not an output of another gate
                 print(f"Warning: Input wire '{input_wire}' for gate '{gate_name}' is not a PI and not in arrival time variables. Assuming AT=0.")

        # Apply constraints: AT[output] >= AT[input] + delay for *all* inputs
        # Constraint formulation for max(inputs) + delay <= output
        if not input_arrival_vars: # All inputs are PIs (or warnings occurred)
            constraints.append(gate_delay <= arrival_times[output_wire]) # AT[output] >= 0 + delay
        else:
            for at_in_var in input_arrival_vars:
                constraints.append(at_in_var + gate_delay <= arrival_times[output_wire])
            # Also need constraint for paths starting from PIs feeding this gate
            if len(input_arrival_vars) < len(gate_info['inputs']): # Checks if there were any PI inputs
                 constraints.append(gate_delay <= arrival_times[output_wire]) # AT[output] >= 0 + delay


    # 2. Circuit Delay Capture constraint
    if not dag.primary_outputs:
        print("Error: No primary outputs found.")
        return None, None, None, None, None, None
    po_constraints_added = 0
    for po_wire in dag.primary_outputs:
         if po_wire in arrival_times:
            constraints.append(arrival_times[po_wire] <= T_max_delay_var)
            po_constraints_added += 1
         # else: # PO wire might not be driven by a gate if it's directly connected to PI or floating
              # print(f"Warning: Primary output '{po_wire}' is not driven by a gate output present in arrival time variables.")
            pass # Allow this, but it won't constrain T_max
    if po_constraints_added == 0:
        print("Error: None of the primary outputs are driven by gates included in the timing analysis.")
        return None, None, None, None, None, None

    # 3. T_spec Constraint
    if T_spec_value is not None:
        constraints.append(T_max_delay_var <= T_spec_value)

    # 4. Gate size limits
    if not gate_sizes:
        print("Error: No gate size variables created.")
        return None, None, None, None, None, None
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
                g_inst = g_params[gate_inst_name]
                pi_load_terms.append(s_inst * g_inst)

        if pi_load_terms:
            total_pi_cap = cp.sum(pi_load_terms)
            constraints.append(total_pi_cap <= MAX_INPUT_CAP)

    if not constraints:
        print("Error: No constraints generated.")
        return None, None, None, None, None, None

    return gate_sizes, arrival_times, T_max_delay_var, constraints, p_params, g_params


def solve_gp_problem(problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=None):
    """
    Common GP solver function, returns results needed for analysis including arrival times.

    Args:
        problem: The CVXPY problem object.
        gate_sizes: Dict of gate size CVXPY variables.
        arrival_times_vars: Dict of arrival time CVXPY variables (wire -> var).
        T_max_delay_var: CVXPY variable for max delay.
        dag: The DAG object (needed to add PI arrival times).
        total_area_var: Optional CVXPY variable for total area.

    Returns:
        Tuple: (status, final_delay, solved_area, solved_sizes, solved_arrival_times)
               solved_arrival_times includes PIs mapped to 0.0.
               Returns Nones for results on failure.
    """
    solved_sizes = None
    solved_arrival_times = None
    final_delay = None
    solved_area = None

    try:
        # Use SCS solver, verbose=False suppresses solver console output
        problem.solve(gp=True, solver=cp.SCS, verbose=False, max_iters=10000) # Allow more iterations
        # Optional: Add requires_grad=True if using solvers that support it and need gradients later
        # problem.solve(gp=True, solver=cp.SCS, verbose=False, max_iters=10000, requires_grad=True)

        if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            final_delay = T_max_delay_var.value
            if final_delay is None or math.isnan(final_delay):
                print(f"Warning: Solver status {problem.status}, but result T_max is invalid ({final_delay}).")
                return problem.status, None, None, None, None

            # Extract results only if delay is valid
            solved_sizes = {name: var.value for name, var in gate_sizes.items()}

            # Extract solved arrival times and add PIs with AT=0
            solved_arrival_times = {wire: var.value for wire, var in arrival_times_vars.items() if var.value is not None}
            for pi in dag.primary_inputs:
                 solved_arrival_times[pi] = 0.0 # Explicitly set PI arrival time

            # Validate sizes
            if any(s is None or math.isnan(s) or s <= 0 for s in solved_sizes.values()): # Check for non-positive sizes too
                print("Warning: Solver status optimal/inaccurate, but some gate sizes are invalid (None/NaN/<=0).")
                # Filter out invalid sizes? Or return failure? Returning failure is safer.
                return problem.status, final_delay, None, None, None # Indicate failure

            # Validate arrival times (check for None, NaN can occur) - None already filtered
            if any(math.isnan(at) for at in solved_arrival_times.values()):
                 print("Warning: Solver status optimal/inaccurate, but some arrival times are NaN.")
                 # Path tracing might fail. Allow continuing but with potential issues.

            if total_area_var is not None:
                solved_area = total_area_var.value
                if solved_area is None or math.isnan(solved_area):
                    print(f"Warning: Solver status {problem.status}, but result Area is invalid ({solved_area}).")
                    solved_area = None # Report area as None

            # Add check: Final delay should match the max arrival time at POs
            max_po_at = 0.0
            for po in dag.primary_outputs:
                 po_at = solved_arrival_times.get(po)
                 if po_at is not None: max_po_at = max(max_po_at, po_at)

            if abs(final_delay - max_po_at) > TOLERANCE * 100: # Looser tolerance for this check
                 print(f"Warning: Solver T_max ({final_delay:.6f}) differs significantly from max PO arrival time ({max_po_at:.6f}).")


            return problem.status, final_delay, solved_area, solved_sizes, solved_arrival_times

        else:
            print(f"Optimization failed. Status: {problem.status}")
            return problem.status, None, None, None, None

    except Exception as e:
        print(f"Error during GP solving: {e}")
        traceback.print_exc()
        return "Solver Error", None, None, None, None


def solve_gp_for_twall(dag, C_load_fixed):
    """
    Solves the GP problem to find T_wall and returns results for critical path analysis.

    Returns:
        Tuple: (status, T_wall_value, solved_sizes, solved_arrival_times, p_params, g_params)
               Returns Nones for results on failure.
    """
    setup_result = setup_gp_parameters_and_constraints(dag, C_load_fixed)
    if setup_result[0] is None:
        return "Setup Error", None, None, None, None, None

    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params = setup_result

    objective = cp.Minimize(T_max_delay_var)
    problem = cp.Problem(objective, constraints)

    print("Solving for T_wall...")
    status, final_delay, _, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag
    )

    # Return parameters needed for critical path analysis
    return status, final_delay, solved_sizes, solved_arrival_times, p_params, g_params


def solve_gp_for_min_area(dag, C_load_fixed, T_spec_value):
    """
    Solves the GP problem for minimum area subject to T_spec.
    (Returns results including arrival times, p/g params - although not used in main loop currently for this)
    """
    setup_result = setup_gp_parameters_and_constraints(
        dag, C_load_fixed, T_spec_value=T_spec_value
    )
    if setup_result[0] is None:
         return "Setup Error", None, None, None, None, None, None

    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params = setup_result

    # Objective: Minimize Total Area = Sum(s_g)
    area_terms = [s_var for s_var in gate_sizes.values()]
    total_area_var = cp.sum(area_terms)
    objective = cp.Minimize(total_area_var)

    problem = cp.Problem(objective, constraints)

    print(f"Solving for Min Area (T_spec = {T_spec_value:.6f})...")
    status, final_delay, solved_area, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=total_area_var
    )

    # Check delay constraint violation post-solve
    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay is not None:
        if final_delay > T_spec_value * (1 + TOLERANCE * 10): # Use tolerance
            print(f"Warning: Solver status {status}, achieved delay {final_delay:.6f} slightly exceeds T_spec {T_spec_value:.6f}.")
            # status = status + "_DelayViolation" # Example: Modify status if needed

    # Return analysis parameters even if not immediately used in the main loop for min_area
    return status, solved_area, final_delay, solved_sizes, solved_arrival_times, p_params, g_params

# -----------------------------------------------------------------------------
# Main Execution Logic
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    netlist_file = ""
    try:
        # Example: Automatically use a test file if needed, or prompt
        # netlist_file = "benchmark_circuits/c17.v" # Or other benchmark
        if not netlist_file:
            netlist_file = input("Enter the path to the Verilog netlist file: ")
    except EOFError:
        print("No input file provided. Exiting.")
        sys.exit(1)

    # Configuration from script
    fixed_output_load = DEFAULT_FIXED_OUTPUT_LOAD
    max_input_cap_constr = MAX_INPUT_CAP

    print(f"--- Configuration ---")
    print(f"Netlist: {netlist_file}")
    print(f"Fixed PO Load (relative to C_unit): {fixed_output_load:.1f}")
    print(f"Max PI Load Constraint (relative to C_unit): {max_input_cap_constr:.1f}")
    print(f"Gate Size Range: [{MIN_GATE_SIZE:.1f}, {MAX_GATE_SIZE:.1f}]")
    print(f"C_unit: {C_unit}")
    print(f"--------------------\n")

    circuit_dag = parse_verilog_netlist(netlist_file)

    if circuit_dag and circuit_dag.gates:
        print(f"\n--- Running T_wall (Minimum Delay) Optimization ---")
        status_twall, T_wall, sizes_twall, ats_twall, p_params, g_params = solve_gp_for_twall(
            circuit_dag, fixed_output_load
        )

        if T_wall is not None and sizes_twall is not None and ats_twall is not None and status_twall not in ["Setup Error", "Solver Error"]:
            print(f"Optimization Status: {status_twall}")
            print(f"===> Minimum Possible Delay (T_wall): {T_wall:.6f}\n")

            print("--- Gate Sizes for T_wall ---")
            for name, size in sorted(sizes_twall.items()):
                print(f"  {name}: {size:.4f}")
            print("-" * 20)

            print("--- Critical Path for T_wall ---")
            # **** Call the new critical path function ****
            critical_path_twall = find_critical_path_for_twall(
                circuit_dag, ats_twall, sizes_twall, T_wall, p_params, g_params, fixed_output_load
            )
            if critical_path_twall:
                print(" -> ".join(critical_path_twall))
            else:
                print("Could not determine critical path for T_wall.")
            print("-" * 20 + "\n")


            # --- Run Minimum Area Optimizations for different T_spec ---
            Tspec_ratios = [1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0] # Example ratios
            results_min_area = {}

            print(f"\n--- Running Minimum Area Optimizations for T_spec = T_wall * Ratio ---")
            for ratio in Tspec_ratios:
                T_spec = T_wall * ratio
                print(f"\n-- Ratio {ratio:.2f} (T_spec = {T_spec:.6f}) --")

                # Note: solve_gp_for_min_area now also returns ats, p, g but they aren't used here
                status_area, min_area, final_delay, final_sizes, _, _, _ = solve_gp_for_min_area(
                    circuit_dag, fixed_output_load, T_spec
                )

                results_min_area[ratio] = {
                    'status': status_area,
                    'T_spec': T_spec,
                    'min_area': min_area,
                    'final_delay': final_delay,
                    'gate_sizes': final_sizes # Store sizes if needed later for inspection
                }

                # Print immediate result for this ratio
                if min_area is not None and status_area not in ["Setup Error", "Solver Error", cp.INFEASIBLE]:
                    print(f"  Status: {status_area}, Min Area: {min_area:.4f}, Achieved Delay: {final_delay:.6f}")
                    # Optional: Print sizes for min_area results too if desired
                    # if final_sizes:
                    #     print("  --- Gate Sizes ---")
                    #     for name, size in sorted(final_sizes.items()): print(f"    {name}: {size:.4f}")

                elif status_area == cp.INFEASIBLE:
                     print(f"  Status: {status_area} (T_spec likely infeasible)")
                else:
                     print(f"  Failed or Incomplete. Status: {status_area}")


            # --- Final Summary Table ---
            print("\n\n--- Summary of Minimum Area Results ---")
            print("Ratio | T_spec   | Min Area | Achieved Delay | Status")
            print("------|----------|----------|----------------|---------------------")
            for ratio in Tspec_ratios: # Iterate in the same order as calculation
                 data = results_min_area.get(ratio, {}) # Get data safely
                 area_str = f"{data.get('min_area'):.4f}" if data.get('min_area') is not None else "N/A"
                 delay_str = f"{data.get('final_delay'):.6f}" if data.get('final_delay') is not None else "N/A"
                 status_str = str(data.get('status', 'Not Run')) # Ensure status is string
                 print(f"{ratio:<5.2f} | {data.get('T_spec', 0.0):<8.6f} | {area_str:<8} | {delay_str:<14} | {status_str}")

        else:
            print(f"\nFailed to calculate T_wall. Status: {status_twall}. Aborting detailed analysis.")
            # Print partial results if they exist
            if T_wall is not None: print(f"  Achieved Delay (possibly inaccurate): {T_wall}")
            if sizes_twall:
                 print("  Partial Gate Sizes (Optimization Failed/Inaccurate):")
                 for name, size in sorted(sizes_twall.items()):
                      size_val = f"{size:.4f}" if size is not None and not math.isnan(size) else "Invalid"
                      print(f"    {name}: {size_val}")


    elif circuit_dag is None:
        print("\nNetlist parsing failed. Cannot proceed.")
    else: # circuit_dag exists but has no gates
        print("\nNetlist parsed, but no gate instances were found. Cannot perform sizing.")

    print("\nScript finished.")
