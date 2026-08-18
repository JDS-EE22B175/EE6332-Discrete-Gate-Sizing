# -*- coding: utf-8 -*-
"""
EE6332 Project Phase 1: GP-based Gate Sizing (GPkit + Mosek)

Implements Geometric Programming (GP) based gate sizing using GPkit
with the MOSEK solver, based on Verilog netlist parsing and Logical Effort.

- Solves for T_wall (minimum circuit delay).
- Solves for Minimum Area under T_spec constraints.
- Identifies and analyzes the critical path for the T_wall solution.
- Uses specified load and input capacitance constraints.
- Requires GPkit and a working Mosek installation/license.
"""

import re
from collections import defaultdict
# Use GPkit instead of CVXPY
try:
    from gpkit import Variable, VectorVariable, Model, units
    from gpkit.exceptions import PrimalInfeasible, SolutionError
except ImportError:
    print("Error: GPkit not found. Please install it (`pip install gpkit`)")
    exit(1)
    
    
# Check for Mosek availability early (optional but good practice)
try:
    import gpkit.build
    # This doesn't guarantee a license, but checks basic integration setup
    # gpkit.build.check_usable_solvers()
    if 'mosek' not in gpkit.settings['installed_solvers']:
         print("Warning: Mosek does not appear to be installed or configured for GPkit.")
         # Optionally exit or let it fail later during solve
except Exception as e:
     print(f"Warning: Could not verify Mosek availability via GPkit ({e}). Ensure Mosek is installed and licensed.")


import numpy as np
import math
import sys
import os

# --- Constants ---

# Tolerances
TOLERANCE = 1e-2 # Tolerance for floating point comparisons in analysis

# Logical Effort Parameters
P_INV = 1.0 # Parasitic delay of a unit inverter

# Technology / Constraint Parameters (using dimensionless units for simplicity in GPkit here)
C_unit_val = 1.0 # Reference capacitance value (e.g., min inverter input cap)
# Note: All loads/caps below are relative multiples of C_unit_val
DEFAULT_FIXED_OUTPUT_LOAD_REL = 1000.0 # Relative fixed load at POs [2]
MAX_INPUT_CAP_REL = 50.0 # Max relative PI capacitance [2]
MIN_GATE_SIZE = 1.0
MAX_GATE_SIZE = 64.0

# GPkit Solver Options
GPKIT_SOLVER = 'mosek' # Explicitly use Mosek
GPKIT_VERBOSITY = 0 # 0: Silent, 1: Setup/Solve phases, 2: Iteration details

# -----------------------------------------------------------------------------
# Verilog Netlist Parser (Handles Positional Ports) - No changes needed
# -----------------------------------------------------------------------------
class DAG:
    """ Directed Acyclic Graph representation of the circuit netlist. (Identical to CVXPY version) """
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
            'type': gate_type_lower,
            'num_inputs': num_inputs,
            'output': output,
            'inputs': inputs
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
    """ Parses a simple Verilog netlist into a DAG object. (Identical to CVXPY version) """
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
# Gate Delay and Capacitance Models (Logical Effort) - No changes needed
# -----------------------------------------------------------------------------
def get_gate_parasitic_delay(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf", "not"]: return 1.0 * P_INV
    elif gate_type == "nand": return num_inputs * P_INV
    elif gate_type == "nor": return num_inputs * P_INV
    elif gate_type in ["xor", "xnor"]: return 4.0 * P_INV
    elif gate_type == "and": return (num_inputs + 1) * P_INV
    elif gate_type == "or": return (num_inputs + 1) * P_INV
    else: return 1.0 * P_INV

def get_gate_logical_effort(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower()
    if num_inputs <= 0: return 1.0
    if gate_type in ["inv", "buf", "not"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type in ["xor", "xnor"]: return 4.0
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0
    else: return 1.0

def get_gate_input_capacitance_factor(gate_type: str, num_inputs: int) -> float:
    # Input cap relative to unit inverter = g * s
    # This factor represents 'g'
    return get_gate_logical_effort(gate_type, num_inputs)

# -----------------------------------------------------------------------------
# Helper Functions for Post-Optimization Analysis - Adapted for GPkit results
# -----------------------------------------------------------------------------

def calculate_gate_delay(gate_name, solved_sizes, dag, p_params, g_params, C_load_fixed_rel):
    """ Calculates the numerical delay of a single gate using solved sizes (from GPkit dict). """
    gate_info = dag.gates.get(gate_name)
    if not gate_info: raise KeyError(f"Gate info not found for {gate_name}")

    output_wire = gate_info['output']
    # solved_sizes is now expected to be a dict {name: value}
    s_g = solved_sizes.get(gate_name)
    if s_g is None: raise KeyError(f"Solved size not found for {gate_name}")
    if s_g <= 0: return float('inf') # Avoid division by zero

    p_g = p_params.get(gate_name)
    if p_g is None: raise KeyError(f"Parasitic delay param not found for {gate_name}")

    C_load_eff_rel_val = 0.0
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
            C_load_eff_rel_val += g_fanout_factor * s_fanout

    if output_wire in dag.primary_outputs:
        C_load_eff_rel_val += C_load_fixed_rel

    # Use C_unit relative value (1.0) if load is effectively zero
    if C_load_eff_rel_val < TOLERANCE * C_unit_val:
        C_load_eff_rel_val = C_unit_val

    # Delay formula: d = p + g*h = p + C_load_eff / C_in = p + C_load_eff_rel / s_g
    gate_delay = p_g + C_load_eff_rel_val / s_g
    return gate_delay

def find_critical_path_for_twall(dag, solved_arrival_times, solved_sizes, max_delay, p_params, g_params, C_load_fixed_rel):
    """ Finds one critical path using solved arrival times and sizes (from GPkit dicts). """
    critical_path_gates = []
    critical_po_wire = None

    critical_candidates = []
    for po_wire in dag.primary_outputs:
        # solved_arrival_times expected dict {wire_name: value}
        arrival_time = solved_arrival_times.get(po_wire)
        if arrival_time is not None and abs(arrival_time - max_delay) < TOLERANCE * 10:
            critical_candidates.append(po_wire)

    if not critical_candidates:
        print("Warning: Could not find PO matching T_wall. Trying fallback.")
        max_at_found = -1.0
        max_at_wire = None
        for wire, at in solved_arrival_times.items():
            if at is not None and wire not in dag.primary_inputs and at > max_at_found:
                 max_at_found = at; max_at_wire = wire
        if max_at_wire and abs(max_at_found - max_delay) < TOLERANCE * 100:
            critical_po_wire = max_at_wire
            print(f" Fallback using wire: {max_at_wire} with AT {max_at_found:.4f}")
        else:
            print("Error: Cannot determine critical path start.")
            return []
    else:
        critical_po_wire = critical_candidates[0]

    current_wire = critical_po_wire
    visited_gates = set()
    path_depth = 0
    MAX_PATH_DEPTH = len(dag.gates) + len(dag.primary_inputs)

    while current_wire is not None and current_wire not in dag.primary_inputs and path_depth < MAX_PATH_DEPTH:
        path_depth += 1
        driver_gate = dag.wire_to_gate.get(current_wire)
        if driver_gate is None: print(f"Error: Wire '{current_wire}' has no driver."); return critical_path_gates[::-1]
        if driver_gate in visited_gates: print(f"Error: Cycle detected at {driver_gate}."); return critical_path_gates[::-1]
        if driver_gate not in dag.gates: print(f"Error: Driver gate '{driver_gate}' details not found."); return critical_path_gates[::-1]

        visited_gates.add(driver_gate)
        critical_path_gates.append(driver_gate)
        gate_info = dag.gates[driver_gate]
        current_arrival_time = solved_arrival_times.get(current_wire)
        if current_arrival_time is None: print(f"Error: Arrival time missing for '{current_wire}'."); return critical_path_gates[::-1]

        try:
            gate_delay = calculate_gate_delay(driver_gate, solved_sizes, dag, p_params, g_params, C_load_fixed_rel)
        except KeyError as e:
            print(f"Error calculating delay for {driver_gate}: {e}"); return critical_path_gates[::-1]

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
            print(f" Warning: Strict timing failed for inputs of {driver_gate}. Using latest arrival fallback.")
            latest_arrival_time_fallback = -1.0; fallback_input_wire = None
            for input_wire in gate_info['inputs']:
                input_at = 0.0 if input_wire in dag.primary_inputs else (solved_arrival_times.get(input_wire) or 0.0)
                if input_at > latest_arrival_time_fallback:
                     latest_arrival_time_fallback = input_at; fallback_input_wire = input_wire
            if fallback_input_wire: latest_input_wire = fallback_input_wire
            else: print(f"Error: Could not determine critical input for {driver_gate}."); return critical_path_gates[::-1]

        current_wire = latest_input_wire

    if current_wire in dag.primary_inputs: critical_path_gates.append(f"PI:{current_wire}")
    elif path_depth >= MAX_PATH_DEPTH: print("Warning: Max path depth reached.")

    critical_path_gates.reverse()
    return critical_path_gates


# -----------------------------------------------------------------------------
# GP Formulation using GPkit
# -----------------------------------------------------------------------------

def setup_gpkit_model(dag, C_load_fixed_rel, T_spec_value=None, minimize_area=False):
    """ Sets up the GPkit Model for gate sizing. """
    if not dag or not dag.gates:
        print("Error: Cannot setup GPkit model - DAG is empty or has no gates.")
        return None

    # --- GPkit Variables ---
    # Use dimensionless units ('-') for simplicity, matching relative inputs
    gate_sizes = {name: Variable(f's_{name}', '-', label=f'Size {name}') for name in dag.gates}
    arrival_times = {
        wire: Variable(f'a_{wire}', '-', label=f'Arrival {wire}')
        for wire in dag.wire_nodes if wire not in dag.primary_inputs
    }
    # Gate delays (intermediate variables for formulation)
    gate_delays = {name: Variable(f'd_{name}', '-', label=f'Delay {name}') for name in dag.gates}

    # Overall circuit delay variable
    T_max = Variable('T_max', '-', label='Max Circuit Delay')

    # --- Parameters (Python floats, used in constraints) ---
    p_params = {} # Parasitic delay
    g_params = {} # Logical effort (used for input cap calc)
    cap_factors = {} # Input cap factor = g
    for name, info in dag.gates.items():
        gate_type = info['type']; num_inputs = info['num_inputs']
        p_params[name] = get_gate_parasitic_delay(gate_type, num_inputs)
        g_params[name] = get_gate_logical_effort(gate_type, num_inputs)
        cap_factors[name] = get_gate_input_capacitance_factor(gate_type, num_inputs)

    constraints = []

    # --- Constraint Generation ---

    # 1. Gate Delay Constraints (d_g >= p_g + C_load_eff_rel / s_g)
    for gate_name, gate_info in dag.gates.items():
        s_g = gate_sizes[gate_name]
        d_g = gate_delays[gate_name]
        p_g = p_params[gate_name]
        output_wire = gate_info['output']

        # Build C_load_eff_rel posynomial (sum of fanout caps + fixed PO load)
        load_terms = []
        fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
        for fanout_gate_name in fanout_gate_names:
            if fanout_gate_name in gate_sizes: # Check if fanout gate exists
                s_fanout = gate_sizes[fanout_gate_name]
                # Use pre-calculated cap factor (g_fanout)
                g_fanout = cap_factors.get(fanout_gate_name)
                if g_fanout is not None:
                    load_terms.append(g_fanout * s_fanout)
                # else: Warning? Unknown fanout gate type for cap factor

        # Add fixed PO load if this gate drives a primary output
        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed_rel)

        # If no loads, C_load_eff = 0. Need a small term to avoid division issues or GPkit warnings.
        # Use relative C_unit_val (which is 1.0 here)
        if not load_terms:
             # Use a small constant monomial term instead of zero
             C_load_eff_rel = Variable(f"Cload_min_{gate_name}", value=C_unit_val, fix=True) # Fixed variable = constant monomial
             # print(f"Debug: Gate {gate_name} has no load terms, using fixed min load {C_unit_val}")
        else:
             C_load_eff_rel = sum(load_terms) # GPkit handles sum of monomials -> posynomial


        # Constraint: d_g >= p_g + C_load_eff_rel / s_g
        # GPkit form: p_g + C_load_eff_rel * s_g**-1 <= d_g
        constraints.append(p_g + C_load_eff_rel / s_g <= d_g)

    # 2. Arrival Time Propagation Constraints (a_out >= a_in + d_g)
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        if output_wire not in arrival_times: continue # Should not happen if gate output is internal/PO

        a_out = arrival_times[output_wire]
        d_g = gate_delays[gate_name] # Use the delay variable for this gate

        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs:
                # Arrival time at PI is 0
                constraints.append(a_out >= 0 + d_g)
            elif input_wire in arrival_times:
                # Arrival time from previous stage
                a_in = arrival_times[input_wire]
                constraints.append(a_out >= a_in + d_g)
            # else: Input wire not PI or internal node (shouldn't happen in connected netlist)

    # 3. Circuit Delay Capture constraint (T_max >= a_po for all POs)
    if not dag.primary_outputs:
        print("Warning: No primary outputs defined.")
    else:
        po_constraints_added = False
        for po_wire in dag.primary_outputs:
            if po_wire in arrival_times:
                constraints.append(T_max >= arrival_times[po_wire])
                po_constraints_added = True
        if not po_constraints_added and dag.primary_outputs:
            print("Warning: None of the POs seem driven by internal gates.")

    # 4. T_spec Constraint (Optional)
    if T_spec_value is not None:
         # Make T_spec a fixed variable (constant monomial) for the constraint
         T_spec_const = Variable("T_spec_limit", value=T_spec_value, fix=True)
         constraints.append(T_max <= T_spec_const)
         # constraints.append(T_max <= T_spec_value) # Direct constant also works

    # 5. Gate size limits
    for s_g in gate_sizes.values():
        constraints.append(s_g >= MIN_GATE_SIZE)
        constraints.append(s_g <= MAX_GATE_SIZE)

    # 6. Max Input Capacitance Constraint at PIs
    for pi_wire in dag.primary_inputs:
        pi_load_terms = []
        gates_driven_by_pi = dag.pi_fanout_gates.get(pi_wire, [])
        for gate_inst_name in gates_driven_by_pi:
            if gate_inst_name in gate_sizes:
                s_inst = gate_sizes[gate_inst_name]
                g_inst = cap_factors.get(gate_inst_name)
                if g_inst is not None:
                     # Input cap relative = g_inst * s_inst
                     pi_load_terms.append(g_inst * s_inst)

        if pi_load_terms:
            # Total relative cap driven by this PI <= MAX_INPUT_CAP_REL
            total_pi_cap_rel = sum(pi_load_terms)
            constraints.append(total_pi_cap_rel <= MAX_INPUT_CAP_REL)


    # --- Define Objective ---
    if minimize_area:
        # Minimize sum of gate sizes
        Area = Variable('TotalArea', '-', label='Sum of Gate Sizes')
        constraints.append(Area >= sum(gate_sizes.values())) # Area >= sum(s_g)
        objective = Area # Minimize Area variable
        objective_var = Area # Track the area variable specifically
    else:
        # Minimize T_max (circuit delay)
        objective = T_max
        objective_var = None # No specific area variable to track

    # --- Create Model ---
    model = Model(objective, constraints)

    # Return necessary items for solving and result extraction
    return model, gate_sizes, arrival_times, T_max, objective_var, p_params, g_params, cap_factors


def solve_gpkit_problem(model, gate_sizes, arrival_times, T_max, dag, area_var=None):
    """ Solves the defined GPkit model using Mosek. """
    solved_sizes = None
    solved_arrival_times = None
    final_delay = None
    solved_area = None
    status_str = "Solver Error" # Default status

    try:
        # Solve using Mosek
        solution = model.solve(solver=GPKIT_SOLVER, verbosity=GPKIT_VERBOSITY, skipsweep=True) # skipsweep often faster for non-swept vars
        status_str = solution.get('status', 'Unknown') # Get status if available

        if status_str == 'optimal':
            # Extract results
            final_delay = solution(T_max) # Access by variable object or string name
            # Use solution.value_of(var_name_string) or solution(var_object)
            solved_sizes = {name: solution(var) for name, var in gate_sizes.items()}
            # Get arrival times, ensure PIs are included with 0
            solved_ats_raw = {wire: solution(var) for wire, var in arrival_times.items()}
            solved_arrival_times = {wire: (val if val is not None and not math.isnan(val) else 0.0) for wire, val in solved_ats_raw.items()}
            for pi in dag.primary_inputs: solved_arrival_times[pi] = 0.0

            if area_var is not None:
                solved_area = solution(area_var)

            # Basic validation (optional, solver should ensure positivity)
            if any(s <= 0 or math.isnan(s) for s in solved_sizes.values()):
                 print("Warning: Some solved gate sizes are non-positive or NaN.")
                 status_str = "optimal_invalid_sizes"
            if math.isnan(final_delay):
                 print("Warning: Solved final delay is NaN.")
                 status_str = "optimal_invalid_delay"

        # Handle non-optimal statuses explicitly if needed (e.g., infeasible)
        elif status_str == 'infeasible':
             print("Problem declared Infeasible by solver.")
             # Keep results as None

        else: # Other statuses (solver error, unknown, primal_infeasible_inaccurate etc.)
             print(f"Solver finished with non-optimal status: {status_str}")
             # Attempt to extract values if available (might be NaN or meaningless)
             try: final_delay = solution.get('cost', None) # Cost might be objective value
             except: pass # Ignore errors if extraction fails on non-optimal

    except PrimalInfeasible:
        print("GPkit Exception: Problem is Primal Infeasible.")
        status_str = "Infeasible"
    except SolutionError as e:
        print(f"GPkit Solution Error: {e}")
        status_str = f"SolutionError: {e}"
    except ImportError as e:
         # Catch potential errors if Mosek isn't found at runtime
         if "mosek" in str(e).lower():
              print(f"Import Error: Could not load Mosek. Is it installed and licensed? ({e})")
              status_str = "Mosek Import Error"
         else:
              print(f"An unexpected import error occurred: {e}")
              status_str = f"Import Error: {e}"
    except Exception as e:
        # Catch other potential errors during solve (e.g., license issues caught by Mosek backend)
        print(f"An unexpected error occurred during GPkit solve: {e}")
        status_str = f"Unexpected Solver Error: {e}"
        # Optionally re-raise if debugging: raise

    return status_str, final_delay, solved_area, solved_sizes, solved_arrival_times


def solve_gpkit_for_twall(dag, C_load_fixed_rel):
    """ Sets up and solves the GPkit model to minimize circuit delay (T_wall). """
    setup_result = setup_gpkit_model(dag, C_load_fixed_rel, minimize_area=False)
    if setup_result is None:
        return "Setup Error", None, None, None, None, None, None

    model, gate_sizes, arrival_times, T_max, _, p_params, g_params, cap_factors = setup_result

    print("Solving for T_wall (Minimum Delay) using GPkit/Mosek...")
    status, final_delay, _, solved_sizes, solved_arrival_times = solve_gpkit_problem(
        model, gate_sizes, arrival_times, T_max, dag
    )

    return status, final_delay, solved_sizes, solved_arrival_times, p_params, g_params, cap_factors


def solve_gpkit_for_min_area(dag, C_load_fixed_rel, T_spec_value):
    """ Sets up and solves the GPkit model to minimize total area under a T_spec constraint. """
    setup_result = setup_gpkit_model(dag, C_load_fixed_rel, T_spec_value=T_spec_value, minimize_area=True)
    if setup_result is None:
        return "Setup Error", None, None, None, None, None, None, None

    model, gate_sizes, arrival_times, T_max, area_var, p_params, g_params, cap_factors = setup_result

    print(f"Solving for Min Area (T_spec = {T_spec_value:.4f}) using GPkit/Mosek...")
    status, final_delay, solved_area, solved_sizes, solved_arrival_times = solve_gpkit_problem(
        model, gate_sizes, arrival_times, T_max, dag, area_var=area_var
    )

    # Optional: Check Tspec violation
    if status == 'optimal' and final_delay is not None:
        if final_delay > T_spec_value * (1 + TOLERANCE * 10):
             print(f"Warning: Achieved delay {final_delay:.6f} exceeds T_spec {T_spec_value:.6f}")
             status = "optimal_Tspec_violated"

    return status, solved_area, final_delay, solved_sizes, solved_arrival_times, p_params, g_params, cap_factors

# -----------------------------------------------------------------------------
# Main Execution Logic
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    netlist_file = ""
    if len(sys.argv) > 1:
         netlist_file = sys.argv[1]

    if not netlist_file:
        try:
            netlist_file = input("Enter the path to the Verilog netlist file: ")
        except EOFError:
            print("\nNo input file provided. Exiting."); sys.exit(1)

    if not os.path.isfile(netlist_file):
         print(f"Error: Netlist file not found at '{netlist_file}'"); sys.exit(1)

    fixed_output_load_rel = DEFAULT_FIXED_OUTPUT_LOAD_REL
    max_input_cap_rel = MAX_INPUT_CAP_REL

    print(f"\n--- Configuration ---")
    print(f"Netlist: {netlist_file}")
    print(f"Fixed PO Load (relative to C_unit={C_unit_val}): {fixed_output_load_rel:.1f}")
    print(f"Max PI Load Constraint (relative): {max_input_cap_rel:.1f}")
    print(f"Gate Size Range: [{MIN_GATE_SIZE:.1f}, {MAX_GATE_SIZE:.1f}]")
    print(f"Solver Backend: GPkit with {GPKIT_SOLVER}")
    print(f"--------------------\n")

    print(f"Parsing Verilog netlist: {netlist_file}...")
    circuit_dag = parse_verilog_netlist(netlist_file)

    if circuit_dag and circuit_dag.gates:
        print(f"Parsing successful: {len(circuit_dag.gates)} gates found.")

        # --- Phase 1: Solve for T_wall (Minimum Delay) ---
        print(f"\n--- Running T_wall (Minimum Delay) Optimization ---")
        # Note: Solver/Setup errors are handled inside the solve function, returning status string
        status_twall, T_wall, sizes_twall, ats_twall, p_params, g_params, cap_factors = solve_gpkit_for_twall(
            circuit_dag, fixed_output_load_rel
        )

        # Check if T_wall solution is valid before proceeding
        # Check status AND ensure results are not None
        if status_twall == 'optimal' and T_wall is not None and sizes_twall is not None and ats_twall is not None:
            print(f"Optimization Status: {status_twall}")
            print(f"===> Minimum Possible Delay (T_wall): {T_wall:.6f}\n")

            # --- Phase 1: Analyze Critical Path for T_wall ---
            print("--- Critical Path Analysis for T_wall ---")
            critical_path_twall = find_critical_path_for_twall(
                circuit_dag, ats_twall, sizes_twall, T_wall, p_params, g_params, fixed_output_load_rel
            )

            if critical_path_twall:
                print("Critical Path Sequence (PI -> PO):")
                print(" -> ".join(critical_path_twall))
                print("\nGate Sizes (s) and Details on Critical Path:")
                total_path_delay_check = 0; current_at = 0.0
                for i, item in enumerate(critical_path_twall):
                    if item.startswith("PI:"):
                        print(f" {item}"); current_at = 0.0
                    else:
                        gate_name = item
                        size = sizes_twall.get(gate_name) # Get from GPkit result dict
                        gate_info = circuit_dag.gates.get(gate_name)
                        if size is not None and gate_info is not None:
                             gate_type = gate_info['type']; num_inputs = gate_info['num_inputs']
                             try:
                                 gate_delay = calculate_gate_delay(gate_name, sizes_twall, circuit_dag, p_params, g_params, fixed_output_load_rel)
                                 total_path_delay_check += gate_delay
                                 output_wire = gate_info['output']
                                 output_at = ats_twall.get(output_wire, float('nan')) # Get from GPkit result dict
                                 input_at_for_this = current_at
                                 current_at = output_at if not math.isnan(output_at) else current_at # Update for next stage

                                 print(f" -> {gate_name} (Type: {gate_type}-{num_inputs}, Size: {size:.4f})")
                                 print(f"      Delay: {gate_delay:.4f} | Input AT: {input_at_for_this:.4f} | Output AT: {output_at:.4f}")
                             except KeyError as e: print(f" -> {gate_name}: Error calculating delay - {e}")
                             except Exception as e: print(f" -> {gate_name}: Unexpected error in analysis - {e}")
                        else: print(f" -> {gate_name}: Size or gate info missing!")
                print(f"\n Check: Sum of critical path gate delays: {total_path_delay_check:.4f} (Should approx. match T_wall)")
            else:
                print("Could not determine critical path for T_wall.")
                print("\n--- All Gate Sizes for T_wall (fallback) ---")
                if sizes_twall:
                     for name, size in sorted(sizes_twall.items()): print(f" {name}: {size:.4f}")
                else: print(" No gate sizes available.")

            print("-" * 30 + "\n")


            # --- Phase 1: Solve for Minimum Area for T_spec Ratios ---
            Tspec_ratios = [1.05, 1.1, 1.2, 1.3, 1.4, 1.5] # Phase 1 Ratios [2]
            results_min_area = {}

            print(f"\n--- Running Minimum Area Optimizations for T_spec = T_wall * Ratio ---")
            for ratio in Tspec_ratios:
                T_spec = T_wall * ratio
                print(f"-- Ratio {ratio:.2f} (T_spec = {T_spec:.6f}) --")

                status_area, min_area, final_delay, final_sizes, _, _, _, _ = solve_gpkit_for_min_area(
                     circuit_dag, fixed_output_load_rel, T_spec
                )

                results_min_area[ratio] = {'status': status_area, 'T_spec': T_spec,
                                           'min_area': min_area, 'final_delay': final_delay,
                                           'sizes': final_sizes}

                if status_area == 'optimal' and min_area is not None and final_delay is not None:
                     print(f" Status: {status_area}, Min Area: {min_area:.4f}, Achieved Delay: {final_delay:.6f}\n")
                elif status_area == 'Infeasible':
                     print(f" Status: {status_area} (Constraint likely too tight for T_spec={T_spec:.6f})\n")
                else:
                     print(f" Optimization Failed or Incomplete. Status: {status_area}\n")


            # --- Final Summary Table (Min Area Results) ---
            print("\n\n--- Summary of Minimum Area Results (GPkit/Mosek) ---")
            print(f"{'Ratio':<6} | {'T_spec':<10} | {'Min Area':<10} | {'Achieved Delay':<15} | {'Status':<25}")
            print("-" * 6 + "-+-" + "-" * 10 + "-+-" + "-" * 10 + "-+-" + "-" * 15 + "-+-" + "-" * 25)
            for ratio in Tspec_ratios:
                data = results_min_area.get(ratio, {})
                t_spec_str = f"{data.get('T_spec', 0.0):.6f}"
                area_str = f"{data.get('min_area'):.4f}" if data.get('min_area') is not None and not math.isnan(data['min_area']) else "N/A"
                delay_str = f"{data.get('final_delay'):.6f}" if data.get('final_delay') is not None and not math.isnan(data['final_delay']) else "N/A"
                status_str = str(data.get('status', 'Not Run'))
                print(f"{ratio:<6.2f} | {t_spec_str:<10} | {area_str:<10} | {delay_str:<15} | {status_str:<25}")


        else:
            # T_wall optimization failed or returned non-optimal/invalid status
            print(f"\nOptimization for T_wall failed or did not yield an optimal solution.")
            print(f"Final Status: {status_twall}")
            if T_wall is not None: print(f" Objective Value (possibly inaccurate): {T_wall}")
            if sizes_twall:
                print(" Gate Sizes obtained (results might be invalid/partial):")
                for name, size in sorted(sizes_twall.items()):
                    size_val = f"{size:.4f}" if size is not None and not math.isnan(size) else "Invalid"
                    print(f" {name}: {size_val}")

    else:
        print(f"\nCould not proceed: Netlist parsing failed or yielded no gates.")

    print("\nScript finished.")

