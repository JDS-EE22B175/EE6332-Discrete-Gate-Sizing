import re
from collections import defaultdict, deque # Added deque for get_topological_order
import cvxpy as cp
import numpy as np
import math
import sys
import os
import time

# --- Constants ---
TOLERANCE = 1e-3
P_INV = 1.0 # Defined P_INV as it's used, assuming it's the same as in MIPcode if not already present.
C_unit = 3.0 # From original phase_2.py
MAX_INPUT_CAP = 50.0 # From original phase_2.py
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0 # From original phase_2.py
MIN_GATE_SIZE = 1.0 # From original phase_2.py
MAX_GATE_SIZE = 64.0 # From original phase_2.py

# CVXPY Solver Configuration (inspired by MIPcode.py)
CANON_BACKEND = cp.SCIPY_CANON_BACKEND # Can help with canonicalization warnings/errors

# ---------------------------------------------------------------------
# Verilog Netlist Parser (Handles Positional Ports)
# ---------------------------------------------------------------------
class DAG:
    def __init__(self):
        self.graph = defaultdict(list)
        self.reverse_graph = defaultdict(list)
        self.gates = {}
        self.wire_to_gate = {} # Maps an output wire to the gate instance driving it
        self.wire_fanout_gates = defaultdict(list) # Maps a wire to gate instances it fans out to
        self.primary_inputs = []
        self.primary_outputs = []
        self.wire_nodes = set() # All wire names encountered
        self.pi_fanout_gates = defaultdict(list) # Maps a PI wire to gate instances it fans out to

    def add_gate(self, gate_type, inst_name, output, inputs):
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
        self.wire_to_gate[output] = inst_name # This wire is the output of inst_name

        for inp_wire in inputs:
            self.wire_fanout_gates[inp_wire].append(inst_name) # inst_name is a fanout of inp_wire
            if inp_wire in self.wire_to_gate: # inp_wire is driven by another gate
                source_gate_inst = self.wire_to_gate[inp_wire]
                self.graph[source_gate_inst].append(inst_name)
                self.reverse_graph[inst_name].append(source_gate_inst)
            elif inp_wire in self.primary_inputs: # inp_wire is a Primary Input
                self.pi_fanout_gates[inp_wire].append(inst_name)

def parse_verilog_netlist(file_path):
    dag = DAG()
    with open(file_path, 'r') as file:
        lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]
        content = "\n".join(lines)

    # Module, inputs, outputs, wires parsing (remains the same as original phase_2.py)
    module_match = re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL)
    # (Assuming module name and port list in () are not strictly needed for this script's logic further)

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

    # Gate parsing (remains the same, assuming positional ports)
    # Regex for gate instantiation: type name (out, in1, in2, ...);
    gate_pattern = re.compile(
        r'^\s*(\w+)\s+(\w+)\s*\((.*?)\);',  # Basic gate regex
        re.IGNORECASE | re.MULTILINE
    )

    for match in gate_pattern.finditer(content):
        gate_type = match.group(1).lower()
        # Filter out keywords that are not gate types
        if gate_type in ['module', 'input', 'output', 'wire', 'endmodule']:
            continue
        inst_name = match.group(2)
        ports_str = match.group(3).replace('\n', '').strip() # Clean up port string
        ports = [p.strip() for p in ports_str.split(',') if p.strip()]

        if not ports: continue # Skip if no ports listed

        # Assuming positional: first port is output, rest are inputs
        output_wire = ports[0]
        input_wires = ports[1:]

        # Handle simple 1-input gates like inv, buf explicitly if only 2 ports given
        # and input_wires list might be empty if only output was parsed initially.
        if not input_wires and gate_type in ['inv', 'buf', 'not', 'buffer']: # common 1-input gates
            if len(ports) == 2: # e.g. inv u1 (out, in);
                output_wire = ports[0] # Redundant but clear
                input_wires = [ports[1]]
            else: # Malformed or unsupported (e.g. inv u1 (out_only_no_input);)
                # print(f"Warning: Skipping {gate_type} {inst_name} due to unexpected port count for 1-input gate: {len(ports)}")
                continue
        elif not input_wires: # For multi-input gates, this means no inputs were found
            # print(f"Warning: Skipping {gate_type} {inst_name} as no input wires found from ports: {ports_str}")
            continue

        dag.add_gate(gate_type, inst_name, output_wire, input_wires)

    # Ensure PIs/POs are fully accounted for in wire_nodes after gate parsing
    dag.wire_nodes.update(dag.primary_inputs)
    dag.wire_nodes.update(dag.primary_outputs)
    return dag

# ---------------------------------------------------------------------
# Gate Delay and Capacitance Models (Logical Effort)
# ---------------------------------------------------------------------
# P_INV already defined in constants

def get_gate_parasitic_delay(gate_type, num_inputs):
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf", "not", "buffer"]: return 1.0 * P_INV
    elif gate_type == "nand": return num_inputs * P_INV
    elif gate_type == "nor": return num_inputs * P_INV
    elif gate_type == "xor": return 4.0 * P_INV # Example value
    elif gate_type == "xnor": return 4.0 * P_INV # Example value
    elif gate_type == "and": return (num_inputs + 1) * P_INV # INV + NAND
    elif gate_type == "or": return (num_inputs + 1) * P_INV  # INV + NOR
    else:
        # print(f"Warning: Unknown gate type '{gate_type}' for parasitic delay. Defaulting to 1.0*P_INV.")
        return 1.0 * P_INV

def get_gate_logical_effort(gate_type, num_inputs):
    gate_type = gate_type.lower()
    if num_inputs <= 0 and gate_type not in ["inv", "buf", "inverter", "buffer"]: # Check for valid num_inputs
        # print(f"Warning: num_inputs is {num_inputs} for {gate_type}. Defaulting LE to 1.0.")
        return 1.0
    if gate_type in ["inv", "buf", "not", "buffer"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type == "xor": return 4.0 # Example value
    elif gate_type == "xnor": return 4.0 # Example value
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0 # NAND + INV, LE_NAND * LE_INV
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0 # NOR + INV, LE_NOR * LE_INV
    else:
        # print(f"Warning: Unknown gate type '{gate_type}' for logical effort. Defaulting to 1.0.")
        return 1.0

def get_gate_input_capacitance_factor(gate_type, num_inputs):
    # This is g_g in C_in_g = g_g * s_g
    # Typically, for a symmetric gate, this is related to its logical effort.
    # For simplicity, often taken as the logical effort itself if normalized to inverter.
    return get_gate_logical_effort(gate_type, num_inputs)

# Other constants from original phase_2.py
# C_unit = 3.0
# MAX_INPUT_CAP = 50.0
# DEFAULT_FIXED_OUTPUT_LOAD = 1000.0
# MIN_GATE_SIZE = 1.0
# MAX_GATE_SIZE = 64.0

# ---------------------------------------------------------------------
# Helper Functions for Post-Optimization Analysis
# (calculate_gate_delay, find_critical_path_for_twall)
# These remain largely the same as in the original phase_2.py
# ---------------------------------------------------------------------
def calculate_gate_delay(gate_name, solved_sizes, dag, p_params, g_params, C_load_fixed):
    gate_info = dag.gates.get(gate_name)
    if not gate_info: return 0.0 # Should not happen if gate_name is valid

    output_wire = gate_info['output']
    s_g = solved_sizes.get(gate_name)
    p_g = p_params.get(gate_name)

    if s_g is None or p_g is None or s_g <= 0: # Invalid size or param
        # print(f"Warning: Invalid size/param for gate {gate_name} in delay calculation. Size: {s_g}, P_param: {p_g}")
        return float('inf') # Or handle error appropriately

    C_load_eff_val = 0.0
    fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gate_names:
        s_fanout = solved_sizes.get(fanout_gate_name)
        # g_params here refers to input capacitance factor of the fanout gate
        g_fanout_cap_factor = g_params.get(fanout_gate_name) # g_params stores cap factors

        if s_fanout is not None and g_fanout_cap_factor is not None and s_fanout > 0:
            C_load_eff_val += g_fanout_cap_factor * s_fanout * C_unit # Multiply by C_unit if g_params are relative factors
        # else:
            # print(f"Warn: Fanout {fanout_gate_name} of {gate_name} has invalid size/g_param. Size:{s_fanout}, g:{g_fanout_cap_factor}")


    if output_wire in dag.primary_outputs:
        C_load_eff_val += C_load_fixed * C_unit # C_load_fixed is relative to C_unit

    if C_load_eff_val < TOLERANCE * C_unit : # Ensure minimum load to prevent division by zero if s_g is also small
        C_load_eff_val = C_unit # Smallest physical capacitance C_unit

    # Delay d_g = p_g + (logical_effort_g * C_load_eff_val) / (input_cap_factor_g * s_g * C_unit)
    # If logical_effort_g and input_cap_factor_g are the same (as per get_gate_input_capacitance_factor)
    # then delay_g = p_g + C_load_eff_val / (s_g * C_unit)
    # The g_params stores input_capacitance_factor. The LE_g factor isn't explicitly in this formula path,
    # it's embedded in p_g and g_params definitions.
    # The formula from slides is d = p + (g*h)/s where h = C_load / (C_in_ref * s_g).
    # Or d_g = p_g + (C_load_total_for_g) / (s_g * C_in_per_size_unit_of_g)
    # Let C_in_per_size_unit_of_g = C_unit if s_g is unitless size.
    # The common model is d_g = tau * (p_g + (g_g * C_load_g) / (s_g * C_in_ref_for_g_g))
    # If s_g is "strength" and C_in_g = g_g_factor * s_g * C_unit_cap, and C_load_g is total capacitance:
    # Effort delay term: (g_g_le * (C_load_g / C_in_g)) = (g_g_le * C_load_g) / (g_g_factor * s_g * C_unit_cap)
    # If g_g_le (logical effort) and g_g_factor (input cap factor) are normalized and numerically same:
    # Then it's C_load_eff_val / (s_g * C_unit)
    gate_delay = p_g + C_load_eff_val / (s_g * C_unit) # Assuming p_g is in units of tau, and s_g is relative strength. C_load_eff_val has C_unit factored in.
    return gate_delay


def find_critical_path_for_twall(dag, solved_arrival_times, solved_sizes, max_delay, p_params, g_params, C_load_fixed):
    critical_path_gates = []
    critical_po_wire = None
    critical_candidates = []

    # Find PO that defines T_wall
    for po_wire in dag.primary_outputs:
        arrival_time = solved_arrival_times.get(po_wire)
        if arrival_time is not None and abs(arrival_time - max_delay) < TOLERANCE:
            critical_candidates.append(po_wire)

    if not critical_candidates: # If no PO matches, maybe it's an internal node for some reason or error
        max_at_found = -1.0
        max_at_wire = None
        # Look for any wire whose arrival time matches max_delay
        for wire, at in solved_arrival_times.items():
            if at is not None and wire not in dag.primary_inputs and at > max_at_found:
                # Check if this wire could be an endpoint of a path defining max_delay
                if abs(at - max_delay) < TOLERANCE * 10 : # Looser tolerance for fallback
                    max_at_found = at
                    max_at_wire = wire
        if max_at_wire:
            critical_po_wire = max_at_wire
        else:
            # print("Error: Cannot find a starting wire for critical path trace matching T_wall.")
            return []
    else:
        critical_po_wire = critical_candidates[0] # Pick the first one if multiple

    current_wire = critical_po_wire
    visited_gates_in_path = set() # To avoid cycles in trace if graph is non-ideal / ATs are tricky

    while current_wire is not None and current_wire not in dag.primary_inputs:
        driver_gate = dag.wire_to_gate.get(current_wire)
        if driver_gate is None:
            # print(f"Trace Error: Wire {current_wire} has no driver gate.")
            break # Reached a PI implicitly or error

        if driver_gate in visited_gates_in_path:
            # print(f"Trace Error: Cycle detected at gate {driver_gate}.")
            break
        visited_gates_in_path.add(driver_gate)

        if driver_gate not in dag.gates:
            # print(f"Trace Error: Gate {driver_gate} not in DAG's gate list.")
            return [] # Should not happen

        critical_path_gates.append(driver_gate)
        gate_info = dag.gates[driver_gate]
        current_arrival_time = solved_arrival_times.get(current_wire)
        if current_arrival_time is None: return [] # Should have AT

        # Recalculate gate delay for this specific gate (can't just subtract ATs due to max())
        gate_delay = calculate_gate_delay(driver_gate, solved_sizes, dag, p_params, g_params, C_load_fixed)

        latest_input_wire = None
        max_input_arrival_time = -1.0 # Correctly find input that leads to current_arrival_time

        found_critical_input = False
        for input_wire in gate_info['inputs']:
            input_arrival_time = 0.0 # For PIs
            if input_wire not in dag.primary_inputs:
                input_arrival_time = solved_arrival_times.get(input_wire, 0.0) or 0.0

            # Check if this input wire is on the critical path to current_wire
            if abs(current_arrival_time - (input_arrival_time + gate_delay)) < TOLERANCE:
                # This input is critical for this gate's output AT
                # If multiple inputs are critical, pick the one with the largest AT
                if input_arrival_time >= max_input_arrival_time - TOLERANCE : # Use tolerance for float comparison
                    latest_input_wire = input_wire
                    max_input_arrival_time = input_arrival_time
                    found_critical_input = True

        if not found_critical_input:
            # Fallback: if no exact match due to float precision, pick latest arriving input
            # This is a heuristic if the ideal condition fails.
            latest_arrival_time_fallback = -1.0
            fallback_input_wire = None
            for input_wire in gate_info['inputs']:
                input_at = 0.0 if input_wire in dag.primary_inputs else (solved_arrival_times.get(input_wire) or 0.0)
                if input_at > latest_arrival_time_fallback:
                    latest_arrival_time_fallback = input_at
                    fallback_input_wire = input_wire
            if fallback_input_wire:
                latest_input_wire = fallback_input_wire
            else: # No inputs or all inputs have 0 AT (e.g. all PIs)
                # print(f"Trace Warning: Could not determine critical input for {driver_gate}. Path may end prematurely.")
                current_wire = None # Stop trace
                break


        current_wire = latest_input_wire

    if current_wire is not None and current_wire in dag.primary_inputs: # Path ends at a PI
        critical_path_gates.append(f"PI:{current_wire}")

    critical_path_gates.reverse() # Path was built from output backwards
    return critical_path_gates


# ---------------------------------------------------------------------
# GP Formulation Functions
# ---------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed, T_spec_value=None):
    # Variables for gate sizes (strengths)
    gate_sizes = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}

    # Variables for arrival times at the output wire of each gate
    # And also for any wire that is an input to a gate but not a PI (internal wires)
    at_vars_needed_for_wires = set()
    for gate_name, gate_info in dag.gates.items():
        at_vars_needed_for_wires.add(gate_info['output'])
        # No need to add inputs here for AT vars if they are PIs or outputs of other gates (covered by their gate's output)

    arrival_times_vars = {
        wire: cp.Variable(pos=True, name=f'a_{wire}')
        for wire in dag.wire_nodes # Iterate over all known wires
        if wire not in dag.primary_inputs and wire in at_vars_needed_for_wires # Must be an output of some gate
    }
    # Max delay variable for the circuit
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')

    # Gate parameters (parasitic delay p_g and input capacitance factor g_g)
    p_params = {} # Parasitic delays
    g_params = {} # Input capacitance factors (g_g in C_in = g_g * s_g * C_unit)

    for name, info in dag.gates.items():
        p_params[name] = get_gate_parasitic_delay(info['type'], info['num_inputs'])
        g_params[name] = get_gate_input_capacitance_factor(info['type'], info['num_inputs'])

    constraints = []

    # Delay constraints for each gate
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        if output_wire not in arrival_times_vars:
            # This can happen if a gate's output is a primary output AND no other gate uses it as input.
            # Or if it's a dangling gate. For GPs, all ATs must be positive.
            # print(f"Warning: Output wire {output_wire} of gate {gate_name} has no AT variable. Skipping constraints for it.")
            continue # Skip if no AT var (e.g. output is PO and not feeding other gates)


        s_g = gate_sizes[gate_name] # Size of current gate
        p_g = p_params[gate_name]   # Parasitic delay of current gate

        # Effective load capacitance C_load_eff = sum(g_fanout * s_fanout * C_unit) + C_fixed_load (if PO)
        load_terms = []
        fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
        for fanout_gate_name in fanout_gate_names:
            if fanout_gate_name in gate_sizes: # Ensure fanout is a gate with a size variable
                s_fanout = gate_sizes[fanout_gate_name]
                g_fanout_cap_factor = g_params[fanout_gate_name] # Input cap factor of fanout
                load_terms.append(g_fanout_cap_factor * s_fanout * C_unit) # C_unit factor
            # else:
                # print(f"Debug: Fanout {fanout_gate_name} of {gate_name} (wire {output_wire}) not in gate_sizes.")


        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed * C_unit) # C_load_fixed is relative, scale by C_unit

        # Sum of loads; ensure it's a posynomial expression and non-zero
        C_load_eff = cp.sum(load_terms) if load_terms else (MIN_GATE_SIZE * C_unit) # Min load if no fanout/PO

        # Gate delay expression: d_g = p_g + C_load_eff / (s_g * C_unit)
        # This is simplified assuming logical effort and input cap factor are normalized out or part of p_g/g_params.
        # The p_g should be unitless (normalized by tau). C_load_eff and s_g*C_unit are capacitances.
        gate_delay = p_g + (1/(s_g * C_unit)) * C_load_eff # This is posynomial

        # Arrival time constraint: AT_out >= AT_in + delay_g
        output_at_var = arrival_times_vars[output_wire]

        # Collect all input arrival times for this gate
        has_pi_input = False
        max_input_arrival_exprs = []

        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs:
                # Arrival time from a PI is 0
                # constraints.append(0 + gate_delay <= output_at_var)
                max_input_arrival_exprs.append(gate_delay) # Arrival is PI_AT (0) + gate_delay
                has_pi_input = True
            elif input_wire in arrival_times_vars:
                # Arrival time from an internal wire
                # constraints.append(arrival_times_vars[input_wire] + gate_delay <= output_at_var)
                max_input_arrival_exprs.append(arrival_times_vars[input_wire] + gate_delay)
            # else:
                # print(f"Warning: Input wire {input_wire} for gate {gate_name} is not PI and has no AT var.")


        if not max_input_arrival_exprs and not has_pi_input : # No inputs connected or parse error
             # print(f"Warning: Gate {gate_name} has no valid input paths for AT calculation. Defaulting to delay <= AT_out.")
             constraints.append(gate_delay <= output_at_var) # AT_in assumed 0
        elif max_input_arrival_exprs:
            # The constraint is AT_out >= max(AT_in_i + delay_g over all inputs i).
            # In GP, this is handled by separate constraints for each path:
            # AT_out >= AT_in1 + delay_g
            # AT_out >= AT_in2 + delay_g ...
            for expr in max_input_arrival_exprs:
                constraints.append(expr <= output_at_var)


    # Max circuit delay constraints (T_max_delay_var)
    # T_max_delay_var must be >= arrival time at each primary output
    for po_wire in dag.primary_outputs:
        if po_wire in arrival_times_vars: # If PO is an output of a gate
            constraints.append(arrival_times_vars[po_wire] <= T_max_delay_var)
        elif po_wire in dag.primary_inputs: # If PO is directly connected to a PI
            # AT is 0. This means T_max_delay_var >= 0, which is true by pos=True.
            # To be explicit if needed: constraints.append(1e-9 <= T_max_delay_var)
            pass # Implicitly handled as AT=0 for PI/PO paths.
        # else:
            # print(f"Warning: Primary output {po_wire} not in AT_vars and not a PI. Max delay constraint might be missed.")


    if T_spec_value is not None:
        constraints.append(T_max_delay_var <= T_spec_value)

    # Gate size constraints
    for s_g_var in gate_sizes.values():
        constraints.append(s_g_var >= MIN_GATE_SIZE)
        constraints.append(s_g_var <= MAX_GATE_SIZE)

    # Max input capacitance constraints for PIs
    for pi_wire in dag.primary_inputs:
        pi_load_terms = []
        gates_driven_by_pi = dag.pi_fanout_gates.get(pi_wire, [])
        for gate_inst_name in gates_driven_by_pi:
            if gate_inst_name in gate_sizes: # Gate must exist
                s_inst = gate_sizes[gate_inst_name]
                g_inst_cap_factor = g_params[gate_inst_name] # Input cap factor
                pi_load_terms.append(s_inst * g_inst_cap_factor * C_unit) # Total cap = s * g * C_unit

        if pi_load_terms:
            total_pi_cap = cp.sum(pi_load_terms)
            constraints.append(total_pi_cap <= MAX_INPUT_CAP * C_unit) # MAX_INPUT_CAP is relative

    return gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params


def solve_gp_problem(problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, 
                     total_area_var=None, mosek_params=None, verbose_solver=False): # Added mosek_params and verbose_solver
    solved_sizes = None
    solved_arrival_times = None
    final_delay = None
    solved_area = None

    #  specific parameters can be passed via mosek_params
    # e.g., mosek_params = {'MSK_DPAR_OPTIMIZER_MAX_TIME': 300.0}
    # CANON_BACKEND can sometimes help with solver interface issues or warnings.
    try:
        problem.solve(gp=True, solver=cp.MOSEK, verbose=verbose_solver, 
                      max_iters=10000, # Default CVXPY iteration limit might be low for some GPs
                      mosek_params=mosek_params,
                      canon_backend=CANON_BACKEND) # Use defined CANON_BACKEND
    except cp.error.SolverError as e:
        print(f"CVXPY SolverError with MOSEK: {e}")
        print("Ensure MOSEK is installed, licensed, and accessible by CVXPY.")
        return "SolverError", None, None, None, None # Propagate error status
    except Exception as e:
        print(f"Unexpected error during MOSEK solve: {e}")
        return "UnexpectedSolveError", None, None, None, None


    if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        final_delay = T_max_delay_var.value
        if final_delay is None or math.isnan(final_delay):
            # print(f"Warning: Solver status {problem.status} but T_max_delay_var.value is problematic ({final_delay}).")
            # Attempt to retrieve sizes anyway, but flag potential issue.
            final_delay = float('inf') # Indicate error in delay value

        solved_sizes = {name: (var.value if var.value is not None and not math.isnan(var.value) else MIN_GATE_SIZE)
                        for name, var in gate_sizes.items()}

        solved_arrival_times = {wire: (var.value if var.value is not None and not math.isnan(var.value) else 0.0)
                                for wire, var in arrival_times_vars.items()}
        for pi in dag.primary_inputs: # PIs have AT=0
            solved_arrival_times[pi] = 0.0

        # Check for problematic sizes (None, NaN, or non-positive)
        if any(s is None or math.isnan(s) or s <= 0 for s in solved_sizes.values()):
            # print("Warning: Some gate sizes are invalid after solve. Results may be unreliable.")
            # This might indicate overall solution failure despite OPTIMAL_INACCURATE status.
            # Return current status, but clear sensitive results if they are not trustworthy.
            return problem.status, final_delay, None, solved_sizes, solved_arrival_times # Keep sizes for debug

        if total_area_var is not None:
            solved_area = total_area_var.value
            if solved_area is None or math.isnan(solved_area):
                # print("Warning: total_area_var.value is problematic. Recalculating from sizes if possible.")
                if solved_sizes:
                    solved_area = sum(s for s in solved_sizes.values() if s is not None and not math.isnan(s))
                else:
                    solved_area = float('inf') # Error
        
        return problem.status, final_delay, solved_area, solved_sizes, solved_arrival_times
    else:
        # print(f"Optimization failed or was infeasible/unbounded. Status: {problem.status}")
        # if problem.solution and problem.solution.attr and 'status_message' in problem.solution.attr:
            # print(f" Solver message: {problem.solution.attr['status_message']}")
        return problem.status, None, None, None, None


def solve_gp_for_twall(dag, C_load_fixed, mosek_solver_options=None, solver_verbosity=False):
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params = \
        setup_gp_parameters_and_constraints(dag, C_load_fixed)

    if not gate_sizes and not any(po in dag.primary_inputs for po in dag.primary_outputs):
        # print("No gates to optimize for Twall and no direct PI->PO paths. Twall undefined.")
        return "NoGatesOrPaths", float('inf'), {}, {}, p_params, g_params
    elif not gate_sizes: # Only PI->PO paths
        # print("No gates to optimize for Twall. Assuming Twall = 0 due to PI->PO paths only.")
        return "NoGates_PIPO_Only", 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, g_params


    objective = cp.Minimize(T_max_delay_var)
    problem = cp.Problem(objective, constraints)

    status, final_delay, _, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, 
        mosek_params=mosek_solver_options, verbose_solver=solver_verbosity
    )
    return status, final_delay, solved_sizes, solved_arrival_times, p_params, g_params


def solve_gp_for_min_area(dag, C_load_fixed, T_spec_value, mosek_solver_options=None, solver_verbosity=False):
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params = \
        setup_gp_parameters_and_constraints(dag, C_load_fixed, T_spec_value=T_spec_value)

    if not gate_sizes and not any(po in dag.primary_inputs for po in dag.primary_outputs):
        # print("No gates for Min-Area and no PI->PO paths. Area 0, Delay undefined.")
        return "NoGatesOrPaths", 0.0, float('inf'), {}, {}, p_params, g_params
    elif not gate_sizes: # Only PI->PO paths
        # print("No gates for Min-Area. Area 0. Delay 0 (PI->PO paths).")
        delay_check = 0.0 # Delay of a PI->PO path is 0
        if delay_check > T_spec_value + TOLERANCE:
            # print(f" T_spec ({T_spec_value:.4f}) not met by PI->PO delay ({delay_check:.4f}) for zero-gate design.")
            return "NoGates_TSpecNotMet", 0.0, delay_check, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, g_params
        return "NoGates_PIPO_Only", 0.0, 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, g_params


    area_terms = [s_var for s_var in gate_sizes.values()] # Area is sum of sizes
    total_area_var = cp.sum(area_terms) if area_terms else 0 # Handle case of no gates (though covered above)

    objective = cp.Minimize(total_area_var)
    problem = cp.Problem(objective, constraints)

    status, final_delay, solved_area, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, 
        total_area_var=total_area_var, mosek_params=mosek_solver_options, verbose_solver=solver_verbosity
    )

    # Check if T_spec was violated post-solve (important for min_area)
    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay is not None:
        if final_delay > T_spec_value * (1 + TOLERANCE*10): # Check with some margin
            # print(f"Warning: Min-Area solution violates T_spec. Solved Delay: {final_delay:.4f} > T_spec: {T_spec_value:.4f}")
            status = f"{status}_TSPEC_VIOLATED_POST_SOLVE" # Append to status

    return status, solved_area, final_delay, solved_sizes, solved_arrival_times, p_params, g_params

# ---------------------------------------------------------------------
# Gate Size Printing Function
# ---------------------------------------------------------------------
def print_gate_sizes(sizes_dict, title="Gate Sizes"):
    print(f"\n--- {title} ---")
    if not sizes_dict:
        print("No gate sizes to display.")
        return
    for name, size in sorted(sizes_dict.items()):
        if size is not None and not math.isnan(size):
            print(f" {name}: {size:.4f}")
        else:
            print(f" {name}: Size not found or invalid!")
    print("-" * (len(title) + 8) + "\n")


# ---------------------------------------------------------------------
# Topological Sort (Kahn's algorithm) - for STA
# ---------------------------------------------------------------------
def get_topological_order(dag):
    # Should use dag.graph and dag.reverse_graph which are already populated
    # This version is from the original phase_2.py's latter part
    in_degree = {gate: 0 for gate in dag.gates}
    # Correctly compute in_degree based on self.reverse_graph (predecessors)
    for gate_name in dag.gates:
        in_degree[gate_name] = len(dag.reverse_graph.get(gate_name, []))
        # Add check for PIs feeding gates, if reverse_graph only contains gate-to-gate
        gate_info = dag.gates[gate_name]
        is_fed_only_by_pi = True
        if not dag.reverse_graph.get(gate_name): # No gate predecessors
            for inp_wire in gate_info['inputs']:
                if inp_wire not in dag.primary_inputs: # Fed by an intermediate wire not from a gate? Error.
                    is_fed_only_by_pi = False; break
        else: # Has gate predecessors
            is_fed_only_by_pi = False

        if is_fed_only_by_pi and not dag.reverse_graph.get(gate_name):
             in_degree[gate_name] = 0 # Starts from PIs or floating

    # Initialize queue with gates having in-degree of 0
    queue = deque([gate for gate, deg in in_degree.items() if deg == 0])
    topo_order = []

    while queue:
        current_gate = queue.popleft()
        topo_order.append(current_gate)

        # For each successor of current_gate
        for successor_gate_name in dag.graph.get(current_gate, []):
            if successor_gate_name in in_degree: # Successor must be a valid gate
                in_degree[successor_gate_name] -= 1
                if in_degree[successor_gate_name] == 0:
                    queue.append(successor_gate_name)
            # else:
                # print(f"Warning: Successor {successor_gate_name} of {current_gate} not in in_degree map during topo sort.")


    if len(topo_order) != len(dag.gates):
        # print("Error: Cycle detected or disconnected components in the circuit DAG. Topological sort incomplete.")
        # print(f" Expected {len(dag.gates)} gates, got {len(topo_order)}.")
        # print(f" Gates not in order: {set(dag.gates.keys()) - set(topo_order)}")
        # print(f" Final in_degrees: {{g: d for g,d in in_degree.items() if d > 0}}")

        # Fallback or raise error. For now, return what we have, but this is problematic.
        # raise ValueError("Cycle detected in circuit DAG or disconnected components.")
        return topo_order # Return partial order, STA will likely fail or be incorrect.

    return topo_order

# ---------------------------------------------------------------------
# Static Timing Analysis (STA) and Discrete Sizing Heuristic
# (perform_sta, calculate_slacks, discrete_gate_sizing)
# These remain largely the same as in original phase_2.py
# ---------------------------------------------------------------------
def perform_sta(dag, gate_sizes, p_params, g_params, C_load_fixed):
    arrival_times = {pi_wire: 0.0 for pi_wire in dag.primary_inputs}
    
    topo_ordered_gates = get_topological_order(dag)
    if len(topo_ordered_gates) != len(dag.gates): # Check if topo sort was successful
        # print("STA Error: Topological sort failed or incomplete. Cannot perform STA.")
        return ({pi:0.0 for pi in dag.primary_inputs}, float('inf')) # Indicate error

    for gate_name in topo_ordered_gates:
        gate_info = dag.gates[gate_name]
        max_input_arrival = 0.0
        for input_wire in gate_info['inputs']:
            max_input_arrival = max(max_input_arrival, arrival_times.get(input_wire, 0.0))

        # Use the same calculate_gate_delay function
        delay = calculate_gate_delay(gate_name, gate_sizes, dag, p_params, g_params, C_load_fixed)
        if math.isinf(delay): # Problem with delay calculation
            # print(f"STA Warning: Infinite delay for gate {gate_name}. Circuit delay will be infinite.")
            arrival_times[gate_info['output']] = float('inf')
            # No need to continue if one path is already infinite, but loop completes for all ATs
        else:
            arrival_times[gate_info['output']] = max_input_arrival + delay

    # Max delay is the latest arrival time at any primary output
    max_circuit_delay = 0.0
    if not dag.primary_outputs and dag.gates: # No POs, use max AT of any gate output
        gate_output_ats = [at for wire, at in arrival_times.items() if wire in dag.wire_to_gate and at is not None]
        if gate_output_ats: max_circuit_delay = max(gate_output_ats)

    for po_wire in dag.primary_outputs:
        po_at = arrival_times.get(po_wire)
        if po_at is None: # PO might be a PI directly
            if po_wire in dag.primary_inputs: po_at = 0.0
            else: po_at = float('inf') # Undefined PO arrival
        max_circuit_delay = max(max_circuit_delay, po_at)
        
    return arrival_times, max_circuit_delay


def calculate_slacks(dag, arrival_times, T_spec):
    slacks = {} # Slack for each gate's output node (or PO if driven by it)
    # Required arrival time (RAT) concept might be more robust for internal nodes.
    # Simpler: Slack(node) = T_spec - AT(node) if node is PO.
    # For internal nodes, slack depends on fanout paths.
    # This simple version calculates slack based on T_spec - AT(output_wire_of_gate)
    # which is only truly slack if that output wire is a PO or on THE critical path.
    # A more standard definition involves RATs propagated backwards from POs.

    # For this heuristic, let's use: Slack(gate G) = min(Slack(fanout_input_pin))
    # Or, simpler still as in original: Slack for gate G is based on AT of its output wire vs T_spec
    for gate_name in dag.gates:
        output_wire = dag.gates[gate_name]['output']
        at_output_wire = arrival_times.get(output_wire, float('inf')) # Default to large AT if missing
        slacks[gate_name] = T_spec - at_output_wire
    return slacks


def discrete_gate_sizing(dag, initial_sizes, p_params, g_params, C_load_fixed, T_spec):
    discrete_sizes = {g: max(MIN_GATE_SIZE, min(MAX_GATE_SIZE, round(s)))
                      for g, s in initial_sizes.items() if s is not None and not math.isnan(s)}
    
    if not discrete_sizes and dag.gates: # If initial_sizes was empty/None
        print("Discrete Sizing Error: initial_sizes are empty. Cannot proceed.")
        return {}, float('inf') if dag.gates else 0.0, float('inf') if dag.gates else 0.0


    # Perform initial STA with rounded sizes
    arrival_times, current_delay = perform_sta(dag, discrete_sizes, p_params, g_params, C_load_fixed)
    
    total_area = sum(s for s in discrete_sizes.values() if s is not None)
    print(f"Discrete Heuristic: Initial state - Area = {total_area:.2f}, Delay = {current_delay:.4f} (T_spec={T_spec:.4f})")

    # Heuristic loop (iterative improvement)
    MAX_ITER_DISCRETE = 100 # Limit iterations
    changed_in_iteration = True
    
    # Timeout logic parameters from original
    timeout_duration_seconds = 3 * 60 # 3 minutes
    last_recorded_area = total_area
    time_area_last_changed = time.time()


    for iter_count in range(MAX_ITER_DISCRETE):
        if not changed_in_iteration:
            print(f" Converged after {iter_count} iterations.")
            break
        
        current_timestamp = time.time()
        if abs(total_area - last_recorded_area) < 1e-9 : # Area is effectively the same
            if (current_timestamp - time_area_last_changed) > timeout_duration_seconds:
                print(f"Timeout: Area ({total_area:.2f}) has not changed for {timeout_duration_seconds/60:.1f} minutes. Exiting heuristic.")
                break
        else: # Area has changed
            last_recorded_area = total_area
            time_area_last_changed = current_timestamp


        changed_in_iteration = False
        slacks = calculate_slacks(dag, arrival_times, T_spec) # Calculate slacks based on current ATs

        # Sort gates: most negative slack first (critical), then by size (try smaller ones first for downsizing)
        # Or largest first for upsizing. Original sorts by (slack, -size) -> smallest slack, largest size.
        sorted_gates = sorted(slacks.keys(),
                              key=lambda g_name: (slacks.get(g_name, float('inf')), -discrete_sizes.get(g_name, 0)))

        for gate_name in sorted_gates:
            current_size = discrete_sizes[gate_name]
            gate_slack = slacks.get(gate_name, float('inf'))

            original_gate_size = current_size # Store for revert

            if gate_slack < -TOLERANCE: # Negative slack: Try to upsize
                new_size_trial = min(current_size + 1, MAX_GATE_SIZE)
                if new_size_trial == current_size: continue # Already max

                discrete_sizes[gate_name] = new_size_trial
                temp_total_area = total_area - original_gate_size + new_size_trial
                
                new_arrival_times, new_circuit_delay = perform_sta(dag, discrete_sizes, p_params, g_params, C_load_fixed)

                # If upsizing helps meet T_spec, or reduces delay if already met (though unlikely beneficial for area)
                # Or if it improves slack significantly even if still violating
                if new_circuit_delay < current_delay or (new_circuit_delay <= T_spec + TOLERANCE):
                    arrival_times = new_arrival_times
                    current_delay = new_circuit_delay
                    total_area = temp_total_area
                    changed_in_iteration = True
                    # print(f"  Upsized {gate_name} to {new_size_trial}. New Area: {total_area:.2f}, New Delay: {current_delay:.4f}")
                    # Re-calculate slacks and re-sort if making a change, or do it per outer loop.
                    # For simplicity, slacks are recalculated at start of each big iteration.
                else:
                    discrete_sizes[gate_name] = original_gate_size # Revert

            elif gate_slack > TOLERANCE: # Positive slack: Try to downsize for area
                new_size_trial = max(current_size - 1, MIN_GATE_SIZE)
                if new_size_trial == current_size: continue # Already min

                discrete_sizes[gate_name] = new_size_trial
                temp_total_area = total_area - original_gate_size + new_size_trial
                
                new_arrival_times, new_circuit_delay = perform_sta(dag, discrete_sizes, p_params, g_params, C_load_fixed)

                if new_circuit_delay <= T_spec + TOLERANCE: # If T_spec is still met
                    arrival_times = new_arrival_times
                    current_delay = new_circuit_delay
                    total_area = temp_total_area
                    changed_in_iteration = True
                    # print(f"  Downsized {gate_name} to {new_size_trial}. New Area: {total_area:.2f}, New Delay: {current_delay:.4f}")
                else:
                    discrete_sizes[gate_name] = original_gate_size # Revert
        
        if changed_in_iteration:
             print(f"Iter {iter_count+1}: Area = {total_area:.2f}, Delay = {current_delay:.4f}. Changes made.")
        # else: # No changes in this full pass over gates
             # print(f"Iter {iter_count+1}: No changes. Area = {total_area:.2f}, Delay = {current_delay:.4f}.")


    if iter_count == MAX_ITER_DISCRETE -1 and changed_in_iteration:
        print("Discrete sizing heuristic reached max iterations.")
        
    print(f"Discrete Heuristic: Final state - Area = {total_area:.2f}, Delay = {current_delay:.4f}")
    return discrete_sizes, total_area, current_delay


# Verification function (remains the same from original phase_2.py, but uses the shared get_topological_order)
def verify_discrete_sizes_timing(dag, discrete_sizes, T_spec, C_load_fixed):
    p_params_verif = {}
    g_params_verif = {} # g_params here are input cap factors
    for gate_name, gate_info in dag.gates.items():
        p_params_verif[gate_name] = get_gate_parasitic_delay(gate_info['type'], gate_info['num_inputs'])
        g_params_verif[gate_name] = get_gate_input_capacitance_factor(gate_info['type'], gate_info['num_inputs'])

    # Use the perform_sta function for verification
    _, max_delay = perform_sta(dag, discrete_sizes, p_params_verif, g_params_verif, C_load_fixed)

    is_valid = max_delay <= (T_spec + TOLERANCE) # Allow small tolerance
    return is_valid, max_delay

# ---------------------------------------------------------------------
# Main Execution Logic
# ---------------------------------------------------------------------
if __name__ == "__main__":
    netlist_file = "c17.txt" # Default, or use sys.argv[1]
    if len(sys.argv) > 1:
        netlist_file = sys.argv[1]
    elif not os.path.exists(netlist_file): # If default doesn't exist, prompt
        # Try a common benchmark directory structure if default is not in cwd
        alt_path = os.path.join("ISCAS_Circuits", netlist_file)
        if os.path.exists(alt_path):
            netlist_file = alt_path
        else:
            netlist_file_input = input(f"Enter Verilog netlist path (default '{netlist_file}' not found): ")
            if netlist_file_input and os.path.exists(netlist_file_input):
                netlist_file = netlist_file_input
            else:
                print(f"Error: Netlist file '{netlist_file_input or netlist_file}' not found. Exiting.")
                sys.exit(1)


    # MOSEK specific options can be defined here if needed
    # e.g. mosek_options = {'MSK_DPAR_OPTIMIZER_MAX_TIME': 300.0, 'MSK_IPAR_INTPNT_SOLVE_FORM': 'MSK_SOLVE_DUAL'}
    mosek_options = None # Use MOSEK defaults via CVXPY
    # mosek_options = {'MSK_IPAR_LOG': 0} # Example: Disable MOSEK internal log messages if verbose_solver=True for CVXPY part
    
    # Verbosity for the solver (CVXPY level)
    solver_debug_verbose = False


    print(f"--- Configuration ---")
    print(f"Netlist: {netlist_file}")
    print(f"Fixed PO Load (relative to C_unit): {DEFAULT_FIXED_OUTPUT_LOAD / C_unit :.3f} * C_unit (abs: {DEFAULT_FIXED_OUTPUT_LOAD})")
    print(f"Max PI Load Constraint (relative to C_unit): {MAX_INPUT_CAP / C_unit:.3f} * C_unit (abs: {MAX_INPUT_CAP})")
    print(f"Gate Size Range: [{MIN_GATE_SIZE:.3f}, {MAX_GATE_SIZE:.3f}]")
    print(f"C_unit (capacitance reference): {C_unit}")
    print(f"P_INV (parasitic delay unit): {P_INV}")
    print(f"CVXPY Canon Backend: {CANON_BACKEND}")
    print(f"--------------------\n")

    circuit_dag = parse_verilog_netlist(netlist_file)

    if not circuit_dag or (not circuit_dag.gates and not any(po in circuit_dag.primary_inputs for po in circuit_dag.primary_outputs)):
        print("Netlist parsing resulted in no gates or direct PI->PO paths. Exiting.")
        sys.exit(1)
    
    print(f"Parsed {len(circuit_dag.gates)} gates, {len(circuit_dag.primary_inputs)} PIs, {len(circuit_dag.primary_outputs)} POs.")


    print(f"\n--- Running T_wall (Minimum Delay) Optimization using MOSEK ---")
    status_twall, T_wall, sizes_twall_cont, ats_twall_cont, p_params_cont, g_params_cont = solve_gp_for_twall(
        circuit_dag, DEFAULT_FIXED_OUTPUT_LOAD, 
        mosek_solver_options=mosek_options, solver_verbosity=solver_debug_verbose
    )
    
    continuous_sizes_for_discrete_phase = None # Store sizes from the chosen continuous run

    if status_twall in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE, "NoGates_PIPO_Only"] and T_wall is not None:
        print(f"Optimization Status: {status_twall}")
        print(f"===> Minimum Continuous Delay (T_wall): {T_wall:.6f}\n")
        continuous_sizes_for_discrete_phase = sizes_twall_cont # Use Twall sizes as base for discrete

        if sizes_twall_cont and ats_twall_cont : # Guard against NoGates case which has empty sizes/ats
            print_gate_sizes(sizes_twall_cont, title="Continuous Gate Sizes from T_wall Opt")
            print("--- Critical Path Analysis for Continuous T_wall ---")
            critical_path_twall = find_critical_path_for_twall(
                circuit_dag, ats_twall_cont, sizes_twall_cont, T_wall, p_params_cont, g_params_cont, DEFAULT_FIXED_OUTPUT_LOAD
            )
            if critical_path_twall:
                print("Critical Path Sequence (Continuous T_wall):")
                print(" -> ".join(critical_path_twall))
            else:
                print("Could not determine critical path for continuous T_wall.")
        
        # --- Min Area Phase (if Twall was successful) ---
        Tspec_ratios = [1.3] # As in original
        results_min_area = {}

        print(f"\n--- Running Minimum Area Optimizations for T_spec = T_wall * Ratio (using MOSEK) ---")
        for ratio in Tspec_ratios:
            T_spec_target = T_wall * ratio
            print(f"-- Ratio {ratio:.3f} (Target T_spec = {T_spec_target:.6f}) --")

            status_area, min_area_cont, final_delay_cont, final_sizes_cont, ats_min_area_cont, p_p_ma, g_p_ma = \
                solve_gp_for_min_area(
                    circuit_dag, DEFAULT_FIXED_OUTPUT_LOAD, T_spec_target,
                    mosek_solver_options=mosek_options, solver_verbosity=solver_debug_verbose
                )

            results_min_area[ratio] = {
                'status': status_area, 'T_spec_target': T_spec_target,
                'min_area_continuous': min_area_cont, 'final_delay_continuous': final_delay_cont,
                'sizes_continuous': final_sizes_cont
            }

            if status_area in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE, "NoGates_PIPO_Only"] and min_area_cont is not None:
                print(f" Status: {status_area}, Min Continuous Area: {min_area_cont:.4f}, Achieved Continuous Delay: {final_delay_cont:.6f}\n")
                if abs(ratio - 1.3) < 1e-6: # If this is the target ratio for discrete phase
                     continuous_sizes_for_discrete_phase = final_sizes_cont # Update base for discrete
                     # Update p_params and g_params if min-area used different ones (should be same)
                     p_params_cont = p_p_ma 
                     g_params_cont = g_p_ma
                print_gate_sizes(final_sizes_cont, title=f"Continuous Gate Sizes for Min Area (Ratio {ratio:.3f})")
                if ats_min_area_cont and final_sizes_cont:
                     cp_min_area = find_critical_path_for_twall(circuit_dag, ats_min_area_cont, final_sizes_cont, final_delay_cont, p_p_ma, g_p_ma, DEFAULT_FIXED_OUTPUT_LOAD)
                     if cp_min_area: print(f" Critical Path (Min Area, Cont., Ratio {ratio:.3f}): {' -> '.join(cp_min_area)}")

            elif f"{cp.OPTIMAL}_TSPEC_VIOLATED_POST_SOLVE" in status_area or f"{cp.OPTIMAL_INACCURATE}_TSPEC_VIOLATED_POST_SOLVE" in status_area :
                 print(f" Status: {status_area}, Min Continuous Area: {min_area_cont:.4f}, Achieved Continuous Delay: {final_delay_cont:.6f} (VIOLATES T_spec)\n")
                 # Decide if these sizes are still useful for discrete phase. Original might use Twall sizes.
            else:
                print(f" Min Area Optimization Failed or Incomplete for ratio {ratio}. Status: {status_area}\n")
                # If T_wall was better, continuous_sizes_for_discrete_phase remains from T_wall.
        
        # --- Summary of Min Area Continuous Results --- (similar to original)
        print("\n\n--- Summary of Continuous Minimum Area Results ---")
        print("Ratio | Target T_spec | Min Area (Cont.) | Achieved Delay (Cont.) | Status")
        print("------|---------------|------------------|------------------------|---------------------")
        for r in Tspec_ratios:
            data = results_min_area.get(r, {})
            area_str = f"{data.get('min_area_continuous'):.4f}" if data.get('min_area_continuous') is not None else "N/A"
            delay_str = f"{data.get('final_delay_continuous'):.6f}" if data.get('final_delay_continuous') is not None else "N/A"
            status_str = str(data.get('status', 'Not Run'))
            print(f"{r:<5.3f} | {data.get('T_spec_target', 0.0):<13.6f} | {area_str:<16} | {delay_str:<22} | {status_str}")


        # --- Discrete Sizing Phase (if continuous phase was successful) ---
        if continuous_sizes_for_discrete_phase is not None and p_params_cont and g_params_cont:
            # Determine the T_spec for the discrete heuristic.
            # Original phase_2 seems to use T_spec from the 1.3 * T_wall case for discrete part.
            T_spec_discrete_target = T_wall * 1.3 # Define clearly
            if not results_min_area.get(1.3) or results_min_area[1.3].get('final_delay_continuous') is None:
                print("\nWarning: Min Area for T_spec=1.3*T_wall failed or no delay. Using T_wall * 1.3 as target for discrete.")
            else:
                # If min_area opt for 1.3 succeeded and met T_spec, use its achieved delay if tighter (unlikely)
                # Or, more robustly, always use the T_spec_target for that run.
                achieved_delay_for_1_3 = results_min_area[1.3]['final_delay_continuous']
                # If the min_area opt achieved a delay much better than T_spec_target, it might be too loose.
                # Sticking to T_spec_target = T_wall * 1.3 is safer for the heuristic.
                pass


            print(f"\n--- Running Discrete Gate Sizing Heuristic ---")
            print(f"Starting with continuous sizes from T_spec={T_spec_discrete_target:.4f} run (or T_wall if that failed).")
            print(f"Target T_spec for discrete heuristic: {T_spec_discrete_target:.4f}")

            
            discrete_sizes, final_discrete_area, final_discrete_delay = discrete_gate_sizing(
                circuit_dag,
                continuous_sizes_for_discrete_phase, # From T_wall or successful MinArea@1.3*Twall
                p_params_cont,   # p_params from the continuous run
                g_params_cont,   # g_params from the continuous run
                DEFAULT_FIXED_OUTPUT_LOAD,
                T_spec_discrete_target # Target for the discrete phase
            )

            print("\n--- Discrete Sizing Results ---")
            print_gate_sizes(discrete_sizes, title="Final Discrete Gate Sizes")
            print(f"Final Discrete Total Area: {final_discrete_area:.2f}")
            print(f"Final Discrete Achieved Delay: {final_discrete_delay:.4f} (Target T_spec: {T_spec_discrete_target:.4f})")

            # Verification
            is_timing_valid, verified_delay = verify_discrete_sizes_timing(
                circuit_dag, discrete_sizes, T_spec_discrete_target, DEFAULT_FIXED_OUTPUT_LOAD
            )
            print(f"Verification of Discrete Sizes: Timing Met = {is_timing_valid}, Verified Delay = {verified_delay:.4f}")

            # Output to file (example)
            output_filename = os.path.splitext(os.path.basename(netlist_file))[0] + "_discrete_sizes.txt"
            with open(output_filename, "w") as f:
                f.write(f"# Discrete Gate Sizes for {netlist_file}\n")
                f.write(f"# Target T_spec: {T_spec_discrete_target:.4f}\n")
                f.write(f"# Achieved Delay: {final_discrete_delay:.4f}\n")
                f.write(f"# Total Area: {final_discrete_area:.2f}\n")
                f.write("# Gate: Size\n")
                for gate, size in sorted(discrete_sizes.items()):
                    f.write(f"{gate}: {int(round(size))}\n")
            print(f"Discrete sizes saved to {output_filename}")

        else:
            print("\nSkipping discrete sizing phase as continuous solution was not obtained or params missing.")

    else: # T_wall optimization failed
        print(f"\nOptimization for T_wall (continuous) FAILED or results are invalid. Status: {status_twall}.")
        if T_wall is not None: print(f" Achieved Delay (possibly inaccurate): {T_wall}")
        # if sizes_twall_cont: print_gate_sizes(sizes_twall_cont, title="Partial Continuous Gate Sizes (Invalid T_wall Results)")
        print("Cannot proceed to further optimization stages.")

    print("\nScript finished.")
