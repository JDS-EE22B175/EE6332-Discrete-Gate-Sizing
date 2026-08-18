# -*- coding: utf-8 -*-
"""

EE6332 Project: GP-based Gate Sizing & Discrete Sizing
Phases 1 & 2 Combined
(CVXPY + MOSEK + Discretization + Multi-Move + Branch & Bound)

"""
import re
from collections import defaultdict, deque
import cvxpy as cp
import numpy as np
import math
import time
import sys
import os

# --- Constants ---
# Tolerances
TOLERANCE = 1e-3 # Tolerance for floating point comparisons

# Logical Effort Parameters
P_INV = 1.0 # Parasitic delay of a unit inverter

# Technology / Constraint Parameters
C_unit = 1.0 # Reference capacitance unit (e.g., min inverter input cap)
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0 # Fixed load at each Primary Output (relative to C_unit)
MAX_INPUT_CAP = 50.0 # Max allowed capacitance driven by a PI (relative to C_unit)
MIN_GATE_SIZE = 1.0 # Minimum relative size for any gate
MAX_GATE_SIZE = 64.0 # Maximum relative size for any gate

# CVXPY Solver Selection
SOLVER = cp.MOSEK
SOLVER_VERBOSE = False # Set True for detailed solver logs

# CVXPY Canonicalization Backend Setting
CANON_BACKEND = cp.SCIPY_CANON_BACKEND # cp.CPP_CANON_BACKEND is default, SCIPY can sometimes help with warnings

# -----------------------------------------------------------------------------
# Verilog Netlist Parser (DAG Class)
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
            elif inp_wire in self.primary_inputs: # Check if input is a PI
                self.pi_fanout_gates[inp_wire].append(inst_name)

def parse_verilog_netlist(file_path):
    """ Parses a simple Verilog netlist into a DAG object. """
    dag = DAG()
    with open(file_path, 'r') as file:
        lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]
    content = "\n".join(lines)

    module_match = re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL)
    if not module_match:
        print("Error: No module definition found.")
        return dag # Return empty dag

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

    # Regex to find gate instantiations: gate_type inst_name (.O(out_wire), .A(in_wire1), .B(in_wire2), ...);
    # More robust regex considering named port connections
    gate_pattern = re.compile(
        r'^\s*(\w+)\s+(\w+)\s*\(\s*(.*?)\s*\);',
        re.IGNORECASE | re.MULTILINE
    )

    # Corrected port parsing logic
    port_conn_pattern = re.compile(r'\.(\w+)\(([\w\[\]:]+)\)') # Matches .PORT_NAME(wire_name)

    for match in gate_pattern.finditer(content):
        gate_type = match.group(1).lower()
        if gate_type in ['module', 'input', 'output', 'wire', 'endmodule']:
            continue
        inst_name = match.group(2)
        ports_str = match.group(3).replace('\n', '').strip()

        port_connections = port_conn_pattern.findall(ports_str)

        if not port_connections: # Fallback to ordered ports if named ports not found
            ports_list = [p.strip() for p in ports_str.split(',') if p.strip()]
            if not ports_list: continue
            output_wire = ports_list[0]
            input_wires = ports_list[1:]
        else:
            output_wire = None
            input_wires_dict = {} # Use dict to handle potential port order variations
            for port_name, wire_name in port_connections:
                # Assuming common port names like 'O', 'Y', 'Q' for output
                # and 'A', 'B', 'I0', 'I1', etc., for inputs
                if port_name.upper() in ['O', 'Y', 'Q', 'Z']: # Add more output port names if needed
                    output_wire = wire_name
                else: # Assume it's an input
                    input_wires_dict[port_name] = wire_name # Store with port name to sort later if needed

            if not output_wire: # If no clear output port was identified by name
                print(f"Warning: Could not determine output port for {gate_type} {inst_name}. Assuming first port if available.")
                # Try to infer based on standard cell libraries (e.g., 'O' or 'Y' often first)
                # This part might need more specific rules based on the cell library
                if port_connections: output_wire = port_connections[0][1] # Risky assumption
                else: continue # Cannot proceed

            # Ensure inputs are ordered if that's important (e.g., for some logical effort models)
            # For now, just take all non-output wires as inputs
            input_wires = [wn for pn, wn in port_connections if wn != output_wire]

            if gate_type in ['inv', 'buf'] and len(input_wires) != 1:
                if gate_type == 'inv': gate_type = 'inverter' # Normalize
                if gate_type == 'buf': gate_type = 'buffer' # Normalize

                if len(port_connections) == 2: # Likely .O(out), .I(in) or similar
                    # Assume first is output, second is input if only two ports for inv/buf
                    output_wire = port_connections[0][1]
                    input_wires = [port_connections[1][1]]
                    # Check if the assumption was wrong (e.g., .I(in), .O(out))
                    if port_connections[0][0].upper() not in ['O', 'Y', 'Q', 'Z'] and \
                       port_connections[1][0].upper() in ['O', 'Y', 'Q', 'Z']:
                        output_wire = port_connections[1][1]
                        input_wires = [port_connections[0][1]]
                else:
                    print(f"Warning: {gate_type} {inst_name} has {len(input_wires)} inputs, expected 1. Ports: {ports_str}. Skipping.")
                    continue

        dag.add_gate(gate_type, inst_name, output_wire, input_wires)

    dag.wire_nodes.update(dag.primary_inputs)
    dag.wire_nodes.update(dag.primary_outputs)

    if not dag.gates:
        print("Warning: No gates parsed. Check netlist format or regex.")
    return dag

# -----------------------------------------------------------------------------
# Gate Delay and Capacitance Models (Logical Effort)
# -----------------------------------------------------------------------------
def get_gate_parasitic_delay(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf", "inverter", "buffer"]: return 1.0 * P_INV
    elif gate_type == "nand": return num_inputs * P_INV
    elif gate_type == "nor": return num_inputs * P_INV
    elif gate_type in ["xor", "xnor"]: return 4.0 * P_INV # Simplified
    elif gate_type == "and": return (num_inputs + 1) * P_INV # Equivalent to NAND + INV
    elif gate_type == "or": return (num_inputs + 1) * P_INV # Equivalent to NOR + INV
    else:
        print(f"Warning: Unknown gate type '{gate_type}' for parasitic delay. Defaulting to 1.0*P_INV.")
        return 1.0 * P_INV

def get_gate_logical_effort(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower()
    if num_inputs <= 0 and gate_type not in ["inv", "buf", "inverter", "buffer"]:
        print(f"Warning: num_inputs is {num_inputs} for {gate_type}. Defaulting LE to 1.0.")
        return 1.0

    if gate_type in ["inv", "buf", "inverter", "buffer"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type in ["xor", "xnor"]: return 4.0 # Simplified
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0 # LE of NAND
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0 # LE of NOR
    else:
        print(f"Warning: Unknown gate type '{gate_type}' for logical effort. Defaulting to 1.0.")
        return 1.0

def get_gate_input_capacitance_factor(gate_type: str, num_inputs: int) -> float:
    # Input cap relative to unit inverter for one input pin = logical_effort_of_gate * s_gate.
    # This factor is 'g' in Cin = g * s.
    # For multi-input gates, this usually means the LE per input pin.
    # The simple LE model often normalizes this to 1 for each input pin of a reference gate.
    # For this project, we assume Cin_pin = LE_gate_normalized_to_inv * S_gate
    # where LE_gate_normalized_to_inv is what get_gate_logical_effort returns.
    return get_gate_logical_effort(gate_type, num_inputs)

# -----------------------------------------------------------------------------
# Helper Functions (Analysis & Discretization)
# -----------------------------------------------------------------------------
def calculate_gate_delay(gate_name, current_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    """ Calculates the numerical delay of a single gate using specified sizes. """
    gate_info = dag.gates.get(gate_name)
    if not gate_info:
        print(f"Error: Gate {gate_name} not found in DAG for delay calculation.")
        return float('inf')

    output_wire = gate_info['output']
    s_g = current_sizes.get(gate_name)
    p_g = p_params.get(gate_name)

    if s_g is None or p_g is None:
        print(f"Warning: Missing size or p_param for gate {gate_name}. s_g={s_g}, p_g={p_g}")
        return float('inf')
    if s_g <= 0:
        print(f"Warning: Non-positive size for gate {gate_name}: {s_g}")
        return float('inf')

    C_load_eff_rel_val = 0.0
    fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gate_names:
        s_fanout = current_sizes.get(fanout_gate_name)
        g_fanout_factor = cap_factors.get(fanout_gate_name)
        if s_fanout is not None and g_fanout_factor is not None and s_fanout > 0:
            C_load_eff_rel_val += g_fanout_factor * s_fanout
        else:
            print(f"Warning: Missing size/cap_factor for fanout {fanout_gate_name} of {gate_name}")

    if output_wire in dag.primary_outputs:
        C_load_eff_rel_val += C_load_fixed_rel

    if C_load_eff_rel_val < TOLERANCE * C_unit: # Avoid division by zero or tiny load
        C_load_eff_rel_val = C_unit # Assume at least unit load if effectively zero

    gate_delay = p_g + C_load_eff_rel_val / s_g
    return gate_delay

def find_critical_path(dag, arrival_times, current_sizes, circuit_delay, p_params, cap_factors, C_load_fixed_rel):
    """Finds one critical path by backtracking from the PO with max arrival time."""
    critical_path_gates = []
    critical_po_wire = None

    # Find the primary output determining the circuit delay
    for po_wire in dag.primary_outputs:
        at = arrival_times.get(po_wire, -1.0)
        if abs(at - circuit_delay) < TOLERANCE:
            critical_po_wire = po_wire
            break

    if critical_po_wire is None and dag.primary_outputs: # Fallback if PO not in arrival_times (e.g. direct PI to PO)
        # This case should ideally not happen if POs are driven by gates or PIs
        # For simplicity, if circuit_delay is 0 and a PO is also a PI, that's the "path"
        for po_wire in dag.primary_outputs:
            if po_wire in dag.primary_inputs and circuit_delay < TOLERANCE:
                critical_path_gates.append(f"PI_PO:{po_wire}")
                return critical_path_gates
        print("Warning: Could not identify critical PO for path tracing.")
        return [] # No clear PO to start from
    elif not dag.primary_outputs:
        print("Warning: No primary outputs in the design to trace critical path from.")
        return []

    current_wire = critical_po_wire
    visited_gates_in_path = set() # To avoid loops in path trace if any issue
    # Max depth to prevent infinite loops in case of unexpected graph structure
    max_path_len = len(dag.gates) + len(dag.primary_inputs)

    while current_wire is not None and current_wire not in dag.primary_inputs and len(critical_path_gates) < max_path_len:
        driving_gate_name = dag.wire_to_gate.get(current_wire)
        if driving_gate_name is None: # Wire not driven by any gate (should be PI or error)
            break
        if driving_gate_name in visited_gates_in_path:
            print(f"Warning: Cycle detected during critical path trace at gate {driving_gate_name}.")
            break
        visited_gates_in_path.add(driving_gate_name)
        critical_path_gates.append(driving_gate_name)

        gate_info = dag.gates[driving_gate_name]
        gate_delay_val = calculate_gate_delay(driving_gate_name, current_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        current_wire_at = arrival_times.get(current_wire, 0.0)

        latest_prev_wire = None
        max_prev_at = -float('inf')

        if not gate_info['inputs']: # Should not happen for valid gates
            break

        for input_wire in gate_info['inputs']:
            prev_at = arrival_times.get(input_wire, 0.0) # PI arrival is 0
            # Check if this input wire is on the critical path to current_wire
            if abs((prev_at + gate_delay_val) - current_wire_at) < TOLERANCE:
                if prev_at > max_prev_at: # Find the latest arriving input
                    max_prev_at = prev_at
                    latest_prev_wire = input_wire

        if latest_prev_wire is None: # Fallback if exact match fails due to precision
            for input_wire in gate_info['inputs']:
                prev_at = arrival_times.get(input_wire, 0.0)
                if prev_at > max_prev_at:
                    max_prev_at = prev_at
                    latest_prev_wire = input_wire
        current_wire = latest_prev_wire

    if current_wire in dag.primary_inputs:
        critical_path_gates.append(f"PI:{current_wire}") # Add PI to path end

    return critical_path_gates[::-1] # Reverse to get path from PI to PO

def discretize_sizes(continuous_sizes, min_size, max_size):
    """ Rounds continuous sizes to nearest integer, clamping within bounds. """
    discrete_sizes = {}
    if not continuous_sizes: return {}
    for name, cont_size in continuous_sizes.items():
        if cont_size is None or math.isnan(cont_size):
            print(f"{name} size not found, giving min size")
            discrete_sizes[name] = float(round(min_size))
            continue
        rounded_size = float(round(cont_size))
        discrete_sizes[name] = max(min_size, min(max_size, rounded_size))
    return discrete_sizes

# def topological_sort(dag):
#     """ Performs a topological sort of the gates in the DAG. Returns list of gate names. """
#     in_degree = {name: 0 for name in dag.gates}
#     # Calculate in-degrees based on actual gate dependencies
#     for gate_name in dag.gates:
#         for upstream_gate_name in dag.reverse_graph.get(gate_name, []):
#             if upstream_gate_name in dag.gates: # Ensure upstream node is a gate
#                 in_degree[gate_name] +=1
#
#     # Also consider PIs as sources with in-degree 0 for gates connected to them
#     # The standard topo sort starts with nodes of in_degree 0...
#     # For gates directly connected to PIs, their "gate input degree" is 0
#     # Correctly initialize queue with gates that have no *gate* predecessors or are driven by PIs
#     queue = deque()
#     for gate_name in dag.gates:
#         is_source_gate = True
#         for input_wire in dag.gates[gate_name]['inputs']:
#             if input_wire in dag.wire_to_gate: # If input wire is driven by another gate
#                 is_source_gate = False
#                 break
#         if is_source_gate: # All inputs are PIs or it's a gate with no inputs (should not happen for std cells)
#             # This logic needs to be based on calculated in_degree
#             pass # Handled by in_degree calculation
#
#     # Re-calculate in_degree correctly
#     in_degree = {name: 0 for name in dag.gates}
#     for u_gate in dag.gates:
#         for v_gate_inst_name in dag.graph.get(u_gate, []):
#             if v_gate_inst_name in dag.gates: # Check if fanout is a gate
#                 in_degree[v_gate_inst_name] += 1
#
#     queue = deque([name for name, degree in in_degree.items() if degree == 0])
#     sorted_gates = []
#
#     while queue:
#         u = queue.popleft()
#         sorted_gates.append(u)
#         for v_inst_name in dag.graph.get(u, []):
#             if v_inst_name in in_degree: # Ensure v is a gate
#                 in_degree[v_inst_name] -= 1
#                 if in_degree[v_inst_name] == 0:
#                     queue.append(v_inst_name)
#
#     if len(sorted_gates) != len(dag.gates):
#         # print(f"Warning: Topological sort incomplete. Sorted {len(sorted_gates)} vs Total {len(dag.gates)} gates.")
#         # Attempt to add remaining gates if possible (e.g. disconnected components or cycle issue)
#         # This indicates a problem with the graph or cycle.
#         # For robustness, one might return sorted_gates and let subsequent functions handle errors.
#         # However, a correct topo sort is crucial.
#         # Identify missing gates:
#         # missing_gates = set(dag.gates.keys()) - set(sorted_gates)
#         # print(f"Missing gates from topo sort: {missing_gates}")
#         # print(f"In-degrees of missing gates: { {g: in_degree.get(g) for g in missing_gates} }")
#         # This usually means there's a cycle or the graph is not fully connected in a way the sort expects.
#         # For now, we'll proceed with what was sorted, but this is a critical warning.
#         pass
#     return sorted_gates

from collections import deque
def topological_sort(dag):
    """
    Performs a topological sort of the gates in the DAG.
    Returns a list of gate names in topological order.
    If a cycle is detected (i.e., not all gates can be sorted),
    it prints an error and returns None to signal this failure.
    """
    if not dag.gates:
        return [] # No gates to sort

    # Initialize in-degree for all gates present in the DAG
    in_degree = {gate_name: 0 for gate_name in dag.gates}

    # Calculate in-degrees by iterating through the graph
    # dag.graph should map a gate to a list of gates it drives (its fanouts)
    for u_gate_name in dag.gates:
        for v_gate_name in dag.graph.get(u_gate_name, []):
            if v_gate_name in dag.gates: # Check if the fanout is a known gate
                # If v_gate_name was not in in_degree map initially (e.g. due to parsing error),
                # this could cause issues. Assuming dag.gates.keys() is the complete set of gates
                # and dag.graph only refers to these gates as destinations.
                if v_gate_name in in_degree:
                    in_degree[v_gate_name] += 1
                else:
                    # This indicates an inconsistency: a gate listed in dag.graph as a fanout
                    # is not a recognized key in dag.gates. This points to a DAG construction problem.
                    print(f"Critical Warning (topological_sort): Gate '{v_gate_name}' (fanout of '{u_gate_name}') "
                          f"is in dag.graph but not in the initial in_degree map derived from dag.gates. "
                          f"This can lead to incorrect sorting. Please check DAG parsing and construction.")
                    # To be safe, we can skip incrementing or handle as an error.
                    # For now, we'll assume it's an issue and it might lead to incomplete sort.
            # else: v_gate_name is not in dag.gates. It might be a primary output wire name
            # or an error in graph construction. This is fine for calculating in_degrees of *gates*.

    # Initialize the queue with all gates that have an in-degree of 0
    queue = deque()
    for gate_name in dag.gates: # Iterate through all known gates
        # If a gate was in dag.gates but somehow missed in_degree init (should not happen with current init)
        # or its in_degree was not calculated correctly, it might not be added.
        if in_degree.get(gate_name, -1) == 0: # Default to -1 if gate_name somehow not in in_degree
            queue.append(gate_name)

    sorted_gates = []
    while queue:
        u_gate = queue.popleft()
        sorted_gates.append(u_gate)

        # For each neighbor v_gate (fanout) of u_gate, decrement its in-degree
        for v_gate_name in dag.graph.get(u_gate, []):
            if v_gate_name in in_degree: # Process only if it's a gate tracked for sorting
                in_degree[v_gate_name] -= 1
                if in_degree[v_gate_name] == 0:
                    queue.append(v_gate_name)
            # else: v_gate_name is not in in_degree (e.g. it's not in dag.gates or an issue as warned above)

    # Check if the topological sort included all gates
    if len(sorted_gates) != len(dag.gates):
        print("\nCritical Error in topological_sort: Sort is incomplete.")
        print(f" - Expected to sort {len(dag.gates)} gates, but only sorted {len(sorted_gates)} gates.")
        print(f" - This usually indicates a cycle in the gate graph or disconnected subgraphs that are not properly handled.")
        missing_gates = set(dag.gates.keys()) - set(sorted_gates)
        print(f" - Gates not included in the sort: {missing_gates}")
        # Optionally, print in-degrees of missing gates to help debug cycles
        # if missing_gates:
        #     print(f" - Current in-degrees of these missing gates (non-zero values may indicate they are part of a cycle):")
        #     for mg in missing_gates:
        #         print(f"   {mg}: {in_degree.get(mg, 'N/A')}")
        return None  # Signal failure to the caller

    return sorted_gates

def calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    """ Calculates the circuit delay using fixed, discrete gate sizes via static timing analysis. """
    if not discrete_sizes or not dag.gates: return 0.0, {}

    sorted_gate_names = topological_sort(dag)
    if sorted_gate_names is None or len(sorted_gate_names) != len(dag.gates):
        print("Error: Topological sort incomplete in calculate_circuit_delay_discrete. Cannot accurately calculate discrete delay.")
        # Fallback: try to compute with potentially incomplete sort, or return inf
        # return float('inf'), {} # Stricter approach
        # If continuing, results might be inaccurate.

    arrival_times = {pi: 0.0 for pi in dag.primary_inputs} # Arrival time at PIs is 0

    for gate_name in sorted_gate_names:
        gate_info = dag.gates.get(gate_name)
        if not gate_info:
            print(f"Warning: Gate {gate_name} from topo sort not in dag.gates during discrete delay calc.")
            continue

        max_input_at = 0.0
        for input_wire in gate_info['inputs']:
            input_at = arrival_times.get(input_wire, 0.0) # Default to 0 if wire not found (e.g. from PI)
            max_input_at = max(max_input_at, input_at)

        gate_delay_val = calculate_gate_delay(gate_name, discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)

        if math.isinf(gate_delay_val):
            arrival_times[gate_info['output']] = float('inf')
            print(f"Warning: Infinite delay for gate {gate_name}, output AT set to inf.")
            continue # Propagate infinity
        arrival_times[gate_info['output']] = max_input_at + gate_delay_val

    max_circuit_delay = 0.0
    for po_wire in dag.primary_outputs:
        po_at = arrival_times.get(po_wire)
        if po_at is None: # PO might be directly connected to a PI
            if po_wire in dag.primary_inputs:
                po_at = 0.0 # Arrival time is 0 for PI->PO connection
            else:
                print(f"Warning: Primary output {po_wire} has no calculated arrival time.")
                po_at = 0.0 # Or handle as error / unknown
        max_circuit_delay = max(max_circuit_delay, po_at)

    if math.isinf(max_circuit_delay):
        print("Warning: Resulting discrete circuit delay is infinite.")
    return max_circuit_delay, arrival_times

# -----------------------------------------------------------------------------
# Phase 1: GP Formulation Functions
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None):
    """ Sets up common CVXPY elements. Uses relative loads/caps. """
    if not dag or not dag.gates:
        print("Error: DAG or gates missing for GP setup.")
        return None, None, None, None, None, None # Ensure consistent return

    gate_sizes_vars = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    # Arrival times at output wires of gates and PIs
    arrival_times_vars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in dag.wire_nodes if wire not in dag.primary_inputs}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')

    p_params = {}    # Parasitic delays
    cap_factors = {} # Input capacitance factors (g_i)

    for name, info in dag.gates.items():
        gate_type = info['type']; num_inputs = info['num_inputs']
        p_params[name] = get_gate_parasitic_delay(gate_type, num_inputs)
        cap_factors[name] = get_gate_input_capacitance_factor(gate_type, num_inputs)

    constraints = []

    # 1. Arrival time propagation constraints
    for gate_name, gate_info in dag.gates.items():
        s_g = gate_sizes_vars[gate_name]
        p_g = p_params[gate_name]
        output_wire = gate_info['output']

        if output_wire not in arrival_times_vars: # Should not happen if wire_nodes is comprehensive
            print(f"Warning: Output wire {output_wire} of gate {gate_name} not in arrival_time_vars. Skipping constraints for this gate.")
            continue
        output_at_var = arrival_times_vars[output_wire]

        # Load capacitance term: sum of (g_fanout * s_fanout) for all fanouts + C_fixed_PO if PO
        load_terms = []
        for fanout_gate_name in dag.wire_fanout_gates.get(output_wire, []):
            if fanout_gate_name in gate_sizes_vars: # Ensure fanout is a gate in the problem
                s_fanout = gate_sizes_vars[fanout_gate_name]
                g_fanout = cap_factors[fanout_gate_name] # cap_factor of the fanout gate's input pin
                load_terms.append(g_fanout * s_fanout)

        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed_rel * C_unit) # C_load_fixed_rel is already relative

        # If load_terms is empty, C_load_eff_rel should be a small positive constant (e.g. C_unit)
        # to avoid division by zero or ill-conditioning if a gate has no fanout listed
        # (though an output gate should either drive another gate or a PO).
        C_load_eff_rel = cp.sum(load_terms) if load_terms else C_unit
        gate_delay_expr = p_g + C_load_eff_rel / s_g

        # Add constraints for each input path to this gate
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs:
                # Input is a Primary Input, arrival time is 0
                constraints.append(0 + gate_delay_expr <= output_at_var)
            elif input_wire in arrival_times_vars:
                # Input is an internal wire driven by another gate
                input_at_var = arrival_times_vars[input_wire]
                constraints.append(input_at_var + gate_delay_expr <= output_at_var)
            else:
                print(f"Warning: Input wire {input_wire} for gate {gate_name} is not a PI and not in arrival_time_vars. Constraint might be missed.")

    # 2. Circuit Delay Capture: T_max_delay_var >= arrival_time_at_POs
    po_constraints_added = False
    for po_wire in dag.primary_outputs:
        if po_wire in arrival_times_vars: # PO is driven by a gate
            constraints.append(arrival_times_vars[po_wire] <= T_max_delay_var)
            po_constraints_added = True
        elif po_wire in dag.primary_inputs: # PO is directly connected to a PI
            constraints.append(0 <= T_max_delay_var) # Arrival time is 0
            po_constraints_added = True
        # else: PO not driven by gate and not a PI - dangling PO or error in parsing

    if not po_constraints_added and dag.primary_outputs:
        print("Warning: No constraints added for primary outputs to T_max_delay_var. T_max_delay_var might be unconstrained if all POs are PIs.")
        # If all POs are PIs, T_max_delay_var should effectively be 0.
        # The 0 <= T_max_delay_var handles this if added for PI->PO paths.

    # 3. T_spec Constraint (if provided for min_area optimization)
    if T_spec_value is not None:
        constraints.append(T_max_delay_var <= T_spec_value)

    # 4. Gate size limits
    for s_g_var in gate_sizes_vars.values():
        constraints.append(s_g_var >= MIN_GATE_SIZE)
        constraints.append(s_g_var <= MAX_GATE_SIZE)

    # 5. Max Input Capacitance Constraint for PIs
    for pi_wire in dag.primary_inputs:
        pi_load_terms = []
        # Gates directly driven by this PI
        for gate_inst_name in dag.pi_fanout_gates.get(pi_wire, []):
            if gate_inst_name in gate_sizes_vars: # Ensure gate is part of the optimization
                s_inst = gate_sizes_vars[gate_inst_name]
                # The capacitance this gate presents to the PI is g_inst * s_inst
                g_inst = cap_factors[gate_inst_name]
                pi_load_terms.append(g_inst * s_inst)
        if pi_load_terms:
            total_pi_cap_rel = cp.sum(pi_load_terms)
            constraints.append(total_pi_cap_rel <= MAX_INPUT_CAP * C_unit) # MAX_INPUT_CAP is relative

    if not constraints and dag.gates:
        print("Warning: No constraints generated for GP problem, though gates exist.")
        return None, None, None, None, None, None

    return gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors

def solve_gp_problem(problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, total_area_var=None, verbose=False):
    """ Solves the defined CVXPY GP problem. """
    solved_sizes_cont = None; solved_arrival_times_cont = None
    final_delay_cont = None; solved_area_cont = None; status = "Solver Error"
    try:
        problem.solve(gp=True, solver=SOLVER, verbose=verbose, canon_backend=CANON_BACKEND)
        status = problem.status

        if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            final_delay_cont = T_max_delay_var.value
            if final_delay_cont is None or math.isnan(final_delay_cont):
                status = f"{status}_INVALID_DELAY"
                return status, None, None, None, None

            temp_sizes = {name: var.value for name, var in gate_sizes_vars.items()}
            if any(s is None or math.isnan(s) or s < (MIN_GATE_SIZE - TOLERANCE) for s in temp_sizes.values()): # Check lower bound too
                # print(f"Warning: Some gate sizes are None, NaN, or too small post-solve. Status: {status}")
                # print({k:v for k,v in temp_sizes.items() if v is None or math.isnan(v) or v < (MIN_GATE_SIZE - TOLERANCE)})
                status = f"{status}_INVALID_SIZES"
                # Keep partially valid sizes if some are problematic
                solved_sizes_cont = {k: (v if v is not None and not math.isnan(v) and v >= (MIN_GATE_SIZE - TOLERANCE) else MIN_GATE_SIZE) for k,v in temp_sizes.items()}
            else:
                solved_sizes_cont = temp_sizes

            # Populate arrival times, including PIs
            solved_arrival_times_cont = {pi: 0.0 for pi in dag.primary_inputs}
            for wire, var in arrival_times_vars.items():
                val = var.value
                solved_arrival_times_cont[wire] = (val if val is not None and not math.isnan(val) else 0.0) # Default to 0 if problematic

            if any(math.isnan(at) for at in solved_arrival_times_cont.values()): # Redundant check, handled above
                status = f"{status}_NAN_ATS" # Should not happen with default

            if total_area_var is not None:
                solved_area_cont = total_area_var.value
                if solved_area_cont is None or math.isnan(solved_area_cont):
                    solved_area_cont = sum(s for s in solved_sizes_cont.values() if s is not None and not math.isnan(s)) # Recalculate if var is bad
                if solved_area_cont is None: status = f"{status}_INVALID_AREA"

            return status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont
        else:
            print(f"Optimization failed or was infeasible. Status: {status}")
            if problem.solution and problem.solution.attr.get('status_message'):
                print(f"Solver message: {problem.solution.attr['status_message']}")
            return status, None, None, None, None
    except cp.error.SolverError as e:
        print(f"CVXPY Solver Error: {e}. Check MOSEK installation and license.")
        return "SolverError", None, None, None, None
    except Exception as e:
        print(f"Unexpected error during CVXPY solve: {e}")
        # import traceback
        # traceback.print_exc()
        return "UnexpectedSolveError", None, None, None, None

def solve_gp_for_twall(dag, C_load_fixed_rel, verbose_solver=False):
    """ Solves for T_wall (minimum delay) using GP. """
    print("\n--- Phase 1: Solving for T_wall (Minimum Delay) ---")
    result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel)
    if result is None or result[0] is None : # Check if setup failed
        print("Error in GP setup for T_wall.")
        return "SetupError", None, None, None, None, None

    gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors = result

    if not gate_sizes_vars: # No gates to optimize
        print("No gates to optimize for T_wall. Circuit delay is likely 0 or determined by PI->PO paths.")
        # Calculate delay based on PI->PO if any. For simplicity, assume 0 if no gates.
        # This case should be handled by checking dag.gates upfront.
        return "NoGates", 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, cap_factors

    objective = cp.Minimize(T_max_delay_var)
    problem = cp.Problem(objective, constraints)
    print(f"Solving for T_wall using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND})...")
    status, final_delay_cont, _, solved_sizes_cont, solved_arrival_times_cont = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, verbose=verbose_solver
    )

    return status, final_delay_cont, solved_sizes_cont, solved_arrival_times_cont, p_params, cap_factors

def solve_gp_for_min_area(dag, C_load_fixed_rel, T_spec_value, verbose_solver=False):
    """ Solves for minimum area given T_spec using GP. """
    print(f"\n--- Phase 1: Solving for Minimum Area (T_spec = {T_spec_value:.4f}) ---")
    result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=T_spec_value)
    if result is None or result[0] is None :
        print("Error in GP setup for Min Area.")
        return "SetupError", None, None, None, None, None, None

    gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors = result

    if not gate_sizes_vars:
        print("No gates to optimize for Min Area. Area is 0.")
        # If T_spec is 0 (or very small), and there are PI->PO paths, this could be "feasible" with 0 area.
        # For simplicity, assume T_spec is met if no gates.
        return "NoGates", 0.0, 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, cap_factors

    area_terms = [s_var for s_var in gate_sizes_vars.values()] # Area is sum of sizes
    total_area_var = cp.sum(area_terms)
    objective = cp.Minimize(total_area_var)
    problem = cp.Problem(objective, constraints)
    print(f"Solving for Min Area using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND})...")
    status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, total_area_var=total_area_var, verbose=verbose_solver
    )

    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay_cont is not None:
        if final_delay_cont > T_spec_value * (1 + TOLERANCE * 10): # Check T_spec violation with tolerance
            # print(f"Warning: MinArea solution violates T_spec. Solved Delay: {final_delay_cont:.4f} > T_spec: {T_spec_value:.4f}")
            status = f"{status}_TSPEC_VIOLATED_POST_SOLVE" # Mark status
            # For practical purposes, if MOSEK finds a solution for min area under T_spec,
            # the T_max_delay_var.value should reflect that. This check is more of a sanity check.
            # If problem was infeasible, status would reflect that directly.

    return status, solved_area_cont, final_delay_cont, solved_sizes_cont, solved_arrival_times_cont, p_params, cap_factors

# -----------------------------------------------------------------------------
# Phase 2: Discrete Gate Sizing
# -----------------------------------------------------------------------------
def calculate_required_times(arrival_times, circuit_delay, dag, discrete_sizes, p_params, cap_factors, C_load_fixed_rel):
    """Calculates required times by traversing backward from POs."""
    required_times = {}
    # Initialize required times at POs
    for po_wire in dag.primary_outputs:
        required_times[po_wire] = circuit_delay # Or T_spec if targeting a specific delay

    # Traverse backward (reverse topological order)
    sorted_gate_names = topological_sort(dag) # Gates sorted PI to PO
    if sorted_gate_names is None or len(sorted_gate_names) != len(dag.gates):
        print("Error: Topological sort incomplete in calculate_required_times. Slacks may be incorrect.")
        # Fallback or return empty/error indicator
        return {wire: -float('inf') for wire in dag.wire_nodes}


    for gate_name in reversed(sorted_gate_names): # PO to PI direction
        gate_info = dag.gates.get(gate_name)
        if not gate_info: continue

        output_wire = gate_info['output']
        # Required time at the output of this gate
        # This is min of ( Req_time_at_input_of_fanout_gate - delay_of_path_to_it )
        # Or, if output_wire is a PO, it's circuit_delay.
        # The required_times[output_wire] should already be set if it's a PO or output of a downstream gate.
        # If it's not set, it means it's an internal node whose fanouts haven't been processed yet,
        # which shouldn't happen in reverse topological order, or it's an unreferenced output.
        # Default to a very large number if not set, implying no timing constraint from its fanout.
        rt_output = required_times.get(output_wire, circuit_delay if output_wire in dag.primary_outputs else float('inf'))

        gate_delay_val = calculate_gate_delay(gate_name, discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)

        if math.isinf(gate_delay_val): # Gate itself has an issue
            for input_wire in gate_info['inputs']:
                required_times[input_wire] = -float('inf') # Propagate problem backward
            continue

        # Required time at the inputs of this gate
        rt_inputs = rt_output - gate_delay_val
        for input_wire in gate_info['inputs']:
            # If an input wire is fanned out to multiple places, its required time is the minimum
            required_times[input_wire] = min(required_times.get(input_wire, float('inf')), rt_inputs)
    return required_times

def calculate_slacks(arrival_times, required_times, dag):
    """Calculates slacks for all gate *output* pins and PI pins."""
    slacks = {} # slack at the output pin of each gate

    # Slacks at PIs (inputs to the first stage of gates)
    for pi_wire in dag.primary_inputs:
        # For a PI, its "arrival time" is 0.
        # Its "required time" is the required time at the input of the gates it drives.
        # This is complex if PI fans out. Simpler: slack related to gates it drives.
        # Slack is typically defined for gate pins.
        # For now, let's focus on gate output slacks.
        # required_times will have entries for PIs if they feed into gates processed by calculate_required_times.
        slacks[f"PI:{pi_wire}"] = required_times.get(pi_wire, float('inf')) - 0.0 # AT_pi = 0

    # Slacks at gate outputs
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        at = arrival_times.get(output_wire)
        rt = required_times.get(output_wire)
        if at is not None and rt is not None:
            slacks[gate_name] = rt - at
        else:
            print(f"Warning: Missing AT or RT for gate {gate_name} output {output_wire}. AT={at}, RT={rt}")
            slacks[gate_name] = -float('inf') # Indicate problem
    return slacks

def calculate_circuit_delay_slacks_and_ats_rts(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=None):
    """
    Calculates circuit delay, slacks, arrival times, and required times.
    T_target is used to set the initial required times at POs. If None, uses calculated circuit_delay.
    """
    # 1. Calculate Arrival Times (Forward Pass)
    circuit_delay, arrival_times = calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)

    if math.isinf(circuit_delay):
        # print("Warning: Circuit delay is infinite. Slacks, RTs will be problematic.")
        # Create dummy RTs and slacks if delay is infinite
        required_times = {wire: (-float('inf') if wire not in dag.primary_inputs else 0) for wire in dag.wire_nodes}
        slacks = {gate: -float('inf') for gate in dag.gates}
        slacks.update({f"PI:{pi}": -float('inf') for pi in dag.primary_inputs})
        return circuit_delay, slacks, arrival_times, required_times

    # 2. Calculate Required Times (Backward Pass)
    # Use T_target if provided (e.g., T_spec for optimization), otherwise use actual calculated delay
    effective_target_delay = T_target if T_target is not None else circuit_delay
    required_times = calculate_required_times(arrival_times, effective_target_delay, dag, discrete_sizes, p_params, cap_factors, C_load_fixed_rel)

    # 3. Calculate Slacks
    slacks = calculate_slacks(arrival_times, required_times, dag)

    return circuit_delay, slacks, arrival_times, required_times

def multi_move_gate_sizing(dag, p_params, cap_factors, C_load_fixed_rel,
                           initial_discrete_sizes, T_spec, gate_size_variants,
                           max_iterations=10):
    """
    Implements the Multi-Move gate sizing algorithm.
    Aims to meet T_spec while minimizing area (implicitly by preferring smaller sizes if delay is met).
    """
    print(f"\n--- Phase 2: Multi-Move Discrete Sizing (T_spec = {T_spec:.4f}) ---")
    print(f"Gate size variants: Min={min(gate_size_variants)}, Max={max(gate_size_variants)}")

    current_sizes = initial_discrete_sizes.copy()
    best_sizes_for_tspec = initial_discrete_sizes.copy() # Keep track of best sizes that meet T_spec

    # Calculate initial state
    # Start from a tightened Tspec and then Relax
    T_tightened_spec = T_spec * 1.2 / 1.3
    current_delay, current_slacks, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
        current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_tightened_spec
    )

    current_area = sum(current_sizes.values())
    print(f"Multi-Move Initial: Delay = {current_delay:.4f}, Area = {current_area:.2f}")

    if current_delay <= T_spec:
        print("Initial solution already meets T_spec.")
        best_area_at_tspec = current_area
    else:
        best_area_at_tspec = float('inf') # No solution meets T_spec yet

    if not dag.gates: return initial_discrete_sizes # No gates to size

    for iteration in range(max_iterations):
        print(f"Multi-Move Iteration {iteration + 1}/{max_iterations}")
        made_change_in_iter = False

        # Sort gates: critical gates (negative slack) first, then by gate name for tie-breaking
        # Slacks here are based on T_spec as the target for RT calculation
        sorted_gate_names = sorted(
            dag.gates.keys(),
            key=lambda gname: (current_slacks.get(gname, float('inf')), gname)
        )

        for gate_name in sorted_gate_names:
            original_size = current_sizes[gate_name]
            # Store current state for this gate before trying variants
            # This is effectively the state we compare against for this gate's decision
            # The 'best_move_delay' and 'best_move_area_if_tspec_met' were a bit confusing.
            # Let's simplify: find the best size for *this gate* in *this iteration*.
            
            best_local_size_for_gate = original_size
            # We need to evaluate delay/area of the *entire circuit* for each candidate size
            # So, the 'best_local_delay_for_gate' is actually the 'best_circuit_delay_with_this_gate_changed'
            best_circuit_delay_for_this_gate_change = current_delay 
            best_circuit_area_for_this_gate_change = current_area

            # Iterate through variants for the current gate
            # Prioritize moves based on whether T_spec is met
            # If T_spec violated, try upsizing. If met, try downsizing.
            # For simplicity, always iterate through sorted_variants and use decision logic.
            sorted_variants_for_gate = sorted(gate_size_variants)

            for new_size_candidate in sorted_variants_for_gate:
                if new_size_candidate == original_size:
                    continue

                current_sizes[gate_name] = new_size_candidate # Tentatively apply new size
                eval_delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                    current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec
                )
                eval_area = sum(current_sizes.values())
                current_sizes[gate_name] = original_size # Revert for next candidate test for this gate

                # Decision logic for accepting this new_size_candidate for current_gate_name
                is_candidate_better = False
                if best_circuit_delay_for_this_gate_change > T_spec: # Currently, chosen config for this gate (or initial) violates T_spec
                    if eval_delay < best_circuit_delay_for_this_gate_change: # Any delay improvement is good
                        is_candidate_better = True
                    elif abs(eval_delay - best_circuit_delay_for_this_gate_change) < TOLERANCE and eval_area < best_circuit_area_for_this_gate_change: # Same delay, better area
                        is_candidate_better = True
                else: # Currently, chosen config for this gate (or initial) meets T_spec
                    if eval_delay <= T_spec: # Candidate also meets T_spec
                        if eval_area < best_circuit_area_for_this_gate_change: # Better area
                            is_candidate_better = True
                        elif abs(eval_area - best_circuit_area_for_this_gate_change) < TOLERANCE and eval_delay < best_circuit_delay_for_this_gate_change: # Same area, better delay
                            is_candidate_better = True
                
                if is_candidate_better:
                    best_local_size_for_gate = new_size_candidate
                    best_circuit_delay_for_this_gate_change = eval_delay
                    best_circuit_area_for_this_gate_change = eval_area
            
            # After checking all variants for `gate_name`, apply the best one found for it
            if best_local_size_for_gate != original_size:
                current_sizes[gate_name] = best_local_size_for_gate
                made_change_in_iter = True
                # Update global circuit state (delay, slacks, area) after this gate's change
                current_delay, current_slacks, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                    current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec
                )
                current_area = sum(current_sizes.values())
                # print(f"  Changed {gate_name} from {original_size} to {best_local_size_for_gate}. New Circuit Delay: {current_delay:.4f}, Area: {current_area:.2f}")


        # After iterating all gates in this iteration, update overall best solution if T_spec is met
        if current_delay <= T_spec:
            if current_area < best_area_at_tspec:
                best_area_at_tspec = current_area
                best_sizes_for_tspec = current_sizes.copy()
                print(f"  Iteration {iteration + 1} found new best solution meeting T_spec: Delay={current_delay:.4f}, Area={current_area:.2f}")

        if not made_change_in_iter:
            print(f"Multi-Move converged in iteration {iteration + 1}.")
            break
        if iteration == max_iterations -1:
            print("Multi-Move reached max iterations.")

    # Determine what to return:
    # If T_spec was ever met, best_sizes_for_tspec holds the min area solution meeting it.
    # If T_spec was never met, best_area_at_tspec is still inf.
    # In that case, current_sizes is the result of the last iteration (best effort for delay).
    
    final_delay_of_best_tspec_solution, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
        best_sizes_for_tspec, dag, p_params, cap_factors, C_load_fixed_rel)
    final_area_of_best_tspec_solution = sum(best_sizes_for_tspec.values())

    if best_area_at_tspec == float('inf'): # T_spec was never met by any configuration tried
        # Return the state from the last iteration ('current_sizes') which is the best effort
        final_delay_current, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(current_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        final_area_current = sum(current_sizes.values())
        print(f"Multi-Move Warning: Final solution does NOT meet T_spec. Best effort Delay={final_delay_current:.4f}, Area={final_area_current:.2f}")
        return current_sizes
    else: # T_spec was met
        print(f"Multi-Move Final: Delay = {final_delay_of_best_tspec_solution:.4f}, Area = {final_area_of_best_tspec_solution:.2f} (T_spec met)")
        return best_sizes_for_tspec


def calculate_area(sizes_dict):
    """Calculates total area from a dictionary of gate sizes."""
    return sum(sizes_dict.values()) if sizes_dict else 0.0


def branch_and_bound_gate_sizing(dag, p_params, cap_factors, C_load_fixed_rel,
                                 initial_sizes, T_spec, gate_size_variants, time_limit_seconds=1800):
    """
    Implements Branch and Bound for gate sizing to minimize area under T_spec.
    This is a basic implementation and can be very slow for larger circuits.
    """
    print(f"\n--- Phase 2: Branch & Bound Discrete Sizing (T_spec = {T_spec:.4f}) ---")
    print(f"Gate size variants: Min={min(gate_size_variants)}, Max={max(gate_size_variants)}")
    start_time = time.time()

    gate_names_ordered = topological_sort(dag)
    if gate_names_ordered is None or len(gate_names_ordered) != len(dag.gates):
        print("Error: Topological sort incomplete for B&B. Aborting B&B.")
        return initial_sizes # Fallback
    
    n_gates = len(gate_names_ordered)
    if n_gates == 0: return {}

    best_solution_sizes = None
    min_known_area = float('inf')
    
    # Check if initial_sizes (e.g., from Multi-Move) provide a good starting upper bound
    initial_delay_check, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
        initial_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec)
    
    if initial_delay_check <= T_spec:
        min_known_area = calculate_area(initial_sizes)
        best_solution_sizes = initial_sizes.copy()
        print(f"B&B: Using initial solution as upper bound. Area = {min_known_area:.2f}, Delay = {initial_delay_check:.4f}")
    else:
        print(f"B&B: Initial solution (Delay={initial_delay_check:.4f}) does NOT meet T_spec. Seeking better.")

    # Stack for DFS search: (current_gate_idx, current_assignment_dict)
    stack = [(0, {})] 
    nodes_explored = 0

    while stack:
        if time.time() - start_time > time_limit_seconds:
            print(f"B&B: Time limit ({time_limit_seconds}s) reached. Explored {nodes_explored} nodes.")
            break
        
        nodes_explored += 1
        if nodes_explored % 10000 == 0:
            print(f"B&B: Explored {nodes_explored} nodes... Min area so far: {min_known_area if best_solution_sizes else 'inf'}")

        current_idx, current_assignment = stack.pop()

        current_partial_area = calculate_area(current_assignment)
        optimistic_total_area = current_partial_area + (n_gates - current_idx) * min(gate_size_variants)
        if optimistic_total_area >= min_known_area:
            continue # Prune based on area lower bound

        if current_idx == n_gates: # All gates assigned (leaf node)
            # Full solution, evaluate it
            delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                current_assignment, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec)
            area = current_partial_area # This is the full area now

            if delay <= T_spec:
                if area < min_known_area:
                    min_known_area = area
                    best_solution_sizes = current_assignment.copy()
                    print(f"B&B: Found new best solution! Area = {area:.2f}, Delay = {delay:.4f} (Explored {nodes_explored} nodes)")
                # Optional: if area is same, prefer one with better delay (needs tracking best_delay_at_min_area)
            continue 

        # Branch for the current_gate_idx
        gate_to_assign = gate_names_ordered[current_idx]
        # Iterate variants (e.g., smallest to largest to find min area faster if lucky)
        for size_variant in sorted(gate_size_variants): 
            new_assignment = current_assignment.copy()
            new_assignment[gate_to_assign] = size_variant
            stack.append((current_idx + 1, new_assignment))

    if best_solution_sizes:
        final_delay_bnb, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
            best_solution_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec)
        print(f"B&B Final: Best solution found: Area = {min_known_area:.2f}, Delay = {final_delay_bnb:.4f}")
        return best_solution_sizes
    else:
        print("B&B: No solution found meeting T_spec (or within time limit). Returning initial sizes provided to B&B.")
        return initial_sizes


# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import json

    if len(sys.argv) < 2:
        print("Usage: python your_script_name.py <path_to_verilog_netlist.v>")
        # Default for testing if no arg provided
        test_file = "ISCAS_Circuits\c17.txt" # Make sure this path is valid or change it
        if not os.path.exists(test_file):
            print(f"Default test file {test_file} not found. Please provide a netlist file as an argument.")
            sys.exit(1)
        print(f"No netlist provided, using default: {test_file}")
        netlist_file = test_file
    else:
        netlist_file = sys.argv[1]

    if not os.path.exists(netlist_file):
        print(f"Error: Netlist file '{netlist_file}' not found.")
        sys.exit(1)

    print(f"Parsing Verilog netlist: {netlist_file}")
    dag = parse_verilog_netlist(netlist_file)

    if not dag.gates:
        print("No gates found in the netlist. Exiting.")
        sys.exit(1)
    print(f"Parsed {len(dag.gates)} gates, {len(dag.primary_inputs)} PIs, {len(dag.primary_outputs)} POs.")
    # print("Gates:", list(dag.gates.keys()))
    # print("PIs:", dag.primary_inputs)
    # print("POs:", dag.primary_outputs)

    # --- Phase 1: GP-based Sizing ---
    # 1. Solve for T_wall (minimum possible delay)
    status_twall, t_wall_continuous, sizes_twall_cont, ats_twall_cont, p_params, cap_factors = solve_gp_for_twall(dag, DEFAULT_FIXED_OUTPUT_LOAD, verbose_solver=SOLVER_VERBOSE)

    if status_twall not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] or t_wall_continuous is None:
        print(f"Error: Failed to solve for T_wall. Status: {status_twall}. Exiting.")
        sys.exit(1)
    
    print(f"GP T_wall (Continuous): Status = {status_twall}, Delay = {t_wall_continuous:.4f}")

    # Discretize T_wall solution
    sizes_twall_discrete = discretize_sizes(sizes_twall_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
    delay_twall_discrete, ats_twall_discrete = calculate_circuit_delay_discrete(
        sizes_twall_discrete, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD
    )
    area_twall_discrete = sum(sizes_twall_discrete.values())
    print(f"GP T_wall (Discrete): Delay = {delay_twall_discrete:.4f}, Area = {area_twall_discrete:.2f}")

    crit_path_twall = find_critical_path(dag, ats_twall_discrete, sizes_twall_discrete, delay_twall_discrete, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
    print(f"GP T_wall (Discrete) Critical Path: {' -> '.join(crit_path_twall)}")
    
    # Writing sizes to file
    try:
        with open("Sizes_File.txt", "w") as f:
            f.write("Continuous Sizes (T_wall):\n")
            f.write(json.dumps(sizes_twall_cont, indent=4))
            f.write("\n\nDiscrete Sizes (T_wall):\n")
            f.write(json.dumps(sizes_twall_discrete, indent=4))
        print("T_wall sizes written to Sizes_File.txt")
    except Exception as e:
        print(f"Error writing T_wall sizes to file: {e}")


    # 2. Solve for Minimum Area with a T_spec
    T_spec_gp = t_wall_continuous * 1.30 # Example T_spec: 30% more than T_wall
    print(f"Using T_spec = {T_spec_gp:.4f} for GP MinArea optimization.")

    status_minarea, area_minarea_cont, delay_minarea_cont, sizes_minarea_cont, ats_minarea_cont, _, _ = \
        solve_gp_for_min_area(dag, DEFAULT_FIXED_OUTPUT_LOAD, T_spec_gp, verbose_solver=SOLVER_VERBOSE)

    initial_sizes_for_phase2 = sizes_twall_discrete.copy() # Default if MinArea fails
    T_spec_phase2 = T_spec_gp # Default T_spec for Phase 2

    if status_minarea not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE, f"{cp.OPTIMAL}_TSPEC_VIOLATED_POST_SOLVE", f"{cp.OPTIMAL_INACCURATE}_TSPEC_VIOLATED_POST_SOLVE"] or area_minarea_cont is None :
        print(f"Warning: GP MinArea optimization issue. Status: {status_minarea}. Proceeding with T_wall solution for Phase 2.")
    else:
        print(f"GP MinArea (Continuous): Status = {status_minarea}, Area = {area_minarea_cont:.2f}, Delay = {delay_minarea_cont:.4f}")
        # print(f"GP MinArea Sizes (Continuous): { {k:round(v,2) for k,v in sizes_minarea_cont.items()} }")
        
        sizes_minarea_discrete = discretize_sizes(sizes_minarea_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
        delay_minarea_discrete, ats_minarea_discrete = calculate_circuit_delay_discrete(
            sizes_minarea_discrete, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD
        )
        area_minarea_discrete = sum(sizes_minarea_discrete.values())
        print(f"GP MinArea (Discrete): Area = {area_minarea_discrete:.2f}, Delay = {delay_minarea_discrete:.4f}")
        # print(f"GP MinArea Sizes (Discrete): {sizes_minarea_discrete}")

        crit_path_minarea = find_critical_path(dag, ats_minarea_discrete, sizes_minarea_discrete, delay_minarea_discrete, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
        print(f"GP MinArea (Discrete) Critical Path: {' -> '.join(crit_path_minarea)}")

        initial_sizes_for_phase2 = sizes_minarea_discrete.copy()
        # T_spec_phase2 = T_spec_gp # Or adjust based on discrete min area result
        if delay_minarea_discrete > T_spec_gp * (1 + TOLERANCE*10) : # If discretized GP MinArea violates T_spec significantly
            print(f"Warning: Discretized GP MinArea solution (Delay={delay_minarea_discrete:.4f}) significantly violates original T_spec_gp ({T_spec_gp:.4f}).")
            # Consider adjusting T_spec_phase2, e.g., T_spec_phase2 = delay_minarea_discrete
            # Or, if we must meet original T_spec_gp, then initial_sizes_for_phase2 might not be a good starting point if it violates.

    # --- Phase 2: Discrete Sizing Heuristics ---
    gate_size_variants_list = list(range(int(MIN_GATE_SIZE), int(MAX_GATE_SIZE) + 1))

    # Ensure p_params and cap_factors are available (should be from T_wall solve)
    if 'p_params' not in locals() or 'cap_factors' not in locals():
        print("Error: p_params or cap_factors not defined before Phase 2. This indicates an issue in Phase 1 T_wall solve.")
        sys.exit(1)

    # Check initial solution for Phase 2 (could be from T_wall_discrete or MinArea_discrete)
    delay_check_init_p2, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(initial_sizes_for_phase2, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_phase2)
    area_check_init_p2 = calculate_area(initial_sizes_for_phase2)
    print(f"\nInitial solution for Phase 2 (from GP): Delay={delay_check_init_p2:.4f}, Area={area_check_init_p2:.2f} (Targeting T_spec={T_spec_phase2:.4f})")

    # 2a. Multi-Move
    sizes_multimove = multi_move_gate_sizing(
        dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD,
        initial_sizes_for_phase2, T_spec_phase2, gate_size_variants_list,
        max_iterations=20 # Or len(dag.gates) * 2, or other heuristic
    )
    delay_multimove, slacks_mm, ats_mm, rts_mm = calculate_circuit_delay_slacks_and_ats_rts(
        sizes_multimove, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_phase2
    )
    area_multimove = sum(sizes_multimove.values())
    print(f"Multi-Move Result: Delay = {delay_multimove:.4f}, Area = {area_multimove:.2f}")
    if delay_multimove > T_spec_phase2 * (1 + TOLERANCE): print(f"  (T_spec {T_spec_phase2:.4f} NOT met by Multi-Move)")
    else: print(f"  (T_spec {T_spec_phase2:.4f} met by Multi-Move)")
    # print(f"Multi-Move Sizes: {sizes_multimove}")
    crit_path_mm = find_critical_path(dag, ats_mm, sizes_multimove, delay_multimove, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
    print(f"Multi-Move Critical Path: {' -> '.join(crit_path_mm)}")

    # 2b. Branch & Bound (Optional, can be very time-consuming)
    run_branch_and_bound = True # Set to True to run B&B
        
    if run_branch_and_bound :
        print("\nAttempting Branch & Bound")
        # Use multi-move solution as a potentially good upper bound for B&B
        initial_sizes_for_bnb = sizes_multimove.copy()
        
        sizes_bnb = branch_and_bound_gate_sizing(
            dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD,
            initial_sizes_for_bnb, T_spec_phase2, gate_size_variants_list,
            time_limit_seconds=60 # Short time limit for example
        )
        delay_bnb, slacks_bnb, ats_bnb, rts_bnb = calculate_circuit_delay_slacks_and_ats_rts(
            sizes_bnb, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_phase2
        )
        area_bnb = sum(sizes_bnb.values())
        print(f"Branch & Bound Result: Delay = {delay_bnb:.4f}, Area = {area_bnb:.2f}")
        if delay_bnb > T_spec_phase2 * (1 + TOLERANCE) : print(f"  (T_spec {T_spec_phase2:.4f} NOT met by B&B)")
        else: print(f"  (T_spec {T_spec_phase2:.4f} met by B&B)")
        # print(f"Branch & Bound Sizes: {sizes_bnb}")
        crit_path_bnb = find_critical_path(dag, ats_bnb, sizes_bnb, delay_bnb, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
        print(f"Branch & Bound Critical Path: {' -> '.join(crit_path_bnb)}")
    else:
        if run_branch_and_bound: # This condition means it was True but then set to False by size check
             pass # Message already printed
        elif not run_branch_and_bound and len(dag.gates) <=15: # Explicitly set to False by user
            print("\nBranch & Bound was manually disabled.")


    print("\n--- Summary of Results ---")
    print(f"GP T_wall (Discrete):      Delay = {delay_twall_discrete:<7.4f}, Area = {area_twall_discrete:<7.2f}")
    if 'area_minarea_discrete' in locals():
        print(f"GP MinArea (Discrete, T_spec={T_spec_gp:.2f}): Delay = {delay_minarea_discrete:<7.4f}, Area = {area_minarea_discrete:<7.2f}")
    else:
        print(f"GP MinArea (Discrete, T_spec={T_spec_gp:.2f}): Not successfully computed or applicable.")
        
    print(f"Multi-Move (T_spec={T_spec_phase2:.2f}):   Delay = {delay_multimove:<7.4f}, Area = {area_multimove:<7.2f}")
    if run_branch_and_bound and 'area_bnb' in locals() and len(dag.gates) <=15 :
        print(f"Branch & Bound (T_spec={T_spec_phase2:.2f}): Delay = {delay_bnb:<7.4f}, Area = {area_bnb:<7.2f}")
    
    print("\nScript finished.")
