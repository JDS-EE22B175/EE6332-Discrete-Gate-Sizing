# -*- coding: utf-8 -*-
"""
EE6332 Project: GP-based Gate Sizing & Discrete Sizing
Phases 1 & 2 Combined
(CVXPY + MOSEK + Discretization + Multi-Move + Branch & Bound)
MODIFIED: Discrete heuristics use GP for timing evaluation.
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
SOLVER = cp.MOSEK # MOSEK is generally recommended for GPs
SOLVER_VERBOSE = False # Set True for detailed solver logs from main GP solves
SOLVER_VERBOSE_INTERNAL_HEURISTICS = False # Verbosity for GP calls within heuristics

# CVXPY Canonicalization Backend Setting
# cp.CPP_CANON_BACKEND is default and usually faster.
# SCIPY_CANON_BACKEND can sometimes help with specific warnings or numerical issues, but might be slower.
CANON_BACKEND = cp.SCIPY_CANON_BACKEND # Or cp.CPP_CANON_BACKEND

# -----------------------------------------------------------------------------
# Verilog Netlist Parser (DAG Class)
# -----------------------------------------------------------------------------
class DAG:
    """ Directed Acyclic Graph representation of the circuit netlist. """
    def __init__(self):
        self.graph = defaultdict(list)
        self.reverse_graph = defaultdict(list)
        self.gates = {} # Stores gate_name -> {type, num_inputs, output_wire, input_wires_list}
        self.wire_to_gate = {} # Stores output_wire_name -> gate_name that drives it
        self.wire_fanout_gates = defaultdict(list) # Stores wire_name -> list of gate_names it fans out to
        self.primary_inputs = []
        self.primary_outputs = []
        self.wire_nodes = set() # All unique wire names encountered
        self.pi_fanout_gates = defaultdict(list) # PI_wire_name -> list of gate_names it fans out to

    def add_gate(self, gate_type, inst_name, output, inputs):
        gate_type_lower = gate_type.lower()
        # Normalize basic gate types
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
            if inp_wire in self.wire_to_gate: # Input wire is driven by another gate
                source_gate_inst = self.wire_to_gate[inp_wire]
                self.graph[source_gate_inst].append(inst_name) # source_gate -> current_gate
                self.reverse_graph[inst_name].append(source_gate_inst) # current_gate <- source_gate
            elif inp_wire in self.primary_inputs: # Check if input is a PI
                 self.pi_fanout_gates[inp_wire].append(inst_name)


def parse_verilog_netlist(file_path):
    """ Parses a simple Verilog netlist into a DAG object. """
    dag = DAG()
    try:
        with open(file_path, 'r') as file:
            lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]
        content = "\n".join(lines)
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return dag # Return empty dag

    # Module definition (optional, mainly for ports)
    module_match = re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL)
    # if not module_match:
    #     print("Warning: No module definition found or malformed. Port parsing might be affected.")

    # Inputs
    input_match = re.search(r'input\s+(.*?);', content, re.DOTALL)
    if input_match:
        input_str = input_match.group(1).replace('\n', '').replace(' ', '')
        dag.primary_inputs = [inp.strip() for inp in input_str.split(',') if inp.strip()]
        dag.wire_nodes.update(dag.primary_inputs)

    # Outputs
    output_match = re.search(r'output\s+(.*?);', content, re.DOTALL)
    if output_match:
        output_str = output_match.group(1).replace('\n', '').replace(' ', '')
        dag.primary_outputs = [out.strip() for out in output_str.split(',') if out.strip()]
        dag.wire_nodes.update(dag.primary_outputs)

    # Wires
    wire_match = re.search(r'wire\s+(.*?);', content, re.DOTALL)
    if wire_match:
        wire_str = wire_match.group(1).replace('\n', '').replace(' ', '')
        declared_wires = {w.strip() for w in wire_str.split(',') if w.strip()}
        dag.wire_nodes.update(declared_wires)

    # Gate instantiations
    # Regex to find gate instantiations: gate_type inst_name (.O(out_wire), .A(in_wire1), .B(in_wire2), ...);
    # This regex attempts to be more robust for named and ordered port connections.
    gate_pattern = re.compile(
        r'^\s*(\w+)\s+'                 # Gate type (e.g., nand2, inv)
        r'(\w+)\s*'                    # Instance name (e.g., u1, g1)
        r'\((.*?)\)\s*;',               # Ports content within parentheses
        re.IGNORECASE | re.MULTILINE | re.DOTALL
    )

    # Regex for individual port connections like .PORT_NAME(wire_name) or just wire_name for ordered
    port_conn_pattern = re.compile(r'\s*\.(?P<port_name>\w+)\s*\(\s*(?P<wire_name>[\w\[\]:]+)\s*\)\s*|' # Named: .P(W)
                                   r'\s*(?P<ordered_wire_name>[\w\[\]:]+)\s*') # Ordered: W

    for match in gate_pattern.finditer(content):
        gate_type = match.group(1).lower()
        # Skip Verilog keywords that are not gates
        if gate_type in ['module', 'input', 'output', 'wire', 'endmodule', 'assign']:
            continue

        inst_name = match.group(2)
        ports_str = match.group(3).replace('\n', '').strip()

        port_connections = list(port_conn_pattern.finditer(ports_str))

        output_wire = None
        input_wires_list = []

        if not port_connections:
            # print(f"Warning: No port connections found for {gate_type} {inst_name}. Ports string: '{ports_str}'. Skipping gate.")
            continue

        # Try to determine output/inputs based on common conventions if named ports are used
        # Or assume ordered (output first) if only ordered wires are found
        
        # Check if all are named or all are ordered
        is_named = all(p.group('port_name') for p in port_connections)
        is_ordered = all(p.group('ordered_wire_name') for p in port_connections)

        if is_named:
            # Standard cell output pins are often 'O', 'Y', 'Q', 'Z'
            output_port_names = {'o', 'y', 'q', 'z'}
            temp_inputs_dict = {} # To sort later if needed, or handle specific input port names

            for p_match in port_connections:
                port_name = p_match.group('port_name').lower()
                wire_name = p_match.group('wire_name')
                if port_name in output_port_names:
                    if output_wire is None:
                        output_wire = wire_name
                    # else: print(f"Warning: Multiple potential output ports for {inst_name}. Using first one found ({output_wire}).")
                else:
                    # Assume other named ports are inputs. Store with port name for potential ordering.
                    temp_inputs_dict[port_name] = wire_name
            
            # For now, order of inputs from dict doesn't matter for simple LE, take values.
            # If specific input order matters (e.g. A, B for asymmetric gates), sort keys or map.
            input_wires_list = list(temp_inputs_dict.values())

        elif is_ordered:
            # Assume first port is output, rest are inputs (common for simple netlists)
            output_wire = port_connections[0].group('ordered_wire_name')
            input_wires_list = [p.group('ordered_wire_name') for p in port_connections[1:]]
        else:
            # Mixed or malformed, try a simple heuristic (e.g. if one port is .O(...) or .Y(...))
            # print(f"Warning: Mixed or unclear port style for {gate_type} {inst_name}. Attempting best guess. Ports: {ports_str}")
            # Try to find a named output, rest are inputs
            found_named_output = False
            temp_inputs = []
            for p_match in port_connections:
                pn = p_match.group('port_name')
                wn = p_match.group('wire_name') or p_match.group('ordered_wire_name')
                if pn and pn.lower() in {'o', 'y', 'q', 'z'} and not output_wire:
                    output_wire = wn
                    found_named_output = True
                else:
                    temp_inputs.append(wn)
            if found_named_output:
                input_wires_list = [w for w in temp_inputs if w != output_wire] # Filter out output if it got into temp_inputs
            elif port_connections: # Fallback to first is output if no named output found
                output_wire = port_connections[0].group('wire_name') or port_connections[0].group('ordered_wire_name')
                input_wires_list = [(p.group('wire_name') or p.group('ordered_wire_name')) for p in port_connections[1:]]
                input_wires_list = [w for w in input_wires_list if w != output_wire]


        if not output_wire:
            # print(f"Warning: Could not determine output wire for {gate_type} {inst_name}. Skipping gate. Ports: {ports_str}")
            continue

        # Basic validation for inv/buf
        norm_gate_type = gate_type.lower()
        if norm_gate_type in ["inverter", "not"]: norm_gate_type = "inv"
        if norm_gate_type == "buffer": norm_gate_type = "buf"

        if norm_gate_type in ["inv", "buf"] and len(input_wires_list) != 1:
            # print(f"Warning: {norm_gate_type} {inst_name} has {len(input_wires_list)} inputs, expected 1. Inputs: {input_wires_list}, Output: {output_wire}. Skipping.")
            continue
        
        dag.add_gate(gate_type, inst_name, output_wire, input_wires_list)

    # Ensure PIs and POs are in wire_nodes (might be redundant if add_gate covers all)
    dag.wire_nodes.update(dag.primary_inputs)
    dag.wire_nodes.update(dag.primary_outputs)

    if not dag.gates and content: # Content exists but no gates parsed
        print("Warning: No gates were parsed from the netlist. Check netlist format or parsing regex.")

    return dag

# -----------------------------------------------------------------------------
# Gate Delay and Capacitance Models (Logical Effort)
# -----------------------------------------------------------------------------
def get_gate_parasitic_delay(gate_type: str, num_inputs: int) -> float:
    """ Returns the normalized parasitic delay (p_g) of a gate. """
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf", "inverter", "buffer"]: return 1.0 * P_INV
    elif gate_type == "nand": return num_inputs * P_INV
    elif gate_type == "nor": return num_inputs * P_INV
    elif gate_type in ["xor", "xnor"]: return 4.0 * P_INV # Simplified placeholder
    elif gate_type == "and": return (num_inputs + 1) * P_INV # Simplified: NAND + INV
    elif gate_type == "or": return (num_inputs + 1) * P_INV  # Simplified: NOR + INV
    else:
        # print(f"Warning: Unknown gate type '{gate_type}' for parasitic delay. Defaulting to 1.0*P_INV.")
        return 1.0 * P_INV

def get_gate_logical_effort(gate_type: str, num_inputs: int) -> float:
    """ Returns the normalized logical effort (g_g) of a gate (per input). """
    gate_type = gate_type.lower()
    if num_inputs <= 0 and gate_type not in ["inv", "buf", "inverter", "buffer"]: # Inv/Buf have fixed num_inputs effectively
        # print(f"Warning: num_inputs is {num_inputs} for {gate_type}. Defaulting LE to 1.0.")
        return 1.0

    if gate_type in ["inv", "buf", "inverter", "buffer"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type in ["xor", "xnor"]: return 4.0 # Simplified placeholder
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0 # LE of NAND (assuming AND = NAND + INV, this is for NAND part)
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0 # LE of NOR (assuming OR = NOR + INV, this is for NOR part)
    else:
        # print(f"Warning: Unknown gate type '{gate_type}' for logical effort. Defaulting to 1.0.")
        return 1.0

def get_gate_input_capacitance_factor(gate_type: str, num_inputs: int) -> float:
    """
    Returns the input capacitance factor (gamma_g or g_pin) for one input pin of the gate.
    In the simple LE model, C_in_pin = (logical_effort_of_gate / num_inputs_if_symmetric) * Size.
    Here, we assume get_gate_logical_effort already gives the effective LE for one pin's contribution
    to the total input capacitance C_in = LE_total_norm_to_inv * Size.
    So, C_pin_i = (LE_gate_type / num_inputs) * S_gate for symmetric gates.
    Or, if get_gate_logical_effort gives per-pin LE (like some definitions), then C_pin_i = LE_pin * S_gate.
    Let's assume get_gate_logical_effort returns the "effective" LE for the gate type,
    and for calculating input cap of a pin, it's this factor.
    Effectively, this is 'g' in Cin_total_for_gate = g * S_gate, where 'g' is the LE.
    """
    return get_gate_logical_effort(gate_type, num_inputs)

# -----------------------------------------------------------------------------
# Helper Functions (Analysis & Discretization)
# -----------------------------------------------------------------------------
def calculate_gate_delay(gate_name, current_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    """ Calculates the numerical delay of a single gate using specified sizes (STA style). """
    gate_info = dag.gates.get(gate_name)
    if not gate_info:
        # print(f"Error: Gate {gate_name} not found in DAG for delay calculation.")
        return float('inf')

    output_wire = gate_info['output']
    s_g = current_sizes.get(gate_name)
    p_g = p_params.get(gate_name) # Pre-calculated parasitic delay for this gate instance

    if s_g is None or p_g is None:
        # print(f"Warning: Missing size or p_param for gate {gate_name}. s_g={s_g}, p_g={p_g}")
        return float('inf')
    if s_g <= 0: # Catches s_g=0 or negative
        # print(f"Warning: Non-positive size for gate {gate_name}: {s_g}")
        return float('inf') # Effectively infinite delay

    # Calculate effective load capacitance C_load_eff = sum(g_fanout * s_fanout)
    C_load_eff_rel_val = 0.0
    fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gate_names:
        s_fanout = current_sizes.get(fanout_gate_name)
        # cap_factors[fanout_gate_name] is g_fanout (input cap factor of the fanout gate)
        g_fanout_factor = cap_factors.get(fanout_gate_name)
        if s_fanout is not None and g_fanout_factor is not None and s_fanout > 0:
            C_load_eff_rel_val += g_fanout_factor * s_fanout
        # else:
            # print(f"Warning: Missing size/cap_factor for fanout {fanout_gate_name} of {gate_name}")

    if output_wire in dag.primary_outputs:
        C_load_eff_rel_val += C_load_fixed_rel * C_unit # C_load_fixed_rel is relative to C_unit

    # Avoid division by zero if load is effectively zero (e.g., unloaded internal gate)
    # This shouldn't happen for gates on a path to PO, but good for robustness.
    if C_load_eff_rel_val < TOLERANCE * C_unit : # If load is extremely small or zero
         C_load_eff_rel_val = C_unit # Assume at least a minimum load (e.g., C_unit itself) to prevent issues.

    gate_delay = p_g + C_load_eff_rel_val / s_g
    return gate_delay

def find_critical_path(dag, arrival_times, current_sizes, circuit_delay, p_params, cap_factors, C_load_fixed_rel):
    """Finds one critical path by backtracking from the PO with max arrival time."""
    critical_path_gates = []
    critical_po_wire = None

    # Find the primary output determining the circuit delay
    if not dag.primary_outputs and not dag.gates: return ["No_POs_No_Gates"]
    if not dag.primary_outputs and dag.gates: return ["No_POs_but_Gates_Exist"]


    # If circuit_delay is 0 and no POs are defined, or PIs directly to POs
    if circuit_delay < TOLERANCE and not any(po in arrival_times for po in dag.primary_outputs):
        # Check for PI -> PO paths
        for po_wire in dag.primary_outputs:
            if po_wire in dag.primary_inputs:
                return [f"PI_PO:{po_wire}"]
        if not dag.gates: return ["Empty_Circuit_No_Path"] # No gates, delay likely 0

    max_at_po = -1.0
    for po_wire in dag.primary_outputs:
        at = arrival_times.get(po_wire, -1.0) # Use get with default
        if abs(at - circuit_delay) < TOLERANCE and at >= max_at_po : # Find latest PO that matches circuit_delay
            critical_po_wire = po_wire
            max_at_po = at
    
    if critical_po_wire is None: # Fallback if no exact match or PO not in ATs
        # This might happen if all POs are PIs and circuit_delay is 0.
        # Or if arrival_times dict is missing entries for POs.
        # print(f"Warning: Could not identify a specific critical PO for path tracing. ATs: {arrival_times}, circuit_delay: {circuit_delay}, POs: {dag.primary_outputs}")
        # If any PO is a PI and delay is near zero, that's a candidate.
        if circuit_delay < TOLERANCE:
            for po_wire_check in dag.primary_outputs:
                if po_wire_check in dag.primary_inputs:
                     return [f"PI_PO:{po_wire_check}"] # Path is just PI to PO
        # If circuit has gates but PO ATs are weird, try to pick one to trace from
        # This part is tricky. If circuit_delay is non-zero, some PO *must* have that AT.
        # The issue might be if arrival_times doesn't include POs not driven by gates.
        # Let's assume if critical_po_wire is None, and delay > 0, there's an issue with AT propagation.
        # For now, if no critical_po_wire, return empty.
        return []


    current_wire = critical_po_wire
    visited_gates_in_path = set()
    max_path_len = len(dag.gates) + len(dag.primary_inputs) # Safety break

    while current_wire is not None and current_wire not in dag.primary_inputs and len(critical_path_gates) < max_path_len:
        driving_gate_name = dag.wire_to_gate.get(current_wire)
        if driving_gate_name is None: # Wire not driven by any gate from our parsed set
            break
        if driving_gate_name in visited_gates_in_path:
            # print(f"Warning: Cycle detected or re-visiting gate during critical path trace at gate {driving_gate_name}.")
            break
        visited_gates_in_path.add(driving_gate_name)
        critical_path_gates.append(driving_gate_name)

        gate_info = dag.gates[driving_gate_name]
        # We need the delay of this specific gate instance
        gate_delay_val = calculate_gate_delay(driving_gate_name, current_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        if math.isinf(gate_delay_val): # If this gate has infinite delay, path tracing logic breaks
            # print(f"Warning: Critical path gate {driving_gate_name} has infinite delay. Path trace may be incorrect.")
            break

        current_wire_at = arrival_times.get(current_wire, 0.0)
        latest_prev_wire = None
        max_prev_at = -float('inf') # Correct initialization for finding max

        if not gate_info['inputs']: # Gate has no inputs (e.g. a constant generator, not typical for sizing)
            break

        for input_wire in gate_info['inputs']:
            # Arrival time at the input pin of this gate coming from input_wire
            prev_at = arrival_times.get(input_wire, 0.0) # PI arrival is 0, or AT of upstream wire
            
            # Check if path through this input_wire leads to current_wire_at
            if abs((prev_at + gate_delay_val) - current_wire_at) < TOLERANCE * (1 + abs(current_wire_at)): # Relative tolerance
                if prev_at > max_prev_at: # This input is the latest arriving one forming the critical path to current_wire
                    max_prev_at = prev_at
                    latest_prev_wire = input_wire
        
        if latest_prev_wire is None: # Fallback if exact match fails due to precision
            # print(f"Debug: Critical path trace fallback for gate {driving_gate_name}. current_wire_at={current_wire_at:.4f}, gate_delay={gate_delay_val:.4f}")
            # print(f"  Input ATs for {driving_gate_name}:")
            # for iw_debug in gate_info['inputs']:
            #     print(f"    {iw_debug}: AT={arrival_times.get(iw_debug, 0.0):.4f}, Expected AT to match = {current_wire_at - gate_delay_val:.4f}")

            # Fallback: pick the input with the numerically largest arrival time
            # This assumes that if no input matches `current_wire_at - gate_delay_val` perfectly,
            # the one that forms the latest path is still the one with max AT.
            temp_max_at = -float('inf')
            temp_latest_prev_wire = None
            for input_wire_fb in gate_info['inputs']:
                prev_at_fb = arrival_times.get(input_wire_fb, 0.0)
                if prev_at_fb > temp_max_at:
                    temp_max_at = prev_at_fb
                    temp_latest_prev_wire = input_wire_fb
            latest_prev_wire = temp_latest_prev_wire
            # if latest_prev_wire:
                # print(f"  Fallback selected input: {latest_prev_wire} with AT {temp_max_at:.4f}")


        current_wire = latest_prev_wire # Move to the selected input wire

    if current_wire is not None and current_wire in dag.primary_inputs:
        critical_path_gates.append(f"PI:{current_wire}")

    return critical_path_gates[::-1] # Reverse to get path from PI to PO

def discretize_sizes(continuous_sizes, min_size, max_size):
    """ Rounds continuous sizes to nearest integer, clamping within bounds. """
    discrete_sizes = {}
    if not continuous_sizes: return {}
    for name, cont_size in continuous_sizes.items():
        if cont_size is None or math.isnan(cont_size):
            # print(f"Warning: Continuous size for {name} is None/NaN. Defaulting to min_size {min_size}.")
            discrete_sizes[name] = float(round(min_size)) # Ensure float if min_size is int
            continue
        rounded_size = float(round(cont_size))
        discrete_sizes[name] = max(min_size, min(max_size, rounded_size))
    return discrete_sizes

def topological_sort(dag):
    """ Performs a topological sort of the gates in the DAG. Returns list of gate names. """
    in_degree = {name: 0 for name in dag.gates}
    # Calculate in-degrees based on actual gate dependencies
    # A gate's in_degree is the number of other *gates* that feed into it.
    for gate_name in dag.gates:
        for upstream_gate_name in dag.reverse_graph.get(gate_name, []): # Gates that are inputs to gate_name
            if upstream_gate_name in dag.gates: # Ensure upstream node is indeed a gate we are tracking
                in_degree[gate_name] +=1
    
    # Initialize queue with gates that have an in-degree of 0 (i.e., only PIs as inputs or no gate inputs)
    queue = deque()
    for gate_name in dag.gates:
        is_true_source_gate = True # Assume it's a source gate initially
        for input_wire in dag.gates[gate_name]['inputs']:
            if input_wire in dag.wire_to_gate: # If any input wire is driven by another gate...
                # ...then this gate is not solely PI-driven for that input.
                # The in_degree calculation above should handle this correctly.
                pass
        # The in_degree calculation is the source of truth for starting nodes.
        if in_degree.get(gate_name, -1) == 0: # Use .get for safety if a gate was not added to in_degree map
            queue.append(gate_name)
            
    sorted_gates = []
    while queue:
        u_gate_name = queue.popleft()
        sorted_gates.append(u_gate_name)

        # For each gate v_gate_name that u_gate_name fans out to:
        for v_gate_name in dag.graph.get(u_gate_name, []):
            if v_gate_name in in_degree: # Ensure v is a gate we are tracking
                in_degree[v_gate_name] -= 1
                if in_degree[v_gate_name] == 0:
                    queue.append(v_gate_name)

    if len(sorted_gates) != len(dag.gates):
        # This is a critical issue, often indicating a cycle or disconnected graph components not handled.
        # print(f"Warning: Topological sort incomplete. Sorted {len(sorted_gates)} gates out of {len(dag.gates)} total.")
        # missing_gates = set(dag.gates.keys()) - set(sorted_gates)
        # print(f"  Missing gates: {missing_gates}")
        # print(f"  Their in-degrees at end of sort: {{g: in_degree.get(g) for g in missing_gates}}")
        # For robustness, if a cycle is detected, an error should ideally be raised or handled.
        # Returning a partial list can lead to incorrect calculations downstream.
        # However, for now, we proceed with the potentially partial sort.
        pass # Allow proceeding with partial sort, though calculations might be wrong.
    return sorted_gates

def calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    """ Calculates the circuit delay using fixed, discrete gate sizes via static timing analysis (STA). """
    if not discrete_sizes or not dag.gates: # No gates to analyze
        # If there are PIs connected directly to POs, delay is 0.
        # If no gates and no PI->PO direct paths, delay is also 0.
        # This function primarily deals with gate delays.
        # A more complete STA would consider PI->PO paths even if no gates.
        # For now, if no gates, assume 0 delay contribution from gates.
        return 0.0, {pi: 0.0 for pi in dag.primary_inputs}


    sorted_gate_names = topological_sort(dag)
    if len(sorted_gate_names) != len(dag.gates) and dag.gates: # Check dag.gates to avoid warning if no gates
        # print("Error: Topological sort incomplete in calculate_circuit_delay_discrete. Cannot accurately calculate discrete delay.")
        # Depending on strictness, could return float('inf')
        # For now, try with potentially incomplete sort, but results may be flawed.
        pass

    arrival_times = {pi: 0.0 for pi in dag.primary_inputs} # Arrival time at PIs is 0

    for gate_name in sorted_gate_names:
        gate_info = dag.gates.get(gate_name)
        if not gate_info:
            # print(f"Warning: Gate {gate_name} from topo sort not in dag.gates during discrete delay calc.")
            continue

        max_input_at = 0.0
        for input_wire in gate_info['inputs']:
            # AT at the input pin of the current gate.
            # If input_wire is a PI, its AT is 0.
            # If input_wire is output of an upstream gate, its AT is already computed.
            input_at = arrival_times.get(input_wire, 0.0) # Default to 0 if wire not found (e.g. if it's a PI not yet in ATs, or error)
            max_input_at = max(max_input_at, input_at)
        
        gate_delay_val = calculate_gate_delay(gate_name, discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)

        if math.isinf(gate_delay_val) or math.isinf(max_input_at):
            arrival_times[gate_info['output']] = float('inf')
            # print(f"Warning: Infinite delay component for gate {gate_name} (delay: {gate_delay_val}, max_input_at: {max_input_at}). Output AT set to inf.")
            # Continue, as this 'inf' will propagate.
        else:
            arrival_times[gate_info['output']] = max_input_at + gate_delay_val

    max_circuit_delay = 0.0
    # Circuit delay is max AT at primary outputs.
    # POs can be outputs of gates or directly connected to PIs.
    if not dag.primary_outputs and dag.gates: # Gates exist but no POs defined
        # Max AT of any gate output could be a proxy, but it's not well-defined circuit delay
        # print("Warning: No primary outputs defined. 'Circuit delay' taken as max AT of any gate output.")
        max_circuit_delay = max(arrival_times.values()) if arrival_times else 0.0
    elif not dag.primary_outputs and not dag.gates: # No POs, No Gates
        max_circuit_delay = 0.0
    else: # POs are defined
        for po_wire in dag.primary_outputs:
            po_at = arrival_times.get(po_wire)
            if po_at is None: # PO might be directly connected to a PI, or an un-driven PO
                if po_wire in dag.primary_inputs:
                    po_at = 0.0 # Arrival time is 0 for PI->PO direct connection
                    arrival_times[po_wire] = 0.0 # Store it for consistency
                # else:
                    # print(f"Warning: Primary output {po_wire} has no calculated arrival time and is not a PI. Assuming AT=0 for it.")
                    # po_at = 0.0 # Or handle as error / unknown if it's supposed to be driven by a gate
            max_circuit_delay = max(max_circuit_delay, po_at if po_at is not None else 0.0)

    if math.isinf(max_circuit_delay):
        # print("Warning: Resulting discrete circuit delay (STA) is infinite.")
        pass
    return max_circuit_delay, arrival_times

# -----------------------------------------------------------------------------
# Phase 1: GP Formulation Functions
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None, fixed_gate_sizes_dict=None):
    """ Sets up common CVXPY elements for GP. Uses relative loads/caps.
        If fixed_gate_sizes_dict is provided, constraints s_g == fixed_value are added.
    """
    if not dag: # dag.gates might be empty for PI->PO only circuits
        print("Error: DAG missing for GP setup.")
        return None, None, None, None, None, None

    # GP Variables
    gate_sizes_vars = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    # Arrival times at output wires of gates. PIs have AT=0.
    # We only need AT variables for wires that are outputs of gates.
    arrival_times_vars = {
        dag.gates[gate_name]['output']: cp.Variable(pos=True, name=f'a_{dag.gates[gate_name]["output"]}')
        for gate_name in dag.gates
    }
    # Add AT vars for POs not driven by gates but are part of T_max_delay_var (should be handled by PI check)
    # This definition of arrival_times_vars is for internal nodes + gate outputs driving POs.

    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')

    # Pre-calculate p_g (parasitic delay) and g_g (input cap factor) for each gate
    p_params = {} # Stores p_g for each gate instance
    cap_factors = {} # Stores g_g (input cap factor / LE) for each gate instance

    for name, info in dag.gates.items():
        gate_type = info['type']
        num_inputs = info['num_inputs']
        p_params[name] = get_gate_parasitic_delay(gate_type, num_inputs)
        cap_factors[name] = get_gate_input_capacitance_factor(gate_type, num_inputs)

    constraints = []

    # 1. Arrival time propagation constraints (d_g = p_g + C_load_eff / s_g)
    for gate_name, gate_info in dag.gates.items():
        s_g_var = gate_sizes_vars[gate_name]
        p_g = p_params[gate_name] # Already computed
        
        output_wire = gate_info['output']
        # The AT variable for this gate's output wire *must* exist if it's a gate output.
        if output_wire not in arrival_times_vars:
            # This should not happen given how arrival_times_vars is constructed.
            # print(f"Critical Error: Output wire {output_wire} of gate {gate_name} not in arrival_time_vars map. Skipping constraints for this gate.")
            continue
        output_at_var = arrival_times_vars[output_wire]

        # Load capacitance term: sum of (g_fanout * s_fanout) for all fanouts + C_fixed_PO if PO
        load_terms = []
        for fanout_gate_name in dag.wire_fanout_gates.get(output_wire, []):
            if fanout_gate_name in gate_sizes_vars: # Ensure fanout is a gate being optimized
                s_fanout_var = gate_sizes_vars[fanout_gate_name]
                g_fanout = cap_factors[fanout_gate_name] # cap_factor of the fanout gate's input pin
                load_terms.append(g_fanout * s_fanout_var)
        
        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed_rel * C_unit) # C_load_fixed_rel is already relative

        # If load_terms is empty (e.g. gate output is unused internally and not a PO),
        # C_load_eff_rel should be a small positive constant to avoid issues.
        # Standard LE assumes outputs are connected.
        C_load_eff_rel = cp.sum(load_terms) if load_terms else (1e-9 * C_unit) # Effectively zero load, but non-zero for GP posynomial rules
                                                                           # Using C_unit might be too large if truly unloaded.
                                                                           # A tiny load can make the s_g term dominate for delay.

        gate_delay_expr = p_g + C_load_eff_rel / s_g_var

        # Add constraints for each input path to this gate
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs:
                # Input is a Primary Input, arrival time is 0
                constraints.append(0 + gate_delay_expr <= output_at_var)
            elif input_wire in arrival_times_vars: # Input is an internal wire driven by another gate
                input_at_var = arrival_times_vars[input_wire]
                constraints.append(input_at_var + gate_delay_expr <= output_at_var)
            # else:
                # print(f"Warning: Input wire {input_wire} for gate {gate_name} is not a PI and not in arrival_time_vars. Constraint might be missed.")
                # This could happen if input_wire is an output of a gate not included in dag.gates (e.g. parsing error)
                # or if it's a PI that wasn't correctly identified.
                # Assuming AT=0 for such unmapped inputs might be a risky default.

    # 2. Circuit Delay Capture: T_max_delay_var >= arrival_time_at_POs
    po_constraints_added_for_Tmax = False
    for po_wire in dag.primary_outputs:
        if po_wire in arrival_times_vars: # PO is driven by a gate whose output AT is a variable
            constraints.append(arrival_times_vars[po_wire] <= T_max_delay_var)
            po_constraints_added_for_Tmax = True
        elif po_wire in dag.primary_inputs: # PO is directly connected to a PI
            constraints.append(0 <= T_max_delay_var) # Arrival time is 0. T_max must be >=0.
            po_constraints_added_for_Tmax = True
        # else: PO is not driven by a gate in arrival_times_vars and not a PI.
              # This could be an undriven PO or an error. If so, T_max might not capture it.
              # print(f"Warning: Primary output {po_wire} is not driven by a tracked gate and not a PI. Its timing might not be constrained in T_max_delay_var.")

    if not po_constraints_added_for_Tmax and dag.primary_outputs:
        # print("Warning: No constraints directly linking PO arrival times to T_max_delay_var. This can happen if all POs are PIs (delay=0) or if there are issues.")
        # If T_max_delay_var is only minimized, it might go to 0 even if internal paths have delay.
        # The constraints `0 <= T_max_delay_var` for PI->PO paths handle the delay=0 case.
        # If no POs, T_max_delay_var should ideally be 0 or constrained by some internal max AT if specified.
        # For this project, we assume POs exist.
        pass
    if not dag.primary_outputs and dag.gates: # No POs, but gates exist. Minimize max internal AT?
        # print("Warning: No primary outputs. T_max_delay_var will capture max AT of any gate output.")
        # This requires T_max_delay_var >= all arrival_times_vars.values()
        for at_var in arrival_times_vars.values():
            constraints.append(at_var <= T_max_delay_var)
    if not dag.primary_outputs and not dag.gates: # No POs, no gates. Delay is 0.
        constraints.append(T_max_delay_var == 0)


    # 3. T_spec Constraint (if provided, e.g., for min_area optimization)
    if T_spec_value is not None:
        constraints.append(T_max_delay_var <= T_spec_value)

    # 4. Gate size limits and fixed size constraints
    if fixed_gate_sizes_dict: # This mode is for calculating delay with fixed sizes
        for name, s_g_var in gate_sizes_vars.items():
            fixed_val = fixed_gate_sizes_dict.get(name)
            if fixed_val is None:
                # print(f"Critical Error: Gate {name} not in fixed_gate_sizes_dict for GP fixed size calculation.")
                return "ErrorFixedSizeMissing", None, None, None, None, None # Indicate error
            constraints.append(s_g_var == fixed_val) # Fix size
            # Ensure fixed value is within global bounds too (for solver stability if fixed_val is outside)
            # These are redundant if fixed_val is already guaranteed to be within MIN/MAX_GATE_SIZE
            constraints.append(s_g_var >= MIN_GATE_SIZE * 0.99) # Allow slight tolerance for solver
            constraints.append(s_g_var <= MAX_GATE_SIZE * 1.01)

    else: # This mode is for optimizing sizes
        for s_g_var in gate_sizes_vars.values():
            constraints.append(s_g_var >= MIN_GATE_SIZE)
            constraints.append(s_g_var <= MAX_GATE_SIZE)

        # 5. Max Input Capacitance Constraint for PIs (only if optimizing sizes)
        for pi_wire in dag.primary_inputs:
            pi_load_terms = []
            # Gates directly driven by this PI
            for gate_inst_name in dag.pi_fanout_gates.get(pi_wire, []):
                if gate_inst_name in gate_sizes_vars: # Ensure gate is part of the optimization
                    s_inst_var = gate_sizes_vars[gate_inst_name]
                    # The capacitance this gate's input pin presents to the PI is g_inst * s_inst
                    g_inst = cap_factors[gate_inst_name] # cap_factor for that gate type
                    pi_load_terms.append(g_inst * s_inst_var)
            
            if pi_load_terms:
                total_pi_cap_rel = cp.sum(pi_load_terms)
                constraints.append(total_pi_cap_rel <= MAX_INPUT_CAP * C_unit) # MAX_INPUT_CAP is relative to C_unit

    if not constraints and dag.gates: # If there are gates but no constraints were generated (edge case)
        # print("Warning: No constraints generated for GP problem, though gates exist. This is unusual.")
        # Could happen if no POs, no PI cap constraints, etc.
        pass
    
    return gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors


def solve_gp_problem(problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, total_area_var=None, verbose_solver_flag=False): # Renamed verbose to verbose_solver_flag
    """ Solves the defined CVXPY GP problem. Returns status, delay, area, sizes, ATs. """
    solved_sizes_cont = None; solved_arrival_times_cont = None
    final_delay_cont = None; solved_area_cont = None; status = "Solver Error Pre-solve"

    if problem is None:
        return "ErrorProblemObjectNone", None, None, None, None

    try:
        # print(f"Attempting to solve GP. Solver: {SOLVER}, Verbose: {verbose_solver_flag}, Backend: {CANON_BACKEND}")
        problem.solve(gp=True, solver=SOLVER, verbose=verbose_solver_flag, canon_backend=CANON_BACKEND)
        status = problem.status
        # print(f"Solver status: {status}")

        if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            final_delay_cont = T_max_delay_var.value
            if final_delay_cont is None or math.isnan(final_delay_cont):
                # print(f"Warning: GP solve status {status} but T_max_delay_var.value is None/NaN.")
                status = f"{status}_INVALID_DELAY_VALUE"
                # Try to get ATs for PIs at least
                ats_pi_only = {pi: 0.0 for pi in dag.primary_inputs}
                return status, None, None, None, ats_pi_only # Return problematic status

            # Gate sizes
            if gate_sizes_vars: # If there are gates
                temp_sizes = {name: (var.value if var.value is not None else MIN_GATE_SIZE) 
                              for name, var in gate_sizes_vars.items()} # Handle None from solver
                
                # Clamp and handle NaN for sizes
                solved_sizes_cont = {}
                for name, s_val in temp_sizes.items():
                    if math.isnan(s_val): s_val = MIN_GATE_SIZE # Default for NaN
                    clamped_s = max(MIN_GATE_SIZE, min(MAX_GATE_SIZE, s_val))
                    solved_sizes_cont[name] = clamped_s
                
                if any(s is None or math.isnan(s) or s < (MIN_GATE_SIZE - TOLERANCE) or s > (MAX_GATE_SIZE + TOLERANCE) 
                       for s in temp_sizes.values()): # Check original values before clamping for status update
                    # print(f"Warning: Some gate sizes were None, NaN, or out of bounds post-solve. Status: {status}. Clamped/defaulted.")
                    status = f"{status}_SIZES_ADJUSTED"
            else: # No gates
                solved_sizes_cont = {}


            # Arrival times
            solved_arrival_times_cont = {pi: 0.0 for pi in dag.primary_inputs} # PIs always AT=0
            if arrival_times_vars:
                for wire, var in arrival_times_vars.items():
                    val = var.value
                    # Default to large value if AT is None/NaN, indicating a problem, unless it's a PI handled above
                    solved_arrival_times_cont[wire] = (val if val is not None and not math.isnan(val) else float('inf'))
                if any(math.isinf(at) for wire, at in solved_arrival_times_cont.items() if wire not in dag.primary_inputs):
                    # print(f"Warning: Some non-PI arrival times are Inf post-solve. Status: {status}")
                    status = f"{status}_INF_ATS"
            
            # Area (if minimizing area)
            if total_area_var is not None:
                solved_area_cont = total_area_var.value
                if solved_area_cont is None or math.isnan(solved_area_cont):
                    # print(f"Warning: total_area_var.value is None/NaN. Recalculating from sizes. Status: {status}")
                    solved_area_cont = sum(s for s in solved_sizes_cont.values() if s is not None and not math.isnan(s))
                    if solved_area_cont is None: status = f"{status}_INVALID_AREA_VALUE"
            elif solved_sizes_cont: # Calculate area if not explicitly optimized but sizes exist
                 solved_area_cont = sum(s for s in solved_sizes_cont.values())
            else: # No gates, area is 0
                solved_area_cont = 0.0


            return status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont
        else: # Solver did not find optimal or optimal_inaccurate solution
            # print(f"GP optimization failed or was infeasible. Status: {status}")
            # if problem.solution and problem.solution.attr and 'status_message' in problem.solution.attr:
            #     print(f"  Solver message: {problem.solution.attr['status_message']}")
            # elif problem.value == float('inf'):
                # print("  Problem value is infinite, likely infeasible.")

            # Return Nones or best-effort data if partially available
            ats_pi_only = {pi: 0.0 for pi in dag.primary_inputs} # Minimal ATs
            return status, None, None, None, ats_pi_only

    except cp.error.SolverError as e:
        print(f"CVXPY Solver Error during problem.solve(): {e}. Check MOSEK (or chosen solver) installation and license.")
        # This often happens if MOSEK is not found or license is missing/expired.
        ats_pi_only = {pi: 0.0 for pi in dag.primary_inputs}
        return "SolverErrorLib", None, None, None, ats_pi_only
    except Exception as e:
        # import traceback
        # print(f"Unexpected error during CVXPY solve_gp_problem: {e}")
        # traceback.print_exc()
        ats_pi_only = {pi: 0.0 for pi in dag.primary_inputs}
        return "UnexpectedSolveError", None, None, None, ats_pi_only


def solve_gp_for_twall(dag, C_load_fixed_rel, verbose_solver_flag=False):
    """ Solves for T_wall (minimum delay) using GP. """
    print("\n--- Phase 1: Solving for T_wall (Minimum Delay) ---")
    if not dag.gates: # No gates in the design
        print("No gates to optimize for T_wall. Circuit delay assumed 0 (or determined by PI->PO paths if any).")
        # Need to return p_params and cap_factors, even if empty, for Phase 2.
        # p_params and cap_factors are gate-specific, so they'd be empty.
        return "NoGates", 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, {}, {}

    # Setup GP problem
    setup_result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None, fixed_gate_sizes_dict=None)
    if setup_result is None or setup_result[0] is None or isinstance(setup_result[0], str): # Check for error string or None
        print(f"Error in GP setup for T_wall. Status: {setup_result[0] if isinstance(setup_result[0], str) else 'UnknownSetupError'}")
        return "SetupError_Twall", None, None, None, None, None # Propagate error

    gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors = setup_result

    if not gate_sizes_vars and dag.gates : # Should not happen if setup was successful and gates exist
         print("Error: GP setup for T_wall returned no gate_sizes_vars but DAG has gates.")
         return "SetupError_NoVars_Twall", None, None, None, p_params, cap_factors


    # Objective: Minimize T_circuit_max
    objective = cp.Minimize(T_max_delay_var)
    problem = cp.Problem(objective, constraints)

    print(f"Solving for T_wall using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND}, Verbose: {verbose_solver_flag})...")
    status, final_delay_cont, _, solved_sizes_cont, solved_arrival_times_cont = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, total_area_var=None, verbose_solver_flag=verbose_solver_flag
    )
    return status, final_delay_cont, solved_sizes_cont, solved_arrival_times_cont, p_params, cap_factors


def solve_gp_for_min_area(dag, C_load_fixed_rel, T_spec_value, p_params_ref, cap_factors_ref, verbose_solver_flag=False):
    """ Solves for minimum area given T_spec using GP.
        Uses p_params_ref and cap_factors_ref from a previous solve (e.g. T_wall) for consistency.
    """
    print(f"\n--- Phase 1: Solving for Minimum Area (T_spec = {T_spec_value:.4f}) ---")
    if not dag.gates:
        print("No gates to optimize for Min Area. Area is 0. T_spec assumed met if 0 or positive.")
        return "NoGates", 0.0, 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params_ref, cap_factors_ref # p_params, cap_factors are empty

    # Setup GP problem with T_spec constraint
    setup_result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=T_spec_value, fixed_gate_sizes_dict=None)
    if setup_result is None or setup_result[0] is None or isinstance(setup_result[0], str):
        print(f"Error in GP setup for Min Area. Status: {setup_result[0] if isinstance(setup_result[0], str) else 'UnknownSetupError'}")
        return "SetupError_MinArea", None, None, None, None, p_params_ref, cap_factors_ref

    gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors = setup_result
    # Note: p_params and cap_factors are re-derived here. Could use passed ones (p_params_ref, cap_factors_ref)
    # if we ensure they are identical. For safety, re-deriving is fine. The underlying functions are deterministic.

    if not gate_sizes_vars and dag.gates:
         print("Error: GP setup for MinArea returned no gate_sizes_vars but DAG has gates.")
         return "SetupError_NoVars_MinArea", None, None, None, None, p_params, cap_factors


    # Objective: Minimize total area (sum of gate sizes)
    area_terms = [s_var for s_var in gate_sizes_vars.values()]
    total_area_var = cp.sum(area_terms) if area_terms else 0 # Handle case of no gates for total_area_var

    objective = cp.Minimize(total_area_var)
    problem = cp.Problem(objective, constraints)

    print(f"Solving for Min Area using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND}, Verbose: {verbose_solver_flag})...")
    status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, total_area_var=total_area_var, verbose_solver_flag=verbose_solver_flag
    )

    # Post-solve check for T_spec violation, as solver might return OPTIMAL_INACCURATE
    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay_cont is not None:
        if final_delay_cont > T_spec_value * (1 + TOLERANCE * 10): # Check T_spec violation with more tolerance
            # print(f"Warning: MinArea solution (Delay: {final_delay_cont:.4f}) significantly violates T_spec ({T_spec_value:.4f}). Status was: {status}")
            status = f"{status}_TSPEC_VIOLATED_POST_SOLVE" # Augment status
    
    # Return p_params, cap_factors derived in *this* setup, or could return passed-in ones if preferred.
    return status, solved_area_cont, final_delay_cont, solved_sizes_cont, solved_arrival_times_cont, p_params, cap_factors


# -----------------------------------------------------------------------------
# NEW: GP-based Timing Evaluation for Discrete Sizes
# -----------------------------------------------------------------------------
def solve_gp_for_delay_with_fixed_sizes(dag, fixed_gate_sizes_dict, C_load_fixed_rel, 
                                        p_params_global, cap_factors_global, # Pass pre-calculated p and g
                                        verbose_solver_flag=False):
    """
    Solves a GP problem to find the circuit delay (T_max_delay_var) and arrival times
    when gate sizes are fixed to the provided discrete values.
    Returns (delay_val, arrival_times_dict). arrival_times_dict includes PIs.
    If error, returns (float('inf'), {pi: 0.0 for pi in dag.primary_inputs}).
    """
    if not dag:
        # print("Error: DAG missing for GP fixed size delay calculation.")
        return float('inf'), {}
    if not dag.gates: # No gates in the design
        # Delay is 0, ATs only for PIs if any exist as POs.
        return 0.0, {pi: 0.0 for pi in dag.primary_inputs}

    # Setup GP problem with fixed sizes
    # We pass fixed_gate_sizes_dict to setup_gp_parameters_and_constraints
    setup_result = setup_gp_parameters_and_constraints(
        dag, C_load_fixed_rel, T_spec_value=None, # No T_spec when just calculating delay
        fixed_gate_sizes_dict=fixed_gate_sizes_dict
    )

    # Check for setup errors (e.g., if fixed_gate_sizes_dict was incomplete)
    if setup_result is None or setup_result[0] is None or isinstance(setup_result[0], str) :
        error_status = setup_result[0] if isinstance(setup_result[0], str) else "UnknownSetupError_FixedSizes"
        # print(f"Error in GP setup for fixed size delay calculation. Status: {error_status}")
        return float('inf'), {pi: 0.0 for pi in dag.primary_inputs}

    gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, _, _ = setup_result
    # p_params and cap_factors are re-derived in setup but we use the passed global ones if needed elsewhere.
    # For this function, the ones from setup are self-contained and correct for the GP.

    if not gate_sizes_vars and dag.gates: # Should not happen if setup was successful and gates exist
         # print("Error: GP setup for fixed sizes returned no gate_sizes_vars but DAG has gates.")
         return float('inf'), {pi: 0.0 for pi in dag.primary_inputs}

    # Objective: Minimize T_circuit_max (this will find the actual delay for the fixed sizes)
    objective = cp.Minimize(T_max_delay_var)
    problem = cp.Problem(objective, constraints)

    # print(f"Solving GP for delay with fixed sizes... Verbose: {verbose_solver_flag}")
    status, final_delay_val, _, _, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, 
        total_area_var=None, verbose_solver_flag=verbose_solver_flag
    )

    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay_val is not None:
        if solved_arrival_times is None: # Should not happen if delay is valid
            solved_arrival_times = {pi: 0.0 for pi in dag.primary_inputs} # Default ATs
        return final_delay_val, solved_arrival_times
    else:
        # print(f"GP for fixed size delay calculation failed or gave invalid result. Status: {status}, Delay: {final_delay_val}")
        # Fallback ATs
        ats_fallback = {pi: 0.0 for pi in dag.primary_inputs}
        if arrival_times_vars: # If vars were created, populate with inf for gate outputs
            for wire_key in arrival_times_vars.keys():
                ats_fallback[wire_key] = float('inf')
        return float('inf'), ats_fallback


def calculate_circuit_timing_via_gp(discrete_sizes, dag, 
                                    p_params_global, cap_factors_global, # Pass pre-calculated global p and g
                                    C_load_fixed_rel, T_target=None, 
                                    verbose_solver_internal_flag=False):
    """
    Calculates circuit delay and ATs using GP solver for fixed discrete_sizes.
    Then calculates RTs and slacks based on these GP-derived values.
    Uses p_params_global and cap_factors_global for consistency with STA if needed by RT/slack.
    """
    # 1. Calculate Delay and Arrival Times using GP
    # print(f"Calculating timing via GP for sizes: {discrete_sizes if len(discrete_sizes) < 5 else ' רבים ' }")
    circuit_delay_gp, arrival_times_gp = solve_gp_for_delay_with_fixed_sizes(
        dag, discrete_sizes, C_load_fixed_rel, 
        p_params_global, cap_factors_global, # These are passed for setup_gp...
        verbose_solver_flag=verbose_solver_internal_flag
    )

    if math.isinf(circuit_delay_gp) or circuit_delay_gp is None:
        # print("Warning: GP-based circuit delay calculation failed or resulted in infinite delay.")
        # Create dummy RTs and slacks for this failure case
        # Ensure arrival_times_gp is structured correctly for failure case
        if not arrival_times_gp or not isinstance(arrival_times_gp, dict):
            arrival_times_gp = {pi: 0.0 for pi in dag.primary_inputs} # Min ATs
            for g_name_iter in dag.gates: # Mark all gate outputs as inf AT
                 arrival_times_gp[dag.gates[g_name_iter]['output']] = float('inf')

        required_times = {wire: (-float('inf') if wire not in dag.primary_inputs else (T_target if T_target is not None else 0.0) ) 
                          for wire in dag.wire_nodes} # Initialize all RTs pessimistically
        slacks = {gate: -float('inf') for gate in dag.gates}
        for pi in dag.primary_inputs: slacks[f"PI:{pi}"] = -float('inf')
        
        return float('inf'), slacks, arrival_times_gp, required_times

    # 2. Calculate Required Times (Backward Pass) - using GP arrival times and p_params_global/cap_factors_global for STA-based gate delays in RT calc.
    # The RT calculation itself uses `calculate_gate_delay` which is STA-based.
    # This is a hybrid approach: GP for forward ATs, STA for backward RTs from GP ATs.
    effective_target_delay = T_target if T_target is not None else circuit_delay_gp
    
    required_times = calculate_required_times(
        arrival_times_gp, # Use GP-derived ATs
        effective_target_delay, 
        dag, 
        discrete_sizes, # Current sizes for individual gate delay calc in RT pass
        p_params_global, # Global p_g values for STA consistency
        cap_factors_global, # Global g_g values for STA consistency
        C_load_fixed_rel
    )

    # 3. Calculate Slacks - using GP arrival times and STA-derived required times
    slacks = calculate_slacks(arrival_times_gp, required_times, dag)

    return circuit_delay_gp, slacks, arrival_times_gp, required_times


# -----------------------------------------------------------------------------
# Phase 2: Discrete Gate Sizing (STA-based calculations for RT/Slack from GP ATs)
# -----------------------------------------------------------------------------
def calculate_required_times(arrival_times, circuit_target_delay, dag, discrete_sizes, p_params, cap_factors, C_load_fixed_rel): # Added target_delay
    """Calculates required times by traversing backward from POs, using STA for gate delays."""
    required_times = {} # RT at output pin of gates / PIs

    # Initialize required times at POs to the circuit_target_delay
    for po_wire in dag.primary_outputs:
        required_times[po_wire] = circuit_target_delay

    # For wires not POs, default RT to infinity (no constraint from downstream)
    # This will be updated by specific paths.
    for wire_node in dag.wire_nodes:
        if wire_node not in required_times:
            required_times[wire_node] = float('inf') # Default for internal wires not yet processed / PIs initially
    for pi_node in dag.primary_inputs: # PIs also start with loose RT
        required_times[pi_node] = float('inf')


    # Traverse backward (reverse topological order of gates)
    sorted_gate_names = topological_sort(dag) # Gates sorted PI to PO
    if len(sorted_gate_names) != len(dag.gates) and dag.gates:
        # print("Error: Topological sort incomplete in calculate_required_times. RTs/Slacks may be incorrect.")
        # Proceeding, but results might be flawed.
        pass

    for gate_name in reversed(sorted_gate_names): # Iterate from PO-side gates towards PI-side gates
        gate_info = dag.gates.get(gate_name)
        if not gate_info: continue

        output_wire = gate_info['output']
        # RT at the output of this gate (rt_output_pin) is already determined by its fanouts processed earlier in reverse topo, or by PO target.
        rt_output_pin = required_times.get(output_wire, circuit_target_delay if output_wire in dag.primary_outputs else float('inf'))

        gate_delay_val_sta = calculate_gate_delay(gate_name, discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)

        if math.isinf(gate_delay_val_sta): # If gate itself has an issue (e.g. size=0)
            rt_at_gate_inputs = -float('inf') # Problematic, propagate critical RT
        else:
            rt_at_gate_inputs = rt_output_pin - gate_delay_val_sta # RT at the input pins of this gate

        for input_wire in gate_info['inputs']:
            # The required time at an input_wire is the minimum of RTs propagated from all gates it drives.
            # So, current_rt_for_input_wire = min(previous_rt_for_input_wire, rt_at_gate_inputs from this specific path)
            current_rt_for_wire = required_times.get(input_wire, float('inf')) # Get existing RT for this wire (might be from another fanout path or initial PI value)
            required_times[input_wire] = min(current_rt_for_wire, rt_at_gate_inputs)
            
    return required_times


def calculate_slacks(arrival_times, required_times, dag):
    """Calculates slacks for all gate *output* pins and PI pins."""
    slacks = {} # slack at the output pin of each gate, and for PIs

    # Slacks at PIs (conceptually, input to the circuit)
    for pi_wire in dag.primary_inputs:
        at_pi = arrival_times.get(pi_wire, 0.0) # Should be 0.0
        rt_pi = required_times.get(pi_wire, float('inf')) # RT at a PI is determined by the paths starting from it
        slacks[f"PI:{pi_wire}"] = rt_pi - at_pi

    # Slacks at gate outputs
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        at_output = arrival_times.get(output_wire)
        rt_output = required_times.get(output_wire)

        if at_output is not None and rt_output is not None:
            if math.isinf(at_output) or math.isinf(rt_output): # Handle inf values carefully
                slacks[gate_name] = -float('inf') if math.isinf(at_output) else float('inf') # crude, but captures extremity
            else:
                slacks[gate_name] = rt_output - at_output
        else:
            # print(f"Warning: Missing AT or RT for gate {gate_name} output {output_wire} during slack calc. AT={at_output}, RT={rt_output}")
            slacks[gate_name] = -float('inf') # Indicate problem or uncalculated path
    return slacks


def calculate_circuit_delay_slacks_and_ats_rts_STA(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=None): # Renamed to STA
    """
    Calculates circuit delay, slacks, arrival times, and required times using full STA.
    T_target is used to set the initial required times at POs for slack calculation. If None, uses calculated circuit_delay.
    """
    # 1. Calculate Arrival Times (Forward Pass STA)
    circuit_delay_sta, arrival_times_sta = calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)

    if math.isinf(circuit_delay_sta):
        # print("Warning (STA): Circuit delay is infinite. Slacks, RTs will be problematic.")
        required_times_sta = {wire: (-float('inf') if wire not in dag.primary_inputs else (T_target if T_target is not None else 0.0)) 
                              for wire in dag.wire_nodes}
        slacks_sta = {gate: -float('inf') for gate in dag.gates}
        for pi in dag.primary_inputs: slacks_sta[f"PI:{pi}"] = -float('inf')
        return circuit_delay_sta, slacks_sta, arrival_times_sta, required_times_sta

    # 2. Calculate Required Times (Backward Pass STA)
    effective_target_delay = T_target if T_target is not None else circuit_delay_sta
    required_times_sta = calculate_required_times(arrival_times_sta, effective_target_delay, dag, discrete_sizes, p_params, cap_factors, C_load_fixed_rel)

    # 3. Calculate Slacks (STA-based)
    slacks_sta = calculate_slacks(arrival_times_sta, required_times_sta, dag)

    return circuit_delay_sta, slacks_sta, arrival_times_sta, required_times_sta


def multi_move_gate_sizing(dag, p_params_global, cap_factors_global, C_load_fixed_rel,
                           initial_discrete_sizes, T_spec, gate_size_variants,
                           max_iterations=10, use_gp_timing=True): # Added use_gp_timing flag
    """
    Implements the Multi-Move gate sizing algorithm.
    Aims to meet T_spec while minimizing area.
    Uses GP-based timing if use_gp_timing is True.
    """
    timing_method_str = "GP-based" if use_gp_timing else "STA-based"
    print(f"\n--- Phase 2: Multi-Move Discrete Sizing (T_spec = {T_spec:.4f}, Timing: {timing_method_str}) ---")
    print(f"Gate size variants: Min={min(gate_size_variants)}, Max={max(gate_size_variants)}")

    current_sizes = initial_discrete_sizes.copy()
    best_sizes_overall = initial_discrete_sizes.copy() # Tracks best solution found (min delay if T_spec not met, else min area meeting T_spec)
    
    # Initial state calculation
    if use_gp_timing:
        current_delay, current_slacks, current_ats, _ = calculate_circuit_timing_via_gp(
            current_sizes, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec,
            verbose_solver_internal_flag=SOLVER_VERBOSE_INTERNAL_HEURISTICS)
    else: # Use STA
        current_delay, current_slacks, current_ats, _ = calculate_circuit_delay_slacks_and_ats_rts_STA(
            current_sizes, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec)

    current_area = sum(current_sizes.values())
    print(f"Multi-Move Initial: Delay = {current_delay:.4f}, Area = {current_area:.2f}")

    best_delay_so_far = current_delay
    best_area_at_tspec = float('inf')
    if current_delay <= T_spec:
        best_area_at_tspec = current_area
        best_sizes_overall = current_sizes.copy() # Initial solution is already good

    if not dag.gates: return initial_discrete_sizes, current_delay, current_area # No gates to size

    for iteration in range(max_iterations):
        print(f"Multi-Move Iteration {iteration + 1}/{max_iterations}. Current best: Delay={best_delay_so_far:.4f}, Area (if T_spec met)={best_area_at_tspec if best_area_at_tspec != float('inf') else 'N/A'}")
        made_change_in_iter = False
        
        # Sort gates by criticality (most negative/smallest positive slack first)
        sorted_gate_names = sorted(
            dag.gates.keys(),
            key=lambda gname: (current_slacks.get(gname, float('inf')), gname) # Slack at gate output
        )

        for gate_name in sorted_gate_names:
            original_size = current_sizes[gate_name]
            
            best_local_size_for_gate = original_size
            # Evaluate based on the global current_delay and current_area before this gate's potential change
            best_eval_metric_for_gate = (current_delay, current_area) 

            # Try all variants for the current gate
            for new_size_candidate in sorted(gate_size_variants): # Iterate small to large
                if new_size_candidate == original_size:
                    continue

                current_sizes[gate_name] = new_size_candidate # Tentative move
                
                if use_gp_timing:
                    eval_delay, _, _, _ = calculate_circuit_timing_via_gp(
                        current_sizes, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec,
                        verbose_solver_internal_flag=SOLVER_VERBOSE_INTERNAL_HEURISTICS)
                else: # Use STA
                    eval_delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts_STA(
                        current_sizes, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec)
                
                eval_area = sum(current_sizes.values()) # Area with the new_size_candidate

                # Decision Policy for accepting this candidate size for *this gate* in *this iteration*:
                # Aim to improve the current global state (best_eval_metric_for_gate initialized from current_delay, current_area)
                # 1. If current global solution (before this gate's change) violates T_spec:
                #    - Prefer any move that reduces delay.
                #    - If delays are equal, prefer smaller area.
                # 2. If current global solution meets T_spec:
                #    - Prefer moves that maintain T_spec and reduce area.
                #    - If area is same, prefer moves that further reduce delay (while still meeting T_spec).
                
                is_candidate_better_for_gate = False
                current_best_delay_for_gate_eval, current_best_area_for_gate_eval = best_eval_metric_for_gate

                if current_best_delay_for_gate_eval > T_spec + TOLERANCE: # Currently violating T_spec globally
                    if eval_delay < current_best_delay_for_gate_eval - TOLERANCE:
                        is_candidate_better_for_gate = True
                    elif abs(eval_delay - current_best_delay_for_gate_eval) < TOLERANCE and eval_area < current_best_area_for_gate_eval:
                        is_candidate_better_for_gate = True
                else: # Currently meeting T_spec globally
                    if eval_delay <= T_spec + TOLERANCE: # Candidate also meets T_spec (or is very close)
                        if eval_area < current_best_area_for_gate_eval - TOLERANCE: # Significantly better area
                            is_candidate_better_for_gate = True
                        elif abs(eval_area - current_best_area_for_gate_eval) < TOLERANCE and eval_delay < current_best_delay_for_gate_eval - TOLERANCE: # Same area, better delay
                            is_candidate_better_for_gate = True
                    # (Optional: allow a move that slightly violates T_spec if area reduction is huge - not implemented here)

                if is_candidate_better_for_gate:
                    best_local_size_for_gate = new_size_candidate
                    best_eval_metric_for_gate = (eval_delay, eval_area)
            
            # End of trying variants for 'gate_name'. Apply the best one found for it.
            if best_local_size_for_gate != original_size:
                current_sizes[gate_name] = best_local_size_for_gate
                made_change_in_iter = True
                # Update global current_delay, current_slacks, current_area AFTER this gate's change is committed
                if use_gp_timing:
                    current_delay, current_slacks, current_ats, _ = calculate_circuit_timing_via_gp(
                        current_sizes, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec,
                        verbose_solver_internal_flag=SOLVER_VERBOSE_INTERNAL_HEURISTICS)
                else:
                    current_delay, current_slacks, current_ats, _ = calculate_circuit_delay_slacks_and_ats_rts_STA(
                        current_sizes, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec)
                current_area = sum(current_sizes.values())
                # print(f"  Changed {gate_name} from {original_size} to {best_local_size_for_gate}. New state: Delay={current_delay:.4f}, Area={current_area:.2f}")
            else:
                current_sizes[gate_name] = original_size # Revert if no better size was found for this gate


        # After iterating all gates, update overall best solution
        if current_delay <= T_spec + TOLERANCE: # If current iteration meets T_spec
            if current_area < best_area_at_tspec - TOLERANCE:
                best_area_at_tspec = current_area
                best_delay_so_far = current_delay # Update best_delay as well
                best_sizes_overall = current_sizes.copy()
                print(f"  Iter {iteration+1} new best T_spec solution: Delay={current_delay:.4f}, Area={current_area:.2f}")
            elif abs(current_area - best_area_at_tspec) < TOLERANCE and current_delay < best_delay_so_far - TOLERANCE: # Same area, better delay
                best_delay_so_far = current_delay
                best_sizes_overall = current_sizes.copy()
                print(f"  Iter {iteration+1} new best T_spec solution (better delay for same area): Delay={current_delay:.4f}, Area={current_area:.2f}")
        else: # Current iteration does not meet T_spec
            if current_delay < best_delay_so_far - TOLERANCE: # But it's the best delay found so far
                best_delay_so_far = current_delay
                # best_area_at_tspec remains float('inf') or its old value
                best_sizes_overall = current_sizes.copy() # This becomes the new "best effort"
                print(f"  Iter {iteration+1} new best effort (T_spec not met): Delay={current_delay:.4f}, Area={current_area:.2f}")


        if not made_change_in_iter:
            print(f"Multi-Move converged in iteration {iteration + 1}.")
            break
    # End of iterations loop

    if iteration == max_iterations - 1 and made_change_in_iter: # Reached max iterations and was still changing
        print("Multi-Move reached max iterations.")

    # Final result is best_sizes_overall, calculate its final properties
    final_delay_mm, _, final_ats_mm, _ = calculate_circuit_timing_via_gp(
        best_sizes_overall, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec,
        verbose_solver_internal_flag=SOLVER_VERBOSE_INTERNAL_HEURISTICS) if use_gp_timing else calculate_circuit_delay_slacks_and_ats_rts_STA(
        best_sizes_overall, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec)
    
    final_area_mm = calculate_area(best_sizes_overall)

    print(f"Multi-Move Final Result: Delay = {final_delay_mm:.4f}, Area = {final_area_mm:.2f}")
    if final_delay_mm > T_spec + TOLERANCE:
        print(f"  (T_spec {T_spec:.4f} was NOT met by Multi-Move)")
    else:
        print(f"  (T_spec {T_spec:.4f} was met by Multi-Move)")
        
    return best_sizes_overall, final_delay_mm, final_area_mm, final_ats_mm


def calculate_area(sizes_dict):
    """Calculates total area from a dictionary of gate sizes."""
    if not sizes_dict: return 0.0
    return sum(s for s in sizes_dict.values() if s is not None and not math.isnan(s))


def branch_and_bound_gate_sizing(dag, p_params_global, cap_factors_global, C_load_fixed_rel,
                                 initial_sizes_for_bound, # Used to set initial min_known_area if it meets T_spec
                                 T_spec, gate_size_variants, time_limit_seconds=1800,
                                 use_gp_timing=True): # Added use_gp_timing flag
    """
    Implements Branch and Bound for gate sizing to minimize area under T_spec.
    This is a basic implementation and can be very slow for larger circuits.
    Uses GP-based timing if use_gp_timing is True.
    """
    timing_method_str = "GP-based" if use_gp_timing else "STA-based"
    print(f"\n--- Phase 2: Branch & Bound Discrete Sizing (T_spec = {T_spec:.4f}, Timing: {timing_method_str}) ---")
    print(f"Gate size variants: Min={min(gate_size_variants)}, Max={max(gate_size_variants)}")
    start_time = time.time()

    gate_names_ordered = topological_sort(dag)
    if len(gate_names_ordered) != len(dag.gates) and dag.gates:
        print("Error: Topological sort incomplete for B&B. Aborting B&B.")
        return initial_sizes_for_bound, float('inf'), calculate_area(initial_sizes_for_bound), {} # Fallback with bad delay

    n_gates = len(gate_names_ordered)
    if n_gates == 0: return {}, 0.0, 0.0, {} # No gates

    # Global bests
    best_solution_sizes = None
    min_known_area = float('inf')
    best_delay_at_min_area = float('inf') # To pick better delay if multiple min_area solutions

    # Initialize with initial_sizes_for_bound if it meets T_spec
    if initial_sizes_for_bound:
        init_delay_check, _, _, _ = calculate_circuit_timing_via_gp(
            initial_sizes_for_bound, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec,
            verbose_solver_internal_flag=SOLVER_VERBOSE_INTERNAL_HEURISTICS) if use_gp_timing else calculate_circuit_delay_slacks_and_ats_rts_STA(
            initial_sizes_for_bound, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec)
        
        init_area_check = calculate_area(initial_sizes_for_bound)
        if init_delay_check <= T_spec + TOLERANCE:
            min_known_area = init_area_check
            best_delay_at_min_area = init_delay_check
            best_solution_sizes = initial_sizes_for_bound.copy()
            print(f"B&B: Initial bound from previous heuristic: Area = {min_known_area:.2f}, Delay = {init_delay_check:.4f}")
        else:
            print(f"B&B: Initial solution from heuristic (Delay={init_delay_check:.4f}) does NOT meet T_spec. Searching.")
    
    # Stack for DFS search: (current_gate_idx, current_assignment_dict, current_partial_area)
    stack = [(0, {}, 0.0)] # (idx, assignment, partial_area)
    nodes_explored = 0

    while stack:
        if time.time() - start_time > time_limit_seconds:
            print(f"B&B: Time limit ({time_limit_seconds}s) reached. Explored {nodes_explored} nodes.")
            break
        
        nodes_explored += 1
        # if nodes_explored % 5000 == 0: # Progress update
            # print(f"B&B: Explored {nodes_explored} nodes... Min area so far: {min_known_area if best_solution_sizes else 'inf'}")

        current_idx, current_assignment, current_partial_area = stack.pop()

        # Pruning: If current_partial_area + optimistic_remaining_area >= min_known_area, prune
        optimistic_total_area = current_partial_area + (n_gates - current_idx) * min(gate_size_variants)
        if optimistic_total_area >= min_known_area - TOLERANCE: # Use tolerance for area comparison
            continue # Prune this branch

        # If all gates are assigned (leaf node)
        if current_idx == n_gates:
            # This is a full solution. Current_partial_area is total_area.
            # Delay was already calculated if we did pruning by partial STA, but here we do full eval.
            delay_eval, _, ats_eval, _ = calculate_circuit_timing_via_gp(
                current_assignment, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec,
                verbose_solver_internal_flag=SOLVER_VERBOSE_INTERNAL_HEURISTICS) if use_gp_timing else calculate_circuit_delay_slacks_and_ats_rts_STA(
                current_assignment, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec)

            if delay_eval <= T_spec + TOLERANCE: # If meets T_spec
                if current_partial_area < min_known_area - TOLERANCE: # Found a new, better area
                    min_known_area = current_partial_area
                    best_delay_at_min_area = delay_eval
                    best_solution_sizes = current_assignment.copy()
                    print(f"B&B: Found new best solution! Area = {min_known_area:.2f}, Delay = {delay_eval:.4f} (Explored {nodes_explored} nodes)")
                elif abs(current_partial_area - min_known_area) < TOLERANCE and delay_eval < best_delay_at_min_area - TOLERANCE: # Same area, but better delay
                    best_delay_at_min_area = delay_eval
                    best_solution_sizes = current_assignment.copy() # Update to this solution
                    print(f"B&B: Found solution with same min_area but better delay! Area = {min_known_area:.2f}, Delay = {delay_eval:.4f}")
            continue # Processed leaf node

        # If not all gates assigned, branch for the current_gate_idx
        gate_to_assign = gate_names_ordered[current_idx]
        
        # Iterate through size variants for this gate (smallest to largest for area-first pruning)
        for size_variant in sorted(gate_size_variants): 
            new_assignment = current_assignment.copy()
            new_assignment[gate_to_assign] = size_variant
            new_partial_area = current_partial_area + size_variant 
            # Check area bound again before pushing to stack
            if new_partial_area + (n_gates - (current_idx+1)) * min(gate_size_variants) < min_known_area - TOLERANCE:
                 stack.append((current_idx + 1, new_assignment, new_partial_area))
    # End of B&B loop

    final_delay_bnb, final_area_bnb, final_ats_bnb = float('inf'), float('inf'), {}
    if best_solution_sizes:
        final_delay_bnb, _, final_ats_bnb, _ = calculate_circuit_timing_via_gp(
            best_solution_sizes, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec,
            verbose_solver_internal_flag=SOLVER_VERBOSE_INTERNAL_HEURISTICS) if use_gp_timing else calculate_circuit_delay_slacks_and_ats_rts_STA(
            best_solution_sizes, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec)
        final_area_bnb = calculate_area(best_solution_sizes)
        print(f"B&B Final: Best solution found: Area = {final_area_bnb:.2f}, Delay = {final_delay_bnb:.4f}")
        return best_solution_sizes, final_delay_bnb, final_area_bnb, final_ats_bnb
    else:
        print("B&B: No solution found meeting T_spec (or within time limit). Returning initial heuristic bound (if any) or failing state.")
        # Fallback to the initial bound if it was set
        if initial_sizes_for_bound :
            delay_init, _, ats_init, _ = calculate_circuit_timing_via_gp(
                initial_sizes_for_bound, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec,
                verbose_solver_internal_flag=SOLVER_VERBOSE_INTERNAL_HEURISTICS) if use_gp_timing else calculate_circuit_delay_slacks_and_ats_rts_STA(
                initial_sizes_for_bound, dag, p_params_global, cap_factors_global, C_load_fixed_rel, T_target=T_spec)
            area_init = calculate_area(initial_sizes_for_bound)
            return initial_sizes_for_bound, delay_init, area_init, ats_init

        return initial_sizes_for_bound if initial_sizes_for_bound else {}, float('inf'), float('inf'), {}


# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    startTime = time.time()
    if len(sys.argv) < 2:
        print("Usage: python your_script_name.py <path_to_verilog_netlist.v>")
        # Fallback to a default test file if no argument provided
        # Ensure this file exists in the specified path or adjust as needed
        default_test_file = "c17.v" # Example, ensure this file exists or provide full path
        if os.path.exists(default_test_file):
            print(f"No netlist provided. Using default: {default_test_file}")
            netlist_file = default_test_file
        else:
            print(f"Default netlist {default_test_file} not found. Please provide a netlist file.")
            sys.exit(1)
    else:
        netlist_file = sys.argv[1]

    if not os.path.exists(netlist_file):
        print(f"Error: Netlist file '{netlist_file}' not found.")
        sys.exit(1)

    print(f"Parsing Verilog netlist: {netlist_file}")
    dag = parse_verilog_netlist(netlist_file)

    if not dag.gates and not (dag.primary_inputs and dag.primary_outputs): # Allow PI->PO only circuits
        print("No gates found in the netlist and not a simple PI->PO mapping. Exiting.")
        sys.exit(1)
    elif not dag.gates and (dag.primary_inputs and dag.primary_outputs):
        print("Netlist contains only PI to PO connections (no gates).")
        print("  Delay: 0.0000, Area: 0.00")
        print("\nScript finished for PI->PO circuit.")
        sys.exit(0)


    print(f"Parsed {len(dag.gates)} gates, {len(dag.primary_inputs)} PIs, {len(dag.primary_outputs)} POs.")

    # --- Phase 1: GP-based Sizing ---
    # 1. Solve for T_wall (minimum possible delay)
    status_twall, t_wall_continuous, sizes_twall_cont, ats_twall_cont, p_params_global, cap_factors_global = \
        solve_gp_for_twall(dag, DEFAULT_FIXED_OUTPUT_LOAD, verbose_solver_flag=SOLVER_VERBOSE)

    if status_twall not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE, f"{cp.OPTIMAL}_SIZES_ADJUSTED", f"{cp.OPTIMAL_INACCURATE}_SIZES_ADJUSTED"] or t_wall_continuous is None:
        print(f"Error: Failed to solve for T_wall. Status: {status_twall}. Exiting.")
        sys.exit(1)
    
    print(f"GP T_wall (Continuous): Status = {status_twall}, Delay = {t_wall_continuous:.4f}")
    # print(f"GP T_wall Sizes (Continuous): { {k:round(v,2) for k,v in (sizes_twall_cont or {}).items()} }") # Handle None

    # Discretize T_wall solution
    sizes_twall_discrete = discretize_sizes(sizes_twall_cont or {}, MIN_GATE_SIZE, MAX_GATE_SIZE)

    # 2. Set T_spec and optionally solve for Minimum Area with GP
    T_spec_target_phase2 = t_wall_continuous * 1.30 # Tspec based on continuous T_wall
    print(f"\nUsing T_spec = {T_spec_target_phase2:.4f} for subsequent optimizations (based on 1.3 * continuous T_wall).")

    # Option: Solve for GP MinArea to get a better starting point for Phase 2
    run_gp_min_area = True # Set to False to skip GP MinArea and use T_wall_discrete sizes for Phase 2
    initial_sizes_for_phase2 = sizes_twall_discrete.copy() # Default starting point

    if run_gp_min_area:
        status_minarea, area_minarea_cont, delay_minarea_cont, sizes_minarea_cont, ats_minarea_cont, _, _ = \
            solve_gp_for_min_area(dag, DEFAULT_FIXED_OUTPUT_LOAD, T_spec_target_phase2, p_params_global, cap_factors_global, verbose_solver_flag=SOLVER_VERBOSE)

        if status_minarea in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE, f"{cp.OPTIMAL}_SIZES_ADJUSTED", f"{cp.OPTIMAL_INACCURATE}_SIZES_ADJUSTED",
                               f"{cp.OPTIMAL}_TSPEC_VIOLATED_POST_SOLVE", f"{cp.OPTIMAL_INACCURATE}_TSPEC_VIOLATED_POST_SOLVE"] and area_minarea_cont is not None:
            print(f"GP MinArea (Continuous): Status = {status_minarea}, Area = {area_minarea_cont:.2f}, Delay = {delay_minarea_cont:.4f}")
            sizes_minarea_discrete = discretize_sizes(sizes_minarea_cont or {}, MIN_GATE_SIZE, MAX_GATE_SIZE)
            delay_minarea_discrete_sta, ats_minarea_discrete_sta = calculate_circuit_delay_discrete(
                sizes_minarea_discrete, dag, p_params_global, cap_factors_global, DEFAULT_FIXED_OUTPUT_LOAD)
            area_minarea_discrete = calculate_area(sizes_minarea_discrete)
            print(f"GP MinArea (Discretized, STA eval): Area = {area_minarea_discrete:.2f}, Delay = {delay_minarea_discrete_sta:.4f}")
            
            # Use this as starting point if it's valid and meets T_spec (or is better than T_wall_discrete)
            if delay_minarea_discrete_sta <= T_spec_target_phase2 * 1.05 : # Allow slight violation due to discretization
                initial_sizes_for_phase2 = sizes_minarea_discrete.copy()
                print("Using GP MinArea (discretized) solution as initial for Phase 2.")
            else:
                print(f"Discretized GP MinArea solution (Delay={delay_minarea_discrete_sta:.4f}) violates T_spec ({T_spec_target_phase2:.4f}) too much. Using T_wall discretized sizes for Phase 2.")
        else:
            print(f"Warning: GP MinArea optimization issue (Status: {status_minarea}). Using T_wall discretized sizes for Phase 2.")
    else:
        print("Skipping GP MinArea optimization. Using T_wall discretized sizes for Phase 2.")


    # --- Phase 2: Discrete Sizing Heuristics ---
    # Define if Phase 2 heuristics should use GP-based timing or STA-based timing
    USE_GP_TIMING_IN_HEURISTICS = True # True = use GP for delay in heuristics, False = use STA

    gate_size_variants_list = list(range(int(MIN_GATE_SIZE), int(MAX_GATE_SIZE) + 1))
    if not gate_size_variants_list: gate_size_variants_list = [1.0] # Ensure not empty

    # Check initial solution for Phase 2
    init_p2_delay, _, init_p2_ats, _ = calculate_circuit_timing_via_gp(
        initial_sizes_for_phase2, dag, p_params_global, cap_factors_global, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_target_phase2,
        verbose_solver_internal_flag=SOLVER_VERBOSE_INTERNAL_HEURISTICS
    ) if USE_GP_TIMING_IN_HEURISTICS else calculate_circuit_delay_slacks_and_ats_rts_STA(
        initial_sizes_for_phase2, dag, p_params_global, cap_factors_global, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_target_phase2
    )
    init_p2_area = calculate_area(initial_sizes_for_phase2)
    print(f"\nInitial solution for Phase 2 Heuristics: Delay={init_p2_delay:.4f}, Area={init_p2_area:.2f} (Targeting T_spec={T_spec_target_phase2:.4f})")


    # 2a. Multi-Move
    sizes_multimove, delay_multimove, area_multimove, ats_multimove = multi_move_gate_sizing(
        dag, p_params_global, cap_factors_global, DEFAULT_FIXED_OUTPUT_LOAD,
        initial_sizes_for_phase2, T_spec_target_phase2, gate_size_variants_list,
        max_iterations=max(10, len(dag.gates)//2), # Iterations based on circuit size
        use_gp_timing=USE_GP_TIMING_IN_HEURISTICS)
    
    # Critical path for Multi-move result (using STA for path tracing for consistency)
    # crit_path_mm = find_critical_path(dag, ats_multimove, sizes_multimove, delay_multimove, p_params_global, cap_factors_global, DEFAULT_FIXED_OUTPUT_LOAD)
    # print(f"Multi-Move Critical Path: {' -> '.join(crit_path_mm)}")


    # 2b. Branch & Bound (Optional, can be very time-consuming)
    run_branch_and_bound = False # Set to True to run B&B
    # Limit B&B to small circuits due to complexity, e.g. <= 10 gates
    # Or if Multi-move failed to meet T_spec by a large margin and we want to try harder.
    if USE_GP_TIMING_IN_HEURISTICS and len(dag.gates) > 7: # GP B&B is VERY slow
        print(f"\nSkipping Branch & Bound with GP timing for {len(dag.gates)} gates (too slow).")
        run_branch_and_bound = False
    elif not USE_GP_TIMING_IN_HEURISTICS and len(dag.gates) > 12: # STA B&B also slow
        print(f"\nSkipping Branch & Bound with STA timing for {len(dag.gates)} gates (can be slow).")
        run_branch_and_bound = False


    if run_branch_and_bound:
        print("\nAttempting Branch & Bound (this may take a long time)...")
        # Use multi-move solution as a potentially good upper bound for B&B
        initial_bound_for_bnb = sizes_multimove.copy()
        
        sizes_bnb, delay_bnb, area_bnb, ats_bnb = branch_and_bound_gate_sizing(
            dag, p_params_global, cap_factors_global, DEFAULT_FIXED_OUTPUT_LOAD,
            initial_bound_for_bnb, T_spec_target_phase2, gate_size_variants_list,
            time_limit_seconds=300, # Time limit for B&B (e.g., 5 minutes)
            use_gp_timing=USE_GP_TIMING_IN_HEURISTICS)
        
        # crit_path_bnb = find_critical_path(dag, ats_bnb, sizes_bnb, delay_bnb, p_params_global, cap_factors_global, DEFAULT_FIXED_OUTPUT_LOAD)
        # print(f"Branch & Bound Critical Path: {' -> '.join(crit_path_bnb)}")
    else:
        if len(dag.gates) > (7 if USE_GP_TIMING_IN_HEURISTICS else 12): # Condition already printed above
             pass # Message already printed
        else: # If run_branch_and_bound was False for other reasons
             print("\nSkipping Branch & Bound based on run_branch_and_bound flag.")


    # --- Summary of Results ---
    print("\n--- Summary of Results ---")
    print(f"Netlist: {netlist_file}, Gates: {len(dag.gates)}, PIs: {len(dag.primary_inputs)}, POs: {len(dag.primary_outputs)}")
    print(f"Target T_spec for discrete heuristics: {T_spec_target_phase2:.4f} (based on 1.3 * continuous T_wall={t_wall_continuous:.4f})")
    
    print(f"\nPhase 1 - GP Continuous Sizing:")
    print(f"  GP T_wall (Continuous):         Delay = {t_wall_continuous:<7.4f}")
    print(f"  GP T_wall (Discretized, STA):   Delay = {delay_twall_discrete_sta:<7.4f}, Area = {area_twall_discrete:<7.2f}")
    if run_gp_min_area and 'area_minarea_discrete' in locals():
        print(f"  GP MinArea (Discr., STA, T_spec={T_spec_target_phase2:.2f}): Delay = {delay_minarea_discrete_sta:<7.4f}, Area = {area_minarea_discrete:<7.2f}")
    
    timing_method_str_summary = "GP-eval" if USE_GP_TIMING_IN_HEURISTICS else "STA-eval"
    print(f"\nPhase 2 - Discrete Sizing Heuristics (Timing eval: {timing_method_str_summary}):")
    print(f"  Multi-Move Result:              Delay = {delay_multimove:<7.4f}, Area = {area_multimove:<7.2f}", end="")
    if delay_multimove <= T_spec_target_phase2 + TOLERANCE: print(" (T_spec MET)")
    else: print(f" (T_spec NOT MET by {delay_multimove - T_spec_target_phase2:.2e})")

    if run_branch_and_bound and 'area_bnb' in locals(): # Check if B&B ran and produced results
        print(f"  Branch & Bound Result:          Delay = {delay_bnb:<7.4f}, Area = {area_bnb:<7.2f}", end="")
        if delay_bnb <= T_spec_target_phase2 + TOLERANCE: print(" (T_spec MET)")
        else: print(f" (T_spec NOT MET by {delay_bnb - T_spec_target_phase2:.2e})")

    print("\nScript finished.")
    print(f"Time Taken: {(time.time() - startTime)}")
