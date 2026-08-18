# -*- coding: utf-8 -*-
"""
EE6332 Project: GP-based Gate Sizing
Focus: Continuous Sizing with Specific Solvers (MOSEK for Twall, CBC for Min-Area)
Modified from MIPcode.py, Phase 2 (discrete heuristics) removed.
"""

import re
from collections import defaultdict, deque
import cvxpy as cp
import numpy as np
import math
import time
import sys
import os
import json
import traceback # For detailed error reporting during solve

# --- Constants ---
TOLERANCE = 1e-3
P_INV = 1.0
C_unit = 1.0
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0 # Relative to C_unit
MAX_INPUT_CAP = 50.0 # Relative to C_unit
MIN_GATE_SIZE = 1.0
MAX_GATE_SIZE = 64.0

# CVXPY Solver Configuration
# SOLVER_VERBOSE: Set True for detailed solver logs from CVXPY.
SOLVER_VERBOSE = False
# CANON_BACKEND: SCIPY_CANON_BACKEND can sometimes help with warnings/errors in canonicalization.
CANON_BACKEND = cp.SCIPY_CANON_BACKEND # Alternatives: cp.CPP_CANON_BACKEND (default)

# --- Verilog Netlist Parser (DAG Class) ---
class DAG:
    """ Directed Acyclic Graph representation of the circuit netlist. """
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
        if gate_type_lower in ["inverter", "not"]: gate_type_lower = "inv"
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
    
    module_match = re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL)
    if not module_match:
        print("Error: No module definition found.")
        return dag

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

    gate_pattern = re.compile(r'^\s*(\w+)\s+(\w+)\s*\(\s*(.*?)\s*\);', re.IGNORECASE | re.MULTILINE)
    port_conn_pattern = re.compile(r'\.(\w+)\(([\w\[\]:]+)\)')

    for match in gate_pattern.finditer(content):
        gate_type = match.group(1).lower()
        if gate_type in ['module', 'input', 'output', 'wire', 'endmodule']:
            continue
        
        inst_name = match.group(2)
        ports_str = match.group(3).replace('\n', '').strip()
        port_connections = port_conn_pattern.findall(ports_str)

        output_wire = None
        input_wires = []
        
        if not port_connections: # Positional port connections
            ports_list = [p.strip() for p in ports_str.split(',') if p.strip()]
            if not ports_list: continue
            output_wire = ports_list[0]
            input_wires = ports_list[1:]
        else: # Named port connections
            input_wires_dict_temp = {}
            for port_name, wire_name in port_connections:
                if port_name.upper() in ['O', 'Y', 'Q', 'Z', 'QN']: # Common output port names
                    output_wire = wire_name
                else:
                    input_wires_dict_temp[port_name] = wire_name
            
            if not output_wire: # Infer output if not explicitly named with common names
                print(f"Warning: Could not auto-detect output port for {gate_type} {inst_name} using common names (O,Y,Q,Z,QN). Assuming first listed port is output if multiple connections exist, or if it's a known output-like name.")
                # Simple fallback: if one port is 'o' or 'y', assume that. Otherwise, take first listed.
                found_o = [wc for pn, wc in port_connections if pn.lower() == 'o']
                if found_o: output_wire = found_o[0]
                else:
                    found_y = [wc for pn, wc in port_connections if pn.lower() == 'y']
                    if found_y: output_wire = found_y[0]
                    elif port_connections: output_wire = port_connections[0][1] # Fallback to first listed
                
                if not output_wire and port_connections:
                     print(f"  Still couldn't determine output for {inst_name}. Skipping gate.")
                     continue
                elif not port_connections:
                    print(f"  No port connections for {inst_name}. Skipping gate.")
                    continue


            input_wires = [wire_name for port_name, wire_name in port_connections if wire_name != output_wire]
            # Note: Input order might matter for some LE models if not symmetric.
            # This parser assumes order from Verilog or that LE model handles it.

        # Specific handling for inv/buf if input count is unexpected
        if gate_type in ['inv', 'buf', 'inverter', 'buffer'] and len(input_wires) != 1:
            if len(port_connections) == 2: # If named e.g. .O(out), .I(in)
                 # Standardize: find which one is not output, assume that's input
                for pn, wn in port_connections:
                    if wn != output_wire:
                        input_wires = [wn]
                        break
            if len(input_wires) != 1: # Still not 1 input
                print(f"Warning: {gate_type} {inst_name} has {len(input_wires)} inputs, expected 1. Ports: {ports_str}. Correcting if possible, else skipping.")
                if len(input_wires) > 1 and output_wire in input_wires: input_wires.remove(output_wire) # try to fix
                if len(input_wires) != 1: continue # Skip if still wrong


        dag.add_gate(gate_type, inst_name, output_wire, input_wires)

    # Ensure all PIs/POs are in wire_nodes (should be by add_gate or initial PI/PO parsing)
    dag.wire_nodes.update(dag.primary_inputs)
    dag.wire_nodes.update(dag.primary_outputs)

    if not dag.gates and (dag.primary_inputs or dag.primary_outputs):
        is_combinational_passthrough = all(po in dag.primary_inputs for po in dag.primary_outputs)
        if not is_combinational_passthrough:
            print("Warning: No gates parsed. Check netlist format or regex. May be PI->PO connections only.")
        elif not dag.gates and not dag.primary_inputs and not dag.primary_outputs:
             print("Warning: Netlist appears empty (no PIs, POs, or gates parsed).")


    return dag

# --- Gate Delay and Capacitance Models (Logical Effort) ---
def get_gate_parasitic_delay(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf", "inverter", "buffer"]: return 1.0 * P_INV
    elif gate_type == "nand": return num_inputs * P_INV
    elif gate_type == "nor": return num_inputs * P_INV
    elif gate_type in ["xor", "xnor"]: return 4.0 * P_INV 
    elif gate_type == "and": return (num_inputs + 1) * P_INV 
    elif gate_type == "or": return (num_inputs + 1) * P_INV  
    else:
        print(f"Warning: Unknown gate type '{gate_type}' for parasitic delay. Defaulting to 1.0*P_INV.")
        return 1.0 * P_INV

def get_gate_logical_effort(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower()
    if num_inputs <= 0 and gate_type not in ["inv", "buf", "inverter", "buffer"]:
        return 1.0 # Default for safety
    if gate_type in ["inv", "buf", "inverter", "buffer"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type in ["xor", "xnor"]: return 4.0 
    elif gate_type == "and": return (num_inputs + 2.0) / 3.0 
    elif gate_type == "or": return (2.0 * num_inputs + 1.0) / 3.0 
    else:
        print(f"Warning: Unknown gate type '{gate_type}' for logical effort. Defaulting to 1.0.")
        return 1.0

def get_gate_input_capacitance_factor(gate_type: str, num_inputs: int) -> float:
    # Assuming input capacitance factor per input pin is related to the gate's logical effort.
    # For simple models, this factor 'g' (in Cin_pin = g * S_gate) is often normalized such that
    # g is equivalent to the LE of the gate (normalized to an inverter).
    return get_gate_logical_effort(gate_type, num_inputs)

# --- Helper Functions (Analysis & Discretization for Reporting) ---
def topological_sort(dag):
    if not dag.gates: return []
    in_degree = {gate_name: 0 for gate_name in dag.gates}
    for u_gate_name in dag.gates:
        for v_gate_name in dag.graph.get(u_gate_name, []):
            if v_gate_name in in_degree: # v_gate_name must be a gate instance
                in_degree[v_gate_name] += 1
    
    queue = deque([gate_name for gate_name in dag.gates if in_degree[gate_name] == 0])
    sorted_gates = []
    while queue:
        u_gate = queue.popleft()
        sorted_gates.append(u_gate)
        for v_gate_name in dag.graph.get(u_gate, []):
            if v_gate_name in in_degree:
                in_degree[v_gate_name] -= 1
                if in_degree[v_gate_name] == 0:
                    queue.append(v_gate_name)

    if len(sorted_gates) != len(dag.gates):
        print("Critical Error: Cycle detected in gate graph or disconnected components. Topological sort incomplete.")
        missing = set(dag.gates.keys()) - set(sorted_gates)
        print(f"  Missing gates: {missing}. In-degrees: { {g:in_degree.get(g) for g in missing} }")
        return None # Indicate failure
    return sorted_gates

def calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    if not dag.gates: # No gates, delay is 0 if PIs map to POs, or undefined
        is_direct_pi_po_path = any(po in dag.primary_inputs for po in dag.primary_outputs)
        if is_direct_pi_po_path and not dag.gates : return 0.0, {pi:0.0 for pi in dag.primary_inputs}
        elif not dag.gates: return 0.0, {} # Empty circuit effectively
        # If there are gates but discrete_sizes is empty, it's an issue.
        
    if not discrete_sizes and dag.gates:
        print("Error: discrete_sizes is empty but DAG has gates. Cannot calculate discrete delay.")
        return float('inf'), {}


    sorted_gate_names = topological_sort(dag)
    if sorted_gate_names is None: # Sort failed
        return float('inf'), {pi: 0.0 for pi in dag.primary_inputs}

    arrival_times_at_wires = {pi_wire: 0.0 for pi_wire in dag.primary_inputs}

    for current_gate_name in sorted_gate_names:
        gate_info = dag.gates.get(current_gate_name)
        if not gate_info: continue

        s_g = discrete_sizes.get(current_gate_name)
        p_g = p_params.get(current_gate_name)
        # For this model, cap_factor is used as both logical effort (ge) and input cap factor (C_in_factor)
        # So, delay_gate = p_g + (ge_g * C_load_g) / (C_in_factor_g * s_g) simplifies to p_g + C_load_g / s_g
        # where C_load_g = sum(C_in_factor_fanout * s_fanout) + C_fixed_PO_if_applicable
        
        if s_g is None or p_g is None or s_g <= 0:
            print(f"Warning: Invalid size/param for gate {current_gate_name} (size={s_g}, p={p_g}). Setting AT to inf.")
            arrival_times_at_wires[gate_info['output']] = float('inf')
            continue

        C_load_eff_val = 0.0
        output_wire = gate_info['output']
        for fanout_gate_name in dag.wire_fanout_gates.get(output_wire, []):
            s_fanout = discrete_sizes.get(fanout_gate_name)
            g_fanout_factor = cap_factors.get(fanout_gate_name) # C_in_factor of fanout gate
            if s_fanout is not None and g_fanout_factor is not None and s_fanout > 0:
                C_load_eff_val += g_fanout_factor * s_fanout
        
        if output_wire in dag.primary_outputs:
            C_load_eff_val += C_load_fixed_rel * C_unit
        
        if C_load_eff_val < TOLERANCE * C_unit : C_load_eff_val = C_unit # Min load
            
        current_gate_delay = p_g + C_load_eff_val / s_g

        max_input_at_val = 0.0
        for input_wire_name in gate_info['inputs']:
            input_wire_at = arrival_times_at_wires.get(input_wire_name, 0.0)
            max_input_at_val = max(max_input_at_val, input_wire_at)
        
        arrival_times_at_wires[gate_info['output']] = max_input_at_val + current_gate_delay

    max_circuit_delay = 0.0
    if not dag.primary_outputs and dag.gates: # No POs, take max AT of any gate output
        gate_output_wires = {dag.gates[g]['output'] for g in dag.gates}
        ats_at_gate_outputs = [v for k, v in arrival_times_at_wires.items() if k in gate_output_wires and v is not None]
        if ats_at_gate_outputs: max_circuit_delay = max(ats_at_gate_outputs)

    for po_wire_name in dag.primary_outputs:
        po_at = arrival_times_at_wires.get(po_wire_name)
        if po_at is None: # PO might be a PI
            if po_wire_name in dag.primary_inputs: 
                po_at = 0.0
                arrival_times_at_wires[po_wire_name] = 0.0
            else: # Dangling PO or error
                print(f"Warning: PO {po_wire_name} has no AT and is not PI. Assuming 0 or check netlist.")
                po_at = 0.0 
        max_circuit_delay = max(max_circuit_delay, po_at)
    
    if math.isinf(max_circuit_delay): print("Warning: Resulting discrete circuit delay is infinite.")
    return max_circuit_delay, arrival_times_at_wires

def discretize_sizes(continuous_sizes, min_s, max_s):
    if not continuous_sizes: return {}
    return {
        name: max(min_s, min(max_s, round(val))) if val is not None and not math.isnan(val) else min_s
        for name, val in continuous_sizes.items()
    }

def find_critical_path(dag, arrival_times, current_sizes, circuit_delay, p_params, cap_factors, C_load_fixed_rel):
    """Finds one critical path by backtracking from the PO with max arrival time."""
    critical_path_gates = []
    critical_po_wire = None

    if not dag.primary_outputs and not dag.gates : return ["No POs and No Gates"]
    if not dag.primary_outputs and dag.gates: # Use gate with max AT if no POs
        max_at_overall = -1.0
        last_gate_output_wire = None
        gate_output_wires = {info['output']: name for name, info in dag.gates.items()}
        for wire, at_val in arrival_times.items():
            if wire in gate_output_wires and at_val > max_at_overall :
                if abs(at_val - circuit_delay) < TOLERANCE: # Ensure it matches overall delay
                    max_at_overall = at_val
                    last_gate_output_wire = wire
        critical_po_wire = last_gate_output_wire # Treat this as the "end" of the path
        if not critical_po_wire:
            # print("Warning: Crit path trace - No POs, and couldn't find a definitive last gate matching circuit_delay.")
            return ["No POs, last gate AT mismatch"]


    for po_wire in dag.primary_outputs:
        at = arrival_times.get(po_wire, -1.0)
        if abs(at - circuit_delay) < TOLERANCE:
            critical_po_wire = po_wire
            break
    
    if critical_po_wire is None:
        if dag.primary_outputs: # Check if delay is effectively zero (PI -> PO)
             for po_wire in dag.primary_outputs:
                if po_wire in dag.primary_inputs and circuit_delay < TOLERANCE:
                    return [f"PI_PO_Direct:{po_wire}"]
        print(f"Warning: Could not identify critical PO/endpoint for path trace. Circuit Delay={circuit_delay:.4f}")
        # print(f"  Arrival times at POs: {{ {po}: {arrival_times.get(po)} for po in dag.primary_outputs} }}")
        return ["Critical PO/Endpoint Undefined"]


    current_wire = critical_po_wire
    visited_gates_in_path = set()
    max_path_len = len(dag.gates) + len(dag.primary_inputs) +1 # Max possible elements

    # Calculate gate delay (local helper, simplified from calculate_gate_delay for this specific use)
    def _get_gate_delay_val(gate_name_local, sizes_local):
        info = dag.gates[gate_name_local]
        s_g = sizes_local[gate_name_local]
        p_g = p_params[gate_name_local]
        if s_g <=0 : return float('inf')
        
        C_load = 0.0
        for fo_gate in dag.wire_fanout_gates.get(info['output'], []):
            C_load += cap_factors[fo_gate] * sizes_local[fo_gate]
        if info['output'] in dag.primary_outputs:
            C_load += C_load_fixed_rel * C_unit
        if C_load < TOLERANCE * C_unit : C_load = C_unit
        return p_g + C_load / s_g

    while current_wire is not None and current_wire not in dag.primary_inputs and len(critical_path_gates) < max_path_len:
        driving_gate_name = dag.wire_to_gate.get(current_wire)
        if driving_gate_name is None: break 
        if driving_gate_name in visited_gates_in_path: break # Cycle
        visited_gates_in_path.add(driving_gate_name)
        critical_path_gates.append(driving_gate_name)
        
        gate_info = dag.gates[driving_gate_name]
        # Use pre-calculated sizes (current_sizes) for delay calculation
        gate_delay_val = _get_gate_delay_val(driving_gate_name, current_sizes)

        current_wire_at = arrival_times.get(current_wire, 0.0)
        
        latest_prev_wire = None
        max_prev_at = -float('inf')
        if not gate_info['inputs']: break

        for input_wire in gate_info['inputs']:
            prev_at = arrival_times.get(input_wire, 0.0) 
            if abs((prev_at + gate_delay_val) - current_wire_at) < TOLERANCE * 10: # Wider tolerance for path trace
                if prev_at >= max_prev_at: # Prefer path through latest arriving input
                    max_prev_at = prev_at
                    latest_prev_wire = input_wire
        
        if latest_prev_wire is None: # Fallback if exact match fails due to summed precisions
            for input_wire in gate_info['inputs']:
                prev_at = arrival_times.get(input_wire, 0.0)
                if prev_at > max_prev_at: # Simply take the one with largest AT
                    max_prev_at = prev_at
                    latest_prev_wire = input_wire
        current_wire = latest_prev_wire

    if current_wire in dag.primary_inputs:
        critical_path_gates.append(f"PI:{current_wire}")
    elif len(critical_path_gates) == max_path_len:
        print("Warning: Critical path trace might be truncated (max length reached).")
    
    return critical_path_gates[::-1]


# --- Phase 1: GP Formulation & Solving ---
def setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None):
    if not dag or (not dag.gates and not any(po in dag.primary_inputs for po in dag.primary_outputs)): # No gates and no direct PI->PO
        print("Error: DAG has no gates or PI->PO paths for GP setup.")
        return None, None, None, None, None, None 

    gate_s_vars = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    # Arrival times at output wires of gates. PIs have AT=0.
    # Wires that are POs but also PIs won't need AT variables if no gates.
    at_vars_needed_for_wires = set()
    for g_info in dag.gates.values():
        at_vars_needed_for_wires.add(g_info['output'])
        for inp_w in g_info['inputs']:
            if inp_w not in dag.primary_inputs: # Internal wires fed by other gates need AT vars
                 at_vars_needed_for_wires.add(inp_w)


    arrival_times_vars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in at_vars_needed_for_wires if wire not in dag.primary_inputs}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')

    p_params, cap_factors = {}, {}
    for name, info in dag.gates.items():
        p_params[name] = get_gate_parasitic_delay(info['type'], info['num_inputs'])
        cap_factors[name] = get_gate_input_capacitance_factor(info['type'], info['num_inputs'])

    constraints = []

    for gate_name, gate_info in dag.gates.items():
        s_g = gate_s_vars[gate_name]
        p_g = p_params[gate_name]
        output_wire = gate_info['output']
        # Output AT var for this gate's output wire
        output_at_var = arrival_times_vars.get(output_wire) # Must exist if gate exists
        if output_at_var is None : # Should not happen with current at_vars_needed_for_wires logic
            print(f"CRITICAL ERROR: No AT var for output {output_wire} of gate {gate_name}. Aborting GP setup for this gate.")
            continue


        load_terms = []
        for fanout_gate_name in dag.wire_fanout_gates.get(output_wire, []):
            if fanout_gate_name in gate_s_vars:
                s_fanout = gate_s_vars[fanout_gate_name]
                g_fanout = cap_factors[fanout_gate_name] 
                load_terms.append(g_fanout * s_fanout)
        
        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed_rel * C_unit)
        
        C_load_eff_rel = cp.sum(load_terms) if load_terms else (C_unit * MIN_GATE_SIZE) # Ensure pos if no load
        
        gate_delay_expr = p_g + C_load_eff_rel / s_g

        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs:
                constraints.append(0 + gate_delay_expr <= output_at_var)
            elif input_wire in arrival_times_vars:
                input_at_var = arrival_times_vars[input_wire]
                constraints.append(input_at_var + gate_delay_expr <= output_at_var)
    
    # Circuit Delay Capture
    po_constraints_added = False
    for po_wire in dag.primary_outputs:
        if po_wire in arrival_times_vars: # PO driven by a gate
            constraints.append(arrival_times_vars[po_wire] <= T_max_delay_var)
            po_constraints_added = True
        elif po_wire in dag.primary_inputs: # PO is a PI (direct connection)
            constraints.append(0 <= T_max_delay_var) 
            po_constraints_added = True
    
    if not po_constraints_added and dag.primary_outputs: # No PO constraint e.g. all POs are dangling
        print("Warning: No T_max_delay_var constraints for POs. Max delay might be uncaptured.")
    if not dag.primary_outputs and dag.gates: # No POs, circuit delay is max AT of any gate output
        for output_gate_wire_at_var in arrival_times_vars.values(): #This is broad, better to select only actual gate outputs
            constraints.append(output_gate_wire_at_var <= T_max_delay_var)


    if T_spec_value is not None:
        constraints.append(T_max_delay_var <= T_spec_value)

    for s_g_var in gate_s_vars.values():
        constraints.extend([s_g_var >= MIN_GATE_SIZE, s_g_var <= MAX_GATE_SIZE])

    for pi_wire in dag.primary_inputs:
        pi_load_terms = [cap_factors[g_name] * gate_s_vars[g_name] 
                         for g_name in dag.pi_fanout_gates.get(pi_wire, []) if g_name in gate_s_vars]
        if pi_load_terms:
            constraints.append(cp.sum(pi_load_terms) <= MAX_INPUT_CAP * C_unit)
    
    if not constraints and dag.gates: # If there are gates, there should be constraints
        print("Warning: No GP constraints generated despite gates present.")
        return None, None, None, None, None, None


    return gate_s_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors

def solve_gp_problem_explicit_solver(problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, 
                                     solver_to_use, total_area_var=None, verbose=SOLVER_VERBOSE):
    """ Solves the CVXPY GP problem using the explicitly provided solver. """
    status = "InitError"
    final_delay_cont, solved_area_cont = None, None
    solved_sizes_cont, solved_arrival_times_cont = None, None
    
    print(f"  Invoking CVXPY problem.solve() with solver: {str(solver_to_use)}")
    try:
        problem.solve(gp=True, solver=solver_to_use, verbose=verbose, canon_backend=CANON_BACKEND)
        status = problem.status

        if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            final_delay_cont = T_max_delay_var.value
            if final_delay_cont is None or math.isnan(final_delay_cont):
                print(f"Warning: Solver status {status} but T_max_delay_var.value is problematic ({final_delay_cont}).")
                status = f"{status}_INVALID_DELAY"
                # Fallback for sizes if delay is bad, or return error
                # For now, try to get sizes if possible
            
            # Retrieve and validate sizes
            temp_sizes = {name: var.value for name, var in gate_sizes_vars.items()}
            solved_sizes_cont = {}
            has_invalid_size = False
            for name, s_val in temp_sizes.items():
                if s_val is None or math.isnan(s_val) or s_val < (MIN_GATE_SIZE - TOLERANCE) or s_val > (MAX_GATE_SIZE + TOLERANCE):
                    # print(f"Warning: Gate {name} has problematic size {s_val}. Clamping/defaulting to MIN_SIZE.")
                    solved_sizes_cont[name] = MIN_GATE_SIZE # Default to min size on error
                    has_invalid_size = True
                else:
                    solved_sizes_cont[name] = s_val
            if has_invalid_size: status = f"{status}_INVALID_SIZES_ADJUSTED"


            # Retrieve arrival times
            solved_arrival_times_cont = {pi: 0.0 for pi in dag.primary_inputs} # PIs have AT=0
            for wire_name, at_var in arrival_times_vars.items():
                at_val = at_var.value
                solved_arrival_times_cont[wire_name] = (at_val if at_val is not None and not math.isnan(at_val) else 0.0) # Default to 0

            if total_area_var is not None:
                solved_area_cont = total_area_var.value
                if solved_area_cont is None or math.isnan(solved_area_cont):
                    print(f"Warning: total_area_var.value is problematic ({solved_area_cont}). Recalculating from sizes.")
                    solved_area_cont = sum(s for s in solved_sizes_cont.values() if s is not None) # Recalculate
                    if solved_area_cont is None : status = f"{status}_INVALID_AREA"
            
            # Final check on critical values
            if final_delay_cont is None: # If it was problematic and not recovered
                 return status, None, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont


        else: # Solver status not optimal
            print(f"  Optimization failed, was infeasible, or unbounded. Status: {status}")
            if problem.solution and problem.solution.attr and 'status_message' in problem.solution.attr:
                 print(f"  Solver message: {problem.solution.attr['status_message']}")
            # Return Nones for values if not solved
            return status, None, None, None, None

    except cp.error.SolverError as e:
        print(f"  CVXPY SolverError with {str(solver_to_use)}: {e}")
        print(f"  Ensure '{str(solver_to_use)}' is installed, licensed (e.g. MOSEK), and CVXPY can access it.")
        traceback.print_exc()
        return "SolverError", None, None, None, None
    except Exception as e:
        print(f"  Unexpected error during CVXPY solve with {str(solver_to_use)}: {e}")
        traceback.print_exc()
        return "UnexpectedSolveError", None, None, None, None
        
    return status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont


def solve_gp_for_twall_using_mosek(dag, C_load_fixed_rel):
    print("\n--- Solving for Twall (Minimum Continuous Delay) using MOSEK ---")
    gp_setup = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel)
    if gp_setup is None or gp_setup[0] is None:
        print("Error in GP setup for Twall.")
        return "SetupError", None, None, None, None, None
    gate_s_vars, at_vars, T_max_var, constrs, p_p, cap_f = gp_setup

    if not gate_s_vars and not any(po in dag.primary_inputs for po in dag.primary_outputs): # No gates and no PI->PO path
        print("No gates to optimize for Twall and no direct PI->PO paths. Twall undefined or infinite.")
        return "NoGatesOrPaths", float('inf'), {}, {}, p_p, cap_f
    elif not gate_s_vars: # Only PI->PO paths
        print("No gates to optimize for Twall. Assuming Twall = 0 due to PI->PO paths only.")
        return "NoGates_PIPO_Only", 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_p, cap_f


    objective = cp.Minimize(T_max_var)
    problem = cp.Problem(objective, constrs)
    
    status, delay, _, sizes, ats = solve_gp_problem_explicit_solver(
        problem, gate_s_vars, at_vars, T_max_var, dag, solver_to_use=cp.MOSEK
    )
    return status, delay, sizes, ats, p_p, cap_f

def solve_gp_min_area_using_cbc(dag, C_load_fixed_rel, T_spec):
    print(f"\n--- Solving for Minimum Continuous Area (T_spec = {T_spec:.4f}) using CBC ---")
    gp_setup = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=T_spec)
    if gp_setup is None or gp_setup[0] is None:
        print("Error in GP setup for Min-Area.")
        return "SetupError", None, None, None, None, None, None
    gate_s_vars, at_vars, T_max_var, constrs, p_p, cap_f = gp_setup

    if not gate_s_vars and not any(po in dag.primary_inputs for po in dag.primary_outputs):
        print("No gates for Min-Area and no PI->PO paths. Area 0, Delay undefined/inf.")
        return "NoGatesOrPaths", 0.0, float('inf'), {}, {}, p_p, cap_f
    elif not gate_s_vars: # Only PI->PO paths
        print("No gates for Min-Area. Area 0. Delay 0 (PI->PO paths).")
        # Check if T_spec=0 is met
        delay_check = 0.0 
        if delay_check > T_spec + TOLERANCE :
            print(f"  T_spec ({T_spec:.4f}) not met by PI->PO delay ({delay_check:.4f}) for zero-gate design.")
            return "NoGates_TSpecNotMet", 0.0, delay_check, {}, {pi:0.0 for pi in dag.primary_inputs}, p_p, cap_f
        return "NoGates_PIPO_Only", 0.0, 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_p, cap_f

    allowed_sizes = [i for i in range(1, 65)]
    for s_g_var in gate_s_vars.values():
        constrs.append(cp.FiniteSet(s_g_var, allowed_sizes))
    total_area_var = cp.sum([s_var for s_var in gate_s_vars.values()]) if gate_s_vars else 0
    objective = cp.Minimize(total_area_var)
    problem = cp.Problem(objective, constrs)

    status, delay, area, sizes, ats = solve_gp_problem_explicit_solver(
        problem, gate_s_vars, at_vars, T_max_var, dag, 
        solver_to_use=cp.MOSEK, total_area_var=total_area_var
    )

    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and delay is not None:
        if delay > T_spec * (1 + TOLERANCE*10): # Check violation with some margin
            print(f"Warning: Min-Area solution (via CBC) violates T_spec. Solved Delay: {delay:.4f} > T_spec: {T_spec:.4f}")
            status = f"{status}_TSPEC_VIOLATED_POST_SOLVE"
            
    return status, area, delay, sizes, ats, p_p, cap_f

# --- Main Execution ---
if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Default test file for convenience if no argument provided
        default_test_dir = "." # Assuming ISCAS_Circuits is in the same dir or provide full/relative path
        default_test_file = os.path.join(default_test_dir, "ISCAS_Circuits", "c17.txt")
        if os.path.exists(default_test_file):
            print(f"Usage: python <script_name>.py <path_to_verilog_netlist.v>")
            print(f"No netlist argument provided. Using default test file: {default_test_file}")
            netlist_file = default_test_file
        else:
            print(f"Usage: python <script_name>.py <path_to_verilog_netlist.v>")
            print(f"Error: Default test file '{default_test_file}' not found. Please provide a netlist file as an argument.")
            sys.exit(1)
    else:
        netlist_file = sys.argv[1]

    if not os.path.exists(netlist_file):
        print(f"Error: Netlist file '{netlist_file}' not found.")
        sys.exit(1)

    print(f"Parsing Verilog netlist: {netlist_file}")
    dag = parse_verilog_netlist(netlist_file)
    
    if not dag.gates and not any(po in dag.primary_inputs for po in dag.primary_outputs):
        print("Netlist parsing resulted in no gates and no direct PI->PO connections. Exiting.")
        sys.exit(1)
    print(f"Parsed {len(dag.gates)} gates, {len(dag.primary_inputs)} PIs, {len(dag.primary_outputs)} POs.")

    output_results = {"netlist": netlist_file, "parameters": {
        "P_INV": P_INV, "C_unit": C_unit, "DEFAULT_FIXED_OUTPUT_LOAD": DEFAULT_FIXED_OUTPUT_LOAD,
        "MAX_INPUT_CAP": MAX_INPUT_CAP, "MIN_GATE_SIZE": MIN_GATE_SIZE, "MAX_GATE_SIZE": MAX_GATE_SIZE
    }}

    # 1. Solve for Twall (continuous) using MOSEK
    status_twall, t_wall_cont, sizes_twall_cont, ats_twall_cont, p_params, cap_factors = \
        solve_gp_for_twall_using_mosek(dag, DEFAULT_FIXED_OUTPUT_LOAD)

    output_results["twall_optimization_mosek"] = {
        "status": status_twall, "continuous_delay_twall": t_wall_cont,
        "continuous_sizes_twall": sizes_twall_cont
    }

    if status_twall not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE, "NoGates_PIPO_Only"] or t_wall_cont is None:
        print(f"Error: Failed to solve for Twall using MOSEK. Status: {status_twall}. Exiting.")
        # Write partial results if any
        with open("gate_sizing_results.json", "w") as f: json.dump(output_results, f, indent=2)
        sys.exit(1)
    
    print(f"MOSEK Twall (Continuous): Status = {status_twall}, Delay = {t_wall_cont if t_wall_cont is not None else 'N/A':.4f}")
    if sizes_twall_cont:
        sizes_twall_discrete = discretize_sizes(sizes_twall_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
        delay_twall_discrete, ats_twall_discrete = calculate_circuit_delay_discrete(
            sizes_twall_discrete, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
        area_twall_discrete = sum(sizes_twall_discrete.values()) if sizes_twall_discrete else 0
        print(f"  Discretized from MOSEK Twall: Delay = {delay_twall_discrete:.4f}, Area = {area_twall_discrete:.2f}")
        output_results["twall_optimization_mosek"]["discretized_delay"] = delay_twall_discrete
        output_results["twall_optimization_mosek"]["discretized_area"] = area_twall_discrete
        output_results["twall_optimization_mosek"]["discretized_sizes"] = sizes_twall_discrete
        if delay_twall_discrete < float('inf'):
            crit_path_twall_d = find_critical_path(dag, ats_twall_discrete, sizes_twall_discrete, delay_twall_discrete, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
            print(f"  Critical Path (Discretized Twall): {' -> '.join(crit_path_twall_d)}")
            output_results["twall_optimization_mosek"]["discretized_critical_path"] = crit_path_twall_d


    # 2. Solve for Min Area (continuous) with T_spec = 1.3 * Twall_continuous, using CBC
    T_spec_for_minarea = t_wall_cont * 1.30
    print(f"Target T_spec for Min-Area (CBC) = 1.3 * {t_wall_cont:.4f} = {T_spec_for_minarea:.4f}")
    
    status_minarea, area_minarea_cont, delay_minarea_cont, sizes_minarea_cont, ats_minarea_cont, _, _ = \
        solve_gp_min_area_using_cbc(dag, DEFAULT_FIXED_OUTPUT_LOAD, T_spec_for_minarea)

    output_results["min_area_optimization_cbc"] = {
        "status": status_minarea, "target_t_spec": T_spec_for_minarea,
        "continuous_area_minarea": area_minarea_cont, "continuous_delay_minarea": delay_minarea_cont,
        "continuous_sizes_minarea": sizes_minarea_cont
    }

    if status_minarea not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE, f"{cp.OPTIMAL}_TSPEC_VIOLATED_POST_SOLVE", 
                              f"{cp.OPTIMAL_INACCURATE}_TSPEC_VIOLATED_POST_SOLVE", "NoGates_PIPO_Only"] \
       or area_minarea_cont is None: # Delay can be None if area is 0 for NoGates
        print(f"Warning: Min-Area optimization (CBC) may have failed or had issues. Status: {status_minarea}.")
    else:
        print(f"CBC Min-Area (Continuous): Status = {status_minarea}, Target T_spec = {T_spec_for_minarea:.4f}")
        print(f"  Solved Area = {area_minarea_cont if area_minarea_cont is not None else 'N/A':.2f}, Solved Delay = {delay_minarea_cont if delay_minarea_cont is not None else 'N/A':.4f}")
        if sizes_minarea_cont:
            sizes_minarea_discrete = discretize_sizes(sizes_minarea_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
            delay_minarea_discrete, ats_minarea_discrete = calculate_circuit_delay_discrete(
                sizes_minarea_discrete, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
            area_minarea_discrete = sum(sizes_minarea_discrete.values()) if sizes_minarea_discrete else 0
            print(f"  Discretized from CBC Min-Area: Area = {area_minarea_discrete:.2f}, Delay = {delay_minarea_discrete:.4f}")
            output_results["min_area_optimization_cbc"]["discretized_delay"] = delay_minarea_discrete
            output_results["min_area_optimization_cbc"]["discretized_area"] = area_minarea_discrete
            output_results["min_area_optimization_cbc"]["discretized_sizes"] = sizes_minarea_discrete
            if delay_minarea_discrete < float('inf'):
                crit_path_minarea_d = find_critical_path(dag, ats_minarea_discrete, sizes_minarea_discrete, delay_minarea_discrete, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
                print(f"  Critical Path (Discretized Min-Area): {' -> '.join(crit_path_minarea_d)}")
                output_results["min_area_optimization_cbc"]["discretized_critical_path"] = crit_path_minarea_d

    # Save results to a JSON file
    output_filename = "MIP_gate_sizing_" + netlist_file.split(".")[0] + ".json"
    try:
        with open(output_filename, "w") as f:
            json.dump(output_results, f, indent=2, default=lambda x: str(x) if isinstance(x, (cp. አንዳንድ, np.ndarray)) else x) # Handle CVXPY expressions if any sneak in
        print(f"\nResults saved to {output_filename}")
    except IOError:
        print(f"Error: Could not write results to {output_filename}")
    except TypeError as e:
        print(f"Error: Could not serialize results to JSON: {e}. Dumping to screen instead.")
        print(json.dumps(output_results, indent=2, default=lambda x: str(x) if isinstance(x, (cp. አንዳንድ, np.ndarray)) else x))


    print("\nScript execution finished.")
