# -*- coding: utf-8 -*-

"""
EE6332 Project: Discrete Gate Sizing using T_wall (from GP) to set T_spec for Branch & Bound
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
TOLERANCE = 1e-3  # Tolerance for floating point comparisons

# Logical Effort Parameters
P_INV = 1.0  # Parasitic delay of a unit inverter

# Technology / Constraint Parameters
C_unit = 3.0  # Reference capacitance unit (e.g., min inverter input cap)
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0  # Fixed load at each Primary Output (relative to C_unit)
MAX_INPUT_CAP = 50.0  # Max allowed capacitance driven by a PI (relative to C_unit)
MIN_GATE_SIZE = 1.0  # Minimum relative size for any gate
MAX_GATE_SIZE = 64.0  # Maximum relative size for any gate

# CVXPY Solver Selection
SOLVER = cp.MOSEK
SOLVER_VERBOSE = False
CANON_BACKEND = cp.SCIPY_CANON_BACKEND

# -----------------------------------------------------------------------------
# File Output Function
# -----------------------------------------------------------------------------
def save_gate_sizes_to_file(gate_sizes_dict, filename):
    """Saves a dictionary of gate sizes to a text file."""
    try:
        with open(filename, 'w') as f:
            f.write("GateName: Size\n")
            f.write("--------------\n")
            for gate_name, size in sorted(gate_sizes_dict.items()):
                f.write(f"{gate_name}: {size}\n")
        print(f"Successfully saved gate sizes to {filename}")
    except IOError as e:
        print(f"Error: Could not write to file {filename}. Reason: {e}")
    except Exception as e:
        print(f"An unexpected error occurred while saving gate sizes: {e}")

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
            elif inp_wire in self.primary_inputs:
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
        if gate_type in ['module', 'input', 'output', 'wire', 'endmodule', 'assign', 'always', 'initial', 'begin', 'end', 'if', 'else', 'case', 'parameter', 'localparam']:
            continue
        inst_name = match.group(2)
        ports_str = match.group(3).replace('\n', '').strip()
        port_connections = port_conn_pattern.findall(ports_str) 
        if not port_connections: 
            ports_list = [p.strip() for p in ports_str.split(',') if p.strip()]
            if not ports_list: continue
            output_wire = ports_list[0] 
            input_wires = ports_list[1:]  
        else: 
            output_wire = None; input_wires_dict = {}
            for port_name, wire_name in port_connections:
                if port_name.upper() in ['O', 'Y', 'Q', 'Z']: output_wire = wire_name
                else: input_wires_dict[port_name] = wire_name 
            if not output_wire:
                if port_connections: output_wire = port_connections[0][1] 
                else: continue
            input_wires = [wn for pn, wn in port_connections if wn != output_wire] 
        actual_ports_list_for_invbuf = [p.strip() for p in ports_str.split(',') if p.strip()]
        if gate_type in ['inv', 'buf', 'inverter', 'buffer'] and len(input_wires) != 1:
            if len(actual_ports_list_for_invbuf) == 2:
                 output_wire = actual_ports_list_for_invbuf[0]
                 input_wires = [actual_ports_list_for_invbuf[1]]
            else:
                print(f"Warning: {gate_type} {inst_name} has {len(input_wires)} inputs (expected 1) from ports '{ports_str}'. Skipping.")
                continue
        dag.add_gate(gate_type, inst_name, output_wire, input_wires)
    dag.wire_nodes.update(dag.primary_inputs); dag.wire_nodes.update(dag.primary_outputs)
    if not dag.gates: print("Warning: No gates parsed.")
    return dag

# -----------------------------------------------------------------------------
# Gate Delay and Capacitance Models
# -----------------------------------------------------------------------------
def get_gate_parasitic_delay(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf", "inverter", "buffer"]: return 1.0 * P_INV
    elif gate_type.startswith("nand"): return num_inputs * P_INV
    elif gate_type.startswith("nor"): return num_inputs * P_INV
    elif gate_type.startswith("xor") or gate_type.startswith("xnor"): return 4.0 * P_INV
    elif gate_type.startswith("and"): return (num_inputs + 1) * P_INV
    elif gate_type.startswith("or"): return (num_inputs + 1) * P_INV
    else: return 1.0 * P_INV

def get_gate_logical_effort(gate_type: str, num_inputs: int) -> float:
    gate_type = gate_type.lower()
    if num_inputs <= 0 and gate_type not in ["inv", "buf", "inverter", "buffer"]: return 1.0
    if gate_type in ["inv", "buf", "inverter", "buffer"]: return 1.0
    elif gate_type.startswith("nand"): return (num_inputs + 2.0) / 3.0
    elif gate_type.startswith("nor"): return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type.startswith("xor") or gate_type.startswith("xnor"): return 4.0
    elif gate_type.startswith("and"): return ((num_inputs + 2.0) / 3.0) * 1.0
    elif gate_type.startswith("or"): return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0
    else: return 1.0

def get_gate_input_capacitance_factor(gate_type: str, num_inputs: int) -> float:
    return get_gate_logical_effort(gate_type, num_inputs)

# -----------------------------------------------------------------------------
# Helper Functions (Analysis & Discretization)
# -----------------------------------------------------------------------------
def calculate_gate_delay(gate_name, current_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    gate_info = dag.gates.get(gate_name)
    if not gate_info: return float('inf')
    s_g = current_sizes.get(gate_name); p_g = p_params.get(gate_name)
    if s_g is None or p_g is None or s_g <= 0: return float('inf')
    C_load_eff_rel_val = 0.0
    for fanout_gate_name in dag.wire_fanout_gates.get(gate_info['output'], []):
        s_fanout = current_sizes.get(fanout_gate_name); g_fanout_factor = cap_factors.get(fanout_gate_name)
        if s_fanout and g_fanout_factor and s_fanout > 0: C_load_eff_rel_val += g_fanout_factor * s_fanout
    if gate_info['output'] in dag.primary_outputs: C_load_eff_rel_val += C_load_fixed_rel
    if C_load_eff_rel_val < TOLERANCE * C_unit: C_load_eff_rel_val = C_unit
    return p_g + C_load_eff_rel_val / s_g

def find_critical_path(dag, arrival_times, current_sizes, circuit_delay, p_params, cap_factors, C_load_fixed_rel):
    critical_path_gates = []; critical_po_wire = None
    path_tolerance = TOLERANCE * max(1.0, circuit_delay) if circuit_delay > TOLERANCE else TOLERANCE
    for po_wire in dag.primary_outputs:
        if abs(arrival_times.get(po_wire, -1.0) - circuit_delay) < path_tolerance:
            critical_po_wire = po_wire; break
    if not critical_po_wire:
        if dag.primary_outputs: # Fallback for direct PI to PO if delay is near zero
             for po in dag.primary_outputs:
                  if po in dag.primary_inputs and circuit_delay < TOLERANCE:
                       return [f"PI_PO:{po}"]
        return [] # Cannot determine critical PO

    current_wire = critical_po_wire; visited_gates_in_path = set()
    max_path_len = len(dag.gates) + len(dag.primary_inputs)
    while current_wire not in dag.primary_inputs and len(critical_path_gates) < max_path_len:
        driving_gate = dag.wire_to_gate.get(current_wire)
        if not driving_gate or driving_gate in visited_gates_in_path: break
        visited_gates_in_path.add(driving_gate); critical_path_gates.append(driving_gate)
        gate_delay = calculate_gate_delay(driving_gate, current_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        current_at = arrival_times.get(current_wire, 0.0); latest_prev_wire = None; max_prev_at = -float('inf')
        for in_wire in dag.gates[driving_gate]['inputs']:
            prev_at = arrival_times.get(in_wire, 0.0)
            if abs((prev_at + gate_delay) - current_at) < path_tolerance:
                if prev_at >= max_prev_at - path_tolerance: max_prev_at = prev_at; latest_prev_wire = in_wire
        if not latest_prev_wire: # Fallback if no exact match
            for in_wire in dag.gates[driving_gate]['inputs']:
                prev_at = arrival_times.get(in_wire, 0.0)
                if prev_at > max_prev_at: max_prev_at = prev_at; latest_prev_wire = in_wire
        current_wire = latest_prev_wire
        if not current_wire : break # Could not determine next step
        if current_wire in dag.primary_inputs: critical_path_gates.append(f"PI:{current_wire}")
    return critical_path_gates[::-1]

def discretize_sizes(continuous_sizes, min_size, max_size):
    if not continuous_sizes: return {}
    return {name: max(min_size, min(max_size, round(val))) if val is not None and not math.isnan(val) else round(min_size)
            for name, val in continuous_sizes.items()}

def topological_sort(dag):
    in_degree = {name: 0 for name in dag.gates}
    for u in dag.gates:
        for v in dag.graph.get(u, []):
            if v in dag.gates: in_degree[v] += 1
    queue = deque([name for name, degree in in_degree.items() if degree == 0])
    sorted_gates = []
    while queue:
        u = queue.popleft(); sorted_gates.append(u)
        for v in dag.graph.get(u, []):
            if v in in_degree:
                in_degree[v] -= 1
                if in_degree[v] == 0: queue.append(v)
    if len(sorted_gates) != len(dag.gates) and dag.gates:
        print("Warning: Topological sort incomplete.")
    return sorted_gates

def calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    if not discrete_sizes and dag.gates: return float('inf'), {} # If sizes are empty but gates exist
    if not dag.gates: return 0.0, {} # No gates, no delay
    
    sorted_gate_names = topological_sort(dag)
    arrival_times = {pi: 0.0 for pi in dag.primary_inputs}
    for gate_name in sorted_gate_names:
        gate_info = dag.gates.get(gate_name);
        if not gate_info: continue
        max_input_at = 0.0
        for input_wire in gate_info['inputs']:
            input_at = arrival_times.get(input_wire, 0.0); max_input_at = max(max_input_at, input_at)
        gate_delay_val = calculate_gate_delay(gate_name, discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        if math.isinf(gate_delay_val): arrival_times[gate_info['output']] = float('inf'); continue
        arrival_times[gate_info['output']] = max_input_at + gate_delay_val
    max_circuit_delay = 0.0
    for po_wire in dag.primary_outputs:
        po_at = arrival_times.get(po_wire)
        if po_at is None: po_at = 0.0 if po_wire in dag.primary_inputs else float('inf') # Unconnected PO implies problem
        max_circuit_delay = max(max_circuit_delay, po_at)
    return max_circuit_delay, arrival_times

# -----------------------------------------------------------------------------
# GP Formulation and Solving (for T_wall calculation)
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None):
    if not dag or not dag.gates: return None, None, None, None, None, None
    gate_sizes_vars = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    arrival_times_vars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in dag.wire_nodes if wire not in dag.primary_inputs}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')
    p_params_gp = {}; cap_factors_gp = {} # Use local dicts to avoid conflict if global ones exist
    for name, info in dag.gates.items():
        gate_type = info['type']; num_inputs = info['num_inputs']
        p_params_gp[name] = get_gate_parasitic_delay(gate_type, num_inputs)
        cap_factors_gp[name] = get_gate_input_capacitance_factor(gate_type, num_inputs)
    constraints = []
    for gate_name, gate_info in dag.gates.items():
        s_g = gate_sizes_vars[gate_name]; p_g_val = p_params_gp[gate_name]; output_wire = gate_info['output']
        if output_wire not in arrival_times_vars: continue
        output_at_var = arrival_times_vars[output_wire]; load_terms = []
        for fanout_gate_name in dag.wire_fanout_gates.get(output_wire, []):
            if fanout_gate_name in gate_sizes_vars:
                s_fanout = gate_sizes_vars[fanout_gate_name]; g_fanout = cap_factors_gp[fanout_gate_name]
                load_terms.append(g_fanout * s_fanout)
        if output_wire in dag.primary_outputs: load_terms.append(C_load_fixed_rel * C_unit)
        C_load_eff_rel = cp.sum(load_terms) if load_terms else C_unit
        gate_delay_expr = p_g_val + C_load_eff_rel / s_g # Corrected to use p_g_val
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs: constraints.append(0 + gate_delay_expr <= output_at_var)
            elif input_wire in arrival_times_vars: constraints.append(arrival_times_vars[input_wire] + gate_delay_expr <= output_at_var)
    for po_wire in dag.primary_outputs:
        if po_wire in arrival_times_vars: constraints.append(arrival_times_vars[po_wire] <= T_max_delay_var)
        elif po_wire in dag.primary_inputs: constraints.append(0 <= T_max_delay_var)
    if T_spec_value is not None: constraints.append(T_max_delay_var <= T_spec_value)
    for s_g_var in gate_sizes_vars.values(): constraints.extend([s_g_var >= MIN_GATE_SIZE, s_g_var <= MAX_GATE_SIZE])
    for pi_wire in dag.primary_inputs:
        pi_load_terms = []
        for gate_inst_name in dag.pi_fanout_gates.get(pi_wire, []):
            if gate_inst_name in gate_sizes_vars:
                s_inst = gate_sizes_vars[gate_inst_name]; g_inst = cap_factors_gp[gate_inst_name]
                pi_load_terms.append(g_inst * s_inst)
        if pi_load_terms: constraints.append(cp.sum(pi_load_terms) <= MAX_INPUT_CAP * C_unit)
    return gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params_gp, cap_factors_gp


def solve_gp_problem(problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, total_area_var=None, verbose=False):
    status = "Solver Error"
    try:
        problem.solve(gp=True, solver=SOLVER, verbose=verbose, canon_backend=CANON_BACKEND)
        status = problem.status
        if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            final_delay_cont = T_max_delay_var.value
            if final_delay_cont is None or math.isnan(final_delay_cont): return f"{status}_INVALID_DELAY", None, None, None, None
            temp_sizes = {name: var.value for name, var in gate_sizes_vars.items()}
            solved_sizes_cont = {k: (v if v is not None and not math.isnan(v) and v >= (MIN_GATE_SIZE - TOLERANCE) else MIN_GATE_SIZE) for k,v in temp_sizes.items()}
            solved_arrival_times_cont = {pi: 0.0 for pi in dag.primary_inputs}
            for wire, var_at in arrival_times_vars.items(): 
                val = var_at.value
                solved_arrival_times_cont[wire] = (val if val is not None and not math.isnan(val) else 0.0)
            solved_area_cont = None
            if total_area_var is not None:
                solved_area_cont = total_area_var.value
                if solved_area_cont is None or math.isnan(solved_area_cont):
                    solved_area_cont = sum(s for s in solved_sizes_cont.values() if s is not None and not math.isnan(s))
            return status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont
        else: return status, None, None, None, None
    except cp.error.SolverError as e: print(f"SolverError: {e}"); return "SolverError", None, None, None, None
    except Exception as e: print(f"UnexpectedSolveError: {e}"); return "UnexpectedSolveError", None, None, None, None

def solve_gp_for_twall(dag, C_load_fixed_rel, verbose_solver=False):
    """ Solves for T_wall (minimum delay) using GP. Returns p_params and cap_factors from this GP setup. """
    result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel)
    if result is None or result[0] is None : return "SetupError", None, None, None, None, None
    gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params_gp, cap_factors_gp = result
    if not gate_sizes_vars: return "NoGates", 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params_gp, cap_factors_gp
    objective = cp.Minimize(T_max_delay_var); problem = cp.Problem(objective, constraints)
    status, final_delay_cont, _, solved_sizes_cont, solved_arrival_times_cont = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, verbose=verbose_solver)
    # Return the p_params and cap_factors derived during this specific GP setup
    return status, final_delay_cont, solved_sizes_cont, solved_arrival_times_cont, p_params_gp, cap_factors_gp

# -----------------------------------------------------------------------------
# Phase 2: Discrete Gate Sizing Supporting Functions
# -----------------------------------------------------------------------------
def calculate_required_times(arrival_times, circuit_delay, dag, discrete_sizes, p_params, cap_factors, C_load_fixed_rel):
    required_times = {po_wire: circuit_delay for po_wire in dag.primary_outputs}
    for wire in dag.wire_nodes:
        if wire not in required_times: required_times[wire] = float('inf')
    sorted_gate_names = topological_sort(dag)
    for gate_name in reversed(sorted_gate_names):
        gate_info = dag.gates.get(gate_name);
        if not gate_info: continue
        output_wire = gate_info['output']
        rt_output = required_times.get(output_wire, float('inf')) 
        gate_delay_val = calculate_gate_delay(gate_name, discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        if math.isinf(gate_delay_val):
            for input_wire in gate_info['inputs']: required_times[input_wire] = -float('inf')
            continue
        rt_inputs = rt_output - gate_delay_val
        for input_wire in gate_info['inputs']:
            current_rt_for_input = required_times.get(input_wire, float('inf'))
            required_times[input_wire] = min(current_rt_for_input, rt_inputs)
    return required_times

def calculate_slacks(arrival_times, required_times, dag):
    slacks = {}
    for pi_wire in dag.primary_inputs:
        slacks[f"PI:{pi_wire}"] = required_times.get(pi_wire, float('inf')) - 0.0
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        at = arrival_times.get(output_wire); rt = required_times.get(output_wire)
        if at is not None and rt is not None and not math.isinf(at) and not math.isinf(rt):
            slacks[gate_name] = rt - at
        else: slacks[gate_name] = -float('inf') 
    return slacks

def calculate_circuit_delay_slacks_and_ats_rts(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=None):
    circuit_delay, arrival_times = calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
    if math.isinf(circuit_delay):
        required_times = {wire: (-float('inf') if wire not in dag.primary_inputs else 0) for wire in dag.wire_nodes}
        slacks = {gate: -float('inf') for gate in dag.gates}; slacks.update({f"PI:{pi}": -float('inf') for pi in dag.primary_inputs})
        return circuit_delay, slacks, arrival_times, required_times
    effective_target_delay = T_target if T_target is not None and not math.isinf(T_target) else circuit_delay
    required_times = calculate_required_times(arrival_times, effective_target_delay, dag, discrete_sizes, p_params, cap_factors, C_load_fixed_rel)
    slacks = calculate_slacks(arrival_times, required_times, dag)
    return circuit_delay, slacks, arrival_times, required_times

def calculate_area(sizes_dict): 
    if not sizes_dict: return 0.0
    return sum(sizes_dict.values())

# -----------------------------------------------------------------------------
# Branch & Bound Function
# -----------------------------------------------------------------------------
def branch_and_bound_gate_sizing(dag, p_params, cap_factors, C_load_fixed_rel,
                                 initial_sizes_for_bnb_ref, 
                                 T_spec, gate_size_variants, time_limit_seconds=300):
    print(f"\n--- Branch & Bound Discrete Sizing (T_spec = {T_spec:.4f}) ---")
    print(f"Gate size variants: Min={min(gate_size_variants)}, Max={max(gate_size_variants)}")
    start_time = time.time()
    gate_names_ordered = topological_sort(dag)
    if len(gate_names_ordered) != len(dag.gates) and dag.gates:
        print("Error: Topological sort incomplete for B&B. Aborting B&B.")
        return initial_sizes_for_bnb_ref 
    n_gates = len(gate_names_ordered)
    if n_gates == 0: return {} 
    initial_delay_check, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
        initial_sizes_for_bnb_ref, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec
    )
    best_solution_sizes = None 
    min_known_area = float('inf') 
    if initial_delay_check <= T_spec * (1 + TOLERANCE):
        min_known_area = calculate_area(initial_sizes_for_bnb_ref)
        best_solution_sizes = initial_sizes_for_bnb_ref.copy() 
        print(f"B&B: Initial reference solution meets T_spec. Area = {min_known_area:.2f}, Delay = {initial_delay_check:.4f}")
    else:
        print(f"B&B: Initial reference solution (Delay={initial_delay_check:.4f}) does NOT meet T_spec ({T_spec:.4f}). Seeking solution.")
    stack = [(0, {})] 
    nodes_explored = 0
    while stack:
        if time.time() - start_time > time_limit_seconds:
            print(f"B&B: Time limit ({time_limit_seconds}s) reached. Explored {nodes_explored} nodes.")
            break
        nodes_explored += 1
        if nodes_explored % 50000 == 0: 
            print(f"B&B: Explored {nodes_explored} nodes... Min area (T_spec compliant) so far: {min_known_area if best_solution_sizes else 'inf'}")
        current_idx, current_assignment = stack.pop()
        current_partial_area = calculate_area(current_assignment)
        optimistic_total_area = current_partial_area + (n_gates - current_idx) * min(gate_size_variants)
        if optimistic_total_area >= min_known_area: continue 
        if current_idx == n_gates: 
            delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                current_assignment, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec
            )
            area = current_partial_area 
            if delay <= T_spec * (1 + TOLERANCE): 
                if area < min_known_area: 
                    min_known_area = area; best_solution_sizes = current_assignment.copy() 
                    print(f"B&B: Found new best solution meeting T_spec! Area = {area:.2f}, Delay = {delay:.4f} (Explored {nodes_explored} nodes)")
                elif abs(area - min_known_area) < TOLERANCE: 
                    if best_solution_sizes: 
                        delay_of_current_best_tspec,_,_,_ = calculate_circuit_delay_slacks_and_ats_rts(best_solution_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
                        if delay < delay_of_current_best_tspec: 
                            best_solution_sizes = current_assignment.copy() 
                            print(f"B&B: Found solution with same best area but better delay. Area = {area:.2f}, Delay = {delay:.4f}")
            continue 
        gate_to_assign = gate_names_ordered[current_idx]
        for size_variant in sorted(gate_size_variants): 
            new_assignment = current_assignment.copy() 
            new_assignment[gate_to_assign] = size_variant
            stack.append((current_idx + 1, new_assignment)) 
    if best_solution_sizes: 
        final_delay_bnb, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(best_solution_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        if final_delay_bnb <= T_spec * (1 + TOLERANCE):
            print(f"B&B Final: Best solution found meeting T_spec: Area = {min_known_area:.2f}, Delay = {final_delay_bnb:.4f}")
            return best_solution_sizes 
        else:
            print(f"B&B WARNING: Recorded 'best_solution_sizes' (Delay={final_delay_bnb:.4f}) does not actually meet T_spec ({T_spec:.4f}) on final check.")
            return initial_sizes_for_bnb_ref 
    else: 
        print(f"B&B: No solution found meeting T_spec ({T_spec:.4f}) within search (or time limit).")
        return initial_sizes_for_bnb_ref

# -----------------------------------------------------------------------------
# Main Execution (GP T_wall for T_spec, then Branch & Bound)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python your_script_name.py <path_to_verilog_netlist.v>")
        sys.exit(1)
    else:
        netlist_file = sys.argv[1]

    if not os.path.exists(netlist_file):
        print(f"Error: Netlist file '{netlist_file}' not found.")
        sys.exit(1)

    print(f"\nParsing Verilog netlist: {netlist_file}")
    dag = parse_verilog_netlist(netlist_file)
    if not dag.gates:
        print("No gates parsed from the netlist. Exiting.")
        sys.exit(1)
    print(f"Parsed {len(dag.gates)} gates, {len(dag.primary_inputs)} PIs, {len(dag.primary_outputs)} POs.")

    # --- Calculate T_wall using GP to inform T_spec for B&B ---
    print("\n--- Calculating T_wall using Geometric Programming ---")
    status_twall, t_wall_continuous, sizes_twall_cont, ats_twall_cont, p_params_from_gp, cap_factors_from_gp = \
        solve_gp_for_twall(dag, DEFAULT_FIXED_OUTPUT_LOAD, verbose_solver=SOLVER_VERBOSE)

    if status_twall not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] or t_wall_continuous is None:
        print(f"Error: Failed to solve for T_wall using GP. Status: {status_twall}.")
        print("Cannot proceed to Branch & Bound without a T_wall based T_spec. Exiting.")
        sys.exit(1)
    
    print(f"GP T_wall (Continuous): Status = {status_twall}, Delay = {t_wall_continuous:.4f}")
    if not sizes_twall_cont: # Should not happen if status is optimal and delay is valid
        print("Error: GP T_wall solve succeeded but returned no sizes. Exiting.")
        sys.exit(1)
        
    sizes_twall_discrete = discretize_sizes(sizes_twall_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
    delay_twall_discrete, _ = calculate_circuit_delay_discrete(
        sizes_twall_discrete, dag, p_params_from_gp, cap_factors_from_gp, DEFAULT_FIXED_OUTPUT_LOAD
    )
    area_twall_discrete = sum(sizes_twall_discrete.values())
    print(f"GP T_wall (Discrete): Delay = {delay_twall_discrete:.4f}, Area = {area_twall_discrete:.2f}")

    # Use the p_params and cap_factors obtained from the successful T_wall GP solve
    p_params = p_params_from_gp
    cap_factors = cap_factors_from_gp

    # --- Define T_spec for Branch & Bound based on T_wall ---
    T_SPEC_FOR_BNB = t_wall_continuous * 1.30 
    
    print(f"\nTarget T_spec for Branch & Bound (based on T_wall): {T_SPEC_FOR_BNB:.4f}")
    if T_SPEC_FOR_BNB <= 0:
        print(f"Critical Warning: T_SPEC_FOR_BNB is {T_SPEC_FOR_BNB:.4f}, which is non-positive. B&B will likely fail or produce meaningless results.")
        print("Adjusting T_SPEC_FOR_BNB to a small positive value as a last resort.")
        T_SPEC_FOR_BNB = max(TOLERANCE, t_wall_continuous if t_wall_continuous > 0 else 1.0) # Ensure positive
        print(f"Adjusted T_SPEC_FOR_BNB to: {T_SPEC_FOR_BNB:.4f}")


    # --- Prepare for Branch & Bound ---
    # B&B will start its search from scratch but can use an initial solution (e.g., all min sizes)
    # for its internal pruning if that solution meets the T_spec.
    initial_sizes_for_bnb_ref = {name: MIN_GATE_SIZE for name in dag.gates} 
    gate_size_variants_list = list(range(int(MIN_GATE_SIZE), int(MAX_GATE_SIZE) + 1))

    print(f"\n--- Running Branch & Bound Discrete Sizing (T_spec from GP T_wall) ---")
    time_limit_for_bnb_seconds = 1800 
    if (18 * len(dag.gates) < 1800): time_limit_for_bnb_seconds = time_limit_for_bnb_seconds

    sizes_bnb = branch_and_bound_gate_sizing(
        dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD,
        initial_sizes_for_bnb_ref, # Pass the all-min-size as a reference for B&B's initial check
        T_SPEC_FOR_BNB, gate_size_variants_list,
        time_limit_seconds=time_limit_for_bnb_seconds
    )
    
    # Evaluate the solution returned by B&B
    delay_bnb, slacks_bnb, ats_bnb, rts_bnb = calculate_circuit_delay_slacks_and_ats_rts(
        sizes_bnb, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_SPEC_FOR_BNB
    )
    area_bnb = sum(sizes_bnb.values())

    # Output results from B&B
    base_netlist_name = os.path.splitext(os.path.basename(netlist_file))[0]
    bnb_output_filename = f"{base_netlist_name}_gpbnb_sizes.txt" # Indicate GP T_wall + B&B
    if sizes_bnb or not dag.gates: 
        save_gate_sizes_to_file(sizes_bnb, bnb_output_filename)
    else:
        print(f"Warning: No gate sizes returned from Branch & Bound to save to {bnb_output_filename}.")

    print("\n--- Branch & Bound (with T_spec from GP T_wall) Summary ---")
    print(f"GP T_wall used for T_spec base: {t_wall_continuous:.4f}")
    print(f"Target T_spec for B&B: {T_SPEC_FOR_BNB:.4f}")
    
    bnb_met_tspec = delay_bnb <= T_SPEC_FOR_BNB * (1 + TOLERANCE)
    bnb_meets_tspec_str = "Met" if bnb_met_tspec else "NOT Met"
    
    print(f"Branch & Bound Result: Delay = {delay_bnb:<7.4f}, Area = {area_bnb:<7.2f} (T_spec {bnb_meets_tspec_str})")
    print(f"Output gate sizes saved to: {bnb_output_filename}")

    if not bnb_met_tspec:
        print(f"  NOTE: Branch & Bound did not find a solution meeting the target T_spec of {T_SPEC_FOR_BNB:.4f} (achieved delay: {delay_bnb:.4f}).")
        # Check if the returned solution is the same as the initial all-min-size one
        is_returned_initial = True
        if len(sizes_bnb) == len(initial_sizes_for_bnb_ref):
            for gate in sizes_bnb:
                if sizes_bnb.get(gate) != initial_sizes_for_bnb_ref.get(gate):
                    is_returned_initial = False; break
        else: is_returned_initial = False
            
        if is_returned_initial:
             print("  The returned solution is the same as the initial all-min-size configuration passed as reference to B&B.")
        else:
             print("  The returned solution is the best found within the B&B search (possibly limited by time, or T_spec was infeasible).")
    
    crit_path_bnb = find_critical_path(dag, ats_bnb, sizes_bnb, delay_bnb, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
    if crit_path_bnb:
        print(f"B&B Critical Path: {' -> '.join(crit_path_bnb)}")
    else:
        print("B&B: Could not determine critical path for the final solution.")

    print("\nScript finished.")

