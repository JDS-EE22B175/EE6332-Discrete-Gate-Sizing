# -*- coding: utf-8 -*-

"""
EE6332 Project: GP-based Gate Sizing & Discrete Sizing
Phases 1 & 2 Combined
(CVXPY + MOSEK + Discretization + Multi-Move + Branch & Bound + Iterative Heuristic)
"""

import re
from collections import defaultdict, deque
import cvxpy as cp
import numpy as np
import math
import time
import sys
import os
import json # Added for main block example

# --- Constants ---
# Tolerances
TOLERANCE = 1e-3  # Tolerance for floating point comparisons

# Logical Effort Parameters
P_INV = 1.0  # Parasitic delay of a unit inverter

# Technology / Constraint Parameters
C_unit = 1.0  # Reference capacitance unit (e.g., min inverter input cap)
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0  # Fixed load at each Primary Output (relative to C_unit)
MAX_INPUT_CAP = 50.0  # Max allowed capacitance driven by a PI (relative to C_unit)
MIN_GATE_SIZE = 1.0  # Minimum relative size for any gate
MAX_GATE_SIZE = 64.0  # Maximum relative size for any gate

# CVXPY Solver Selection
SOLVER = cp.MOSEK
SOLVER_VERBOSE = False  # Set True for detailed solver logs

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

    gate_pattern = re.compile(
        r'^\s*(\w+)\s+(\w+)\s*\(\s*(.*?)\s*\);',
        re.IGNORECASE | re.MULTILINE
    )
    port_conn_pattern = re.compile(r'\.(\w+)\(([\w\[\]:]+)\)')

    for match in gate_pattern.finditer(content):
        gate_type = match.group(1).lower()
        if gate_type in ['module', 'input', 'output', 'wire', 'endmodule']:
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
            output_wire = None
            input_wires_dict = {} 
            for port_name, wire_name in port_connections:
                if port_name.upper() in ['O', 'Y', 'Q', 'Z']: 
                    output_wire = wire_name
                else: 
                    input_wires_dict[port_name] = wire_name 

            if not output_wire: 
                if port_connections: output_wire = port_connections[0][1] 
                else: continue 
            input_wires = [wn for pn, wn in port_connections if wn != output_wire]

        if gate_type in ['inv', 'buf'] and len(input_wires) != 1:
            if gate_type == 'inv': gate_type = 'inverter' 
            if gate_type == 'buf': gate_type = 'buffer' 
            if len(port_connections) == 2: 
                output_wire = port_connections[0][1]
                input_wires = [port_connections[1][1]]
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
    elif gate_type in ["xor", "xnor"]: return 4.0 * P_INV 
    elif gate_type == "and": return (num_inputs + 1) * P_INV 
    elif gate_type == "or": return (num_inputs + 1) * P_INV  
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
    elif gate_type in ["xor", "xnor"]: return 4.0 
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0 
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0 
    else:
        print(f"Warning: Unknown gate type '{gate_type}' for logical effort. Defaulting to 1.0.")
        return 1.0

def get_gate_input_capacitance_factor(gate_type: str, num_inputs: int) -> float:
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

    if C_load_eff_rel_val < TOLERANCE * C_unit: 
        C_load_eff_rel_val = C_unit 

    gate_delay = p_g + C_load_eff_rel_val / s_g
    return gate_delay

def find_critical_path(dag, arrival_times, current_sizes, circuit_delay, p_params, cap_factors, C_load_fixed_rel):
    """Finds one critical path by backtracking from the PO with max arrival time."""
    critical_path_gates = []
    critical_po_wire = None

    for po_wire in dag.primary_outputs:
        at = arrival_times.get(po_wire, -1.0)
        if abs(at - circuit_delay) < TOLERANCE:
            critical_po_wire = po_wire
            break
    if critical_po_wire is None and dag.primary_outputs: 
        for po_wire in dag.primary_outputs:
            if po_wire in dag.primary_inputs and circuit_delay < TOLERANCE:
                 critical_path_gates.append(f"PI_PO:{po_wire}")
                 return critical_path_gates
        print("Warning: Could not identify critical PO for path tracing.")
        return [] 
    elif not dag.primary_outputs:
        print("Warning: No primary outputs in the design to trace critical path from.")
        return []

    current_wire = critical_po_wire
    visited_gates_in_path = set() 
    max_path_len = len(dag.gates) + len(dag.primary_inputs)

    while current_wire is not None and current_wire not in dag.primary_inputs and len(critical_path_gates) < max_path_len:
        driving_gate_name = dag.wire_to_gate.get(current_wire)
        if driving_gate_name is None: 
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

        if not gate_info['inputs']: 
            break

        for input_wire in gate_info['inputs']:
            prev_at = arrival_times.get(input_wire, 0.0) 
            if abs((prev_at + gate_delay_val) - current_wire_at) < TOLERANCE:
                if prev_at > max_prev_at: 
                    max_prev_at = prev_at
                    latest_prev_wire = input_wire
        
        if latest_prev_wire is None: 
            for input_wire in gate_info['inputs']:
                prev_at = arrival_times.get(input_wire, 0.0)
                if prev_at > max_prev_at:
                    max_prev_at = prev_at
                    latest_prev_wire = input_wire
        
        current_wire = latest_prev_wire

        if current_wire in dag.primary_inputs:
            critical_path_gates.append(f"PI:{current_wire}") 

    return critical_path_gates[::-1] 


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


def topological_sort(dag):
    """ Performs a topological sort of the gates in the DAG. """
    if not dag.gates:
        return [] 

    in_degree = {gate_name: 0 for gate_name in dag.gates}
    for u_gate_name in dag.gates:
        for v_gate_name in dag.graph.get(u_gate_name, []):
            if v_gate_name in dag.gates:  
                if v_gate_name in in_degree:
                    in_degree[v_gate_name] += 1
                else:
                    print(f"Critical Warning (topological_sort): Gate '{v_gate_name}' (fanout of '{u_gate_name}') "
                          f"is in dag.graph but not in the initial in_degree map derived from dag.gates. ")

    queue = deque()
    for gate_name in dag.gates: 
        if in_degree.get(gate_name, -1) == 0: 
            queue.append(gate_name)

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
        print("\nCritical Error in topological_sort: Sort is incomplete.")
        print(f"  - Expected to sort {len(dag.gates)} gates, but only sorted {len(sorted_gates)} gates.")
        missing_gates = set(dag.gates.keys()) - set(sorted_gates)
        print(f"  - Gates not included in the sort: {missing_gates}")
        return None  
    return sorted_gates


def calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    """ Calculates the circuit delay using fixed, discrete gate sizes via static timing analysis. """
    if not discrete_sizes or not dag.gates:
        return 0.0, {}

    sorted_gate_names = topological_sort(dag) 
    if sorted_gate_names is None or len(sorted_gate_names) != len(dag.gates):
        print("Error: Topological sort incomplete in calculate_circuit_delay_discrete.")
        if sorted_gate_names is None:
             return float('inf'), {pi: 0.0 for pi in dag.primary_inputs}

    arrival_times_at_wires = {pi_wire: 0.0 for pi_wire in dag.primary_inputs}
    for current_gate_name in sorted_gate_names:
        gate_info = dag.gates.get(current_gate_name)
        if not gate_info:
            print(f"Warning: Gate {current_gate_name} from topo sort not in dag.gates during discrete delay calc.")
            continue
        
        size_current_gate = discrete_sizes.get(current_gate_name)
        p_effort_current_gate = p_params.get(current_gate_name)
        ge_effort_current_gate = cap_factors.get(current_gate_name) 
        C_in_factor_current_gate = cap_factors.get(current_gate_name)

        if size_current_gate is None or p_effort_current_gate is None or \
           ge_effort_current_gate is None or C_in_factor_current_gate is None:
            print(f"Warning: Missing size or LE/parasitic params for gate {current_gate_name}. Assigning infinite delay.")
            arrival_times_at_wires[gate_info['output']] = float('inf')
            continue

        if size_current_gate <= 0:
            print(f"Warning: Non-positive size for gate {current_gate_name}: {size_current_gate}. Assigning infinite delay.")
            arrival_times_at_wires[gate_info['output']] = float('inf')
            continue
        
        if C_in_factor_current_gate <= 0 : 
            print(f"Warning: Non-positive C_in_factor for gate {current_gate_name}: {C_in_factor_current_gate}. Assigning infinite delay.")
            arrival_times_at_wires[gate_info['output']] = float('inf')
            continue

        Cfan = 0.0
        output_wire_of_current_gate = gate_info['output']
        fanout_gate_instances = dag.wire_fanout_gates.get(output_wire_of_current_gate, [])

        for fanout_gate_name in fanout_gate_instances:
            size_fanout_gate = discrete_sizes.get(fanout_gate_name)
            C_in_factor_fanout_gate = cap_factors.get(fanout_gate_name)
            if size_fanout_gate is not None and C_in_factor_fanout_gate is not None and size_fanout_gate > 0:
                Cfan += C_in_factor_fanout_gate * size_fanout_gate

        if output_wire_of_current_gate in dag.primary_outputs:
            Cfan += C_load_fixed_rel

        if Cfan < TOLERANCE * C_unit: 
            Cfan = C_unit

        current_gate_delay = (ge_effort_current_gate * Cfan) / \
                             (C_in_factor_current_gate * size_current_gate) + \
                             p_effort_current_gate
        
        if math.isinf(current_gate_delay):
             print(f"Warning: Calculated infinite delay for gate {current_gate_name}.")

        max_input_at_val = 0.0
        for input_wire_name in gate_info['inputs']:
            input_wire_at = arrival_times_at_wires.get(input_wire_name, 0.0) 
            max_input_at_val = max(max_input_at_val, input_wire_at)
        
        arrival_times_at_wires[output_wire_of_current_gate] = max_input_at_val + current_gate_delay

    max_circuit_delay = 0.0
    if not dag.primary_outputs and dag.gates: 
        print("Warning: No primary outputs defined. Max circuit delay might be underestimated or based on last gate.")
        if arrival_times_at_wires: 
            gate_output_wires = {dag.gates[g]['output'] for g in dag.gates}
            relevant_ats = [v for k,v in arrival_times_at_wires.items() if k in gate_output_wires]
            if relevant_ats: max_circuit_delay = max(relevant_ats)

    for po_wire_name in dag.primary_outputs:
        po_arrival_time = arrival_times_at_wires.get(po_wire_name)
        if po_arrival_time is None:
            if po_wire_name in dag.primary_inputs:
                po_arrival_time = 0.0 
                arrival_times_at_wires[po_wire_name] = 0.0 
            else:
                print(f"Warning: Primary output {po_wire_name} has no calculated arrival time and is not a PI.")
                po_arrival_time = 0.0 
        max_circuit_delay = max(max_circuit_delay, po_arrival_time)

    if math.isinf(max_circuit_delay):
        print("Warning: Resulting discrete circuit delay is infinite.")
        
    return max_circuit_delay, arrival_times_at_wires


# -----------------------------------------------------------------------------
# Phase 1: GP Formulation Functions
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None):
    """ Sets up common CVXPY elements. Uses relative loads/caps. """
    if not dag or not dag.gates:
        print("Error: DAG or gates missing for GP setup.")
        return None, None, None, None, None, None 

    gate_sizes_vars = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    arrival_times_vars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in dag.wire_nodes if wire not in dag.primary_inputs}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')

    p_params = {}  
    cap_factors = {} 

    for name, info in dag.gates.items():
        gate_type = info['type']; num_inputs = info['num_inputs']
        p_params[name] = get_gate_parasitic_delay(gate_type, num_inputs)
        cap_factors[name] = get_gate_input_capacitance_factor(gate_type, num_inputs)

    constraints = []
    for gate_name, gate_info in dag.gates.items():
        s_g = gate_sizes_vars[gate_name]
        p_g = p_params[gate_name]
        output_wire = gate_info['output']

        if output_wire not in arrival_times_vars: 
            print(f"Warning: Output wire {output_wire} of gate {gate_name} not in arrival_time_vars. Skipping constraints for this gate.")
            continue
        
        output_at_var = arrival_times_vars[output_wire]
        load_terms = []
        for fanout_gate_name in dag.wire_fanout_gates.get(output_wire, []):
            if fanout_gate_name in gate_sizes_vars: 
                s_fanout = gate_sizes_vars[fanout_gate_name]
                g_fanout = cap_factors[fanout_gate_name] 
                load_terms.append(g_fanout * s_fanout)

        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed_rel * C_unit) 

        C_load_eff_rel = cp.sum(load_terms) if load_terms else C_unit
        gate_delay_expr = p_g + C_load_eff_rel / s_g

        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs:
                constraints.append(0 + gate_delay_expr <= output_at_var)
            elif input_wire in arrival_times_vars:
                input_at_var = arrival_times_vars[input_wire]
                constraints.append(input_at_var + gate_delay_expr <= output_at_var)
            else:
                print(f"Warning: Input wire {input_wire} for gate {gate_name} is not a PI and not in arrival_time_vars. Constraint might be missed.")

    po_constraints_added = False
    for po_wire in dag.primary_outputs:
        if po_wire in arrival_times_vars: 
            constraints.append(arrival_times_vars[po_wire] <= T_max_delay_var)
            po_constraints_added = True
        elif po_wire in dag.primary_inputs: 
            constraints.append(0 <= T_max_delay_var) 
            po_constraints_added = True

    if not po_constraints_added and dag.primary_outputs:
        print("Warning: No constraints added for primary outputs to T_max_delay_var. T_max_delay_var might be unconstrained if all POs are PIs.")

    if T_spec_value is not None:
        constraints.append(T_max_delay_var <= T_spec_value)

    for s_g_var in gate_sizes_vars.values():
        constraints.append(s_g_var >= MIN_GATE_SIZE)
        constraints.append(s_g_var <= MAX_GATE_SIZE)

    for pi_wire in dag.primary_inputs:
        pi_load_terms = []
        for gate_inst_name in dag.pi_fanout_gates.get(pi_wire, []):
            if gate_inst_name in gate_sizes_vars: 
                s_inst = gate_sizes_vars[gate_inst_name]
                g_inst = cap_factors[gate_inst_name]
                pi_load_terms.append(g_inst * s_inst)

        if pi_load_terms:
            total_pi_cap_rel = cp.sum(pi_load_terms)
            constraints.append(total_pi_cap_rel <= MAX_INPUT_CAP * C_unit) 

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
            if any(s is None or math.isnan(s) or s < (MIN_GATE_SIZE - TOLERANCE) for s in temp_sizes.values()): 
                status = f"{status}_INVALID_SIZES"
                solved_sizes_cont = {k: (v if v is not None and not math.isnan(v) and v >= (MIN_GATE_SIZE - TOLERANCE) else MIN_GATE_SIZE) for k,v in temp_sizes.items()}
            else:
                solved_sizes_cont = temp_sizes

            solved_arrival_times_cont = {pi: 0.0 for pi in dag.primary_inputs}
            for wire, var in arrival_times_vars.items():
                val = var.value
                solved_arrival_times_cont[wire] = (val if val is not None and not math.isnan(val) else 0.0) 

            if any(math.isnan(at) for at in solved_arrival_times_cont.values()): 
                status = f"{status}_NAN_ATS" 

            if total_area_var is not None:
                solved_area_cont = total_area_var.value
                if solved_area_cont is None or math.isnan(solved_area_cont):
                    solved_area_cont = sum(s for s in solved_sizes_cont.values() if s is not None and not math.isnan(s)) 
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
        return "UnexpectedSolveError", None, None, None, None

def solve_gp_for_twall(dag, C_load_fixed_rel, verbose_solver=False):
    """ Solves for T_wall (minimum delay) using GP. """
    print("\n--- Phase 1: Solving for T_wall (Minimum Delay) ---")
    result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel)
    if result is None or result[0] is None : 
        print("Error in GP setup for T_wall.")
        return "SetupError", None, None, None, None, None
    gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors = result

    if not gate_sizes_vars: 
        print("No gates to optimize for T_wall. Circuit delay is likely 0 or determined by PI->PO paths.")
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
        return "NoGates", 0.0, 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, cap_factors

    area_terms = [s_var for s_var in gate_sizes_vars.values()] 
    total_area_var = cp.sum(area_terms)
    objective = cp.Minimize(total_area_var)
    problem = cp.Problem(objective, constraints)

    print(f"Solving for Min Area using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND})...")
    status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, total_area_var=total_area_var, verbose=verbose_solver
    )

    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay_cont is not None:
        if final_delay_cont > T_spec_value * (1 + TOLERANCE * 10): 
            status = f"{status}_TSPEC_VIOLATED_POST_SOLVE" 
    return status, solved_area_cont, final_delay_cont, solved_sizes_cont, solved_arrival_times_cont, p_params, cap_factors


# -----------------------------------------------------------------------------
# Phase 2: Discrete Gate Sizing
# -----------------------------------------------------------------------------

def calculate_required_times(arrival_times, circuit_delay, dag, discrete_sizes, p_params, cap_factors, C_load_fixed_rel):
    """Calculates required times by traversing backward from POs."""
    required_times = {}
    for po_wire in dag.primary_outputs:
        required_times[po_wire] = circuit_delay 

    sorted_gate_names = topological_sort(dag) 
    if sorted_gate_names is None or len(sorted_gate_names) != len(dag.gates): # check for None from topo sort
        print("Error: Topological sort incomplete in calculate_required_times. Slacks may be incorrect.")
        # If sort failed, return empty or partially filled RTs
        return required_times


    for gate_name in reversed(sorted_gate_names): 
        gate_info = dag.gates.get(gate_name)
        if not gate_info: continue

        output_wire = gate_info['output']
        rt_output = required_times.get(output_wire, circuit_delay if output_wire in dag.primary_outputs else float('inf'))

        gate_delay_val = calculate_gate_delay(gate_name, discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        if math.isinf(gate_delay_val): 
            for input_wire in gate_info['inputs']:
                required_times[input_wire] = -float('inf') 
            continue

        rt_inputs = rt_output - gate_delay_val
        for input_wire in gate_info['inputs']:
            required_times[input_wire] = min(required_times.get(input_wire, float('inf')), rt_inputs)
    return required_times

def calculate_slacks(arrival_times, required_times, dag):
    """Calculates slacks for all gate *output* pins and PI pins."""
    slacks = {} 
    for pi_wire in dag.primary_inputs:
        slacks[f"PI:{pi_wire}"] = required_times.get(pi_wire, float('inf')) - 0.0 

    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        at = arrival_times.get(output_wire)
        rt = required_times.get(output_wire)
        if at is not None and rt is not None:
            slacks[gate_name] = rt - at
        else:
            print(f"Warning: Missing AT or RT for gate {gate_name} output {output_wire}. AT={at}, RT={rt}")
            slacks[gate_name] = -float('inf') 
    return slacks


def calculate_circuit_delay_slacks_and_ats_rts(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=None):
    """ Calculates circuit delay, slacks, arrival times, and required times. """
    circuit_delay, arrival_times = calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)

    if math.isinf(circuit_delay):
        required_times = {wire: (-float('inf') if wire not in dag.primary_inputs else 0) for wire in dag.wire_nodes}
        slacks = {gate: -float('inf') for gate in dag.gates}
        slacks.update({f"PI:{pi}": -float('inf') for pi in dag.primary_inputs})
        return circuit_delay, slacks, arrival_times, required_times

    effective_target_delay = T_target if T_target is not None else circuit_delay
    required_times = calculate_required_times(arrival_times, effective_target_delay, dag, discrete_sizes, p_params, cap_factors, C_load_fixed_rel)
    slacks = calculate_slacks(arrival_times, required_times, dag)
    return circuit_delay, slacks, arrival_times, required_times


def multi_move_gate_sizing(dag, p_params, cap_factors, C_load_fixed_rel,
                           initial_discrete_sizes, T_spec, gate_size_variants,
                           max_iterations=20):
    """ Implements a robust iterative improvement (Multi-Move style) heuristic for discrete gate sizing. """
    print(f"\n--- Phase 2: Corrected Multi-Move Discrete Sizing (T_spec = {T_spec:.4f}) ---")
    print(f"Gate size variants: Min={min(gate_size_variants)}, Max={max(gate_size_variants)}")

    if not dag.gates:
        return initial_discrete_sizes

    current_sizes = initial_discrete_sizes.copy()
    sorted_gate_variants = sorted(gate_size_variants)

    best_solution_meeting_tspec = {
        "area": float('inf'), "delay": float('inf'), "sizes": None
    }
    best_effort_solution = {
        "delay": float('inf'), "area": float('inf'), "sizes": None
    }

    for iteration in range(max_iterations):
        print(f"Multi-Move Iteration {iteration + 1}/{max_iterations}")
        made_change_in_iter = False

        current_delay, current_slacks, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
            current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec
        )
        current_area = sum(current_sizes.values())

        if current_delay <= T_spec:
            if current_area < best_solution_meeting_tspec["area"]:
                best_solution_meeting_tspec.update({
                    "area": current_area, "delay": current_delay, "sizes": current_sizes.copy()
                })
                print(f"  > New best solution meeting T_spec: Area = {current_area:.2f}, Delay = {current_delay:.4f}")
        
        if current_delay < best_effort_solution["delay"]:
             best_effort_solution.update({
                "delay": current_delay, "area": current_area, "sizes": current_sizes.copy()
            })

        is_violating_tspec = current_delay > T_spec
        if is_violating_tspec:
            print(f"  Mode: Fix Timing (Current Delay = {current_delay:.4f})")
        else:
            print(f"  Mode: Reduce Area (Current Area = {current_area:.2f})")
        
        sorted_gate_names = sorted(
            dag.gates.keys(), key=lambda g: current_slacks.get(g, float('inf'))
        )

        for gate_name in sorted_gate_names:
            original_size = current_sizes[gate_name]
            best_move = {"new_size": original_size, "delay": current_delay, "area": current_area}

            for new_size in sorted_gate_variants:
                if new_size == original_size:
                    continue
                current_sizes[gate_name] = new_size
                eval_delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                    current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec
                )
                eval_area = current_area - original_size + new_size
                is_candidate_better = False
                if is_violating_tspec:
                    if eval_delay < best_move["delay"]:
                        is_candidate_better = True
                    elif eval_delay == best_move["delay"] and eval_area < best_move["area"]:
                        is_candidate_better = True
                else:
                    if eval_delay <= T_spec:
                        if eval_area < best_move["area"]:
                            is_candidate_better = True
                        elif eval_area == best_move["area"] and eval_delay < best_move["delay"]:
                            is_candidate_better = True
                
                if is_candidate_better:
                    best_move.update({"new_size": new_size, "delay": eval_delay, "area": eval_area})
            current_sizes[gate_name] = original_size
            
            if best_move["new_size"] != original_size:
                new_gate_size = best_move["new_size"]
                current_sizes[gate_name] = new_gate_size
                current_delay = best_move["delay"] 
                current_area = best_move["area"]
                is_violating_tspec = current_delay > T_spec 
                made_change_in_iter = True

        if not made_change_in_iter:
            print(f"Multi-Move converged in iteration {iteration + 1}.")
            break
        if iteration == max_iterations - 1:
            print("Multi-Move reached max iterations.")

    final_delay_after_iter, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts( # Renamed to avoid conflict
        current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec
    )
    final_area_after_iter = sum(current_sizes.values()) # Renamed
    if final_delay_after_iter <= T_spec:
        if final_area_after_iter < best_solution_meeting_tspec["area"]:
            best_solution_meeting_tspec.update({"area": final_area_after_iter, "delay": final_delay_after_iter, "sizes": current_sizes.copy()})
    if final_delay_after_iter < best_effort_solution["delay"]:
        best_effort_solution.update({"delay": final_delay_after_iter, "area": final_area_after_iter, "sizes": current_sizes.copy()})

    if best_solution_meeting_tspec["sizes"] is not None:
        print(f"Multi-Move Final: Returning best solution that meets T_spec.")
        final_sizes_mm = best_solution_meeting_tspec["sizes"] # Renamed
        final_delay_mm = best_solution_meeting_tspec["delay"] # Renamed
        final_area_mm = best_solution_meeting_tspec["area"] # Renamed
        print(f"Multi-Move Final Result: Delay = {final_delay_mm:.4f}, Area = {final_area_mm:.2f} (T_spec met)")
        return final_sizes_mm
    else:
        print(f"Multi-Move Warning: No solution met T_spec. Returning best-effort (lowest delay) solution.")
        final_sizes_mm = best_effort_solution["sizes"] # Renamed
        final_delay_mm = best_effort_solution["delay"] # Renamed
        final_area_mm = best_effort_solution["area"] # Renamed
        print(f"Multi-Move Final Result: Delay = {final_delay_mm:.4f}, Area = {final_area_mm:.2f} (T_spec NOT met)")
        return final_sizes_mm


def calculate_area(sizes_dict):
    """Calculates total area from a dictionary of gate sizes."""
    if not sizes_dict: return 0.0
    return sum(s for s in sizes_dict.values() if s is not None and not math.isnan(s))


def branch_and_bound_gate_sizing(dag, p_params, cap_factors, C_load_fixed_rel,
                                 initial_sizes, T_spec, gate_size_variants, time_limit_seconds=1800):
    """ Implements an optimized Branch and Bound for gate sizing to minimize area under T_spec. """
    print(f"\n--- Phase 2: Optimized Branch & Bound Discrete Sizing (T_spec = {T_spec:.4f}) ---")
    start_time = time.time()

    gate_names_ordered = topological_sort(dag)
    if not gate_names_ordered or len(gate_names_ordered) != len(dag.gates):
        print("Error: Topological sort failed or incomplete. Aborting B&B.")
        return initial_sizes.copy() if initial_sizes else {}

    n_gates = len(gate_names_ordered)
    if n_gates == 0:
        return {}

    if not gate_size_variants:
        print("Error: gate_size_variants list cannot be empty. Aborting B&B.")
        return initial_sizes.copy() if initial_sizes else {}
        
    sorted_gate_size_variants = sorted(gate_size_variants)
    min_gate_size_variant = sorted_gate_size_variants[0]
    max_gate_size_fastest = sorted_gate_size_variants[-1]

    print(f"Gate size variants: Min={min_gate_size_variant}, Max={max_gate_size_fastest}, Count={len(gate_size_variants)}")

    best_solution_sizes = None
    min_known_area = float('inf')
    
    # Check initial_sizes (could be from MultiMove or other heuristic)
    if initial_sizes:
        initial_delay_check, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
            initial_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec)
        
        if initial_delay_check <= T_spec:
            min_known_area = calculate_area(initial_sizes)
            best_solution_sizes = initial_sizes.copy()
            print(f"B&B: Using initial solution as upper bound. Area = {min_known_area:.2f}, Delay = {initial_delay_check:.4f}")
        else:
            print(f"B&B: Initial solution (Delay={initial_delay_check:.4f}) does NOT meet T_spec. Seeking a valid solution.")
    else: # No initial solution provided or it's empty
        print("B&B: No valid initial solution provided. Starting search.")


    stack = [(0, {})] 
    nodes_explored = 0

    while stack:
        if time.time() - start_time > time_limit_seconds:
            print(f"B&B: Time limit ({time_limit_seconds}s) reached. Explored {nodes_explored} nodes.")
            break
        
        nodes_explored += 1
        current_idx, current_assignment = stack.pop()

        current_partial_area = calculate_area(current_assignment)
        optimistic_total_area = current_partial_area + (n_gates - current_idx) * min_gate_size_variant # Use variant min
        if optimistic_total_area >= min_known_area:
            continue

        if current_idx < n_gates: 
            optimistic_sizes_for_delay = current_assignment.copy()
            for i in range(current_idx, n_gates):
                gate_name = gate_names_ordered[i]
                optimistic_sizes_for_delay[gate_name] = max_gate_size_fastest
            
            optimistic_delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                optimistic_sizes_for_delay, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec
            )
            if optimistic_delay > T_spec + TOLERANCE: # Add tolerance for pruning
                continue

        if current_idx == n_gates:
            final_delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                current_assignment, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec)

            if final_delay <= T_spec + TOLERANCE: # Add tolerance for acceptance
                if current_partial_area < min_known_area: # Check area again, strictly less
                    min_known_area = current_partial_area
                    best_solution_sizes = current_assignment.copy()
                    print(f"B&B: Found new best solution! Area = {min_known_area:.2f}, Delay = {final_delay:.4f} (Explored {nodes_explored} nodes)")
            continue

        gate_to_assign = gate_names_ordered[current_idx]
        for size_variant in sorted_gate_size_variants:
            new_assignment = current_assignment.copy()
            new_assignment[gate_to_assign] = size_variant
            stack.append((current_idx + 1, new_assignment))

    if best_solution_sizes:
        final_delay_bnb, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
            best_solution_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec)
        print(f"B&B Final: Best solution found. Area = {min_known_area:.2f}, Delay = {final_delay_bnb:.4f}")
        return best_solution_sizes
    else:
        print("B&B: No solution found meeting T_spec (or within time limit). Returning initial sizes as fallback.")
        return initial_sizes.copy() if initial_sizes else {}


# --- Functions for the new discrete sizing heuristic (adapted from phase 2.py) ---
def calculate_slacks_phase2_style(dag, arrival_times, T_spec):
    """Calculate slack for each gate's output node, phase2.py style."""
    slacks = {}
    if not dag.gates or not arrival_times: # Basic check
        return slacks
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        # Ensure arrival_times contains the output_wire, default to T_spec if not (implies not reached or error)
        # A large positive slack if AT is very small or 0, negative if AT > T_spec.
        slacks[gate_name] = T_spec - arrival_times.get(output_wire, T_spec + 1.0) # Default to make slack negative if AT missing
    return slacks

def iterative_discrete_sizing_phase2_style(dag, initial_sizes, p_params, cap_factors, 
                                           C_load_fixed_rel, T_spec, 
                                           min_gate_size_const, max_gate_size_const):
    """
    Iterative discrete gate sizing heuristic adapted from phase 2.py.
    Uses existing STA and topological sort from projPhase2v0.py.
    """
    print(f"\n--- Applying Iterative Discrete Sizing (Phase 2 Style) ---")
    print(f"Target T_spec: {T_spec:.4f}, Min/Max Sizes: {min_gate_size_const}/{max_gate_size_const}")

    if not dag.gates or not initial_sizes:
        print("Warning: No gates or initial_sizes for iterative discrete sizing.")
        return initial_sizes.copy() if initial_sizes else {}, 0.0, 0.0

    # Initialize discrete sizes with rounded continuous solution (or provided discrete)
    # Ensure sizes are within the global min/max constraints
    discrete_sizes = {
        g: max(min_gate_size_const, min(max_gate_size_const, round(s)))
        for g, s in initial_sizes.items()
    }

    # Perform initial STA using projPhase2v0.py's function
    # calculate_circuit_delay_discrete returns (circuit_delay, arrival_times)
    current_delay, arrival_times = calculate_circuit_delay_discrete(
        discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel
    )
    initial_area = calculate_area(discrete_sizes)
    print(f"Iterative Heuristic Initial State: Delay = {current_delay:.4f}, Area = {initial_area:.2f}")


    # Iterative improvement loop
    MAX_HEURISTIC_ITERATIONS = 20 # Prevent infinite loops
    for iteration in range(MAX_HEURISTIC_ITERATIONS):
        made_change_in_iter = False
        
        # Calculate slacks using the phase2.py style
        slacks = calculate_slacks_phase2_style(dag, arrival_times, T_spec)

        # Sort gates by slack (most negative first for critical, then by current size for tie-breaking)
        # Gates with more negative slack are more critical.
        # For positive slack, we might want to reduce larger gates first.
        sorted_gates = sorted(
            slacks.keys(),
            key=lambda gname: (slacks.get(gname, 0), -discrete_sizes.get(gname, 0)) 
        )
        
        print(f"Iterative Heuristic Iteration {iteration + 1}/{MAX_HEURISTIC_ITERATIONS}. Current Delay: {current_delay:.4f}, Area: {calculate_area(discrete_sizes):.2f}")

        for gate_name in sorted_gates:
            current_gate_size = discrete_sizes[gate_name]
            gate_slack = slacks.get(gate_name, 0)

            original_gate_size = current_gate_size # For reverting if move is bad

            if gate_slack < -TOLERANCE:  # Negative slack: try to upsize
                new_gate_size = min(current_gate_size + 1, max_gate_size_const)
                if new_gate_size == current_gate_size: # Already at max size
                    continue

                # Tentatively apply size increase
                discrete_sizes[gate_name] = new_gate_size
                new_delay, new_arrival_times = calculate_circuit_delay_discrete(
                    discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel
                )

                # Accept if it improves overall delay or helps meet T_spec without worsening too much
                # This simple heuristic prioritizes fixing negative slack.
                if new_delay < current_delay or (new_delay <= T_spec and current_delay > T_spec) : # Improvement or met T_spec
                    # print(f"  Upsized {gate_name} from {original_gate_size} to {new_gate_size}. OldDelay={current_delay:.2f}, NewDelay={new_delay:.2f}")
                    arrival_times = new_arrival_times
                    current_delay = new_delay
                    made_change_in_iter = True
                else:
                    discrete_sizes[gate_name] = original_gate_size  # Revert

            elif gate_slack > TOLERANCE:  # Positive slack: try to downsize for area
                new_gate_size = max(current_gate_size - 1, min_gate_size_const)
                if new_gate_size == current_gate_size: # Already at min size
                    continue

                # Tentatively apply size decrease
                discrete_sizes[gate_name] = new_gate_size
                new_delay, new_arrival_times = calculate_circuit_delay_discrete(
                    discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel
                )

                # Accept if T_spec is still met
                if new_delay <= T_spec + TOLERANCE: # Allow slight violation for area recovery
                    # print(f"  Downsized {gate_name} from {original_gate_size} to {new_gate_size}. OldDelay={current_delay:.2f}, NewDelay={new_delay:.2f}")
                    arrival_times = new_arrival_times
                    current_delay = new_delay
                    made_change_in_iter = True
                else:
                    discrete_sizes[gate_name] = original_gate_size  # Revert
        
        if not made_change_in_iter:
            print(f"Iterative Heuristic converged in iteration {iteration + 1}.")
            break
        if iteration == MAX_HEURISTIC_ITERATIONS -1:
            print("Iterative Heuristic reached max iterations.")


    final_area = calculate_area(discrete_sizes)
    # Final STA for accurate delay
    final_delay_heuristic, _ = calculate_circuit_delay_discrete(
        discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel
    )
    print(f"Iterative Heuristic Final Result: Delay = {final_delay_heuristic:.4f}, Area = {final_area:.2f}")
    if final_delay_heuristic > T_spec : print(f"  (T_spec {T_spec:.4f} NOT met by this heuristic)")
    else: print(f"  (T_spec {T_spec:.4f} met by this heuristic)")

    return discrete_sizes, final_area, final_delay_heuristic

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python your_script_name.py <path_to_verilog_netlist.v>")
        # Fallback to a default test file if no argument is provided
        test_file_dir = "ISCAS_Circuits"
        test_file_name = "c17.txt" # Example file
        netlist_file = os.path.join(test_file_dir, test_file_name)
        print(f"No netlist provided, using default: {netlist_file}")
        if not os.path.exists(netlist_file):
            # Create dummy directory and file for testing if it doesn't exist
            print(f"Default netlist {netlist_file} not found. Please provide a valid netlist.")
            # Example c17 content for a truly self-contained run if needed:
            # module c17 ( N1, N2, N3, N6, N7, N22, N23 );
            #   input N1, N2, N3, N6, N7;
            #   output N22, N23;
            #   wire N10, N11, N16, N19;
            #   NAND2 G1 (N10, N1, N3);
            #   NAND2 G2 (N11, N3, N6);
            #   NAND2 G3 (N16, N2, N11);
            #   NAND2 G4 (N19, N11, N7);
            #   NAND2 G5 (N22, N10, N16);
            #   NAND2 G6 (N23, N16, N19);
            # endmodule
            # For now, exit if default is not found and not provided
            sys.exit(1)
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

    status_twall, t_wall_continuous, sizes_twall_cont, ats_twall_cont, p_params, cap_factors = solve_gp_for_twall(dag, DEFAULT_FIXED_OUTPUT_LOAD, verbose_solver=SOLVER_VERBOSE)

    if status_twall not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] or t_wall_continuous is None:
        print(f"Error: Failed to solve for T_wall. Status: {status_twall}. Exiting.")
        sys.exit(1)
    print(f"GP T_wall (Continuous): Status = {status_twall}, Delay = {t_wall_continuous:.4f}")

    sizes_twall_discrete = discretize_sizes(sizes_twall_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
    delay_twall_discrete, ats_twall_discrete = calculate_circuit_delay_discrete(
        sizes_twall_discrete, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD
    )
    area_twall_discrete = calculate_area(sizes_twall_discrete)
    print(f"GP T_wall (Discrete): Delay = {delay_twall_discrete:.4f}, Area = {area_twall_discrete:.2f}")
    
    crit_path_twall = find_critical_path(dag, ats_twall_discrete, sizes_twall_discrete, delay_twall_discrete, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
    print(f"GP T_wall (Discrete) Critical Path: {' -> '.join(crit_path_twall)}")

    # Example of writing sizes to a file (optional)
    # with open("Sizes_File.txt", "w") as f:
    #     f.write("Continuous Sizes (T_wall):\n")
    #     f.write(json.dumps(sizes_twall_cont) + "\n")
    #     f.write("\nDiscrete Sizes (T_wall):\n")
    #     f.write(json.dumps(sizes_twall_discrete) + "\n")

    T_spec_gp = t_wall_continuous * 1.30 
    print(f"Using T_spec = {T_spec_gp:.4f} for GP MinArea optimization.")

    status_minarea, area_minarea_cont, delay_minarea_cont, sizes_minarea_cont, ats_minarea_cont, _, _ = \
        solve_gp_for_min_area(dag, DEFAULT_FIXED_OUTPUT_LOAD, T_spec_gp, verbose_solver=SOLVER_VERBOSE)

    initial_sizes_for_phase2 = None
    T_spec_phase2 = T_spec_gp 

    if status_minarea not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE, f"{cp.OPTIMAL}_TSPEC_VIOLATED_POST_SOLVE", f"{cp.OPTIMAL_INACCURATE}_TSPEC_VIOLATED_POST_SOLVE"] or area_minarea_cont is None :
        print(f"Warning: GP MinArea optimization issue. Status: {status_minarea}. Proceeding with T_wall solution for Phase 2.")
        initial_sizes_for_phase2 = sizes_twall_discrete.copy()
    else:
        print(f"GP MinArea (Continuous): Status = {status_minarea}, Area = {area_minarea_cont:.2f}, Delay = {delay_minarea_cont:.4f}")
        sizes_minarea_discrete = discretize_sizes(sizes_minarea_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
        delay_minarea_discrete, ats_minarea_discrete = calculate_circuit_delay_discrete(
            sizes_minarea_discrete, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD
        )
        area_minarea_discrete = calculate_area(sizes_minarea_discrete)
        print(f"GP MinArea (Discrete): Area = {area_minarea_discrete:.2f}, Delay = {delay_minarea_discrete:.4f}")
        crit_path_minarea = find_critical_path(dag, ats_minarea_discrete, sizes_minarea_discrete, delay_minarea_discrete, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
        print(f"GP MinArea (Discrete) Critical Path: {' -> '.join(crit_path_minarea)}")
        initial_sizes_for_phase2 = sizes_minarea_discrete.copy()
        if delay_minarea_discrete > T_spec_gp * 1.01: 
            print(f"Warning: Discretized GP MinArea solution (Delay={delay_minarea_discrete:.4f}) violates original T_spec ({T_spec_gp:.4f}).")

    gate_size_variants_list = list(range(int(MIN_GATE_SIZE), int(MAX_GATE_SIZE) + 1))

    if 'p_params' not in locals() or 'cap_factors' not in locals():
        print("Error: p_params or cap_factors not defined before Phase 2. This indicates an issue in Phase 1 T_wall solve.")
        sys.exit(1)
        
    delay_check_init_p2, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(initial_sizes_for_phase2, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_phase2)
    area_check_init_p2 = calculate_area(initial_sizes_for_phase2)
    print(f"Initial solution for Phase 2 (MultiMove input): Delay={delay_check_init_p2:.4f}, Area={area_check_init_p2:.2f} (Targeting T_spec={T_spec_phase2:.4f})")

    sizes_multimove = multi_move_gate_sizing(
        dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD,
        initial_sizes_for_phase2, T_spec_phase2, gate_size_variants_list,
        max_iterations=20 
    )
    delay_multimove, slacks_mm, ats_mm, rts_mm = calculate_circuit_delay_slacks_and_ats_rts(
        sizes_multimove, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_phase2
    )
    area_multimove = calculate_area(sizes_multimove)
    print(f"Multi-Move Result: Delay = {delay_multimove:.4f}, Area = {area_multimove:.2f}")
    if delay_multimove > T_spec_phase2 : print(f"  (T_spec {T_spec_phase2:.4f} NOT met by Multi-Move)")
    else: print(f"  (T_spec {T_spec_phase2:.4f} met by Multi-Move)")
    crit_path_mm = find_critical_path(dag, ats_mm, sizes_multimove, delay_multimove, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
    print(f"Multi-Move Critical Path: {' -> '.join(crit_path_mm)}")

    # --- Branch & Bound Configuration ---
    run_branch_and_bound = True 
    bnb_time_limit_seconds = 600 # 10 minutes for B&B
    # Limit B&B to smaller circuits to manage runtime, e.g., 30 gates. Adjust as needed.
    # For very large circuits, B&B might still be too slow even with a time limit.
    bnb_gate_count_limit = 30 
    
    final_sizes_before_phase2_heuristic = sizes_multimove.copy() # Default to MultiMove result

    if run_branch_and_bound and len(dag.gates) <= bnb_gate_count_limit:
        print(f"\nAttempting Branch & Bound (time limit: {bnb_time_limit_seconds}s, gate count: {len(dag.gates)} <= {bnb_gate_count_limit})...")
        initial_sizes_for_bnb = sizes_multimove.copy() # Start B&B from MultiMove result
        
        sizes_bnb = branch_and_bound_gate_sizing(
            dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD,
            initial_sizes_for_bnb, T_spec_phase2, gate_size_variants_list,
            time_limit_seconds=bnb_time_limit_seconds
        )
        if sizes_bnb: # Check if B&B returned a valid solution
            delay_bnb, slacks_bnb, ats_bnb, rts_bnb = calculate_circuit_delay_slacks_and_ats_rts(
                sizes_bnb, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_phase2
            )
            area_bnb = calculate_area(sizes_bnb)
            print(f"Branch & Bound Result: Delay = {delay_bnb:.4f}, Area = {area_bnb:.2f}")
            if delay_bnb > T_spec_phase2 : print(f"  (T_spec {T_spec_phase2:.4f} NOT met by B&B)")
            else: print(f"  (T_spec {T_spec_phase2:.4f} met by B&B)")
            crit_path_bnb = find_critical_path(dag, ats_bnb, sizes_bnb, delay_bnb, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
            print(f"Branch & Bound Critical Path: {' -> '.join(crit_path_bnb)}")
            final_sizes_before_phase2_heuristic = sizes_bnb # Use B&B result
        else:
            print("Branch & Bound did not find a better solution or timed out with no solution; using MultiMove result for next step.")
            # final_sizes_before_phase2_heuristic remains sizes_multimove
    else:
        if run_branch_and_bound: # Only print skip message if it was intended to run
            print(f"\nSkipping Branch & Bound (gate count {len(dag.gates)} > {bnb_gate_count_limit} or run_branch_and_bound is False).")
        print("Using Multi-Move result as input for the iterative discrete sizing heuristic.")
        # final_sizes_before_phase2_heuristic is already sizes_multimove

    # --- Apply the iterative discrete sizing heuristic from phase 2.py ---
    if final_sizes_before_phase2_heuristic:
        print(f"\n--- Applying Iterative Discrete Sizing Heuristic (adapted from phase 2.py code) ---")
        # Use T_spec_phase2, which was derived from GP T_wall * 1.3
        # Or, if a tighter T_spec is desired and known to be achievable:
        # T_spec_for_heuristic = min(T_spec_phase2, delay_multimove if delay_multimove <= T_spec_phase2 else T_spec_phase2)
        T_spec_for_heuristic = T_spec_phase2

        sizes_iter_heuristic, area_iter_heuristic, delay_iter_heuristic = \
            iterative_discrete_sizing_phase2_style(
                dag, final_sizes_before_phase2_heuristic, p_params, cap_factors,
                DEFAULT_FIXED_OUTPUT_LOAD, T_spec_for_heuristic,
                MIN_GATE_SIZE, MAX_GATE_SIZE
            )
        # Further analysis of sizes_iter_heuristic if needed
        if sizes_iter_heuristic:
            crit_path_iter_heuristic, ats_iter_heuristic, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                sizes_iter_heuristic, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_for_heuristic
            )
            # Note: calculate_circuit_delay_slacks_and_ats_rts returns delay as first param, so re-get it
            delay_iter_heuristic_check = crit_path_iter_heuristic # This is actually the delay from this function
            
            # To get the critical path string, we need arrival times from the STA run by the heuristic or a fresh one
            # The heuristic itself does STAs, but let's run one more for critical path display
            _, ats_for_crit_path_display = calculate_circuit_delay_discrete(
                sizes_iter_heuristic, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD
            )
            crit_path_str_iter_heuristic = find_critical_path(dag, ats_for_crit_path_display, sizes_iter_heuristic, delay_iter_heuristic_check, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
            print(f"Iterative Heuristic Critical Path: {' -> '.join(crit_path_str_iter_heuristic)}")

    else:
        print("\nNo valid initial sizes available for the iterative discrete sizing heuristic.")


    print("\n--- Summary of Results ---")
    print(f"GP T_wall (Discrete):                   Delay = {delay_twall_discrete:<7.4f}, Area = {area_twall_discrete:<7.2f}")
    if 'area_minarea_discrete' in locals(): # Check if GP MinArea ran successfully
        print(f"GP MinArea (Discrete, T_spec={T_spec_gp:.2f}):   Delay = {delay_minarea_discrete:<7.4f}, Area = {area_minarea_discrete:<7.2f}")
    print(f"Multi-Move (T_spec={T_spec_phase2:.2f}):         Delay = {delay_multimove:<7.4f}, Area = {area_multimove:<7.2f}")
    if run_branch_and_bound and len(dag.gates) <= bnb_gate_count_limit and 'area_bnb' in locals():
        print(f"Branch & Bound (T_spec={T_spec_phase2:.2f}):   Delay = {delay_bnb:<7.4f}, Area = {area_bnb:<7.2f}")
    if 'area_iter_heuristic' in locals() and final_sizes_before_phase2_heuristic : # Check if iterative heuristic ran
        print(f"Iterative Heuristic (T_spec={T_spec_for_heuristic:.2f}): Delay = {delay_iter_heuristic:<7.4f}, Area = {area_iter_heuristic:<7.2f}")


    print("\nScript finished.")

