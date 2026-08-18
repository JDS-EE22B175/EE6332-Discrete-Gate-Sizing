# -*- coding: utf-8 -*-
"""

EE6332 Project: GP-based Gate Sizing & Discrete Sizing
Phases 1 & 2 Combined
(CVXPY + MOSEK + Discretization + Multi-Move + Branch & Bound)
MODIFIED TO USE GP FOR TIMING EVALUATION IN DISCRETE SIZING.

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
            if gate_type in ['inv', 'buf', 'inverter', 'buffer'] and len(input_wires) != 1:
                if gate_type == 'inv': gate_type = 'inverter'
                if gate_type == 'buf': gate_type = 'buffer'
                if len(port_connections) == 2:
                    potential_output = None
                    potential_input = None
                    for pn, wn in port_connections:
                        if pn.upper() in ['O','Y','Q','Z']: potential_output = wn
                        else: potential_input = wn
                    
                    if potential_output and potential_input:
                        output_wire = potential_output
                        input_wires = [potential_input]
                    else: # fallback if port names are not O/Y/Q/Z or typical input names
                        print(f"Warning: Ambiguous ports for {gate_type} {inst_name} with {len(port_connections)} named ports. Assuming order if two ports.")
                        if len(port_connections) == 2: # A common case might be .A(in), .Z(out)
                             # Try to see if one is output-like and other input-like from the parsed port_connections
                             # This part might need more sophisticated library knowledge
                             # For now, if one is 'O'/'Y'/'Q'/'Z' and other isn't, use that.
                             # If both or neither are, then it's truly ambiguous without order or better names.
                            pass # Handled by the general output_wire and input_wires extraction if one is O/Y/Q/Z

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
    """ Calculates the numerical delay of a single gate using specified sizes (STA helper). """
    gate_info = dag.gates.get(gate_name)
    if not gate_info: return float('inf')
    output_wire = gate_info['output']
    s_g = current_sizes.get(gate_name)
    p_g = p_params.get(gate_name)
    if s_g is None or p_g is None or s_g <= 0: return float('inf')

    C_load_eff_rel_val = 0.0
    fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gate_names:
        s_fanout = current_sizes.get(fanout_gate_name)
        g_fanout_factor = cap_factors.get(fanout_gate_name)
        if s_fanout is not None and g_fanout_factor is not None and s_fanout > 0:
            C_load_eff_rel_val += g_fanout_factor * s_fanout
    if output_wire in dag.primary_outputs:
        C_load_eff_rel_val += C_load_fixed_rel
    if C_load_eff_rel_val < TOLERANCE * C_unit: C_load_eff_rel_val = C_unit
    return p_g + C_load_eff_rel_val / s_g

def find_critical_path(dag, arrival_times, current_sizes, circuit_delay, p_params, cap_factors, C_load_fixed_rel):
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
        # Fallback: find PO with max AT if exact match failed
        max_at_po = -1.0
        for po_w in dag.primary_outputs:
            at_po = arrival_times.get(po_w, -1.0)
            if at_po > max_at_po:
                max_at_po = at_po
                critical_po_wire = po_w
        if critical_po_wire is None: return []


    elif not dag.primary_outputs: return []

    current_wire = critical_po_wire
    visited_gates_in_path = set()
    max_path_len = len(dag.gates) + len(dag.primary_inputs)
    while current_wire is not None and current_wire not in dag.primary_inputs and len(critical_path_gates) < max_path_len:
        driving_gate_name = dag.wire_to_gate.get(current_wire)
        if driving_gate_name is None or driving_gate_name in visited_gates_in_path: break
        visited_gates_in_path.add(driving_gate_name)
        critical_path_gates.append(driving_gate_name)
        gate_info = dag.gates[driving_gate_name]
        # Use analytical gate delay for path tracing, consistent with how RTs are calculated
        gate_delay_val = calculate_gate_delay(driving_gate_name, current_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        current_wire_at = arrival_times.get(current_wire, 0.0)
        latest_prev_wire = None
        max_prev_at = -float('inf')
        if not gate_info['inputs']: break
        for input_wire in gate_info['inputs']:
            prev_at = arrival_times.get(input_wire, 0.0)
            if abs((prev_at + gate_delay_val) - current_wire_at) < TOLERANCE * 10: # Looser tolerance for path trace
                if prev_at > max_prev_at:
                    max_prev_at = prev_at
                    latest_prev_wire = input_wire
        if latest_prev_wire is None: # Fallback if precise match fails
            for input_wire in gate_info['inputs']:
                prev_at = arrival_times.get(input_wire,0.0)
                if prev_at > max_prev_at:
                    max_prev_at = prev_at
                    latest_prev_wire = input_wire
        current_wire = latest_prev_wire
    if current_wire in dag.primary_inputs:
        critical_path_gates.append(f"PI:{current_wire}")
    return critical_path_gates[::-1]

def discretize_sizes(continuous_sizes, min_size, max_size):
    discrete_sizes = {}
    if not continuous_sizes: return {}
    for name, cont_size in continuous_sizes.items():
        if cont_size is None or math.isnan(cont_size) or cont_size <=0 : # ensure positive
            discrete_sizes[name] = float(round(min_size))
            continue
        rounded_size = float(round(cont_size))
        discrete_sizes[name] = max(min_size, min(max_size, rounded_size))
    return discrete_sizes

def topological_sort(dag):
    if not dag.gates: return []
    in_degree = {gate_name: 0 for gate_name in dag.gates}
    for u_gate_name in dag.gates:
        for v_gate_name in dag.graph.get(u_gate_name, []):
            if v_gate_name in in_degree: # Process only if fanout is a gate
                in_degree[v_gate_name] += 1
    queue = deque([name for name, degree in in_degree.items() if degree == 0])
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
        missing_gates = set(dag.gates.keys()) - set(sorted_gates)
        print(f" - Missing gates: {missing_gates}")
        return None
    return sorted_gates

# Original STA-based calculator (no longer primary for delay/AT if GP is used, but kept for reference/potential fallback)
def calculate_circuit_delay_discrete_STA(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    if not discrete_sizes or not dag.gates: return 0.0, {}
    sorted_gate_names = topological_sort(dag)
    if sorted_gate_names is None: return float('inf'), {pi: 0.0 for pi in dag.primary_inputs}
    arrival_times_at_wires = {pi_wire: 0.0 for pi_wire in dag.primary_inputs}
    for current_gate_name in sorted_gate_names:
        gate_info = dag.gates.get(current_gate_name)
        if not gate_info: continue
        size_current_gate = discrete_sizes.get(current_gate_name)
        p_effort_current_gate = p_params.get(current_gate_name)
        ge_effort_current_gate = cap_factors.get(current_gate_name) # ge_effort == C_in_factor
        if size_current_gate is None or p_effort_current_gate is None or ge_effort_current_gate is None or size_current_gate <= 0 or ge_effort_current_gate <=0:
            arrival_times_at_wires[gate_info['output']] = float('inf'); continue
        Cfan = 0.0
        output_wire_of_current_gate = gate_info['output']
        for fanout_gate_name in dag.wire_fanout_gates.get(output_wire_of_current_gate, []):
            s_fanout = discrete_sizes.get(fanout_gate_name); g_fanout = cap_factors.get(fanout_gate_name)
            if s_fanout is not None and g_fanout is not None and s_fanout > 0: Cfan += g_fanout * s_fanout
        if output_wire_of_current_gate in dag.primary_outputs: Cfan += C_load_fixed_rel
        if Cfan < TOLERANCE * C_unit: Cfan = C_unit
        current_gate_delay = p_effort_current_gate + Cfan / size_current_gate # Simplified as ge/C_in_factor = 1
        max_input_at_val = 0.0
        for input_wire_name in gate_info['inputs']:
            max_input_at_val = max(max_input_at_val, arrival_times_at_wires.get(input_wire_name, 0.0))
        arrival_times_at_wires[output_wire_of_current_gate] = max_input_at_val + current_gate_delay
    max_circuit_delay = 0.0
    if not dag.primary_outputs and dag.gates:
        gate_output_wires = {dag.gates[g]['output'] for g in dag.gates}
        relevant_ats = [v for k, v in arrival_times_at_wires.items() if k in gate_output_wires]
        if relevant_ats: max_circuit_delay = max(relevant_ats) if relevant_ats else 0.0
    for po_wire_name in dag.primary_outputs:
        po_at = arrival_times_at_wires.get(po_wire_name)
        if po_at is None: po_at = 0.0 if po_wire_name in dag.primary_inputs else 0.0
        max_circuit_delay = max(max_circuit_delay, po_at)
    return max_circuit_delay, arrival_times_at_wires
# -----------------------------------------------------------------------------
# Phase 1: GP Formulation Functions
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None, fixed_gate_sizes_constraints=None):
    if not dag or not dag.gates:
        return None, None, None, None, None, None, None
    gate_sizes_vars = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    arrival_times_vars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in dag.wire_nodes if wire not in dag.primary_inputs}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')
    p_params = {name: get_gate_parasitic_delay(info['type'], info['num_inputs']) for name, info in dag.gates.items()}
    cap_factors = {name: get_gate_input_capacitance_factor(info['type'], info['num_inputs']) for name, info in dag.gates.items()}
    constraints = []
    for gate_name, gate_info in dag.gates.items():
        s_g = gate_sizes_vars[gate_name]
        p_g = p_params[gate_name]
        output_wire = gate_info['output']
        if output_wire not in arrival_times_vars: continue
        output_at_var = arrival_times_vars[output_wire]
        load_terms = []
        for fanout_gate_name in dag.wire_fanout_gates.get(output_wire, []):
            if fanout_gate_name in gate_sizes_vars:
                load_terms.append(cap_factors[fanout_gate_name] * gate_sizes_vars[fanout_gate_name])
        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed_rel * C_unit)
        C_load_eff_rel = cp.sum(load_terms) if load_terms else C_unit
        gate_delay_expr = p_g + C_load_eff_rel / s_g
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs:
                constraints.append(0 + gate_delay_expr <= output_at_var)
            elif input_wire in arrival_times_vars:
                constraints.append(arrival_times_vars[input_wire] + gate_delay_expr <= output_at_var)
    po_constraints_added = False
    for po_wire in dag.primary_outputs:
        if po_wire in arrival_times_vars:
            constraints.append(arrival_times_vars[po_wire] <= T_max_delay_var)
            po_constraints_added = True
        elif po_wire in dag.primary_inputs:
            constraints.append(0 <= T_max_delay_var); po_constraints_added = True
    if not po_constraints_added and dag.primary_outputs: constraints.append(0 <= T_max_delay_var) # Ensure T_max is bounded if no output gates
    if T_spec_value is not None:
        constraints.append(T_max_delay_var <= T_spec_value)

    # Add fixed gate size constraints if provided (for GP-based timing evaluation)
    if fixed_gate_sizes_constraints:
        for name, size_val in fixed_gate_sizes_constraints.items():
            if name in gate_sizes_vars:
                constraints.append(gate_sizes_vars[name] == size_val)
    else: # Only add min/max size constraints if sizes are not fixed
        for s_g_var in gate_sizes_vars.values():
            constraints.append(s_g_var >= MIN_GATE_SIZE)
            constraints.append(s_g_var <= MAX_GATE_SIZE)
        for pi_wire in dag.primary_inputs: # PI cap constraints only for variable sizes
            pi_load_terms = []
            for gate_inst_name in dag.pi_fanout_gates.get(pi_wire, []):
                if gate_inst_name in gate_sizes_vars:
                    pi_load_terms.append(cap_factors[gate_inst_name] * gate_sizes_vars[gate_inst_name])
            if pi_load_terms:
                constraints.append(cp.sum(pi_load_terms) <= MAX_INPUT_CAP * C_unit)
    if not constraints and dag.gates: return None, None, None, None, None, None, None
    return gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors, SOLVER_VERBOSE

def solve_gp_problem(problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, total_area_var=None, verbose=False):
    solved_sizes_cont = None; solved_arrival_times_cont = None
    final_delay_cont = None; solved_area_cont = None; status = "Solver Error"
    try:
        problem.solve(gp=True, solver=SOLVER, verbose=verbose, canon_backend=CANON_BACKEND)
        status = problem.status
        if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            final_delay_cont = T_max_delay_var.value
            if final_delay_cont is None or math.isnan(final_delay_cont):
                status = f"{status}_INVALID_DELAY"; return status, None, None, None, None
            temp_sizes = {name: var.value for name, var in gate_sizes_vars.items()}
            # Check for invalid sizes, including None, NaN, or out of MIN_GATE_SIZE bounds for robustness
            # (even if fixed, solver might return tiny deviations or if problem was on edge of feasibility)
            if any(s is None or math.isnan(s) or s < (MIN_GATE_SIZE - TOLERANCE*100) or s > (MAX_GATE_SIZE + TOLERANCE*100) for s in temp_sizes.values()):
                status = f"{status}_INVALID_SIZES"
                # For fixed size evaluation, this would mean the fixed sizes were problematic for the GP.
                # Fallback: use the input fixed sizes, but the delay might be unreliable.
                # For now, let solve_gp_problem signal this. The caller (evaluate_delay_gp_with_fixed_sizes) should handle.
            solved_sizes_cont = temp_sizes # Store solver's view of sizes
            solved_arrival_times_cont = {pi: 0.0 for pi in dag.primary_inputs}
            for wire, var in arrival_times_vars.items():
                val = var.value
                solved_arrival_times_cont[wire] = (val if val is not None and not math.isnan(val) else float('inf')) # Propagate failure as inf
            if any(math.isinf(at) for at in solved_arrival_times_cont.values()): status = f"{status}_INF_ATS"
            if total_area_var is not None: # Only relevant for MinArea GP, not fixed-size timing eval
                solved_area_cont = total_area_var.value
                if solved_area_cont is None or math.isnan(solved_area_cont):
                    solved_area_cont = sum(s for s_name, s in solved_sizes_cont.items() if s is not None and not math.isnan(s))
            return status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont
        else:
            # print(f"GP optimization failed or was infeasible. Status: {status}")
            return status, None, None, None, None
    except cp.error.SolverError as e: print(f"CVXPY Solver Error: {e}"); return "SolverError", None, None, None, None
    except Exception as e: print(f"Unexpected error during CVXPY solve: {e}"); return "UnexpectedSolveError", None, None, None, None

def solve_gp_for_twall(dag, C_load_fixed_rel, verbose_solver=False):
    print("\n--- Phase 1: Solving for T_wall (Minimum Delay) ---")
    result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel)
    if result is None or result[0] is None : return "SetupError", None, None, None, None, None
    gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors, _ = result
    if not gate_sizes_vars: return "NoGates", 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, cap_factors
    objective = cp.Minimize(T_max_delay_var)
    problem = cp.Problem(objective, constraints)
    print(f"Solving for T_wall using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND})...")
    status, final_delay_cont, _, solved_sizes_cont, solved_arrival_times_cont = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, verbose=verbose_solver)
    return status, final_delay_cont, solved_sizes_cont, solved_arrival_times_cont, p_params, cap_factors

def solve_gp_for_min_area(dag, C_load_fixed_rel, T_spec_value, verbose_solver=False):
    print(f"\n--- Phase 1: Solving for Minimum Area (T_spec = {T_spec_value:.4f}) ---")
    result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=T_spec_value)
    if result is None or result[0] is None : return "SetupError", None, None, None, None, None, None
    gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors, _ = result
    if not gate_sizes_vars: return "NoGates", 0.0, 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, cap_factors
    total_area_var = cp.sum([s_var for s_var in gate_sizes_vars.values()])
    objective = cp.Minimize(total_area_var)
    problem = cp.Problem(objective, constraints)
    print(f"Solving for Min Area using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND})...")
    status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, total_area_var=total_area_var, verbose=verbose_solver)
    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay_cont is not None:
        if final_delay_cont > T_spec_value * (1 + TOLERANCE * 10): status = f"{status}_TSPEC_VIOLATED_POST_SOLVE"
    return status, solved_area_cont, final_delay_cont, solved_sizes_cont, solved_arrival_times_cont, p_params, cap_factors

# -----------------------------------------------------------------------------
# Phase 2: Discrete Gate Sizing - WITH GP-BASED TIMING EVALUATION
# -----------------------------------------------------------------------------

def evaluate_delay_gp_with_fixed_sizes(dag, C_load_fixed_rel, current_fixed_sizes, verbose_solver=False):
    """
    Evaluates circuit delay for a given set of FIXED discrete gate sizes using a GP formulation.
    The GP minimizes T_max_delay_var with gate sizes constrained to current_fixed_sizes.
    """
    if not dag.gates or not current_fixed_sizes:
        # print("Warning (evaluate_delay_gp): No gates or no sizes provided.")
        return float('inf') if dag.gates else 0.0, {pi: 0.0 for pi in dag.primary_inputs}

    # Setup GP problem, but with additional constraints to fix sizes
    # T_spec_value is None because we are minimizing delay, not constraining it.
    result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None, fixed_gate_sizes_constraints=current_fixed_sizes)

    if result is None or result[0] is None:
        # print("Error (evaluate_delay_gp): GP setup failed for fixed sizes.")
        return float('inf'), {pi: 0.0 for pi in dag.primary_inputs}
    
    gate_sizes_vars, arrival_times_vars, T_max_delay_var, gp_constraints, _, _, _ = result
    
    objective = cp.Minimize(T_max_delay_var)
    problem = cp.Problem(objective, gp_constraints)

    # print(f"Evaluating delay for fixed sizes via GP: { {k:round(v,1) for k,v in current_fixed_sizes.items()} }")
    status, final_delay, _, _, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, verbose=verbose_solver
    )

    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay is not None:
        # Ensure arrival times are properly formatted (PIs=0, others from solver)
        # solve_gp_problem already handles filling PIs with 0.0 and defaulting NaNs for ATs.
        return final_delay, solved_arrival_times
    else:
        # print(f"Warning (evaluate_delay_gp): GP solve failed or infeasible for fixed sizes. Status: {status}. Sizes: {current_fixed_sizes}")
        # Create a default arrival_times map with PIs at 0 and others at infinity for failure cases.
        failed_ats = {pi: 0.0 for pi in dag.primary_inputs}
        for wire in dag.wire_nodes:
            if wire not in dag.primary_inputs:
                failed_ats[wire] = float('inf')
        return float('inf'), failed_ats

def calculate_required_times(arrival_times, circuit_delay_target, dag, discrete_sizes, p_params, cap_factors, C_load_fixed_rel):
    """Calculates required times by traversing backward from POs. Uses analytical gate delays."""
    required_times = {}
    for po_wire in dag.primary_outputs:
        required_times[po_wire] = circuit_delay_target
    sorted_gate_names = topological_sort(dag)
    if sorted_gate_names is None: return {wire: -float('inf') for wire in dag.wire_nodes}
    for gate_name in reversed(sorted_gate_names):
        gate_info = dag.gates.get(gate_name);
        if not gate_info: continue
        output_wire = gate_info['output']
        rt_output = required_times.get(output_wire, circuit_delay_target if output_wire in dag.primary_outputs else float('inf'))
        # Use analytical calculate_gate_delay for RT calculation, as it's about the gate's intrinsic contribution
        gate_delay_val = calculate_gate_delay(gate_name, discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        if math.isinf(gate_delay_val):
            for input_wire in gate_info['inputs']: required_times[input_wire] = -float('inf')
            continue
        rt_inputs = rt_output - gate_delay_val
        for input_wire in gate_info['inputs']:
            required_times[input_wire] = min(required_times.get(input_wire, float('inf')), rt_inputs)
    return required_times

def calculate_slacks(arrival_times, required_times, dag):
    slacks = {f"PI:{pi_wire}": required_times.get(pi_wire, float('inf')) - 0.0 for pi_wire in dag.primary_inputs}
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        at = arrival_times.get(output_wire); rt = required_times.get(output_wire)
        if at is not None and rt is not None and not math.isinf(at) and not math.isinf(rt):
            slacks[gate_name] = rt - at
        else: slacks[gate_name] = -float('inf')
    return slacks

def calculate_circuit_delay_slacks_and_ats_rts(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=None, verbose_gp_eval=False):
    """
    Calculates circuit delay and ATs using GP evaluation for fixed sizes.
    Then calculates RTs and slacks based on these ATs and analytical gate delays.
    """
    # 1. Calculate Arrival Times and Circuit Delay using GP evaluation
    # print(f"Triggering GP eval for sizes: {discrete_sizes}")
    circuit_delay, arrival_times = evaluate_delay_gp_with_fixed_sizes(
        dag, C_load_fixed_rel, discrete_sizes, verbose_solver=verbose_gp_eval
    )
    # print(f"GP eval result: Delay={circuit_delay}, ATs obtained for {len(arrival_times)} wires.")


    if arrival_times is None or math.isinf(circuit_delay): # GP evaluation failed critically
        # print(f"Warning: GP-based delay evaluation resulted in infinite delay or failure. Sizes: {discrete_sizes}")
        # Fallback RTs and slacks for failure
        required_times = {wire: (-float('inf') if wire not in dag.primary_inputs else (T_target if T_target is not None else 0)) for wire in dag.wire_nodes}
        slacks = {gate: -float('inf') for gate in dag.gates}
        slacks.update({f"PI:{pi}": -float('inf') for pi in dag.primary_inputs})
        # Ensure arrival_times is a dict even on failure for consistency
        if arrival_times is None: arrival_times = {pi:0.0 for pi in dag.primary_inputs}
        for gate_name in dag.gates: # Mark gate output ATs as inf if not already
            output_wire = dag.gates[gate_name]['output']
            if output_wire not in arrival_times or arrival_times[output_wire] is None:
                 arrival_times[output_wire] = float('inf')
        return circuit_delay, slacks, arrival_times, required_times

    # 2. Calculate Required Times (Backward Pass) using analytical gate delays
    effective_target_delay_for_rt = T_target if T_target is not None else circuit_delay
    required_times = calculate_required_times(arrival_times, effective_target_delay_for_rt, dag, discrete_sizes, p_params, cap_factors, C_load_fixed_rel)

    # 3. Calculate Slacks
    slacks = calculate_slacks(arrival_times, required_times, dag)

    return circuit_delay, slacks, arrival_times, required_times

def multi_move_gate_sizing(dag, p_params, cap_factors, C_load_fixed_rel,
                           initial_discrete_sizes, T_spec, gate_size_variants,
                           max_iterations=10, verbose_gp_eval_mm=False):
    print(f"\n--- Phase 2: Multi-Move Discrete Sizing (T_spec = {T_spec:.4f}, using GP for timing) ---")
    print(f"Gate size variants: Min={min(gate_size_variants)}, Max={max(gate_size_variants)}")
    current_sizes = initial_discrete_sizes.copy()
    best_sizes_for_tspec = initial_discrete_sizes.copy()
    
    # Calculate initial state using the new GP-based evaluation
    current_delay, current_slacks, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
        current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec, verbose_gp_eval=verbose_gp_eval_mm
    )
    current_area = sum(current_sizes.values())
    print(f"Multi-Move Initial (GP Timed): Delay = {current_delay:.4f}, Area = {current_area:.2f}")

    if not math.isinf(current_delay) and current_delay <= (T_spec + TOLERANCE):
        print("Initial solution already meets T_spec.")
        best_area_at_tspec = current_area
    else:
        best_area_at_tspec = float('inf')

    if not dag.gates: return initial_discrete_sizes
    
    min_delay_overall = current_delay
    min_delay_sizes = current_sizes.copy()

    for iteration in range(max_iterations):
        print(f"Multi-Move Iteration {iteration + 1}/{max_iterations}")
        made_change_in_iter = False
        
        # Sort gates: critical gates (negative slack) first, then by gate name
        # Ensure slacks are valid; if inf delay, slacks will be -inf, effectively prioritizing all.
        sorted_gate_names = sorted(
            dag.gates.keys(),
            key=lambda gname: (current_slacks.get(gname, float('inf')), gname)
        )

        for gate_name in sorted_gate_names:
            original_size = current_sizes[gate_name]
            
            # Store the best state found *for this specific gate's iteration*
            best_local_size_for_gate = original_size
            # Initialize with current global state before trying variants for this gate
            best_circuit_delay_for_this_gate_change = current_delay 
            best_circuit_area_for_this_gate_change = current_area

            for new_size_candidate in sorted(gate_size_variants):
                if new_size_candidate == original_size: continue

                current_sizes[gate_name] = new_size_candidate # Tentatively apply
                # Evaluate this candidate move using GP-based timing
                eval_delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                    current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec, verbose_gp_eval=verbose_gp_eval_mm
                )
                eval_area = sum(current_sizes.values())
                current_sizes[gate_name] = original_size # Revert for next candidate test

                is_candidate_better = False
                if math.isinf(eval_delay): continue # Skip if this sizing leads to GP failure or infinite delay

                # Decision logic:
                if best_circuit_delay_for_this_gate_change > (T_spec + TOLERANCE) or math.isinf(best_circuit_delay_for_this_gate_change):
                    # Currently violating T_spec (or current best for this gate is bad)
                    if eval_delay < best_circuit_delay_for_this_gate_change: # Any delay improvement
                        is_candidate_better = True
                    elif abs(eval_delay - best_circuit_delay_for_this_gate_change) < TOLERANCE and eval_area < best_circuit_area_for_this_gate_change: # Same delay, better area
                        is_candidate_better = True
                else:
                    # Currently meeting T_spec for this gate's consideration
                    if eval_delay <= (T_spec + TOLERANCE): # Candidate also meets T_spec
                        if eval_area < best_circuit_area_for_this_gate_change: # Better area
                            is_candidate_better = True
                        elif abs(eval_area - best_circuit_area_for_this_gate_change) < TOLERANCE and eval_delay < best_circuit_delay_for_this_gate_change: # Same area, better delay
                            is_candidate_better = True
                
                if is_candidate_better:
                    best_local_size_for_gate = new_size_candidate
                    best_circuit_delay_for_this_gate_change = eval_delay
                    best_circuit_area_for_this_gate_change = eval_area
            
            if best_local_size_for_gate != original_size:
                current_sizes[gate_name] = best_local_size_for_gate
                made_change_in_iter = True
                # Update global circuit state (delay, slacks, area) after this gate's change
                current_delay, current_slacks, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                    current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec, verbose_gp_eval=verbose_gp_eval_mm
                )
                current_area = sum(current_sizes.values())
                # print(f"  Changed {gate_name} to {best_local_size_for_gate}. New GP Timed Circuit Delay: {current_delay:.4f}, Area: {current_area:.2f}")

        # After iterating all gates, update overall best T_spec-meeting solution and min_delay solution
        if not math.isinf(current_delay):
            if current_delay < min_delay_overall:
                min_delay_overall = current_delay
                min_delay_sizes = current_sizes.copy()

            if current_delay <= (T_spec + TOLERANCE):
                if current_area < best_area_at_tspec: # If current_area is inf, this condition fails.
                    best_area_at_tspec = current_area
                    best_sizes_for_tspec = current_sizes.copy()
                    print(f"  Iter {iteration+1} new best for T_spec: Delay={current_delay:.4f}, Area={current_area:.2f}")

        if not made_change_in_iter:
            print(f"Multi-Move converged in iteration {iteration + 1}.")
            break
        if iteration == max_iterations - 1:
            print("Multi-Move reached max iterations.")

    # Final decision on what to return
    if best_area_at_tspec != float('inf'): # A solution meeting T_spec was found
        final_selected_sizes = best_sizes_for_tspec
        final_delay_check, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(final_selected_sizes, dag, p_params, cap_factors, C_load_fixed_rel, verbose_gp_eval=verbose_gp_eval_mm)
        final_area_check = sum(final_selected_sizes.values())
        print(f"Multi-Move Final (met T_spec): Delay = {final_delay_check:.4f}, Area = {final_area_check:.2f}")
        return final_selected_sizes
    else: # T_spec was never met, return the solution that had the minimum delay found
        final_selected_sizes = min_delay_sizes
        final_delay_check, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(final_selected_sizes, dag, p_params, cap_factors, C_load_fixed_rel, verbose_gp_eval=verbose_gp_eval_mm)
        final_area_check = sum(final_selected_sizes.values())
        print(f"Multi-Move Final (best effort for delay, T_spec NOT met): Delay = {final_delay_check:.4f}, Area = {final_area_check:.2f}")
        return final_selected_sizes


def calculate_area(sizes_dict):
    return sum(s for s in sizes_dict.values() if s is not None and not math.isnan(s)) if sizes_dict else 0.0

def branch_and_bound_gate_sizing(dag, p_params, cap_factors, C_load_fixed_rel,
                                 initial_sizes, T_spec, gate_size_variants, 
                                 time_limit_seconds=1800, verbose_gp_eval_bnb=False):
    print(f"\n--- Phase 2: Branch & Bound Discrete Sizing (T_spec = {T_spec:.4f}, using GP for timing) ---")
    print(f"WARNING: B&B with GP timing evaluation will be EXTREMELY SLOW.")
    start_time = time.time()
    gate_names_ordered = topological_sort(dag)
    if not gate_names_ordered or len(gate_names_ordered) != len(dag.gates):
        print("Error: Topological sort failed. Aborting B&B.")
        return initial_sizes
    n_gates = len(gate_names_ordered)
    if n_gates == 0: return {}
    if not gate_size_variants : return initial_sizes

    sorted_gate_size_variants = sorted(gate_size_variants)
    min_gate_size_for_bound = sorted_gate_size_variants[0]
    
    best_solution_sizes = None
    min_known_area = float('inf')

    # Check initial solution (e.g., from Multi-Move)
    if initial_sizes and len(initial_sizes) == n_gates:
        initial_delay_check, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
            initial_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec, verbose_gp_eval=verbose_gp_eval_bnb)
        if not math.isinf(initial_delay_check) and initial_delay_check <= (T_spec + TOLERANCE):
            min_known_area = calculate_area(initial_sizes)
            best_solution_sizes = initial_sizes.copy()
            print(f"B&B (GP Timed): Using initial solution as upper bound. Area = {min_known_area:.2f}, Delay = {initial_delay_check:.4f}")
        else:
            print(f"B&B (GP Timed): Initial solution (Delay={initial_delay_check:.4f}) does NOT meet T_spec. Seeking better.")
    
    stack = [(0, {})] # (current_gate_idx, current_assignment_dict)
    nodes_explored = 0

    while stack:
        if time.time() - start_time > time_limit_seconds:
            print(f"B&B (GP Timed): Time limit ({time_limit_seconds}s) reached. Explored {nodes_explored} nodes.")
            break
        
        nodes_explored += 1
        if nodes_explored % 100 == 0: # Reduced frequency due to slow GP calls
             print(f"B&B (GP Timed): Explored {nodes_explored} nodes... Min area so far: {min_known_area if best_solution_sizes else 'inf'}")

        current_idx, current_assignment = stack.pop()
        current_partial_area = calculate_area(current_assignment)
        optimistic_total_area = current_partial_area + (n_gates - current_idx) * min_gate_size_for_bound
        if optimistic_total_area >= min_known_area:
            continue # Prune based on area lower bound

        # Timing-based pruning using GP could be added here, but would be extremely slow:
        # optimistic_sizes_for_delay_eval = current_assignment.copy()
        # for i in range(current_idx, n_gates): optimistic_sizes_for_delay_eval[gate_names_ordered[i]] = sorted_gate_size_variants[-1] # Fastest size
        # optimistic_delay, _ = evaluate_delay_gp_with_fixed_sizes(dag, C_load_fixed_rel, optimistic_sizes_for_delay_eval, verbose_solver=verbose_gp_eval_bnb)
        # if optimistic_delay > (T_spec + TOLERANCE): continue

        if current_idx == n_gates: # Leaf node: full assignment
            delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                current_assignment, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec, verbose_gp_eval=verbose_gp_eval_bnb)
            area = current_partial_area 

            if not math.isinf(delay) and delay <= (T_spec + TOLERANCE):
                if area < min_known_area:
                    min_known_area = area
                    best_solution_sizes = current_assignment.copy()
                    print(f"B&B (GP Timed): Found new best! Area={area:.2f}, Delay={delay:.4f} (Nodes:{nodes_explored})")
                # Could add tie-breaking for same area, better delay here
            continue

        # Branch for the current_gate_idx
        gate_to_assign = gate_names_ordered[current_idx]
        for size_variant in sorted_gate_size_variants: 
            new_assignment = current_assignment.copy()
            new_assignment[gate_to_assign] = size_variant
            stack.append((current_idx + 1, new_assignment))

    if best_solution_sizes:
        final_delay_bnb, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
            best_solution_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec, verbose_gp_eval=verbose_gp_eval_bnb)
        print(f"B&B Final (GP Timed): Best Area = {min_known_area:.2f}, Delay = {final_delay_bnb:.4f}")
        return best_solution_sizes
    else:
        print("B&B (GP Timed): No solution found meeting T_spec. Returning initial sizes.")
        return initial_sizes
# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python your_script_name.py <path_to_verilog_netlist.v>")
        # Default for testing if no arg provided
        test_file = "ISCAS_Circuits/c17.txt" # Make sure this path is valid
        if not os.path.exists(test_file):
            # Try a simpler path if the above fails (e.g. if script is in same dir as ISCAS_Circuits)
            alt_test_file = "c17.txt"
            if os.path.exists(alt_test_file):
                test_file = alt_test_file
            else:
                print(f"Default test file {test_file} (and {alt_test_file}) not found. Please provide a netlist file as an argument.")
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

    if not dag.gates: print("No gates found. Exiting."); sys.exit(1)
    print(f"Parsed {len(dag.gates)} gates, {len(dag.primary_inputs)} PIs, {len(dag.primary_outputs)} POs.")

    # --- Phase 1: GP-based Sizing (Original STA for post-analysis of GP results) ---
    status_twall, t_wall_continuous, sizes_twall_cont, ats_twall_cont, p_params, cap_factors = solve_gp_for_twall(dag, DEFAULT_FIXED_OUTPUT_LOAD, verbose_solver=SOLVER_VERBOSE)
    if status_twall not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] or t_wall_continuous is None:
        print(f"Error: Failed to solve for T_wall. Status: {status_twall}. Exiting."); sys.exit(1)
    print(f"GP T_wall (Continuous): Status = {status_twall}, Delay = {t_wall_continuous:.4f}")
    
    sizes_twall_discrete = discretize_sizes(sizes_twall_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
    # For initial analysis of GP results, use STA as it's faster and what was implicitly assumed for discretization logic.
    delay_twall_discrete_STA, ats_twall_discrete_STA = calculate_circuit_delay_discrete_STA(
        sizes_twall_discrete, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD
    )
    area_twall_discrete = calculate_area(sizes_twall_discrete)
    print(f"GP T_wall (Discrete, STA timed): Delay = {delay_twall_discrete_STA:.4f}, Area = {area_twall_discrete:.2f}")
    # crit_path_twall = find_critical_path(dag, ats_twall_discrete_STA, sizes_twall_discrete, delay_twall_discrete_STA, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
    # print(f"GP T_wall (Discrete, STA timed) Critical Path: {' -> '.join(crit_path_twall)}")
    
    output_filename = "Sizes_File.txt"
    try:
        with open(output_filename, "w") as f:
            f.write("Continuous Sizes (T_wall):\n")
            f.write(json.dumps(sizes_twall_cont, indent=4) if sizes_twall_cont else "{}")
            f.write("\n\nDiscrete Sizes (T_wall):\n")
            f.write(json.dumps(sizes_twall_discrete, indent=4))
        print(f"T_wall sizes written to {output_filename}")
    except Exception as e:
        print(f"Error writing T_wall sizes to file: {e}")


    T_spec_factor = 1.30
    T_spec_gp = t_wall_continuous * T_spec_factor
    print(f"Using T_spec = {T_spec_gp:.4f} (T_wall * {T_spec_factor}) for GP MinArea optimization.")
    status_minarea, area_minarea_cont, delay_minarea_cont, sizes_minarea_cont, ats_minarea_cont, _, _ = \
        solve_gp_for_min_area(dag, DEFAULT_FIXED_OUTPUT_LOAD, T_spec_gp, verbose_solver=SOLVER_VERBOSE)

    initial_sizes_for_phase2 = sizes_twall_discrete.copy() # Default if MinArea fails
    T_spec_phase2 = T_spec_gp

    if status_minarea not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE, f"{cp.OPTIMAL}_TSPEC_VIOLATED_POST_SOLVE", f"{cp.OPTIMAL_INACCURATE}_TSPEC_VIOLATED_POST_SOLVE"] or area_minarea_cont is None :
        print(f"Warning: GP MinArea optimization issue. Status: {status_minarea}. Proceeding with T_wall solution for Phase 2.")
    else:
        print(f"GP MinArea (Continuous): Status = {status_minarea}, Area = {area_minarea_cont:.2f}, Delay = {delay_minarea_cont:.4f}")
        sizes_minarea_discrete = discretize_sizes(sizes_minarea_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
        delay_minarea_discrete_STA, ats_minarea_discrete_STA = calculate_circuit_delay_discrete_STA(
            sizes_minarea_discrete, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD
        )
        area_minarea_discrete = calculate_area(sizes_minarea_discrete)
        print(f"GP MinArea (Discrete, STA timed): Area = {area_minarea_discrete:.2f}, Delay = {delay_minarea_discrete_STA:.4f}")
        # crit_path_minarea = find_critical_path(dag, ats_minarea_discrete_STA, sizes_minarea_discrete, delay_minarea_discrete_STA, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
        # print(f"GP MinArea (Discrete, STA timed) Critical Path: {' -> '.join(crit_path_minarea)}")
        initial_sizes_for_phase2 = sizes_minarea_discrete.copy()
        if delay_minarea_discrete_STA > T_spec_gp * (1 + TOLERANCE*10) :
            print(f"Warning: Discretized GP MinArea solution (STA Delay={delay_minarea_discrete_STA:.4f}) significantly violates T_spec_gp ({T_spec_gp:.4f}).")
            # T_spec_phase2 = delay_minarea_discrete_STA # Consider adjusting T_spec for phase 2

    # --- Phase 2: Discrete Sizing Heuristics (Now using GP for timing evaluation) ---
    print("\n--- Starting Phase 2: Discrete Sizing with GP-based Timing Evaluation ---")
    print("--- WARNING: This will be significantly slower than STA-based timing. ---")
    
    gate_size_variants_list = list(range(int(MIN_GATE_SIZE), int(MAX_GATE_SIZE) + 1))
    if not p_params or not cap_factors: # Should be populated by GP T_wall solve
        print("Error: p_params or cap_factors not defined before Phase 2. Exiting."); sys.exit(1)

    # Initial check of the solution that will go into Phase 2, using the new GP-based timing
    delay_check_init_p2_gp, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
        initial_sizes_for_phase2, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, 
        T_target=T_spec_phase2, verbose_gp_eval=False # Keep this initial check less verbose
    )
    area_check_init_p2 = calculate_area(initial_sizes_for_phase2)
    print(f"Initial solution for Phase 2 (GP Timed): Delay={delay_check_init_p2_gp:.4f}, Area={area_check_init_p2:.2f} (Targeting T_spec={T_spec_phase2:.4f})")

    # 2a. Multi-Move (with GP timing)
    # For Multi-Move, set verbose_gp_eval_mm to True for detailed GP logs per eval, or False for quieter operation.
    sizes_multimove = multi_move_gate_sizing(
        dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD,
        initial_sizes_for_phase2, T_spec_phase2, gate_size_variants_list,
        max_iterations=5, # Reduced max_iterations due to GP slowness
        verbose_gp_eval_mm=False # Set to True for very detailed logs from each GP timing call in MM
    )
    delay_multimove_gp, _, ats_mm_gp, _ = calculate_circuit_delay_slacks_and_ats_rts(
        sizes_multimove, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_phase2, verbose_gp_eval=False
    )
    area_multimove = calculate_area(sizes_multimove)
    print(f"Multi-Move Result (GP Timed): Delay = {delay_multimove_gp:.4f}, Area = {area_multimove:.2f}")
    if math.isinf(delay_multimove_gp) or delay_multimove_gp > (T_spec_phase2 + TOLERANCE): print(f"  (T_spec {T_spec_phase2:.4f} NOT met by Multi-Move)")
    else: print(f"  (T_spec {T_spec_phase2:.4f} met by Multi-Move)")
    # crit_path_mm_gp = find_critical_path(dag, ats_mm_gp, sizes_multimove, delay_multimove_gp, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
    # print(f"Multi-Move (GP Timed) Critical Path: {' -> '.join(crit_path_mm_gp)}")

    # 2b. Branch & Bound (with GP timing) - EXTREMELY SLOW, USE WITH CAUTION
    run_branch_and_bound = False # Default to False due to extreme slowness
    if len(dag.gates) > 7: # Further reduce B&B run limit for GP timing
        print("\nSkipping Branch & Bound with GP timing due to circuit size ( > 7 gates). It's too slow.")
    elif not run_branch_and_bound:
        print("\nBranch & Bound with GP timing is manually disabled (run_branch_and_bound=False).")
        
    if run_branch_and_bound and len(dag.gates) <= 7:
        print("\nAttempting Branch & Bound with GP timing (EXTREMELY SLOW, for very small circuits only)...")
        initial_sizes_for_bnb = sizes_multimove.copy() # Start B&B from Multi-Move result
        sizes_bnb = branch_and_bound_gate_sizing(
            dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD,
            initial_sizes_for_bnb, T_spec_phase2, gate_size_variants_list,
            time_limit_seconds=300, # Very short time limit for B&B with GP timing
            verbose_gp_eval_bnb=False # Keep B&B's internal GP calls quiet
        )
        delay_bnb_gp, _, ats_bnb_gp, _ = calculate_circuit_delay_slacks_and_ats_rts(
            sizes_bnb, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_phase2, verbose_gp_eval=False
        )
        area_bnb = calculate_area(sizes_bnb)
        print(f"Branch & Bound Result (GP Timed): Delay = {delay_bnb_gp:.4f}, Area = {area_bnb:.2f}")
        if math.isinf(delay_bnb_gp) or delay_bnb_gp > (T_spec_phase2 + TOLERANCE): print(f"  (T_spec {T_spec_phase2:.4f} NOT met by B&B)")
        else: print(f"  (T_spec {T_spec_phase2:.4f} met by B&B)")
        # crit_path_bnb_gp = find_critical_path(dag, ats_bnb_gp, sizes_bnb, delay_bnb_gp, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
        # print(f"Branch & Bound (GP Timed) Critical Path: {' -> '.join(crit_path_bnb_gp)}")
    
    print("\n--- Summary of Results (STA timing for GP Phase 1, GP timing for Phase 2 Heuristics) ---")
    print(f"GP T_wall (Discrete, STA timed):      Delay = {delay_twall_discrete_STA:<7.4f}, Area = {area_twall_discrete:<7.2f}")
    if 'area_minarea_discrete' in locals() and 'delay_minarea_discrete_STA' in locals():
        print(f"GP MinArea (Discrete, STA timed, T_spec={T_spec_gp:.2f}): Delay = {delay_minarea_discrete_STA:<7.4f}, Area = {area_minarea_discrete:<7.2f}")
    else:
        print(f"GP MinArea (Discrete, STA timed, T_spec={T_spec_gp:.2f}): Not successfully computed or applicable.")
        
    print(f"Multi-Move (GP Timed, T_spec={T_spec_phase2:.2f}): Delay = {delay_multimove_gp:<7.4f}, Area = {area_multimove:<7.2f}")
    if run_branch_and_bound and 'area_bnb' in locals() and len(dag.gates) <= 7:
        print(f"Branch & Bound (GP Timed, T_spec={T_spec_phase2:.2f}): Delay = {delay_bnb_gp:<7.4f}, Area = {area_bnb:<7.2f}")
    
    print("\nScript finished.")

