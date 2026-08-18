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
import json # For writing sizes to file if needed

# --- Constants ---
TOLERANCE = 1e-3
P_INV = 1.0
C_unit = 1.0
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0
MAX_INPUT_CAP = 50.0
MIN_GATE_SIZE = 1.0
MAX_GATE_SIZE = 64.0
SOLVER = cp.MOSEK
SOLVER_VERBOSE = False
CANON_BACKEND = cp.SCIPY_CANON_BACKEND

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

    @staticmethod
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
            output_wire = None
            input_wires = []
            if not port_connections:
                ports_list = [p.strip() for p in ports_str.split(',') if p.strip()]
                if not ports_list: continue
                output_wire = ports_list[0]
                input_wires = ports_list[1:]
            else:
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
                normalized_gate_type = 'inv' if gate_type in ['inv', 'inverter'] else 'buf'
                if len(port_connections) == 2: # Common case for inv/buf: .O(out), .I(in) or vice-versa
                    # Determine output and input based on port names if possible, else by order
                    port0_is_output_candidate = port_connections[0][0].upper() in ['O', 'Y', 'Q', 'Z']
                    port1_is_output_candidate = port_connections[1][0].upper() in ['O', 'Y', 'Q', 'Z']

                    if port0_is_output_candidate and not port1_is_output_candidate:
                        output_wire = port_connections[0][1]
                        input_wires = [port_connections[1][1]]
                    elif not port0_is_output_candidate and port1_is_output_candidate:
                        output_wire = port_connections[1][1]
                        input_wires = [port_connections[0][1]]
                    else: # Ambiguous or both/neither are output-like names, assume order O, I
                        output_wire = port_connections[0][1]
                        input_wires = [port_connections[1][1]]
                else:
                    print(f"Warning: {normalized_gate_type} {inst_name} has {len(input_wires)} inputs, expected 1. Ports: {ports_str}. Skipping.")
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
    if critical_po_wire is None:
        if dag.primary_outputs and circuit_delay < TOLERANCE and any(po in dag.primary_inputs for po in dag.primary_outputs):
             for po_wire in dag.primary_outputs:
                if po_wire in dag.primary_inputs:
                    critical_path_gates.append(f"PI_PO:{po_wire}")
                    return critical_path_gates # Path is just PI->PO
        return [] 

    current_wire = critical_po_wire
    visited_gates_in_path = set()
    max_path_len = len(dag.gates) + len(dag.primary_inputs)
    
    while current_wire not in dag.primary_inputs and len(critical_path_gates) < max_path_len:
        driving_gate_name = dag.wire_to_gate.get(current_wire)
        if driving_gate_name is None or driving_gate_name in visited_gates_in_path: break
        visited_gates_in_path.add(driving_gate_name)
        critical_path_gates.append(driving_gate_name)
        
        gate_info = dag.gates[driving_gate_name]
        gate_delay_val = calculate_gate_delay(driving_gate_name, current_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        current_wire_at = arrival_times.get(current_wire, 0.0)
        
        latest_prev_wire = None
        max_prev_at = -float('inf')
        if not gate_info['inputs']: break

        for input_wire in gate_info['inputs']:
            prev_at = arrival_times.get(input_wire, 0.0)
            if abs((prev_at + gate_delay_val) - current_wire_at) < TOLERANCE:
                if prev_at > max_prev_at:
                    max_prev_at = prev_at
                    latest_prev_wire = input_wire
        
        if latest_prev_wire is None: # Fallback if precision issue
             for input_wire in gate_info['inputs']:
                prev_at = arrival_times.get(input_wire, 0.0)
                if prev_at > max_prev_at:
                    max_prev_at = prev_at
                    latest_prev_wire = input_wire
        current_wire = latest_prev_wire
        if current_wire is None: break

    if current_wire in dag.primary_inputs:
        critical_path_gates.append(f"PI:{current_wire}")
    return critical_path_gates[::-1]

def discretize_sizes(continuous_sizes, min_size, max_size):
    discrete_sizes = {}
    if not continuous_sizes: return {}
    for name, cont_size in continuous_sizes.items():
        if cont_size is None or math.isnan(cont_size):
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
            if v_gate_name in in_degree: # Process only if v_gate_name is a gate
                in_degree[v_gate_name] += 1
    
    queue = deque([gate_name for gate_name, degree in in_degree.items() if degree == 0])
    sorted_gates = []
    while queue:
        u_gate = queue.popleft()
        sorted_gates.append(u_gate)
        for v_gate_name in dag.graph.get(u_gate, []):
            if v_gate_name in in_degree: # Process only if v_gate_name is a gate
                in_degree[v_gate_name] -= 1
                if in_degree[v_gate_name] == 0:
                    queue.append(v_gate_name)
    
    if len(sorted_gates) != len(dag.gates):
        print("Error: Topological sort incomplete (cycle detected or disconnected graph).")
        return None
    return sorted_gates

def calculate_circuit_delay_discrete(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel):
    if not discrete_sizes or not dag.gates: return 0.0, {}
    sorted_gate_names = topological_sort(dag)
    if sorted_gate_names is None: return float('inf'), {pi: 0.0 for pi in dag.primary_inputs}

    arrival_times_at_wires = {pi_wire: 0.0 for pi_wire in dag.primary_inputs}
    for current_gate_name in sorted_gate_names:
        gate_info = dag.gates.get(current_gate_name)
        if not gate_info: continue

        size_current_gate = discrete_sizes.get(current_gate_name)
        p_effort_current_gate = p_params.get(current_gate_name)
        ge_effort_current_gate = cap_factors.get(current_gate_name) # Used as g_i for current gate's input cap calculation relative to its size
        
        if None in [size_current_gate, p_effort_current_gate, ge_effort_current_gate] or size_current_gate <= 0 :
            arrival_times_at_wires[gate_info['output']] = float('inf')
            continue

        Cfan = 0.0
        output_wire_of_current_gate = gate_info['output']
        fanout_gate_instances = dag.wire_fanout_gates.get(output_wire_of_current_gate, [])
        for fanout_gate_name in fanout_gate_instances:
            size_fanout_gate = discrete_sizes.get(fanout_gate_name)
            # cap_factor of fanout gate (g_fanout) determines its input capacitance
            C_in_factor_fanout_gate = cap_factors.get(fanout_gate_name) 
            if size_fanout_gate is not None and C_in_factor_fanout_gate is not None and size_fanout_gate > 0:
                Cfan += C_in_factor_fanout_gate * size_fanout_gate
        
        if output_wire_of_current_gate in dag.primary_outputs:
            Cfan += C_load_fixed_rel
        if Cfan < TOLERANCE * C_unit: Cfan = C_unit

        # Delay formula: d = p_g + (C_load / s_g) effectively, as g_self_input / g_self_input cancels
        # Here, ge_effort_current_gate is g_i for the current gate.
        # The LE model d_gate = p_gate + (g_gate * h_gate) where h_gate = C_load / (g_gate_input_pin_norm * S_gate)
        # C_load is sum of (g_fanout_pin_norm * S_fanout).
        # If g_gate_input_pin_norm is represented by ge_effort_current_gate, then:
        # Delay = p_params[current_gate_name] + Cfan / size_current_gate
        current_gate_delay = p_effort_current_gate + Cfan / size_current_gate
        
        max_input_at_val = 0.0
        for input_wire_name in gate_info['inputs']:
            max_input_at_val = max(max_input_at_val, arrival_times_at_wires.get(input_wire_name, 0.0))
        arrival_times_at_wires[output_wire_of_current_gate] = max_input_at_val + current_gate_delay

    max_circuit_delay = 0.0
    if not dag.primary_outputs and dag.gates: # No POs defined
        gate_output_wires = {dag.gates[g]['output'] for g in dag.gates}
        relevant_ats = [v for k,v in arrival_times_at_wires.items() if k in gate_output_wires and v is not None]
        if relevant_ats: max_circuit_delay = max(relevant_ats) if relevant_ats else 0.0
    else:
        for po_wire_name in dag.primary_outputs:
            po_at = arrival_times_at_wires.get(po_wire_name)
            if po_at is None: # PO might be a PI
                po_at = 0.0 if po_wire_name in dag.primary_inputs else float('inf')
                arrival_times_at_wires[po_wire_name] = po_at
            max_circuit_delay = max(max_circuit_delay, po_at)
            
    return max_circuit_delay, arrival_times_at_wires

# -----------------------------------------------------------------------------
# Phase 1: GP Formulation Functions
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=None):
    if not dag or not dag.gates: return None, None, None, None, None, None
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
        
        load_terms = [cap_factors[fo_name] * gate_sizes_vars[fo_name]
                      for fo_name in dag.wire_fanout_gates.get(output_wire, []) if fo_name in gate_sizes_vars]
        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed_rel * C_unit)
        C_load_eff_rel = cp.sum(load_terms) if load_terms else C_unit
        
        gate_delay_expr = p_g + C_load_eff_rel / s_g
        for input_wire in gate_info['inputs']:
            input_at = 0 if input_wire in dag.primary_inputs else arrival_times_vars.get(input_wire)
            if input_at is not None:
                constraints.append(input_at + gate_delay_expr <= output_at_var)

    for po_wire in dag.primary_outputs:
        po_at = 0 if po_wire in dag.primary_inputs else arrival_times_vars.get(po_wire)
        if po_at is not None: constraints.append(po_at <= T_max_delay_var)

    if T_spec_value is not None: constraints.append(T_max_delay_var <= T_spec_value)
    for s_g_var in gate_sizes_vars.values():
        constraints.extend([s_g_var >= MIN_GATE_SIZE, s_g_var <= MAX_GATE_SIZE])

    for pi_wire in dag.primary_inputs:
        pi_load_terms = [cap_factors[name] * gate_sizes_vars[name]
                         for name in dag.pi_fanout_gates.get(pi_wire, []) if name in gate_sizes_vars]
        if pi_load_terms:
            constraints.append(cp.sum(pi_load_terms) <= MAX_INPUT_CAP * C_unit)
            
    return gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors

def solve_gp_problem(problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, total_area_var=None, verbose=False):
    try:
        problem.solve(gp=True, solver=SOLVER, verbose=verbose, canon_backend=CANON_BACKEND)
        status = problem.status
        if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            final_delay_cont = T_max_delay_var.value
            if final_delay_cont is None or math.isnan(final_delay_cont):
                return f"{status}_INVALID_DELAY", None, None, None, None
            
            temp_sizes = {name: var.value for name, var in gate_sizes_vars.items()}
            solved_sizes_cont = {k: (v if v is not None and not math.isnan(v) and v >= (MIN_GATE_SIZE - TOLERANCE) else MIN_GATE_SIZE) 
                                 for k,v in temp_sizes.items()}

            solved_arrival_times_cont = {pi: 0.0 for pi in dag.primary_inputs}
            solved_arrival_times_cont.update({wire: (var.value if var.value is not None and not math.isnan(var.value) else 0.0)
                                             for wire, var in arrival_times_vars.items()})
            
            solved_area_cont = None
            if total_area_var is not None:
                solved_area_cont = total_area_var.value
                if solved_area_cont is None or math.isnan(solved_area_cont):
                    solved_area_cont = sum(s for s in solved_sizes_cont.values() if s is not None and not math.isnan(s))
            
            return status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont
        else:
            return status, None, None, None, None
    except cp.error.SolverError as e:
        print(f"CVXPY Solver Error: {e}")
        return "SolverError", None, None, None, None
    except Exception as e:
        print(f"Unexpected error during CVXPY solve: {e}")
        return "UnexpectedSolveError", None, None, None, None

def solve_gp_for_twall(dag, C_load_fixed_rel, verbose_solver=False):
    print("\n--- Phase 1: Solving for T_wall (Minimum Delay) ---")
    result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel)
    if result is None or result[0] is None: return "SetupError", None, None, None, None, None
    gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors = result
    if not gate_sizes_vars: return "NoGates", 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, cap_factors
    
    problem = cp.Problem(cp.Minimize(T_max_delay_var), constraints)
    status, final_delay, _, sizes, ats = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, verbose=verbose_solver)
    return status, final_delay, sizes, ats, p_params, cap_factors

def solve_gp_for_min_area(dag, C_load_fixed_rel, T_spec_value, verbose_solver=False):
    print(f"\n--- Phase 1: Solving for Minimum Area (T_spec = {T_spec_value:.4f}) ---")
    result = setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=T_spec_value)
    if result is None or result[0] is None: return "SetupError", None, None, None, None, None, None
    gate_sizes_vars, arrival_times_vars, T_max_delay_var, constraints, p_params, cap_factors = result
    if not gate_sizes_vars: return "NoGates", 0.0, 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, cap_factors
    
    total_area_var = cp.sum([s_var for s_var in gate_sizes_vars.values()])
    problem = cp.Problem(cp.Minimize(total_area_var), constraints)
    status, delay, area, sizes, ats = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag, total_area_var=total_area_var, verbose=verbose_solver)
    
    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and delay is not None and delay > T_spec_value * (1 + TOLERANCE * 10):
        status = f"{status}_TSPEC_VIOLATED_POST_SOLVE"
    return status, area, delay, sizes, ats, p_params, cap_factors

# -----------------------------------------------------------------------------
# Phase 2: Discrete Gate Sizing (Helper functions for slacks, ATs, RTs)
# -----------------------------------------------------------------------------
def calculate_required_times(arrival_times, circuit_delay_target, dag, discrete_sizes, p_params, cap_factors, C_load_fixed_rel):
    required_times = {po_wire: circuit_delay_target for po_wire in dag.primary_outputs}
    sorted_gate_names = topological_sort(dag)
    if sorted_gate_names is None: return {w: -float('inf') for w in dag.wire_nodes}

    for gate_name in reversed(sorted_gate_names):
        gate_info = dag.gates.get(gate_name)
        if not gate_info: continue
        output_wire = gate_info['output']
        rt_output = required_times.get(output_wire, circuit_delay_target if output_wire in dag.primary_outputs else float('inf'))
        gate_delay_val = calculate_gate_delay(gate_name, discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        if math.isinf(gate_delay_val):
            for input_wire in gate_info['inputs']: required_times[input_wire] = -float('inf')
            continue
        rt_inputs = rt_output - gate_delay_val
        for input_wire in gate_info['inputs']:
            required_times[input_wire] = min(required_times.get(input_wire, float('inf')), rt_inputs)
    return required_times

def calculate_slacks(arrival_times, required_times, dag):
    slacks = {f"PI:{pi}": required_times.get(pi, float('inf')) - 0.0 for pi in dag.primary_inputs}
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        at = arrival_times.get(output_wire)
        rt = required_times.get(output_wire)
        slacks[gate_name] = rt - at if at is not None and rt is not None else -float('inf')
    return slacks

def calculate_circuit_delay_slacks_and_ats_rts(discrete_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=None):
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

# -----------------------------------------------------------------------------
# Phase 2: Multi-Move Heuristic
# -----------------------------------------------------------------------------
def multi_move_gate_sizing(dag, p_params, cap_factors, C_load_fixed_rel,
                           initial_discrete_sizes, T_spec, gate_size_variants,
                           max_iterations=10):
    print(f"\n--- Phase 2: Multi-Move Discrete Sizing (T_spec = {T_spec:.4f}) ---")
    current_sizes = initial_discrete_sizes.copy()
    best_sizes_meeting_tspec = initial_discrete_sizes.copy()
    
    current_delay, current_slacks, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
        current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec)
    current_area = sum(current_sizes.values())
    
    best_area_meeting_tspec = current_area if current_delay <= T_spec else float('inf')
    if current_delay <= T_spec: best_sizes_meeting_tspec = current_sizes.copy()

    print(f"Multi-Move Initial: Delay = {current_delay:.4f}, Area = {current_area:.2f}")

    if not dag.gates or not gate_size_variants: return initial_discrete_sizes

    for iteration in range(max_iterations):
        made_change_in_iter = False
        sorted_gate_names = sorted(dag.gates.keys(), key=lambda g: (current_slacks.get(g, float('inf')), g))

        for gate_name in sorted_gate_names:
            original_size = current_sizes[gate_name]
            
            best_local_candidate_size = original_size
            best_local_metric_val = (current_delay, current_area) # (delay, area) tuple for comparison

            for new_size_candidate in gate_size_variants:
                if new_size_candidate == original_size: continue
                
                current_sizes[gate_name] = new_size_candidate
                eval_delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                    current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec)
                eval_area = sum(current_sizes.values())

                candidate_is_better = False
                current_best_delay_local, current_best_area_local = best_local_metric_val

                if eval_delay <= T_spec: # Candidate meets T_spec
                    if current_best_delay_local > T_spec: # Previous best did not meet T_spec
                        candidate_is_better = True
                    elif eval_area < current_best_area_local: # Meets T_spec and better area
                        candidate_is_better = True
                    elif eval_area == current_best_area_local and eval_delay < current_best_delay_local: # Meets T_spec, same area, better delay
                        candidate_is_better = True
                else: # Candidate does NOT meet T_spec
                    if current_best_delay_local > T_spec: # Previous best also did not meet T_spec
                        if eval_delay < current_best_delay_local: # Better delay
                            candidate_is_better = True
                        elif eval_delay == current_best_delay_local and eval_area < current_best_area_local: # Same delay, better area
                            candidate_is_better = True
                
                if candidate_is_better:
                    best_local_candidate_size = new_size_candidate
                    best_local_metric_val = (eval_delay, eval_area)
            
            # Apply the best change found for this gate
            if best_local_candidate_size != original_size:
                current_sizes[gate_name] = best_local_candidate_size
                made_change_in_iter = True
                # Update global state after this gate's change
                current_delay, current_slacks, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                    current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec)
                current_area = sum(current_sizes.values())

            # Revert if not making a permanent change, or update if it was made
            current_sizes[gate_name] = best_local_candidate_size


        # After iterating all gates, check if overall T_spec is met and update best_sizes_meeting_tspec
        if current_delay <= T_spec:
            if current_area < best_area_meeting_tspec:
                best_area_meeting_tspec = current_area
                best_sizes_meeting_tspec = current_sizes.copy()
                print(f"  Iter {iteration+1} new best T_spec solution: Delay={current_delay:.4f}, Area={current_area:.2f}")
        
        if not made_change_in_iter:
            print(f"Multi-Move converged in iteration {iteration + 1}.")
            break
    
    if iteration == max_iterations -1 : print("Multi-Move reached max iterations.")

    # Return the best solution found that meets T_spec, or the last state if T_spec was never met by best_sizes_meeting_tspec
    if best_area_meeting_tspec == float('inf'): # T_spec never met by a recorded "best"
        print(f"Multi-Move Warning: Final best_sizes_meeting_tspec did not meet T_spec. Returning last configuration.")
        # Ensure current_delay and current_area reflect the state of current_sizes
        current_delay_final, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(current_sizes, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec)
        current_area_final = sum(current_sizes.values())
        print(f"Multi-Move Final (last state): Delay = {current_delay_final:.4f}, Area = {current_area_final:.2f}")
        return current_sizes
    else:
        final_delay_check,_,_,_ = calculate_circuit_delay_slacks_and_ats_rts(best_sizes_meeting_tspec, dag, p_params, cap_factors, C_load_fixed_rel, T_target=T_spec)
        final_area_check = sum(best_sizes_meeting_tspec.values())
        print(f"Multi-Move Final (best T_spec met): Delay = {final_delay_check:.4f}, Area = {final_area_check:.2f}")
        return best_sizes_meeting_tspec

# -----------------------------------------------------------------------------
# Phase 2: GP-based Branch & Bound (like phase2.py)
# -----------------------------------------------------------------------------
class BnbNode:
    def __init__(self, name, bnb_constraints, constrained_gate_names_list):
        self.name = name
        self.bnb_constraints = bnb_constraints # List of tuples, e.g., [('g1', '<=', 5.0)]
        self.constrained_gate_names = constrained_gate_names_list

    def __lt__(self, other): # For priority queue if used, not strictly needed for simple stack
        return len(self.constrained_gate_names) < len(other.constrained_gate_names)

def solve_gp_min_area_bnb_subproblem(dag, C_load_fixed_rel, T_spec_value,
                                     p_params_global, cap_factors_global,
                                     additional_bnb_constraints_tuples,
                                     verbose_solver=False):
    gate_sizes_vars, arrival_times_vars, T_max_delay_var, base_constraints, _, _ = \
        setup_gp_parameters_and_constraints(dag, C_load_fixed_rel, T_spec_value=T_spec_value)

    if gate_sizes_vars is None: return "SubproblemSetupError", None, None, None, None
    current_constraints = list(base_constraints)

    for gate_name, op_str, value in additional_bnb_constraints_tuples:
        if gate_name in gate_sizes_vars:
            s_var = gate_sizes_vars[gate_name]
            if op_str == '<=': current_constraints.append(s_var <= value)
            elif op_str == '>=': current_constraints.append(s_var >= value)
        else: # Gate in B&B constraint not found, could mean infeasible path earlier
            return "ConstrainedGateMissing", None, None, None, None


    if not gate_sizes_vars: return "NoGatesInSubproblem", 0.0, 0.0, {}, {}
    area_terms = [s_var for s_var in gate_sizes_vars.values()]
    total_area_var = cp.sum(area_terms) if area_terms else 0
    objective = cp.Minimize(total_area_var)
    problem = cp.Problem(objective, current_constraints)

    return solve_gp_problem(problem, gate_sizes_vars, arrival_times_vars, T_max_delay_var, dag,
                            total_area_var=total_area_var, verbose=verbose_solver)

def is_solution_integer_bnb(solved_sizes_dict, tolerance=TOLERANCE):
    if not solved_sizes_dict: return True
    for size_val in solved_sizes_dict.values():
        if size_val is None or abs(size_val - round(size_val)) > tolerance:
            return False
    return True

def select_branching_gate_bnb(solved_sizes_dict, already_constrained_gate_names):
    max_frac_val = -1.0
    gate_to_branch_on = None
    if not solved_sizes_dict: return None
    
    sorted_gate_names = sorted(solved_sizes_dict.keys()) # Deterministic choice
    for gate_name in sorted_gate_names:
        if gate_name in already_constrained_gate_names: continue
        size_val = solved_sizes_dict[gate_name]
        if size_val is None: continue
        frac_part = abs(size_val - round(size_val))
        if frac_part > TOLERANCE:
            if frac_part > max_frac_val:
                max_frac_val = frac_part
                gate_to_branch_on = gate_name
    return gate_to_branch_on

def gp_branch_and_bound_stop_first(dag, p_params_global, cap_factors_global, C_load_fixed_rel,
                                   T_spec, time_limit_seconds=1800, verbose_solver=False):
    print(f"\n--- GP-based Branch & Bound (Stop-at-First) for T_spec = {T_spec:.4f} ---")
    start_overall_time = time.time()
    initial_bnb_node = BnbNode("root", [], [])
    lifo_stack = [initial_bnb_node]
    nodes_processed_count = 0

    while lifo_stack:
        current_bnb_node = lifo_stack.pop()
        nodes_processed_count += 1

        if (time.time() - start_overall_time) > time_limit_seconds:
            print(f"B&B: Time limit ({time_limit_seconds}s) reached. Processed {nodes_processed_count} nodes.")
            return None, None 

        status, area_val, delay_val, sizes_val, _ = solve_gp_min_area_bnb_subproblem(
            dag, C_load_fixed_rel, T_spec, p_params_global, cap_factors_global,
            current_bnb_node.bnb_constraints, verbose_solver=verbose_solver)

        if status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] or area_val is None or delay_val is None or sizes_val is None:
            continue
        if delay_val > T_spec * (1 + TOLERANCE * 10): # Check T_spec violation with tolerance
            continue

        if is_solution_integer_bnb(sizes_val):
            final_integer_sizes = {name: round(val) for name, val in sizes_val.items()}
            actual_delay_int, _ = calculate_circuit_delay_discrete(final_integer_sizes, dag, p_params_global, cap_factors_global, C_load_fixed_rel)
            actual_area_int = sum(final_integer_sizes.values())
            print(f"B&B: FIRST INTEGER SOLUTION FOUND (Node {current_bnb_node.name})!")
            print(f"  Area (discrete) = {actual_area_int:.2f}, Relaxed GP Area = {area_val:.2f}")
            print(f"  Delay (discrete) = {actual_delay_int:.4f}, Relaxed GP Delay = {delay_val:.4f}")
            print(f"  Explored {nodes_processed_count} nodes.")
            if actual_delay_int > T_spec * (1 + TOLERANCE * 10) :
                 print(f"  WARNING: Final integer solution delay {actual_delay_int:.4f} may violate T_spec {T_spec:.4f} after rounding.")
            return final_integer_sizes, actual_area_int

        gate_to_branch = select_branching_gate_bnb(sizes_val, current_bnb_node.constrained_gate_names)
        if gate_to_branch is None: continue

        continuous_val_for_branch_gate = sizes_val[gate_to_branch]
        floor_branch_val = math.floor(continuous_val_for_branch_gate)
        ceil_branch_val = math.ceil(continuous_val_for_branch_gate)

        if ceil_branch_val <= MAX_GATE_SIZE and ceil_branch_val >= MIN_GATE_SIZE: # Ensure ceil is valid
            right_bnb_constraints = current_bnb_node.bnb_constraints + [(gate_to_branch, '>=', ceil_branch_val)]
            right_constrained_names = current_bnb_node.constrained_gate_names + [gate_to_branch]
            right_node = BnbNode(f"{current_bnb_node.name}/{gate_to_branch}>={ceil_branch_val}", right_bnb_constraints, right_constrained_names)
            lifo_stack.append(right_node)

        if floor_branch_val >= MIN_GATE_SIZE and floor_branch_val <= MAX_GATE_SIZE : # Ensure floor is valid
            left_bnb_constraints = current_bnb_node.bnb_constraints + [(gate_to_branch, '<=', floor_branch_val)]
            left_constrained_names = current_bnb_node.constrained_gate_names + [gate_to_branch]
            left_node = BnbNode(f"{current_bnb_node.name}/{gate_to_branch}<={floor_branch_val}", left_bnb_constraints, left_constrained_names)
            lifo_stack.append(left_node)
            
    print(f"B&B: Explored {nodes_processed_count} nodes. No integer solution found meeting criteria.")
    return None, None

def calculate_area(sizes_dict):
    if not sizes_dict: return 0.0
    return sum(sizes_dict.values())

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Default to c17.txt if no argument provided, assuming it's in a subdir
        script_dir = os.path.dirname(__file__) if "__file__" in locals() else "."
        test_file_path = os.path.join(script_dir, "ISCAS_Circuits", "c17.txt")
        if not os.path.exists(test_file_path):
            print(f"Default netlist {test_file_path} not found.")
            # Fallback to expecting it in current dir or a simple relative path
            test_file_path = "c17.txt" 
            if not os.path.exists(test_file_path):
                 print("Usage: python your_script_name.py <path_to_verilog_netlist.v>")
                 print(f"Also tried default: {test_file_path}, not found.")
                 sys.exit(1)
        netlist_file = test_file_path
        print(f"No netlist provided, using default: {netlist_file}")
    else:
        netlist_file = sys.argv[1]

    if not os.path.exists(netlist_file):
        print(f"Error: Netlist file '{netlist_file}' not found.")
        sys.exit(1)

    print(f"Parsing Verilog netlist: {netlist_file}")
    dag = DAG.parse_verilog_netlist(netlist_file)
    if not dag.gates:
        print("No gates found in the netlist. Exiting.")
        sys.exit(1)
    print(f"Parsed {len(dag.gates)} gates, {len(dag.primary_inputs)} PIs, {len(dag.primary_outputs)} POs.")

    status_twall, t_wall_continuous, sizes_twall_cont, ats_twall_cont, p_params, cap_factors = \
        solve_gp_for_twall(dag, DEFAULT_FIXED_OUTPUT_LOAD, verbose_solver=SOLVER_VERBOSE)
    if status_twall not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] or t_wall_continuous is None:
        print(f"Error: Failed to solve for T_wall. Status: {status_twall}. Exiting.")
        sys.exit(1)
    print(f"GP T_wall (Continuous): Status = {status_twall}, Delay = {t_wall_continuous:.4f}")
    sizes_twall_discrete = discretize_sizes(sizes_twall_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
    delay_twall_discrete, ats_twall_discrete = calculate_circuit_delay_discrete(
        sizes_twall_discrete, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
    area_twall_discrete = calculate_area(sizes_twall_discrete)
    print(f"GP T_wall (Discrete): Delay = {delay_twall_discrete:.4f}, Area = {area_twall_discrete:.2f}")
    
    T_spec_gp = t_wall_continuous * 1.30
    print(f"Using T_spec = {T_spec_gp:.4f} for subsequent optimizations.")
    status_minarea, area_minarea_cont, delay_minarea_cont, sizes_minarea_cont, ats_minarea_cont, _, _ = \
        solve_gp_for_min_area(dag, DEFAULT_FIXED_OUTPUT_LOAD, T_spec_gp, verbose_solver=SOLVER_VERBOSE)

    initial_sizes_for_phase2 = None
    T_spec_phase2 = T_spec_gp

    if status_minarea in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and area_minarea_cont is not None:
        print(f"GP MinArea (Continuous): Status = {status_minarea}, Area = {area_minarea_cont:.2f}, Delay = {delay_minarea_cont:.4f}")
        sizes_minarea_discrete = discretize_sizes(sizes_minarea_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
        delay_minarea_discrete, _ = calculate_circuit_delay_discrete(
            sizes_minarea_discrete, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
        area_minarea_discrete = calculate_area(sizes_minarea_discrete)
        print(f"GP MinArea (Discrete): Area = {area_minarea_discrete:.2f}, Delay = {delay_minarea_discrete:.4f}")
        initial_sizes_for_phase2 = sizes_minarea_discrete.copy()
        if delay_minarea_discrete > T_spec_gp * (1 + TOLERANCE * 10) :
            print(f"Warning: Discretized GP MinArea solution (Delay={delay_minarea_discrete:.4f}) violates T_spec ({T_spec_gp:.4f}).")
    else:
        print(f"Warning: GP MinArea optimization issue (Status: {status_minarea}). Using T_wall discrete solution for Phase 2.")
        initial_sizes_for_phase2 = sizes_twall_discrete.copy()

    gate_size_variants_list = sorted(list(set(np.round(np.logspace(np.log10(MIN_GATE_SIZE), np.log10(MAX_GATE_SIZE), num=10)).astype(int))))
    if MIN_GATE_SIZE not in gate_size_variants_list: gate_size_variants_list.insert(0,int(MIN_GATE_SIZE))
    if MAX_GATE_SIZE not in gate_size_variants_list: gate_size_variants_list.append(int(MAX_GATE_SIZE))
    gate_size_variants_list = sorted(list(set(g for g in gate_size_variants_list if g >= MIN_GATE_SIZE and g <= MAX_GATE_SIZE)))
    if not gate_size_variants_list : gate_size_variants_list = [int(MIN_GATE_SIZE)]


    delay_check_init_p2, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(initial_sizes_for_phase2, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_phase2)
    area_check_init_p2 = calculate_area(initial_sizes_for_phase2)
    print(f"Initial solution for Phase 2: Delay={delay_check_init_p2:.4f}, Area={area_check_init_p2:.2f} (Targeting T_spec={T_spec_phase2:.4f})")

    sizes_multimove = multi_move_gate_sizing(
        dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD,
        initial_sizes_for_phase2, T_spec_phase2, gate_size_variants_list, max_iterations=20)
    delay_multimove, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
        sizes_multimove, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_phase2)
    area_multimove = calculate_area(sizes_multimove)
    print(f"Multi-Move Result: Delay = {delay_multimove:.4f}, Area = {area_multimove:.2f} "
          f"({'T_spec MET' if delay_multimove <= T_spec_phase2 * (1 + TOLERANCE * 10) else 'T_spec NOT MET'})")

    run_gp_branch_and_bound = True # Set to True to run the new GP-based B&B
    sizes_bnb, area_bnb = None, None
    if run_gp_branch_and_bound:
        print("\nAttempting GP-based Branch & Bound (stop-at-first)...")
        # Note: This B&B does not use initial_sizes_for_phase2 for pruning in stop-at-first.
        sizes_bnb, area_bnb = gp_branch_and_bound_stop_first(
            dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD,
            T_spec_phase2, 
            time_limit_seconds=max(180, len(dag.gates) * 10), # Dynamic time limit
            verbose_solver=False 
        )
        if sizes_bnb and area_bnb is not None:
            delay_bnb, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                sizes_bnb, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD, T_target=T_spec_phase2)
            print(f"GP Branch & Bound Result: Delay = {delay_bnb:.4f}, Area = {area_bnb:.2f} "
                  f"({'T_spec MET' if delay_bnb <= T_spec_phase2 * (1 + TOLERANCE * 10) else 'T_spec NOT MET'})")
        else:
            print("GP Branch & Bound: No integer solution found or timed out.")
            
    print("\n--- Summary of Results ---")
    print(f"GP T_wall (Discrete): Delay = {delay_twall_discrete:<7.4f}, Area = {area_twall_discrete:<7.2f}")
    if 'area_minarea_discrete' in locals():
        print(f"GP MinArea (Discrete, T_spec={T_spec_gp:.2f}): Delay = {delay_minarea_discrete:<7.4f}, Area = {area_minarea_discrete:<7.2f}")
    print(f"Multi-Move (T_spec={T_spec_phase2:.2f}): Delay = {delay_multimove:<7.4f}, Area = {area_multimove:<7.2f}")
    if run_gp_branch_and_bound and area_bnb is not None:
        # Re-calculate delay for summary to be sure
        delay_bnb_summary, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(sizes_bnb, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD)
        print(f"GP Branch & Bound (T_spec={T_spec_phase2:.2f}): Delay = {delay_bnb_summary:<7.4f}, Area = {area_bnb:<7.2f}")

    print("\nScript finished.")
