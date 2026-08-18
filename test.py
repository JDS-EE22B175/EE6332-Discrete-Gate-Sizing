# -*- coding: utf-8 -*-
"""
EE6332 Project Phase 1: GP-based Gate Sizing (v5 - Mosek Version, v4 Area Logic, Param Fix 2)

Combines Verilog netlist parsing with GP formulation using CVXPY.
Uses Logical Effort (g, p) model.
Adds Max Input Capacitance Constraint.
Uses Area definition = Sum(size) like v4 [paste-2.txt].
Updates Delay formula (d = p + C_load_rel / s).
Adds Critical Path identification.
Uses MOSEK SOLVER with corrected parameter passing.
"""

import re
from collections import defaultdict, deque
import cvxpy as cp
import numpy as np
import math
import traceback # For detailed error prints

# -----------------------------------------------------------------------------
# Verilog Netlist Parser (Handles Positional Ports) - No changes needed
# -----------------------------------------------------------------------------
class DAG:
    # ... (DAG class remains the same) ...
    def __init__(self):
        self.graph = defaultdict(list)
        self.reverse_graph = defaultdict(list)
        self.gates = {} # {'type': gate_type, 'num_inputs': n, 'output': output_wire, 'inputs': [input_wires]}
        self.wire_to_gate = {}
        self.wire_fanout_gates = defaultdict(list)
        self.primary_inputs = []
        self.primary_outputs = []
        self.wire_nodes = set()
        self.pi_fanout_gates = defaultdict(list)

    def add_gate(self, gate_type, inst_name, output, inputs):
        # ... (add_gate logic remains the same) ...
        if inst_name in self.gates:
            print(f"Warning: Gate instance '{inst_name}' redefined.")
            return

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

        if output in self.wire_to_gate: print(f"Warning: Multiple gates driving wire '{output}'.")
        self.wire_to_gate[output] = inst_name

        for inp_wire in inputs:
            if inp_wire in self.wire_to_gate:
                source_gate_inst = self.wire_to_gate[inp_wire]
                self.graph[source_gate_inst].append(inst_name)
                self.reverse_graph[inst_name].append(source_gate_inst)
            elif inp_wire in self.primary_inputs:
                 self.pi_fanout_gates[inp_wire].append(inst_name)

            self.wire_fanout_gates[inp_wire].append(inst_name)

def parse_verilog_netlist(file_path):
    # ... (parse_verilog_netlist logic remains the same) ...
    dag = DAG()
    print(f"Parsing Verilog netlist: {file_path}")
    try:
        with open(file_path, 'r') as file:
            lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]
        content = "\n".join(lines)

        module_match = re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL)
        if module_match: print(f"  Found module: {module_match.group(1)}")

        input_match = re.search(r'input\s+(.*?);', content, re.DOTALL)
        if input_match:
            input_str = input_match.group(1).replace('\n', '').replace(' ', '')
            dag.primary_inputs = [inp.strip() for inp in input_str.split(',') if inp.strip()]
            dag.wire_nodes.update(dag.primary_inputs)
            print(f"  Found Primary Inputs: {dag.primary_inputs}")
        else: print("  Warning: Could not find primary input declarations.")

        output_match = re.search(r'output\s+(.*?);', content, re.DOTALL)
        if output_match:
            output_str = output_match.group(1).replace('\n', '').replace(' ', '')
            dag.primary_outputs = [out.strip() for out in output_str.split(',') if out.strip()]
            dag.wire_nodes.update(dag.primary_outputs)
            print(f"  Found Primary Outputs: {dag.primary_outputs}")
        else: print("  Warning: Could not find primary output declarations.")

        wire_match = re.search(r'wire\s+(.*?);', content, re.DOTALL)
        if wire_match:
             wire_str = wire_match.group(1).replace('\n', '').replace(' ', '')
             declared_wires = {w.strip() for w in wire_str.split(',') if w.strip()}
             dag.wire_nodes.update(declared_wires)
             print(f"  Found Declared Wires: {declared_wires}")

        gate_pattern = re.compile(
            r'^\s*(\w+)\s+(\w+)\s*\((.*?)\);',
            re.IGNORECASE | re.MULTILINE
        )

        gates_found = 0
        for match in gate_pattern.finditer(content):
            gate_type = match.group(1).lower()
            if gate_type in ['module', 'input', 'output', 'wire', 'endmodule']: continue

            inst_name = match.group(2)
            ports_str = match.group(3)
            ports = [p.strip() for p in ports_str.split(',') if p.strip()]

            if not ports: continue

            output_wire = ports[0]
            input_wires = ports[1:]

            if not input_wires and gate_type in ['inv', 'buf', 'not', 'buffer'] and len(ports) == 2:
                 output_wire = ports[0]; input_wires = [ports[1]]
            elif not input_wires and gate_type in ['inv', 'buf', 'not', 'buffer']:
                 print(f"  Warning: Gate '{inst_name}' ({gate_type}) needs 2 ports. Skipping."); continue
            elif not input_wires:
                 print(f"  Warning: Gate '{inst_name}' ({gate_type}) has output but no inputs. Skipping."); continue

            dag.add_gate(gate_type, inst_name, output_wire, input_wires)
            gates_found += 1

        print(f"Parsing complete. Gates found: {gates_found}. Total gates stored: {len(dag.gates)}. Total wires: {len(dag.wire_nodes)}")
        dag.wire_nodes.update(dag.primary_inputs)
        dag.wire_nodes.update(dag.primary_outputs)
        if gates_found == 0 and len(dag.gates) == 0 : return None
        return dag

    except FileNotFoundError: print(f"Error: File '{file_path}' not found."); return None
    except Exception as e: print(f"Error parsing Verilog file: {e}"); traceback.print_exc(); return None

# -----------------------------------------------------------------------------
# Gate Delay and Capacitance Models (Logical Effort) - No changes needed
# -----------------------------------------------------------------------------
P_INV = 1.0

def get_gate_parasitic_delay(gate_type, num_inputs):
    # ... (same as before) ...
    if gate_type in ["inv", "buf"]: return 1.0 * P_INV
    elif gate_type == "nand": return num_inputs * P_INV
    elif gate_type == "nor": return num_inputs * P_INV
    elif gate_type == "xor": return 4.0 * P_INV
    elif gate_type == "xnor": return 4.0 * P_INV
    elif gate_type == "and": return (num_inputs + 1) * P_INV
    elif gate_type == "or": return (num_inputs + 1) * P_INV
    else: print(f"Warning: Unknown gate '{gate_type}' for parasitic delay. Using p=1.0."); return 1.0 * P_INV

def get_gate_logical_effort(gate_type, num_inputs):
    # ... (same as before) ...
    if num_inputs <= 0: return 1.0
    if gate_type in ["inv", "buf"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type == "xor": return 4.0 if num_inputs == 2 else 4.0
    elif gate_type == "xnor": return 4.0 if num_inputs == 2 else 4.0
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0
    else: print(f"Warning: Unknown gate '{gate_type}' for logical effort. Using g=1.0."); return 1.0

C_unit = 3.0 # From paste-2.txt
MAX_INPUT_CAP = 50.0

# -----------------------------------------------------------------------------
# Helper Function for Calculating Gate Delay Post-Optimization - No changes needed
# -----------------------------------------------------------------------------
def calculate_final_gate_delay(gate_name, dag, final_sizes, p, g, C_load_fixed):
    # ... (same as before) ...
    if gate_name not in final_sizes or gate_name not in dag.gates:
        return 0.0

    gate_info = dag.gates[gate_name]
    output_wire = gate_info['output']
    s_g = final_sizes[gate_name]
    p_g = p[gate_name]
    g_g = g[gate_name]

    C_load_relative = 0.0
    fanout_gates = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gates:
         if fanout_gate_name in final_sizes:
             s_fanout = final_sizes[fanout_gate_name]
             g_fanout = g[fanout_gate_name]
             C_load_relative += g_fanout * s_fanout
         else:
              print(f"Warning (Delay Calc): Fanout gate '{fanout_gate_name}' not found.")

    if output_wire in dag.primary_outputs:
        C_load_relative += C_load_fixed

    if C_load_relative < C_unit:
        C_load_relative = C_unit

    if s_g is None or s_g <= 1e-9:
         print(f"Warning (Delay Calc): Gate {gate_name} has invalid size {s_g}. Returning large delay.")
         return float('inf')

    delay = p_g + C_load_relative / s_g
    return delay

# -----------------------------------------------------------------------------
# GP Setup Function (Using max_gate_size from paste-2.txt)
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed, T_spec_value=None):
    # ... (Setup logic mostly same as before) ...
    if not dag or not dag.gates:
         print("Error: DAG is empty or contains no gates.")
         return None, None, None, None, None, None

    gate_sizes = {name: cp.Variable(pos=True, name=f'size_{name}') for name in dag.gates}
    arrival_times = {wire: cp.Variable(pos=True, name=f'arrival_{wire}') for wire in dag.wire_nodes}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')

    p = {}
    g = {}
    print("  Calculating gate parameters (Logical Effort model)...")
    for name, info in dag.gates.items():
         gate_type = info['type']; num_inputs = info['num_inputs']
         p[name] = get_gate_parasitic_delay(gate_type, num_inputs)
         g[name] = get_gate_logical_effort(gate_type, num_inputs)

    constraints = []
    print("  Adding arrival time constraints...")
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']; s_g = gate_sizes[gate_name]
        C_load_terms = []
        fanout_gates = dag.wire_fanout_gates.get(output_wire, [])
        for fanout_gate_name in fanout_gates:
             if fanout_gate_name in gate_sizes:
                 s_fanout = gate_sizes[fanout_gate_name]; g_fanout = g[fanout_gate_name]
                 C_load_terms.append(g_fanout * s_fanout)
        if output_wire in dag.primary_outputs: C_load_terms.append(C_load_fixed)
        C_load_relative = cp.sum(C_load_terms) if C_load_terms else C_unit
        gate_delay = p[name] + (1/s_g) * C_load_relative

        max_input_arrival_vars = []
        has_pi_input = False
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs: has_pi_input = True
            elif input_wire in arrival_times: max_input_arrival_vars.append(arrival_times[input_wire])
            else: pass

        if max_input_arrival_vars:
            max_at_var = cp.Variable(pos=True, name=f"max_at_{gate_name}")
            for at in max_input_arrival_vars: constraints.append(at <= max_at_var)
            constraints.append(max_at_var + gate_delay <= arrival_times[output_wire])
        elif has_pi_input: constraints.append(gate_delay <= arrival_times[output_wire])
        else: constraints.append(gate_delay <= arrival_times[output_wire])

    print("  Adding circuit max delay capture constraints...")
    if not dag.primary_outputs: print("Error: No primary outputs found."); return None, None, None, None, None, None
    po_wires_in_at = 0
    for po_wire in dag.primary_outputs:
         if po_wire in arrival_times:
             constraints.append(arrival_times[po_wire] <= T_max_delay_var); po_wires_in_at += 1
    if po_wires_in_at == 0: print("Error: None of the primary outputs are driven."); return None, None, None, None, None, None

    if T_spec_value is not None:
        print(f"  Adding T_spec constraint: T_max_delay <= {T_spec_value:.4f}")
        constraints.append(T_max_delay_var <= T_spec_value)

    min_gate_size = 1.0
    max_gate_size = 64.0 # From paste-2.txt
    print(f"  Adding gate size constraints ({min_gate_size} <= size <= {max_gate_size})...")
    if not gate_sizes: print("Error: No gate size variables."); return None, None, None, None, None, None
    for s_g in gate_sizes.values():
        constraints.extend([s_g >= min_gate_size, s_g <= max_gate_size])

    print(f"  Adding max input capacitance constraints (<= {MAX_INPUT_CAP:.1f})...")
    for pi_wire in dag.primary_inputs:
        input_cap_terms = []
        gates_driven_by_pi = dag.pi_fanout_gates.get(pi_wire, [])
        for gate_inst_name in gates_driven_by_pi:
            if gate_inst_name in gate_sizes:
                s_inst = gate_sizes[gate_inst_name]; g_inst = g[gate_inst_name]
                input_cap_terms.append(s_inst * g_inst)
        if input_cap_terms: constraints.append(cp.sum(input_cap_terms) <= MAX_INPUT_CAP)

    if not constraints: print("Error: No constraints generated."); return None, None, None, None, None, None
    return gate_sizes, arrival_times, T_max_delay_var, constraints, p, g


# -----------------------------------------------------------------------------
# GP Solver Functions (Using Mosek, v4 Area Logic, Corrected Params v2)
# -----------------------------------------------------------------------------

def solve_gp_for_twall(dag, C_load_fixed):
    """Solves for T_wall using Mosek. Returns status, T_wall, sizes, arrival_times, p, g."""
    print("\nSetting up GP problem for T_wall...")
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p, g = setup_gp_parameters_and_constraints(
        dag, C_load_fixed
    )
    if gate_sizes is None: return "Setup Error", None, None, None, None, None

    objective = cp.Minimize(T_max_delay_var)
    print("Objective: Minimize T (circuit delay)")
    problem = cp.Problem(objective, constraints)

    print("\nSolving the GP problem for T_wall using Mosek...")
    try:
        # *** CORRECTED: Use 'MSK_IPAR_INTPNT_MAX_ITERATIONS' (plural) ***
        problem.solve(gp=True, solver=cp.MOSEK, verbose=True,
                      mosek_params={'MSK_DPAR_INTPNT_CO_TOL_DFEAS': 1e-8,
                                    'MSK_DPAR_INTPNT_CO_TOL_PFEAS': 1e-8,
                                    'MSK_DPAR_INTPNT_CO_TOL_REL_GAP': 1e-8,
                                    'MSK_IPAR_INTPNT_MAX_ITERATIONS': 200, # CORRECTED NAME [3, 5, 6, 7]
                                    'MSK_DPAR_OPTIMIZER_MAX_TIME': 60.0},
                      feastol=1e-8)
        print(f"Solver Status: {problem.status}")
        if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            max_violation = 0.0
            for constraint in constraints:
                if isinstance(constraint, cp.constraints.leq.Inequality):
                    try:
                        lhs_val = constraint.args[0].value
                        rhs_val = constraint.args[1].value
                        if lhs_val is not None and rhs_val is not None:
                            violation = np.max(lhs_val - rhs_val)
                            max_violation = max(max_violation, violation)
                        else:
                            print(f"  (Skipping violation check for constraint due to None value: {constraint})")
                    except Exception as e:
                        print(f"  (Violation check failed for constraint: {constraint}, Error: {e})")

            if max_violation > 1e-6:
                print(f"Warning: Large constraint violation detected post-solve: {max_violation}. Solution may be unreliable.")

            t_wall_value = T_max_delay_var.value
            solved_sizes = {name: var.value for name, var in gate_sizes.items()}
            solved_arrival_times = {wire: var.value for wire, var in arrival_times_vars.items()}

            if t_wall_value is None or any(v is None for v in solved_sizes.values()) or any(v is None for v in solved_arrival_times.values()):
                 print("Warning: Solver status optimal/inaccurate, but results *still* contain None (post-violation check).")
                 return problem.status, None, None, None, None, None
            print(f"Minimum Delay (T_wall): {t_wall_value:.4f} (normalized units)")
            return problem.status, t_wall_value, solved_sizes, solved_arrival_times, p, g
        else:
            print(f"Optimization failed. Status: {problem.status}")
            return problem.status, None, None, None, None, None
    except cp.SolverError as e:
        print(f"CVXPY SolverError: {e}")
        print("Mosek is likely not installed, licensed correctly, or could not solve.")
        return "Solver Setup Error", None, None, None, None, None
    except Exception as e:
        print(f"Error during GP solving: {e}")
        traceback.print_exc()
        return "Solver Error", None, None, None, None, None


def solve_gp_for_min_area(dag, C_load_fixed, T_spec_value):
    """Solves for min area using Mosek, using Area = Sum(size) logic from v4.
       Returns status, area, delay, sizes, arrival_times, p, g."""
    print(f"\nSetting up GP problem for Min Area (T_spec = {T_spec_value:.4f})...")
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p, g = setup_gp_parameters_and_constraints(
        dag, C_load_fixed, T_spec_value=T_spec_value
    )
    if gate_sizes is None: return "Setup Error", None, None, None, None, None, None

    area_terms = [s_var for name, s_var in gate_sizes.items()] # v4 Area logic
    total_area = cp.sum(area_terms)
    objective = cp.Minimize(total_area)
    print("Objective: Minimize Total Area (Sum of size - v4 logic)")

    problem = cp.Problem(objective, constraints)

    print("\nSolving the GP problem for minimum area using Mosek...")
    try:
        # *** CORRECTED: Use 'MSK_IPAR_INTPNT_MAX_ITERATIONS' (plural) ***
        problem.solve(gp=True, solver=cp.MOSEK, verbose=True,
                      mosek_params={'MSK_DPAR_INTPNT_CO_TOL_DFEAS': 1e-8,
                                    'MSK_DPAR_INTPNT_CO_TOL_PFEAS': 1e-8,
                                    'MSK_DPAR_INTPNT_CO_TOL_REL_GAP': 1e-8,
                                    'MSK_IPAR_INTPNT_MAX_ITERATIONS': 200, # CORRECTED NAME [3, 5, 6, 7]
                                    'MSK_DPAR_OPTIMIZER_MAX_TIME': 60.0},
                      feastol=1e-8)
        print(f"Solver Status: {problem.status}")
        if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            max_violation = 0.0
            for constraint in constraints:
                 if isinstance(constraint, cp.constraints.leq.Inequality):
                    try:
                        lhs_val = constraint.args[0].value
                        rhs_val = constraint.args[1].value
                        if lhs_val is not None and rhs_val is not None:
                            violation = np.max(lhs_val - rhs_val)
                            max_violation = max(max_violation, violation)
                        else:
                             print(f"  (Skipping violation check for constraint due to None value: {constraint})")
                    except Exception as e:
                         print(f"  (Violation check failed for constraint: {constraint}, Error: {e})")

            if max_violation > 1e-6:
                print(f"Warning: Large constraint violation detected post-solve: {max_violation}. Solution may be unreliable.")

            solved_area = total_area.value
            final_delay = T_max_delay_var.value
            solved_sizes = {name: var.value for name, var in gate_sizes.items()}
            solved_arrival_times = {wire: var.value for wire, var in arrival_times_vars.items()}

            if solved_area is None or final_delay is None or any(v is None for v in solved_sizes.values()) or any(v is None for v in solved_arrival_times.values()):
                 print("Warning: Solver status optimal/inaccurate, but results *still* contain None (post-violation check).")
                 if final_delay is not None and final_delay > T_spec_value * 1.001 : print(f"  -> Achieved delay {final_delay:.4f} > T_spec {T_spec_value:.4f}. Infeasible?")
                 return problem.status, None, None, None, None, None, None
            print(f"Minimum Area: {solved_area:.4f} (Using v4 Area = Sum(size))")
            print(f"Achieved Delay: {final_delay:.4f} (Constraint was T <= {T_spec_value:.4f})")
            return problem.status, solved_area, final_delay, solved_sizes, solved_arrival_times, p, g
        elif problem.status == cp.INFEASIBLE:
             print(f"Optimization failed: Problem INFEASIBLE. T_spec ({T_spec_value:.4f}) likely too tight.")
             return problem.status, None, None, None, None, None, None
        else:
            print(f"Optimization failed. Status: {problem.status}")
            return problem.status, None, None, None, None, None, None
    except cp.SolverError as e:
        print(f"CVXPY SolverError: {e}")
        print("Mosek is likely not installed, licensed correctly, or could not solve.")
        return "Solver Setup Error", None, None, None, None, None, None
    except Exception as e:
        print(f"Error during GP solving: {e}")
        traceback.print_exc()
        return "Solver Error", None, None, None, None, None, None


# -----------------------------------------------------------------------------
# Critical Path Identification Function - No changes needed
# -----------------------------------------------------------------------------
def find_critical_paths(dag, final_arrival_times, final_sizes, p, g, C_load_fixed, tolerance=1e-6):
    # ... (same as before) ...
    print("\nIdentifying critical path(s)...")
    if not final_arrival_times or not dag.primary_outputs:
        print("Error: Missing arrival times or primary outputs.")
        return []

    max_arrival_time = 0.0
    critical_po_wires = []
    for po_wire in dag.primary_outputs:
        at = final_arrival_times.get(po_wire)
        if at is not None:
            if abs(at - max_arrival_time) < tolerance:
                 critical_po_wires.append(po_wire)
            elif at > max_arrival_time:
                 max_arrival_time = at
                 critical_po_wires = [po_wire]

    if not critical_po_wires:
        print(f"Error: Could not determine critical primary outputs.")
        return []

    print(f"  Max arrival time (Circuit Delay): {max_arrival_time:.6f}")
    print(f"  Critical Primary Output(s): {critical_po_wires}")

    all_critical_paths = []
    queue = deque()

    for po_wire in critical_po_wires:
        if po_wire in dag.wire_to_gate:
            start_gate = dag.wire_to_gate[po_wire]
            queue.append([start_gate])
        else:
            print(f"  Warning: Critical PO '{po_wire}' is not driven by any gate?")

    processed_paths = 0
    max_paths_to_find = 1000

    while queue and processed_paths < max_paths_to_find:
        current_path = queue.popleft()
        current_gate_name = current_path[-1]
        current_gate_info = dag.gates[current_gate_name]
        output_wire = current_gate_info['output']
        current_output_at = final_arrival_times.get(output_wire)

        if current_output_at is None:
             print(f"Warning: Missing arrival time for {output_wire}, cannot backtrack from {current_gate_name}.")
             continue

        current_gate_delay = calculate_final_gate_delay(current_gate_name, dag, final_sizes, p, g, C_load_fixed)
        expected_input_at = current_output_at - current_gate_delay

        found_critical_predecessor = False
        for input_wire in current_gate_info['inputs']:
            input_at = final_arrival_times.get(input_wire)

            if input_wire in dag.primary_inputs:
                if abs(expected_input_at - 0.0) < tolerance:
                    final_path = current_path[::-1]
                    all_critical_paths.append(final_path)
                    found_critical_predecessor = True
                    processed_paths += 1
                continue

            if input_wire in dag.wire_to_gate:
                pred_gate_name = dag.wire_to_gate[input_wire]
                pred_output_at = final_arrival_times.get(input_wire)

                if pred_output_at is None: continue

                if abs(pred_output_at - expected_input_at) < tolerance:
                    new_path = current_path + [pred_gate_name]
                    queue.append(new_path)
                    found_critical_predecessor = True

    if processed_paths >= max_paths_to_find:
         print(f"Warning: Reached critical path limit ({max_paths_to_find}). Results may be incomplete.")

    unique_paths = []
    seen_paths = set()
    for path in all_critical_paths:
         path_tuple = tuple(path)
         if path_tuple not in seen_paths:
             unique_paths.append(path)
             seen_paths.add(path_tuple)

    print(f"  Found {len(unique_paths)} unique critical path(s).")
    return unique_paths


# -----------------------------------------------------------------------------
# Main Execution - No changes needed in logic flow
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # ... (main logic remains the same) ...
    try: netlist_file = input("Enter the path to the Verilog netlist file: ")
    except EOFError: print("No input file provided."); exit()

    fixed_output_load = 1000.0
    print(f"\n--- Configuration ---")
    print(f"Netlist: {netlist_file}")
    print(f"Fixed PO Load: {fixed_output_load:.1f} (relative units)")
    print(f"Max PI Load: {MAX_INPUT_CAP:.1f} (relative units)")
    print(f"Gate Size Definition: Relative to unit gate of same type")
    print(f"Area Definition: Sum(size) - v4 logic") # Updated area definition note
    print(f"SOLVER: MOSEK")
    print(f"--------------------\n")

    circuit_dag = parse_verilog_netlist(netlist_file)

    if circuit_dag and circuit_dag.gates:
        status_twall, T_wall, sizes_twall, at_twall, p_twall, g_twall = solve_gp_for_twall(circuit_dag, fixed_output_load)

        if status_twall == "Solver Setup Error":
            print("\nExiting due to Mosek setup error.")
            exit()

        if T_wall is not None:
            print(f"\n===> Calculated T_wall = {T_wall:.6f}\n")

            Tspec_ratios = [1.05, 1.1, 1.2, 1.3, 1.4, 1.5]
            results_min_area = {}

            target_ratio_for_crit_path = 1.2
            print(f"\n*** Will analyze critical path for Tspec ratio: {target_ratio_for_crit_path} ***\n")

            final_sizes_for_crit_path = None
            final_at_for_crit_path = None
            p_for_crit_path = None
            g_for_crit_path = None
            achieved_delay_for_crit_path = None

            for ratio in Tspec_ratios:
                T_spec = T_wall * ratio
                print(f"\n======================================================")
                print(f"Running Min Area for T_spec = {T_spec:.6f} ({ratio:.2f} * T_wall)")
                print(f"======================================================")

                status_area, min_area, final_delay, final_sizes, final_at, p, g = solve_gp_for_min_area(circuit_dag, fixed_output_load, T_spec)

                if status_area == "Solver Setup Error":
                    print("\nExiting due to Mosek setup error during area minimization.")
                    exit()

                results_min_area[ratio] = {'status': status_area, 'T_spec': T_spec, 'min_area': min_area, 'final_delay': final_delay, 'gate_sizes': final_sizes, 'arrival_times': final_at, 'p': p, 'g': g}

                if min_area is not None:
                    print(f"\n--- Results for T_spec Ratio {ratio:.2f} ---")
                    print(f"  Optimization Status: {status_area}")
                    print(f"  Target T_spec:      {T_spec:.6f}")
                    print(f"  Achieved Delay:     {final_delay:.6f}")
                    print(f"  Minimum Area:       {min_area:.4f} (Using v4 Area = Sum(size))")

                    if abs(ratio - target_ratio_for_crit_path) < 1e-6:
                         final_sizes_for_crit_path = final_sizes
                         final_at_for_crit_path = final_at
                         p_for_crit_path = p
                         g_for_crit_path = g
                         achieved_delay_for_crit_path = final_delay
                else:
                     print(f"\n--- Failed for T_spec Ratio {ratio:.2f} (Status: {status_area}) ---")

            print("\n\n--- Summary of Minimum Area Results (Using v4 Area = Sum(size)) ---")
            print("Ratio | T_spec   | Min Area | Achieved Delay | Status")
            print("------|----------|----------|----------------|--------")
            for ratio, data in sorted(results_min_area.items()):
                 area_str = f"{data['min_area']:.4f}" if data['min_area'] is not None else "N/A"
                 delay_str = f"{data['final_delay']:.4f}" if data['final_delay'] is not None else "N/A"
                 print(f"{ratio:<5.2f} | {data['T_spec']:<8.4f} | {area_str:<8} | {delay_str:<14} | {data['status']}")


            if final_sizes_for_crit_path and final_at_for_crit_path:
                critical_paths = find_critical_paths(circuit_dag, final_at_for_crit_path, final_sizes_for_crit_path, p_for_crit_path, g_for_crit_path, fixed_output_load)

                print(f"\n--- Critical Path Analysis (for T_spec Ratio {target_ratio_for_crit_path}, Achieved Delay {achieved_delay_for_crit_path:.6f}) ---")
                if critical_paths:
                    for i, path in enumerate(critical_paths):
                        print(f"\nCritical Path #{i+1}:")
                        print("  Gate Instance -> Size (relative to unit type)")
                        print("  ---------------------------------------------")
                        for gate_name in path:
                             size = final_sizes_for_crit_path.get(gate_name, None)
                             size_str = f"{size:.4f}" if size is not None else "N/A"
                             print(f"  {gate_name:<12} -> {size_str}")
                else:
                    print("  No critical paths found (or error during identification).")
            else:
                 print(f"\nCould not perform critical path analysis for T_spec ratio {target_ratio_for_crit_path} (optimization failed or data missing).")

        else: print("\nFailed to calculate T_wall.")
    elif circuit_dag and not circuit_dag.gates: print("\nError: No gate instances found.")
    else: print("\nNetlist parsing failed.")
