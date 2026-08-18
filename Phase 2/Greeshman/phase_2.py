import re
from collections import defaultdict
import cvxpy as cp
import numpy as np
import math
import sys
import os
import time

# --- Constants ---
TOLERANCE = 1e-3

# ---------------------------------------------------------------------
# Verilog Netlist Parser (Handles Positional Ports)
# ---------------------------------------------------------------------
class DAG:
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
        if gate_type_lower == "inverter": gate_type_lower = "inv"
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
            if inp_wire in self.wire_to_gate:
                source_gate_inst = self.wire_to_gate[inp_wire]
                self.graph[source_gate_inst].append(inst_name)
                self.reverse_graph[inst_name].append(source_gate_inst)
            elif inp_wire in self.primary_inputs:
                self.pi_fanout_gates[inp_wire].append(inst_name)
            self.wire_fanout_gates[inp_wire].append(inst_name)

def parse_verilog_netlist(file_path):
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

    gate_pattern = re.compile(
        r'^\s*(\w+)\s+(\w+)\s*\((.*?)\);',
        re.IGNORECASE | re.MULTILINE
    )

    for match in gate_pattern.finditer(content):
        gate_type = match.group(1).lower()
        if gate_type in ['module', 'input', 'output', 'wire', 'endmodule']: continue

        inst_name = match.group(2)
        ports_str = match.group(3).replace('\n', '').strip()
        ports = [p.strip() for p in ports_str.split(',') if p.strip()]
        if not ports: continue

        output_wire = ports[0]
        input_wires = ports[1:]

        if not input_wires and gate_type in ['inv', 'buf', 'not', 'buffer']:
            if len(ports) == 2:
                output_wire = ports[0]; input_wires = [ports[1]]
            else:
                continue
        elif not input_wires:
            continue

        dag.add_gate(gate_type, inst_name, output_wire, input_wires)

    dag.wire_nodes.update(dag.primary_inputs)
    dag.wire_nodes.update(dag.primary_outputs)
    return dag

# ---------------------------------------------------------------------
# Gate Delay and Capacitance Models (Logical Effort)
# ---------------------------------------------------------------------
P_INV = 1.0

def get_gate_parasitic_delay(gate_type, num_inputs):
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf", "not", "buffer"]: return 1.0 * P_INV
    elif gate_type == "nand": return num_inputs * P_INV
    elif gate_type == "nor": return num_inputs * P_INV
    elif gate_type == "xor": return 4.0 * P_INV
    elif gate_type == "xnor": return 4.0 * P_INV
    elif gate_type == "and": return (num_inputs + 1) * P_INV
    elif gate_type == "or": return (num_inputs + 1) * P_INV
    else: return 1.0 * P_INV

def get_gate_logical_effort(gate_type, num_inputs):
    gate_type = gate_type.lower()
    if num_inputs <= 0: return 1.0
    if gate_type in ["inv", "buf", "not", "buffer"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type == "xor": return 4.0
    elif gate_type == "xnor": return 4.0
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0
    else: return 1.0

def get_gate_input_capacitance_factor(gate_type, num_inputs):
    return get_gate_logical_effort(gate_type, num_inputs)

C_unit = 3.0
MAX_INPUT_CAP = 50.0
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0
MIN_GATE_SIZE = 1.0
MAX_GATE_SIZE = 64.0

# ---------------------------------------------------------------------
# Helper Functions for Post-Optimization Analysis
# ---------------------------------------------------------------------
def calculate_gate_delay(gate_name, solved_sizes, dag, p_params, g_params, C_load_fixed):
    gate_info = dag.gates[gate_name]
    output_wire = gate_info['output']
    s_g = solved_sizes[gate_name]
    p_g = p_params[gate_name]

    C_load_eff_val = 0.0
    fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gate_names:
        s_fanout = solved_sizes.get(fanout_gate_name)
        g_fanout = g_params.get(fanout_gate_name)
        if s_fanout is not None and g_fanout is not None and s_fanout > 0:
            C_load_eff_val += g_fanout * s_fanout

    if output_wire in dag.primary_outputs:
        C_load_eff_val += C_load_fixed

    if C_load_eff_val < TOLERANCE:
        C_load_eff_val = C_unit

    gate_delay = p_g + C_load_eff_val / s_g
    return gate_delay

def find_critical_path_for_twall(dag, solved_arrival_times, solved_sizes, max_delay, p_params, g_params, C_load_fixed):
    critical_path_gates = []
    critical_po_wire = None
    critical_candidates = []

    for po_wire in dag.primary_outputs:
        arrival_time = solved_arrival_times.get(po_wire)
        if arrival_time is not None and abs(arrival_time - max_delay) < TOLERANCE:
            critical_candidates.append(po_wire)

    if not critical_candidates:
        max_at_found = -1.0
        max_at_wire = None
        for wire, at in solved_arrival_times.items():
            if at is not None and wire not in dag.primary_inputs and at > max_at_found:
                max_at_found = at
                max_at_wire = wire
        if max_at_wire and abs(max_at_found - max_delay) < TOLERANCE * 10:
            critical_po_wire = max_at_wire
        else:
            return []
    else:
        critical_po_wire = critical_candidates[0]

    current_wire = critical_po_wire
    visited_gates = set()

    while current_wire is not None and current_wire not in dag.primary_inputs:
        driver_gate = dag.wire_to_gate.get(current_wire)
        if driver_gate is None: return []
        if driver_gate in visited_gates: return critical_path_gates[::-1]
        if driver_gate not in dag.gates: return []

        visited_gates.add(driver_gate)
        critical_path_gates.append(driver_gate)
        gate_info = dag.gates[driver_gate]
        current_arrival_time = solved_arrival_times.get(current_wire)
        if current_arrival_time is None: return []

        gate_delay = calculate_gate_delay(driver_gate, solved_sizes, dag, p_params, g_params, C_load_fixed)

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
            latest_arrival_time_fallback = -1.0
            fallback_input_wire = None
            for input_wire in gate_info['inputs']:
                input_at = 0.0 if input_wire in dag.primary_inputs else (solved_arrival_times.get(input_wire) or 0.0)
                if input_at > latest_arrival_time_fallback:
                    latest_arrival_time_fallback = input_at
                    fallback_input_wire = input_wire
            if fallback_input_wire:
                latest_input_wire = fallback_input_wire
            else:
                return critical_path_gates[::-1]

        current_wire = latest_input_wire

    if current_wire in dag.primary_inputs:
        critical_path_gates.append(f"PI:{current_wire}")

    critical_path_gates.reverse()
    return critical_path_gates

# ---------------------------------------------------------------------
# GP Formulation Functions
# ---------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, C_load_fixed, T_spec_value=None):
    gate_sizes = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    arrival_times_vars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in dag.wire_nodes if wire not in dag.primary_inputs}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')

    p_params = {}
    g_params = {}
    for name, info in dag.gates.items():
        p_params[name] = get_gate_parasitic_delay(info['type'], info['num_inputs'])
        g_params[name] = get_gate_logical_effort(info['type'], info['num_inputs'])

    constraints = []

    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        if output_wire not in arrival_times_vars: continue

        s_g = gate_sizes[gate_name]
        load_terms = []
        fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
        for fanout_gate_name in fanout_gate_names:
            if fanout_gate_name in gate_sizes:
                s_fanout = gate_sizes[fanout_gate_name]
                g_fanout = g_params[fanout_gate_name]
                load_terms.append(g_fanout * s_fanout)

        if output_wire in dag.primary_outputs:
            load_terms.append(C_load_fixed)

        C_load_eff = cp.sum(load_terms) if load_terms else C_unit
        gate_delay = p_params[gate_name] + (1/s_g) * C_load_eff

        input_arrival_vars_list = []
        has_pi_input = False
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs:
                has_pi_input = True
            elif input_wire in arrival_times_vars:
                input_arrival_vars_list.append(arrival_times_vars[input_wire])

        output_at_var = arrival_times_vars[output_wire]
        if not input_arrival_vars_list:
            constraints.append(gate_delay <= output_at_var)
        else:
            for at_in_var in input_arrival_vars_list:
                constraints.append(at_in_var + gate_delay <= output_at_var)
            if has_pi_input:
                constraints.append(gate_delay <= output_at_var)

    for po_wire in dag.primary_outputs:
        if po_wire in arrival_times_vars:
            constraints.append(arrival_times_vars[po_wire] <= T_max_delay_var)

    if T_spec_value is not None:
        constraints.append(T_max_delay_var <= T_spec_value)

    for s_g in gate_sizes.values():
        constraints.append(s_g >= MIN_GATE_SIZE)
        constraints.append(s_g <= MAX_GATE_SIZE)

    for pi_wire in dag.primary_inputs:
        pi_load_terms = []
        gates_driven_by_pi = dag.pi_fanout_gates.get(pi_wire, [])
        for gate_inst_name in gates_driven_by_pi:
            if gate_inst_name in gate_sizes:
                s_inst = gate_sizes[gate_inst_name]
                g_inst = g_params[gate_inst_name]
                pi_load_terms.append(s_inst * g_inst)
        if pi_load_terms:
            total_pi_cap = cp.sum(pi_load_terms)
            constraints.append(total_pi_cap <= MAX_INPUT_CAP)

    return gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params

def solve_gp_problem(problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=None):
    solved_sizes = None
    solved_arrival_times = None
    final_delay = None
    solved_area = None

    problem.solve(gp=True, solver=cp.SCS, verbose=False, max_iters=10000)

    if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        final_delay = T_max_delay_var.value
        if final_delay is None or math.isnan(final_delay):
            return problem.status, None, None, None, None

        solved_sizes = {name: var.value for name, var in gate_sizes.items()}
        solved_arrival_times = {wire: var.value for wire, var in arrival_times_vars.items() if var.value is not None}
        for pi in dag.primary_inputs:
            solved_arrival_times[pi] = 0.0

        if any(s is None or math.isnan(s) or s <= 0 for s in solved_sizes.values()):
            return problem.status, final_delay, None, None, None

        if total_area_var is not None:
            solved_area = total_area_var.value
            if solved_area is None or math.isnan(solved_area):
                solved_area = None

        return problem.status, final_delay, solved_area, solved_sizes, solved_arrival_times
    else:
        return problem.status, None, None, None, None

def solve_gp_for_twall(dag, C_load_fixed):
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params = \
        setup_gp_parameters_and_constraints(dag, C_load_fixed)

    objective = cp.Minimize(T_max_delay_var)
    problem = cp.Problem(objective, constraints)

    status, final_delay, _, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag
    )

    return status, final_delay, solved_sizes, solved_arrival_times, p_params, g_params

def solve_gp_for_min_area(dag, C_load_fixed, T_spec_value):
    gate_sizes, arrival_times_vars, T_max_delay_var, constraints, p_params, g_params = \
        setup_gp_parameters_and_constraints(dag, C_load_fixed, T_spec_value=T_spec_value)

    area_terms = [s_var for s_var in gate_sizes.values()]
    total_area_var = cp.sum(area_terms)
    objective = cp.Minimize(total_area_var)

    problem = cp.Problem(objective, constraints)

    status, final_delay, solved_area, solved_sizes, solved_arrival_times = solve_gp_problem(
        problem, gate_sizes, arrival_times_vars, T_max_delay_var, dag, total_area_var=total_area_var
    )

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
            print(f"  {name}: {size:.4f}")
        else:
            print(f"  {name}: Size not found or invalid!")
    print("-" * 20 + "\n")

# ---------------------------------------------------------------------
# Main Execution Logic
# ---------------------------------------------------------------------
if __name__ == "__main__":
    netlist_file = "c7552.txt"
    if not netlist_file:
        netlist_file = input("Enter the path to the Verilog netlist file: ")

    fixed_output_load = DEFAULT_FIXED_OUTPUT_LOAD
    max_input_cap_constr = MAX_INPUT_CAP

    print(f"--- Configuration ---")
    print(f"Netlist: {netlist_file}")
    print(f"Fixed PO Load (relative to C_unit): {fixed_output_load:.3f}")
    print(f"Max PI Load Constraint (relative to C_unit): {max_input_cap_constr:.3f}")
    print(f"Gate Size Range: [{MIN_GATE_SIZE:.3f}, {MAX_GATE_SIZE:.3f}]")
    print(f"C_unit: {C_unit}")
    print(f"--------------------\n")

    circuit_dag = parse_verilog_netlist(netlist_file)

    if circuit_dag and circuit_dag.gates:
        print(f"\n--- Running T_wall (Minimum Delay) Optimization ---")
        status_twall, T_wall, sizes_twall, ats_twall, p_params, g_params = solve_gp_for_twall(
            circuit_dag, fixed_output_load
        )

        # Store the gate sizes as continuous_sizes
        continuous_sizes = sizes_twall

        if T_wall is not None and sizes_twall is not None and ats_twall is not None:
            print(f"Optimization Status: {status_twall}")
            print(f"===> Minimum Possible Delay (T_wall): {T_wall:.6f}\n")

            print("--- Critical Path Analysis for T_wall ---")
            critical_path_twall = find_critical_path_for_twall(
                circuit_dag, ats_twall, sizes_twall, T_wall, p_params, g_params, fixed_output_load
            )

            if critical_path_twall:
                print("Critical Path Sequence:")
                print(" -> ".join(critical_path_twall))
            else:
                print("Could not determine critical path for T_wall.")

            # Do NOT print gate sizes for T_wall as per user request

            Tspec_ratios = [1.3]
            results_min_area = {}

            print(f"\n--- Running Minimum Area Optimizations for T_spec = T_wall * Ratio ---")
            for ratio in Tspec_ratios:
                T_spec = T_wall * ratio
                print(f"-- Ratio {ratio:.3f} (T_spec = {T_spec:.6f}) --")

                status_area, min_area, final_delay, final_sizes, _, _, _ = solve_gp_for_min_area(
                    circuit_dag, fixed_output_load, T_spec
                )

                results_min_area[ratio] = {
                    'status': status_area, 'T_spec': T_spec,
                    'min_area': min_area, 'final_delay': final_delay,
                }

                if min_area is not None and final_delay is not None:
                    print(f"  Status: {status_area}, Min Area: {min_area:.4f}, Achieved Delay: {final_delay:.6f}\n")
                    # Store and print gate sizes for T_spec = 1.3 * T_wall
                    if abs(ratio - 1.3) < 1e-6:
                        sizes_tspec_1_3 = final_sizes
                        print_gate_sizes(sizes_tspec_1_3, title=f"Gate Sizes for Min Area (Ratio {ratio:.3f})")
                else:
                    print(f"  Failed or Incomplete. Status: {status_area}\n")

            print("\n\n--- Summary of Minimum Area Results ---")
            print("Ratio | T_spec   | Min Area | Achieved Delay | Status")
            print("------|----------|----------|----------------|---------------------")
            for ratio in Tspec_ratios:
                data = results_min_area.get(ratio, {})
                area_str = f"{data.get('min_area'):.4f}" if data.get('min_area') is not None else "N/A"
                delay_str = f"{data.get('final_delay'):.6f}" if data.get('final_delay') is not None else "N/A"
                status_str = str(data.get('status', 'Not Run'))
                print(f"{ratio:<5.3f} | {data.get('T_spec', 0.0):<8.6f} | {area_str:<8} | {delay_str:<14} | {status_str}")

        else:
            print(f"\nOptimization for T_wall finished with status {status_twall}, but results are invalid.")
            if T_wall is not None: print(f"  Achieved Delay (possibly inaccurate): {T_wall}")
            if sizes_twall:
                print("  Partial Gate Sizes (Results Invalid):")
                print_gate_sizes(sizes_twall, title="Partial Gate Sizes (Invalid Results)")

    print("\n finished.")

def calculate_slacks(dag, arrival_times, T_spec):
    """Calculate slack for each gate's output node"""
    slacks = {}
    for gate in dag.gates:
        output_wire = dag.gates[gate]['output']
        slacks[gate] = T_spec - arrival_times.get(output_wire, 0)
    return slacks

def discrete_gate_sizing(dag, initial_sizes, p_params, g_params, C_load_fixed, T_spec):
    # Initialize discrete sizes with rounded continuous solution
    discrete_sizes = {g: max(MIN_GATE_SIZE, min(MAX_GATE_SIZE, round(s)))
                      for g, s in initial_sizes.items()}

    # Perform initial STA
    arrival_times, current_delay = perform_sta(dag, discrete_sizes,
                                              p_params, g_params, C_load_fixed)

    # Track changes and area
    changed = True # Original loop control flag
    total_area = sum(discrete_sizes.values())

    # Timeout logic parameters
    timeout_duration_seconds = 3 * 60  # 3 minutes
    last_recorded_area = total_area
    time_area_last_changed = time.time()

    print(f"Initial state: Area = {total_area:.2f}, Delay = {current_delay:.4f}")

    while changed:
        # Check for timeout due to area stagnation
        current_timestamp = time.time()
        if abs(total_area - last_recorded_area) < 1e-9 : # Area is effectively the same
            if (current_timestamp - time_area_last_changed) > timeout_duration_seconds:
                print(f"Timeout: Area ({total_area:.2f}) has not changed for {timeout_duration_seconds/60:.1f} minutes. Exiting optimization loop.")
                break
        else: # Area has changed since the last check
            last_recorded_area = total_area
            time_area_last_changed = current_timestamp # Reset the timer

        changed = False # Reset for the current iteration
        
        # Ensure calculate_slacks is defined and works as expected
        slacks = calculate_slacks(dag, arrival_times, T_spec)

        # Sort gates by slack (most negative first, then by size for tie-breaking)
        sorted_gates = sorted(slacks.keys(),
                            key=lambda x: (slacks.get(x, float('inf')), -discrete_sizes.get(x, 0)), # handle missing slack/size
                            reverse=False)

        for gate in sorted_gates:
            current_size = discrete_sizes[gate]
            slack = slacks.get(gate, float('inf')) # Get slack for the gate

            if slack < -1e-6:  # Negative slack: Try to upsize
                new_size = min(current_size + 1, MAX_GATE_SIZE)
                if new_size == current_size: # Already at max size
                    continue

                # Tentative size increase
                discrete_sizes[gate] = new_size
                temp_total_area = total_area - current_size + new_size # Store potential new area

                new_arrival, new_delay = perform_sta(dag, discrete_sizes,
                                                    p_params, g_params,
                                                    C_load_fixed)

                if new_delay <= T_spec: # If upsizing helps meet T_spec (or improves if already met)
                    arrival_times = new_arrival
                    current_delay = new_delay
                    total_area = temp_total_area # Commit area change
                    changed = True
                    # print(f"  Upsized {gate} to {new_size}. New Area: {total_area:.2f}, New Delay: {current_delay:.4f}")
                else:
                    discrete_sizes[gate] = current_size  # Revert size change

            elif slack > 1e-6:  # Positive slack: Try to downsize for area
                new_size = max(current_size - 1, MIN_GATE_SIZE)
                if new_size == current_size: # Already at min size
                    continue

                # Tentative size decrease
                discrete_sizes[gate] = new_size
                temp_total_area = total_area - current_size + new_size # Store potential new area
                
                new_arrival, new_delay = perform_sta(dag, discrete_sizes,
                                                    p_params, g_params,
                                                    C_load_fixed)

                if new_delay <= T_spec: # If T_spec is still met after downsizing
                    arrival_times = new_arrival
                    current_delay = new_delay
                    total_area = temp_total_area # Commit area change
                    changed = True
                    # print(f"  Downsized {gate} to {new_size}. New Area: {total_area:.2f}, New Delay: {current_delay:.4f}")
                else:
                    discrete_sizes[gate] = current_size  # Revert size change
        
        if changed:
            print(f"Iteration end: Area = {total_area:.2f}, Delay = {current_delay:.4f}, Changed in iter: True")
            # If area changed in this iteration, the check at the start of the next will reset the timer
        else:
            print(f"Iteration end: No changes made. Final Area = {total_area:.2f}, Delay = {current_delay:.4f}")


    return discrete_sizes, total_area, current_delay


def perform_sta(dag, gate_sizes, p_params, g_params, C_load_fixed):
    """Static Timing Analysis with current gate sizes"""
    arrival_times = {}

    # Initialize primary inputs
    for pi in dag.primary_inputs:
        arrival_times[pi] = 0.0

    # Process gates in topological order
    for gate in get_topological_order(dag):
        info = dag.gates[gate]
        max_input_arrival = 0.0

        # Find maximum input arrival time
        for inp in info['inputs']:
            max_input_arrival = max(max_input_arrival, arrival_times.get(inp, 0.0))

        # Calculate gate delay
        delay = calculate_gate_delay(gate, gate_sizes, dag, p_params, g_params, C_load_fixed)
        arrival_times[info['output']] = max_input_arrival + delay

    # Find maximum output delay
    max_delay = max(arrival_times[po] for po in dag.primary_outputs)

    return arrival_times, max_delay

from collections import deque

def get_topological_order(dag):
    """
    Returns gates in topological order using Kahn's algorithm.
    Assumes dag has:
    - dag.gates: Dictionary of gates, each with 'inputs' and 'output' fields
    - dag.primary_inputs: List of primary input wires
    """
    # Map output wires to their producing gates
    wire_to_gate = {dag.gates[g]['output']: g for g in dag.gates}

    # Build successor list and in-degree count
    successors = {g: [] for g in dag.gates}
    in_degree = {g: 0 for g in dag.gates}

    for gate in dag.gates:
        for inp_wire in dag.gates[gate]['inputs']:
            if inp_wire in wire_to_gate:  # Ignore primary inputs
                predecessor = wire_to_gate[inp_wire]
                successors[predecessor].append(gate)
                in_degree[gate] += 1

    # Initialize queue with gates having no predecessor dependencies
    queue = deque([g for g in dag.gates if in_degree[g] == 0])
    topo_order = []

    while queue:
        current_gate = queue.popleft()
        topo_order.append(current_gate)

        for successor in successors[current_gate]:
            in_degree[successor] -= 1
            if in_degree[successor] == 0:
                queue.append(successor)

    if len(topo_order) != len(dag.gates):
        raise ValueError("Cycle detected in circuit DAG")

    return topo_order

def perform_sta(dag, gate_sizes, p_params, g_params, C_load_fixed):
    """Static Timing Analysis with current gate sizes"""
    arrival_times = {}

    # Initialize primary inputs
    for pi in dag.primary_inputs:
        arrival_times[pi] = 0.0

    # Process gates in topological order
    for gate in get_topological_order(dag):  # Now using the implemented function
        info = dag.gates[gate]
        max_input_arrival = 0.0

        # Find maximum input arrival time
        for inp in info['inputs']:
            max_input_arrival = max(max_input_arrival, arrival_times.get(inp, 0.0))

        # Calculate gate delay
        delay = calculate_gate_delay(gate, gate_sizes, dag, p_params, g_params, C_load_fixed)
        arrival_times[info['output']] = max_input_arrival + delay

    # Find maximum output delay
    max_delay = max(arrival_times[po] for po in dag.primary_outputs)

    return arrival_times, max_delay

# Run the discrete gate sizing optimization
discrete_sizes, total_area, final_delay = discrete_gate_sizing(
    circuit_dag,
    continuous_sizes,
    p_params,
    g_params,
    fixed_output_load,
    T_spec
)

outputFile = open("c7552_sizes.txt", "w")
# Print each gate's size
print("Gate Sizes after Discrete Sizing:")
for gate, size in discrete_sizes.items():
    outputFile.write(f"Gate {gate}: Size {int(size)}\n")
    #print(f"Gate {gate}: Size {size}")
outputFile.write(f"\nTotal Area: {total_area}")
# Print the total area
print(f"\nTotal Area: {total_area}")

# Optionally, print the final achieved delay
print(f"Final Achieved Delay: {final_delay:.3f} (Spec: {T_spec:.3f})")

def verify_discrete_sizes_timing(dag, discrete_sizes, T_spec, C_load_fixed):
    """
    Verify if discrete gate sizes meet timing constraints.

    Args:
        dag (DAG): Circuit DAG structure.
        discrete_sizes (dict): Dictionary of gate sizes (e.g., {'G1': 2.0, 'G2': 4.0}).
        T_spec (float): Target maximum clock period constraint.
        C_load_fixed (float): Fixed output load capacitance.

    Returns:
        tuple: (is_valid, max_delay)
    """
    # Recompute p_params and g_params for verification
    p_params = {}
    g_params = {}
    for gate_name, gate_info in dag.gates.items():
        p_params[gate_name] = get_gate_parasitic_delay(gate_info['type'], gate_info['num_inputs'])
        g_params[gate_name] = get_gate_logical_effort(gate_info['type'], gate_info['num_inputs'])

    # Compute topological order using Kahn's algorithm
    in_degree = {gate: 0 for gate in dag.gates}
    for gate in dag.gates:
        in_degree[gate] = len(dag.reverse_graph[gate])

    queue = [gate for gate, deg in in_degree.items() if deg == 0]
    topo_order = []

    while queue:
        current_gate = queue.pop(0)
        topo_order.append(current_gate)
        for successor in dag.graph[current_gate]:
            in_degree[successor] -= 1
            if in_degree[successor] == 0:
                queue.append(successor)

    # Initialize arrival times (PIs = 0)
    arrival_times = {wire: 0.0 for wire in dag.primary_inputs}

    # Process gates in topological order
    for gate in topo_order:
        gate_info = dag.gates[gate]
        input_wires = gate_info['inputs']

        # Get max input arrival time
        input_arrivals = [arrival_times.get(inp_wire, 0.0) for inp_wire in input_wires]
        max_input_arrival = max(input_arrivals) if input_arrivals else 0.0

        # Calculate gate delay with discrete size
        if gate not in discrete_sizes:
            raise ValueError(f"Discrete size not provided for gate {gate}")

        # Calculate load capacitance from fanout gates
        output_wire = gate_info['output']
        C_load = 0.0
        for fanout_gate in dag.wire_fanout_gates.get(output_wire, []):
            if fanout_gate in discrete_sizes:
                C_load += g_params[fanout_gate] * discrete_sizes[fanout_gate]

        if output_wire in dag.primary_outputs:
            C_load += C_load_fixed

        # Calculate delay for this gate
        gate_delay = p_params[gate] + C_load / discrete_sizes[gate]

        # Update output wire arrival time
        arrival_times[output_wire] = max_input_arrival + gate_delay

    # Check primary outputs
    po_arrivals = [arrival_times.get(po, 0.0) for po in dag.primary_outputs]
    max_delay = max(po_arrivals) if po_arrivals else 0.0

    is_valid = max_delay <= T_spec
    return is_valid, max_delay

# After obtaining T_spec (e.g., 1.3 * T_wall)
is_valid, achieved_delay = verify_discrete_sizes_timing(
    circuit_dag,
    discrete_sizes,
    T_spec,
    fixed_output_load
)

if is_valid:
    print("Valid gate sizes meet timing constraints")
else:
    print(f"Invalid gate sizes: Achieved delay {achieved_delay:.3f} > T_spec {T_spec:.3f}")