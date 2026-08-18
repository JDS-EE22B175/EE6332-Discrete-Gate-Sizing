# -*- coding: utf-8 -*-
"""
EE6332 Project Phase 1: GP-based Gate Sizing (v4)

Combines Verilog netlist parsing with GP formulation using CVXPY.
Uses Logical Effort (g, p) model.
Adds Max Input Capacitance Constraint.
Updates Gate Size definition (relative to unit gate of same type).
Updates Area definition (Sum of size*g).
Updates Delay formula (d = p + C_load_rel / s).
"""

import re
from collections import defaultdict
import cvxpy as cp
import numpy as np # CVXPY often uses numpy arrays
import math

# -----------------------------------------------------------------------------
# Verilog Netlist Parser (Handles Positional Ports) - No changes needed here
# -----------------------------------------------------------------------------
class DAG:
    def __init__(self):
        self.graph = defaultdict(list)
        self.reverse_graph = defaultdict(list)
        self.gates = {} # {'type': gate_type, 'num_inputs': n, 'output': output_wire, 'inputs': [input_wires]}
        self.wire_to_gate = {}
        self.wire_fanout_gates = defaultdict(list)
        self.primary_inputs = []
        self.primary_outputs = []
        self.wire_nodes = set()
        # New: Store gates driven by each PI for input cap constraint
        self.pi_fanout_gates = defaultdict(list)

    def add_gate(self, gate_type, inst_name, output, inputs):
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
            # Check if input is a primary input for the constraint
            elif inp_wire in self.primary_inputs:
                 self.pi_fanout_gates[inp_wire].append(inst_name)

            self.wire_fanout_gates[inp_wire].append(inst_name)


def parse_verilog_netlist(file_path):
    dag = DAG() # Initialize DAG here so PIs are known when adding gates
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
            dag.primary_inputs = [inp.strip() for inp in input_str.split(',') if inp.strip()] # Store PIs in DAG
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

            # Add gate - this will now populate dag.pi_fanout_gates correctly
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
# Gate Delay and Capacitance Models (Logical Effort) - No changes needed here
# -----------------------------------------------------------------------------
P_INV = 1.0

def get_gate_parasitic_delay(gate_type, num_inputs):
    if gate_type in ["inv", "buf", "not"]: return 1.0 * P_INV
    elif gate_type == "nand": return num_inputs * P_INV
    elif gate_type == "nor": return num_inputs * P_INV
    elif gate_type == "xor": return 4.0 * P_INV
    elif gate_type == "xnor": return 4.0 * P_INV
    elif gate_type == "and": return (num_inputs + 1) * P_INV
    elif gate_type == "or": return (num_inputs + 1) * P_INV
    else: print(f"Warning: Unknown gate '{gate_type}' for parasitic delay. Using p=1.0."); return 1.0 * P_INV

def get_gate_logical_effort(gate_type, num_inputs):
    if num_inputs <= 0: return 1.0
    if gate_type in ["inv", "buf", "not"]: return 1.0
    elif gate_type == "nand": return (num_inputs + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * num_inputs + 1.0) / 3.0
    elif gate_type == "xor": return 4.0 if num_inputs == 2 else 4.0
    elif gate_type == "xnor": return 4.0 if num_inputs == 2 else 4.0
    elif gate_type == "and": return ((num_inputs + 2.0) / 3.0) * 1.0
    elif gate_type == "or": return ((2.0 * num_inputs + 1.0) / 3.0) * 1.0
    else: print(f"Warning: Unknown gate '{gate_type}' for logical effort. Using g=1.0."); return 1.0

# Input capacitance factor relative to C_unit is g
def get_gate_input_capacitance_factor(gate_type, num_inputs):
    return get_gate_logical_effort(gate_type, num_inputs)

C_unit = 3.0 # Reference capacitance (e.g., min inverter input cap)
MAX_INPUT_CAP = 50.0 # Max input capacitance limit in units of C_unit [cite: 8]

# -----------------------------------------------------------------------------
# GP Formulation Functions (Updated)
# -----------------------------------------------------------------------------

def setup_gp_parameters_and_constraints(dag, C_load_fixed, T_spec_value=None):
    """
    Helper function to set up common parameters and constraints for both GP problems.

    Args:
        dag: The DAG object.
        C_load_fixed: Fixed load capacitance at primary outputs (relative units).
        T_spec_value: Optional target max delay constraint for min area problem.

    Returns:
        Tuple: (gate_sizes, arrival_times, T_max_delay_var, constraints, p, g)
               Returns None for variables if setup fails.
    """
    if not dag or not dag.gates:
         print("Error: DAG is empty or contains no gates.")
         return None, None, None, None, None, None

    # --- Variables ---
    # s_g: size relative to unit gate of *same type*
    gate_sizes = {name: cp.Variable(pos=True, name=f'size_{name}') for name in dag.gates}
    arrival_times = {wire: cp.Variable(pos=True, name=f'arrival_{wire}') for wire in dag.wire_nodes}
    T_max_delay_var = cp.Variable(pos=True, name='T_circuit_max') # Variable to capture max PO arrival time

    # --- Parameters (Logical Effort Model) ---
    p = {} # Parasitic delay
    g = {} # Logical effort
    print("  Calculating gate parameters (Logical Effort model)...")
    for name, info in dag.gates.items():
         gate_type = info['type']
         num_inputs = info['num_inputs']
         p[name] = get_gate_parasitic_delay(gate_type, num_inputs)
         g[name] = get_gate_logical_effort(gate_type, num_inputs)
         # print(f"  Gate {name} ({gate_type}{num_inputs}): p={p[name]:.3f}, g={g[name]:.3f}")

    # --- Constraints ---
    constraints = []

    # 1. Arrival time constraints
    print("  Adding arrival time constraints...")
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        s_g = gate_sizes[gate_name] # size relative to unit gate of this type

        # Calculate load capacitance relative to C_unit
        # C_load_relative = Sum(C_in_abs_k / C_unit) + C_load_fixed
        # C_in_abs_k = s_k * g_k * C_unit  => C_in_abs_k / C_unit = s_k * g_k
        C_load_terms = []
        fanout_gates = dag.wire_fanout_gates.get(output_wire, [])
        for fanout_gate_name in fanout_gates:
             if fanout_gate_name in gate_sizes:
                 s_fanout = gate_sizes[fanout_gate_name]
                 g_fanout = g[fanout_gate_name] # Logical effort of fanout
                 C_load_terms.append(g_fanout * s_fanout) # Load term = s_k * g_k
             else: print(f"Warning: Fanout gate '{fanout_gate_name}' not found.")

        if output_wire in dag.primary_outputs:
            C_load_terms.append(C_load_fixed)

        C_load_relative = cp.sum(C_load_terms) if C_load_terms else C_unit # Min load = C_unit

        # Gate delay formula: d = p + C_load_relative / s_g
        gate_delay = p[name] + (1/s_g) * C_load_relative

        # Arrival time propagation (Max operation handled by auxiliary variable)
        max_input_arrival_vars = []
        has_pi_input = False
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs: has_pi_input = True
            elif input_wire in arrival_times: max_input_arrival_vars.append(arrival_times[input_wire])
            else: print(f"Warning: Input wire '{input_wire}' for '{gate_name}' not in arrival_times.")

        if max_input_arrival_vars:
            max_at_var = cp.Variable(pos=True, name=f"max_at_{gate_name}")
            for at in max_input_arrival_vars: constraints.append(at <= max_at_var)
            constraints.append(max_at_var + gate_delay <= arrival_times[output_wire])
        elif has_pi_input: constraints.append(gate_delay <= arrival_times[output_wire])
        else: constraints.append(gate_delay <= arrival_times[output_wire])

    # 2. Circuit Delay Capture
    print("  Adding circuit max delay capture constraints...")
    if not dag.primary_outputs: print("Error: No primary outputs found."); return None, None, None, None, None, None
    po_wires_in_at = 0
    for po_wire in dag.primary_outputs:
         if po_wire in arrival_times:
             constraints.append(arrival_times[po_wire] <= T_max_delay_var)
             po_wires_in_at += 1
    if po_wires_in_at == 0: print("Error: None of the primary outputs are driven."); return None, None, None, None, None, None

    # 3. T_spec Constraint (if provided)
    if T_spec_value is not None:
        print(f"  Adding T_spec constraint: T_max_delay <= {T_spec_value:.4f}")
        constraints.append(T_max_delay_var <= T_spec_value)

    # 4. Gate size limits
    min_gate_size = 1.0 # Min size is 1x unit gate of its type
    # Max size might need adjustment depending on library/process
    # Let's keep it reasonably large for now.
    max_gate_size = 64.0 # Max size is 100x unit gate of its type
    print(f"  Adding gate size constraints ({min_gate_size} <= size <= {max_gate_size})...")
    if not gate_sizes: print("Error: No gate size variables."); return None, None, None, None, None, None
    for s_g in gate_sizes.values():
        constraints.append(s_g >= min_gate_size)
        constraints.append(s_g <= max_gate_size)

    # 5. *** NEW *** Max Input Capacitance Constraint
    print(f"  Adding max input capacitance constraints (<= {MAX_INPUT_CAP:.1f})...")
    for pi_wire in dag.primary_inputs:
        input_cap_terms = []
        # Use the pre-computed list from the DAG
        gates_driven_by_pi = dag.pi_fanout_gates.get(pi_wire, [])
        # print(f"    PI: {pi_wire}, drives gates: {gates_driven_by_pi}") # Debug print
        for gate_inst_name in gates_driven_by_pi:
            if gate_inst_name in gate_sizes:
                s_inst = gate_sizes[gate_inst_name]
                g_inst = g[gate_inst_name] # Logical effort of the driven gate
                # Input cap relative to C_unit = s_inst * g_inst
                input_cap_terms.append(s_inst * g_inst)
            else:
                 print(f"    Warning: Gate '{gate_inst_name}' driven by PI '{pi_wire}' not found.")

        if input_cap_terms:
             # Sum(s_k * g_k) <= MAX_INPUT_CAP
             constraints.append(cp.sum(input_cap_terms) <= MAX_INPUT_CAP)
             # print(f"    Added constraint for PI {pi_wire}") # Debug print
        #else:
        #     print(f"    No gates found driven by PI {pi_wire}, no constraint added.")


    if not constraints: print("Error: No constraints generated."); return None, None, None, None, None, None

    return gate_sizes, arrival_times, T_max_delay_var, constraints, p, g


def solve_gp_for_twall(dag, C_load_fixed):
    """Solves for minimum delay (T_wall)."""
    print("\nSetting up GP problem for T_wall...")
    gate_sizes, _, T_max_delay_var, constraints, _, g = setup_gp_parameters_and_constraints(
        dag, C_load_fixed
    )

    if gate_sizes is None: return "Setup Error", None, None

    # --- Objective: Minimize T (captured max delay) ---
    objective = cp.Minimize(T_max_delay_var)
    print("Objective: Minimize T (circuit delay)")

    problem = cp.Problem(objective, constraints)

    # --- Solve ---
    print("\nSolving the GP problem for T_wall...")
    try:
        problem.solve(gp=True, solver=cp.SCS, verbose=False, max_iters=10000)
        print(f"Solver Status: {problem.status}")

        if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            t_wall_value = T_max_delay_var.value
            solved_sizes = {name: var.value for name, var in gate_sizes.items()}
            if t_wall_value is None or any(v is None for v in solved_sizes.values()):
                 print("Warning: Solver status optimal/inaccurate, but results contain None.")
                 return problem.status, None, None
            print(f"Minimum Delay (T_wall): {t_wall_value:.4f} (normalized units)")
            return problem.status, t_wall_value, solved_sizes
        else:
            print(f"Optimization failed. Status: {problem.status}")
            return problem.status, None, None
    except Exception as e: print(f"Error during GP solving: {e}"); return "Solver Error", None, None


def solve_gp_for_min_area(dag, C_load_fixed, T_spec_value):
    """Solves for minimum area subject to T_spec."""
    print(f"\nSetting up GP problem for Min Area (T_spec = {T_spec_value:.4f})...")
    gate_sizes, _, T_max_delay_var, constraints, _, g = setup_gp_parameters_and_constraints(
        dag, C_load_fixed, T_spec_value=T_spec_value # Pass T_spec here
    )

    if gate_sizes is None: return "Setup Error", None, None, None

    # --- Objective: Minimize Area = Sum(s_g * g_g) ---
    area_terms = []
    for name, s_var in gate_sizes.items():
        area_terms.append(s_var) # Area term is size 
    total_area = cp.sum(area_terms)
    objective = cp.Minimize(total_area)
    print("Objective: Minimize Total Area (Sum of size * g)")

    problem = cp.Problem(objective, constraints)

    # --- Solve ---
    print("\nSolving the GP problem for minimum area...")
    try:
        problem.solve(gp=True, solver=cp.SCS, verbose=False, max_iters=10000)
        print(f"Solver Status: {problem.status}")

        if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            solved_area = total_area.value
            final_delay = T_max_delay_var.value
            solved_sizes = {name: var.value for name, var in gate_sizes.items()}
            if solved_area is None or final_delay is None or any(v is None for v in solved_sizes.values()):
                 print("Warning: Solver status optimal/inaccurate, but results contain None.")
                 if final_delay is not None and final_delay > T_spec_value * 1.001 :
                      print(f"  -> Achieved delay {final_delay:.4f} > T_spec {T_spec_value:.4f}. Infeasible?")
                 return problem.status, None, None, None
            print(f"Minimum Area: {solved_area:.4f}")
            print(f"Achieved Delay: {final_delay:.4f} (Constraint was T <= {T_spec_value:.4f})")
            return problem.status, solved_area, final_delay, solved_sizes
        elif problem.status == cp.INFEASIBLE:
             print(f"Optimization failed: Problem INFEASIBLE. T_spec ({T_spec_value:.4f}) likely too tight.")
             return problem.status, None, None, None
        else:
            print(f"Optimization failed. Status: {problem.status}")
            return problem.status, None, None, None
    except Exception as e: print(f"Error during GP solving: {e}"); return "Solver Error", None, None, None


# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    try: netlist_file = input("Enter the path to the Verilog netlist file: ")
    except EOFError: print("No input file provided."); exit()

    fixed_output_load = 1000.0 # Relative units (e.g., 1000x C_inv_min) [cite: 8]
    print(f"\n--- Configuration ---")
    print(f"Netlist: {netlist_file}")
    print(f"Fixed PO Load: {fixed_output_load:.1f} (relative units)")
    print(f"Max PI Load: {MAX_INPUT_CAP:.1f} (relative units)")
    print(f"Gate Size Definition: Relative to unit gate of same type")
    print(f"Area Definition: Sum(size * logical_effort)")
    print(f"--------------------\n")

    circuit_dag = parse_verilog_netlist(netlist_file)

    if circuit_dag and circuit_dag.gates:
        status_twall, T_wall, sizes_twall = solve_gp_for_twall(circuit_dag, fixed_output_load)

        if T_wall is not None:
            print(f"\n===> Calculated T_wall = {T_wall:.6f}\n")
            # Optional: Print T_wall sizes
            # print("Gate Sizes for T_wall:")
            # if sizes_twall:
            #      for name, size in sorted(sizes_twall.items()): print(f"  {name}: {size:.4f}")

            Tspec_ratios = [1.05, 1.1, 1.2, 1.3, 1.4, 1.5] # As per project Phase 1, Task 2 [cite: 2]
            results_min_area = {}

            for ratio in Tspec_ratios:
                T_spec = T_wall * ratio
                print(f"\n======================================================")
                print(f"Running Min Area for T_spec = {T_spec:.6f} ({ratio:.2f} * T_wall)")
                print(f"======================================================")

                status_area, min_area, final_delay, final_sizes = solve_gp_for_min_area(circuit_dag, fixed_output_load, T_spec)
                results_min_area[ratio] = {'status': status_area, 'T_spec': T_spec, 'min_area': min_area, 'final_delay': final_delay, 'gate_sizes': final_sizes}

                if min_area is not None:
                    print(f"\n--- Results for T_spec Ratio {ratio:.2f} ---")
                    print(f"  Optimization Status: {status_area}")
                    print(f"  Target T_spec:      {T_spec:.6f}")
                    print(f"  Achieved Delay:     {final_delay:.6f}")
                    print(f"  Minimum Area:       {min_area:.4f}")
                    # Optionally print sizes...
                else:
                     print(f"\n--- Failed for T_spec Ratio {ratio:.2f} (Status: {status_area}) ---")

            print("\n\n--- Summary of Minimum Area Results ---")
            print("Ratio | T_spec   | Min Area | Achieved Delay | Status")
            print("------|----------|----------|----------------|--------")
            for ratio, data in sorted(results_min_area.items()):
                 area_str = f"{data['min_area']:.4f}" if data['min_area'] is not None else "N/A"
                 delay_str = f"{data['final_delay']:.4f}" if data['final_delay'] is not None else "N/A"
                 print(f"{ratio:<5.2f} | {data['T_spec']:<8.4f} | {area_str:<8} | {delay_str:<14} | {data['status']}")

        else: print("\nFailed to calculate T_wall.")
    elif circuit_dag and not circuit_dag.gates: print("\nError: No gate instances found.")
    else: print("\nNetlist parsing failed.")