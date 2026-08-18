"""
Combined Script for GP-based Gate Sizing & Discrete Sizing
Based on phase-2.py and projPhase2v0.py

Features:
- Robust Verilog Netlist Parser (handles named and positional ports)
- Logical Effort Delay Model
- Geometric Programming (GP) for:
    - Minimum Delay (T_wall)
    - Minimum Area under Timing Constraint (T_spec)
- Static Timing Analysis (STA) including slack and required time calculation
- Critical Path Identification
- Discrete Gate Sizing Algorithms:
    - Rounding of GP solution
    - Multi-Move Heuristic
    - Branch and Bound (Optimized for speed)
- Configurable Solver (MOSEK default) and Parameters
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
TOLERANCE = 1e-3  # Tolerance for floating point comparisons

# Logical Effort Parameters
P_INV = 1.0  # Parasitic delay of a unit inverter

# Technology / Constraint Parameters
C_UNIT = 1.0  # Reference capacitance unit (e.g., min inverter input cap)
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0  # Fixed load at each Primary Output (relative to C_UNIT)
MAX_INPUT_CAP = 50.0  # Max allowed capacitance driven by a PI (relative to C_UNIT)
MIN_GATE_SIZE = 1.0  # Minimum relative size for any gate
MAX_GATE_SIZE = 64.0  # Maximum relative size for any gate

# CVXPY Solver Selection
SOLVER = cp.MOSEK  # Recommended solver: MOSEK. Alternatives: cp.SCS (might be slower or less accurate)
SOLVER_VERBOSE = False  # Set True for detailed solver logs

# CVXPY Canonicalization Backend Setting
# cp.CPP_CANON_BACKEND is default. SCIPY_CANON_BACKEND can sometimes help with warnings/performance.
CANON_BACKEND = cp.SCIPY_CANON_BACKEND


# -----------------------------------------------------------------------------
# Verilog Netlist Parser (DagCircuit Class)
# -----------------------------------------------------------------------------
class DagCircuit:
    """ Directed Acyclic Graph representation of the circuit netlist. """

    def __init__(self):
        self.graph = defaultdict(list)  # gate_name -> list of fanout gate_names
        self.reverse_graph = defaultdict(list)  # gate_name -> list of fanin gate_names
        self.gates = {}  # gate_name -> {'type', 'num_inputs', 'output', 'inputs'}
        self.wire_to_gate = {}  # output_wire_name -> driving_gate_name
        self.wire_fanout_gates = defaultdict(list)  # wire_name -> list of gates it fans out to
        self.primary_inputs = []
        self.primary_outputs = []
        self.wire_nodes = set()  # Set of all wire names (PIs, POs, internal)
        self.pi_fanout_gates = defaultdict(list)  # pi_wire_name -> list of gates it drives

    def add_gate(self, gate_type: str, inst_name: str, output_wire: str, input_wires: list):
        gate_type_lower = gate_type.lower()
        if gate_type_lower in ["inverter", "not"]:
            gate_type_lower = "inv"
        elif gate_type_lower == "buffer":
            gate_type_lower = "buf"
        
        num_inputs = len(input_wires)
        self.gates[inst_name] = {
            'type': gate_type_lower,
            'num_inputs': num_inputs,
            'output': output_wire,
            'inputs': input_wires
        }

        self.wire_nodes.add(output_wire)
        self.wire_nodes.update(input_wires)
        self.wire_to_gate[output_wire] = inst_name

        for inp_wire in input_wires:
            self.wire_fanout_gates[inp_wire].append(inst_name) # Track fanout for this input wire
            if inp_wire in self.wire_to_gate:  # If input wire is driven by another gate
                source_gate_inst = self.wire_to_gate[inp_wire]
                self.graph[source_gate_inst].append(inst_name)
                self.reverse_graph[inst_name].append(source_gate_inst)
            elif inp_wire in self.primary_inputs:  # If input wire is a primary input
                self.pi_fanout_gates[inp_wire].append(inst_name)


def parse_verilog_netlist(file_path: str) -> DagCircuit:
    """ Parses a simple Verilog netlist into a DagCircuit object. """
    dag = DagCircuit()
    try:
        with open(file_path, 'r') as file:
            lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]
        content = "\n".join(lines)
    except FileNotFoundError:
        print(f"Error: Netlist file '{file_path}' not found.")
        return dag # Return empty dag

    # Module definition (optional, mainly for ports if PIs/POs aren't explicitly declared)
    # module_match = re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL)
    # if not module_match:
    #     print("Warning: No module definition found or module ports not parsed. Relying on input/output/wire declarations.")

    # Primary Inputs
    input_match = re.search(r'input\s+(.*?);', content, re.DOTALL)
    if input_match:
        input_str = input_match.group(1).replace('\n', '').replace(' ', '')
        dag.primary_inputs = [inp.strip() for inp in input_str.split(',') if inp.strip()]
        dag.wire_nodes.update(dag.primary_inputs)

    # Primary Outputs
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
    
    # Gate Instantiations
    # Regex for: gate_type inst_name (.PORT_NAME(wire_name), ...); OR gate_type inst_name (wire1, wire2, ...);
    gate_pattern = re.compile(
        r'^\s*(\w+)\s+(\w+)\s*\(\s*(.*?)\s*\);',
        re.IGNORECASE | re.MULTILINE
    )
    port_conn_pattern = re.compile(r'\.(\w+)\(([\w\[\]:]+)\)') # Matches .PORT_NAME(wire_name)

    for match in gate_pattern.finditer(content):
        gate_type = match.group(1) # Keep original case for now, will be lowercased in add_gate
        inst_name = match.group(2)
        ports_str = match.group(3).replace('\n', '').strip()

        if gate_type.lower() in ['module', 'input', 'output', 'wire', 'endmodule']:
            continue

        port_connections = port_conn_pattern.findall(ports_str)
        
        output_wire = None
        input_wires = []

        if port_connections:  # Named port connections
            output_candidates = []
            temp_input_wires_dict = {} # Using dict to handle order later if needed

            # Common output port names (case-insensitive check)
            # Order of preference for output ports if multiple output-like names are found.
            # Example: in some libraries 'O' is the main output, 'QN' might be an inverted output.
            # We need to be careful if a cell has multiple outputs, this model assumes one.
            output_port_names_std = ['O', 'Y', 'Q', 'Z', 'ZN', 'X', 'XN']


            for port_name, wire_name in port_connections:
                is_output_port = False
                for std_out_name in output_port_names_std:
                    if port_name.upper().startswith(std_out_name): # simple check
                        is_output_port = True
                        break
                
                if is_output_port:
                    # This simple model assumes one primary output pin for a gate's delay calc.
                    # If multiple are named, we need a priority. Let's take the first one that matches.
                    if output_wire is None: # Take first match as the output
                         output_wire = wire_name
                    # else: print(f"Warning: Gate {inst_name} has multiple potential output ports ({output_wire}, then {wire_name} for port {port_name}). Using first one found.")
                    # To be more robust, a library definition would be needed.
                else: # Assume it's an input
                    temp_input_wires_dict[port_name] = wire_name
            
            if not output_wire and port_connections: # If no standard output port name matched
                 # Fallback: if only one port, assume it's output (unlikely for logic gates)
                 # Or, if a known gate type, assume convention (e.g. first port for some libraries if not named .O)
                 # This part is heuristic. A robust parser needs cell library info.
                 # For simple cells, if only one output port is expected:
                 # Assume the port that is NOT in the input list of typical cell libraries might be the output
                 # Or, assume the first port is output if all else fails and ports_list was used.
                 # Let's try a common fallback: if .A, .B, etc. are present, the other one is likely output.
                if len(port_connections) - len(temp_input_wires_dict) == 1: # One port not classified as input
                    for pn, wn in port_connections:
                        if pn not in temp_input_wires_dict:
                            output_wire = wn
                            break
                if not output_wire:
                    print(f"Warning: Could not definitively identify output port for {gate_type} {inst_name} with named ports: {ports_str}. Attempting positional if applicable or skipping.")
                    # If only two ports for inv/buf, could try to infer.
                    if gate_type.lower() in ['inv', 'buf', 'inverter', 'buffer'] and len(port_connections) == 2:
                        # A common pattern is .I(in), .O(out) or .A(in), .Y(out)
                        # Check if one is clearly an output name
                        port1_is_out = any(port_connections[0][0].upper().startswith(std_out) for std_out in output_port_names_std)
                        port2_is_out = any(port_connections[1][0].upper().startswith(std_out) for std_out in output_port_names_std)

                        if port1_is_out and not port2_is_out:
                            output_wire = port_connections[0][1]
                            temp_input_wires_dict['INFERRED_INPUT'] = port_connections[1][1]
                        elif port2_is_out and not port1_is_out:
                            output_wire = port_connections[1][1]
                            temp_input_wires_dict['INFERRED_INPUT'] = port_connections[0][1]
                        else: # Ambiguous or neither looks like a standard output
                             print(f"Ambiguous inv/buf {inst_name}: {ports_str}. Cannot infer. Skipping.")
                             continue


            # Collect all wires not chosen as output_wire into input_wires list
            # The order of inputs can matter for some logical effort models, though often averaged.
            # For now, collect them. If specific input pin order is critical, parsing needs to be smarter or rely on conventions.
            input_wires = [wn for pn, wn in port_connections if wn != output_wire]


        else:  # Positional port connections
            ports_list = [p.strip() for p in ports_str.split(',') if p.strip()]
            if not ports_list:
                # print(f"Warning: No ports found for {gate_type} {inst_name}. Skipping.")
                continue
            output_wire = ports_list[0]
            input_wires = ports_list[1:]

        if not output_wire:
            print(f"Warning: Gate {gate_type} {inst_name} has no output wire identified. Skipping. Ports: {ports_str}")
            continue
        
        # Basic validation for common 1-input gates
        if gate_type.lower() in ['inv', 'buf', 'inverter', 'buffer'] and len(input_wires) != 1:
            # print(f"Warning: {gate_type} {inst_name} expected 1 input, found {len(input_wires)}. Ports: {ports_str}. Using identified I/O if plausible.")
            # This might happen if named port parsing for inv/buf was not perfect.
            # If we have an output_wire and exactly one other wire, assume it's the input.
            if len(port_connections) == 2 and output_wire and len(input_wires) !=1: # Exactly two connections, one identified as output
                all_wires_in_conn = [wc[1] for wc in port_connections]
                potential_inputs = [w for w in all_wires_in_conn if w != output_wire]
                if len(potential_inputs) == 1:
                    input_wires = potential_inputs
                else:
                    # print(f"Correcting input wires for {gate_type} {inst_name} failed. Skipping.")
                    continue
            elif len(input_wires) == 0 and gate_type.lower() in ['inv', 'buf', 'inverter', 'buffer']:
                print(f"Error: {gate_type} {inst_name} has 0 inputs. Skipping. Ports: {ports_str}")
                continue


        dag.add_gate(gate_type, inst_name, output_wire, input_wires)

    # Final check: ensure all PIs and POs are in wire_nodes (they should be if declared and parsed)
    dag.wire_nodes.update(dag.primary_inputs)
    dag.wire_nodes.update(dag.primary_outputs)

    if not dag.gates:
        print("Warning: No gates parsed. Check netlist format or parsing logic.")
    return dag


# -----------------------------------------------------------------------------
# Gate Delay and Capacitance Models (Logical Effort)
# -----------------------------------------------------------------------------
def get_gate_parasitic_delay(gate_type: str, num_inputs: int) -> float:
    """ Gets the normalized parasitic delay (p) of a gate. """
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf", "inverter", "buffer"]: return 1.0 * P_INV
    elif gate_type == "nand": return float(num_inputs) * P_INV
    elif gate_type == "nor": return float(num_inputs) * P_INV
    elif gate_type in ["xor", "xnor"]: return 4.0 * P_INV  # Simplified
    elif gate_type == "and": return (float(num_inputs) + 1.0) * P_INV  # Equivalent to NAND + INV
    elif gate_type == "or": return (float(num_inputs) + 1.0) * P_INV   # Equivalent to NOR + INV
    else:
        print(f"Warning: Unknown gate type '{gate_type}' for parasitic delay. Defaulting to 1.0*P_INV.")
        return 1.0 * P_INV


def get_gate_logical_effort(gate_type: str, num_inputs: int) -> float:
    """ Gets the normalized logical effort (g or le) of a gate per input. """
    gate_type = gate_type.lower()
    if num_inputs <= 0 and gate_type not in ["inv", "buf", "inverter", "buffer"]: # inv/buf can be modeled with num_inputs=1 implicitly
        # print(f"Warning: num_inputs is {num_inputs} for {gate_type}. Defaulting LE to 1.0.")
        # For robust handling, if num_inputs is unexpected for complex gates, it might signal an issue.
        # Let's assume for inv/buf num_inputs is implicitly 1 if not passed correctly or if using a simplified call.
        if gate_type in ["inv", "buf", "inverter", "buffer"]:
             num_inputs = 1 # Correct for these if passed as 0
        else:
             return 1.0 # Default for other unknown cases

    if gate_type in ["inv", "buf", "inverter", "buffer"]: return 1.0
    elif gate_type == "nand": return (float(num_inputs) + 2.0) / 3.0
    elif gate_type == "nor": return (2.0 * float(num_inputs) + 1.0) / 3.0
    elif gate_type in ["xor", "xnor"]: return 4.0  # Simplified
    # For AND/OR, logical effort is often given for the primitive (NAND/NOR)
    # Assuming AND = NAND + INV. LE(AND_pin) = LE(NAND_pin)
    # Assuming OR = NOR + INV. LE(OR_pin) = LE(NOR_pin)
    elif gate_type == "and": return (float(num_inputs) + 2.0) / 3.0
    elif gate_type == "or": return (2.0 * float(num_inputs) + 1.0) / 3.0
    else:
        print(f"Warning: Unknown gate type '{gate_type}' for logical effort. Defaulting to 1.0.")
        return 1.0


def get_gate_input_capacitance_factor(gate_type: str, num_inputs: int) -> float:
    """
    Gets the input capacitance factor (g_pin) for one input pin of the gate,
    relative to a unit inverter's input capacitance. C_in_pin = g_pin * S_gate.
    In many simple logical effort models, this is the same as the gate's logical effort.
    """
    return get_gate_logical_effort(gate_type, num_inputs)


# -----------------------------------------------------------------------------
# Helper Functions (Analysis & Discretization)
# -----------------------------------------------------------------------------
def topological_sort(dag: DagCircuit) -> list:
    """
    Performs a topological sort of the gates in the DAG.
    Returns a list of gate names in topological order.
    If a cycle is detected, prints an error and returns None.
    """
    if not dag.gates:
        return []

    in_degree = {gate_name: 0 for gate_name in dag.gates}
    
    # Calculate in-degrees based on dag.reverse_graph (fan-in gates)
    for gate_name in dag.gates:
        in_degree[gate_name] = len(dag.reverse_graph.get(gate_name, []))

    queue = deque([gate_name for gate_name, degree in in_degree.items() if degree == 0])
    sorted_gates = []

    while queue:
        u_gate = queue.popleft()
        sorted_gates.append(u_gate)

        for v_gate_name in dag.graph.get(u_gate, []): # Fanouts of u_gate
            if v_gate_name in in_degree: # Should always be true if graph is consistent
                in_degree[v_gate_name] -= 1
                if in_degree[v_gate_name] == 0:
                    queue.append(v_gate_name)
            # else: print(f"Warning (topological_sort): Fanout gate '{v_gate_name}' of '{u_gate}' not in in_degree map.")


    if len(sorted_gates) != len(dag.gates):
        print("\nCritical Error in topological_sort: Sort is incomplete.")
        print(f" - Expected to sort {len(dag.gates)} gates, but only sorted {len(sorted_gates)} gates.")
        print(" - This usually indicates a cycle in the gate graph or unhandled disconnected subgraphs.")
        missing_gates = set(dag.gates.keys()) - set(sorted_gates)
        print(f" - Gates not included in the sort: {missing_gates}")
        # print(" - In-degrees of missing gates:", {mg: in_degree.get(mg) for mg in missing_gates})
        return None # Signal failure

    return sorted_gates


def calculate_gate_delay(gate_name: str, current_sizes: dict, dag: DagCircuit,
                         p_params: dict, cap_factors: dict, c_load_fixed_rel: float) -> float:
    """ Calculates the numerical delay of a single gate using specified sizes. """
    gate_info = dag.gates.get(gate_name)
    if not gate_info:
        print(f"Error: Gate {gate_name} not found in DAG for delay calculation.")
        return float('inf')

    output_wire = gate_info['output']
    s_g = current_sizes.get(gate_name)
    p_g = p_params.get(gate_name) # Parasitic delay of the gate

    if s_g is None or p_g is None:
        # print(f"Warning: Missing size or p_param for gate {gate_name}. s_g={s_g}, p_g={p_g}")
        return float('inf')
    if s_g <= 0:
        # print(f"Warning: Non-positive size for gate {gate_name}: {s_g}")
        return float('inf')

    # Calculate effective load capacitance (C_load_eff_rel_val)
    # This is Sum(C_in_fanout_pin) = Sum(g_fanout_pin * s_fanout)
    c_load_eff_rel_val = 0.0
    fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gate_names:
        s_fanout = current_sizes.get(fanout_gate_name)
        # cap_factor_fanout is g_pin of the fanout gate's input pin connected to output_wire
        g_fanout_pin = cap_factors.get(fanout_gate_name) 
        
        if s_fanout is not None and g_fanout_pin is not None and s_fanout > 0:
            c_load_eff_rel_val += g_fanout_pin * s_fanout
        # else: print(f"Warning: Missing size/cap_factor for fanout {fanout_gate_name} of {gate_name} during C_load calc.")

    if output_wire in dag.primary_outputs:
        c_load_eff_rel_val += c_load_fixed_rel * C_UNIT # c_load_fixed_rel is already relative to C_UNIT

    # Avoid division by zero or tiny load; assume at least C_UNIT if effective load is near zero.
    if c_load_eff_rel_val < TOLERANCE * C_UNIT:
        c_load_eff_rel_val = C_UNIT
    
    # Gate delay = p_g + (C_load_eff_rel_val / (s_g * C_UNIT)) * C_UNIT_LE_MODEL_GAMMA_FACTOR
    # Assuming C_in_gate_pin = g_gate_pin * s_g * C_UNIT (absolute capacitance)
    # And LE delay formula d = p + g*h, where h = C_load / C_in_pin_driving_stage
    # Simplified: d = p_g + C_load_eff_rel_val / s_g (if all terms are normalized correctly to C_UNIT and P_INV time)
    # Here, p_g is normalized parasitic delay. c_load_eff_rel_val is normalized load cap. s_g is normalized size.
    # The "gamma" factor (process dependent, often relates to C_drain/C_gate) is implicitly 1.0 in this simple model.
    
    gate_delay = p_g + c_load_eff_rel_val / s_g
    return gate_delay


def calculate_circuit_delay_discrete(current_sizes: dict, dag: DagCircuit, p_params: dict,
                                     cap_factors: dict, c_load_fixed_rel: float) -> tuple[float, dict]:
    """
    Calculates the circuit delay using fixed, discrete gate sizes via static timing analysis.
    Returns: (max_circuit_delay, arrival_times_at_wires)
    """
    if not current_sizes or not dag.gates:
        return 0.0, {pi_wire: 0.0 for pi_wire in dag.primary_inputs}

    sorted_gate_names = topological_sort(dag)
    if sorted_gate_names is None: # Cycle detected or error
        print("Error: Topological sort failed in calculate_circuit_delay_discrete. Cannot accurately calculate delay.")
        return float('inf'), {pi_wire: 0.0 for pi_wire in dag.primary_inputs}

    arrival_times_at_wires = {pi_wire: 0.0 for pi_wire in dag.primary_inputs}

    for gate_name in sorted_gate_names:
        gate_info = dag.gates.get(gate_name)
        if not gate_info: # Should not happen if sorted_gate_names is from dag.gates
            # print(f"Warning: Gate {gate_name} from topo sort not in dag.gates during discrete delay calc.")
            continue

        # Find maximum arrival time at the inputs of this gate
        max_input_at = 0.0
        for input_wire_name in gate_info['inputs']:
            input_at = arrival_times_at_wires.get(input_wire_name, 0.0) # PIs have 0, others are calculated
            max_input_at = max(max_input_at, input_at)
        
        if math.isinf(max_input_at): # If an input already has infinite AT, propagate it
            arrival_times_at_wires[gate_info['output']] = float('inf')
            # print(f"Warning: Infinite arrival time at input of {gate_name}, output AT set to inf.")
            continue

        gate_delay_val = calculate_gate_delay(gate_name, current_sizes, dag, p_params, cap_factors, c_load_fixed_rel)
        
        if math.isinf(gate_delay_val):
            arrival_times_at_wires[gate_info['output']] = float('inf')
            # print(f"Warning: Infinite delay calculated for gate {gate_name}, output AT set to inf.")
            continue
            
        arrival_times_at_wires[gate_info['output']] = max_input_at + gate_delay_val

    # Determine the maximum circuit delay (max arrival time at any primary output wire)
    max_circuit_delay = 0.0
    if not dag.primary_outputs and dag.gates: # Circuit with gates but no defined POs
        # print("Warning: No primary outputs defined. Max circuit delay will be based on the latest internal wire AT.")
        gate_output_wires = {dag.gates[g]['output'] for g in dag.gates if dag.gates[g]['output'] in arrival_times_at_wires}
        if gate_output_wires:
            max_circuit_delay = max(arrival_times_at_wires[w] for w in gate_output_wires)
        else: max_circuit_delay = 0.0 # No outputs, no gates with outputs, effectively 0 delay
    
    elif dag.primary_outputs:
        for po_wire_name in dag.primary_outputs:
            po_arrival_time = arrival_times_at_wires.get(po_wire_name)
            if po_arrival_time is None: # PO might be directly connected to a PI or undriven
                if po_wire_name in dag.primary_inputs:
                    po_arrival_time = 0.0 # AT is 0 for direct PI->PO
                    arrival_times_at_wires[po_wire_name] = 0.0 # Ensure it's in the map
                else:
                    # print(f"Warning: Primary output {po_wire_name} has no calculated arrival time and is not a PI. Assuming 0 or error.")
                    po_arrival_time = 0.0 # Fallback, or could be float('inf') / error
            max_circuit_delay = max(max_circuit_delay, po_arrival_time)
    
    if math.isinf(max_circuit_delay):
        pass # print("Warning: Resulting discrete circuit delay is infinite.")
        
    return max_circuit_delay, arrival_times_at_wires


def calculate_required_times(arrival_times_at_wires: dict, target_circuit_delay: float, dag: DagCircuit,
                             current_sizes: dict, p_params: dict, cap_factors: dict, c_load_fixed_rel: float) -> dict:
    """Calculates required times (RTs) by traversing backward from POs."""
    required_times_at_wires = {}

    # Initialize RTs at POs to the target_circuit_delay
    for po_wire in dag.primary_outputs:
        required_times_at_wires[po_wire] = target_circuit_delay
    
    # For wires that are not POs but might be floating, initialize to a late time (or handle if this is an issue)
    # This ensures all wires get some RT, though ideally all driven wires eventually hit a PO or a gate driving one.
    for wire_name in dag.wire_nodes:
        if wire_name not in required_times_at_wires:
             required_times_at_wires[wire_name] = target_circuit_delay # Default for non-PO outputs of gates if any

    sorted_gate_names = topological_sort(dag)
    if sorted_gate_names is None:
        print("Error: Topological sort incomplete in calculate_required_times. RTs may be incorrect.")
        return {wire: 0.0 for wire in dag.wire_nodes} # Return dummy if sort fails

    for gate_name in reversed(sorted_gate_names): # Process from POs backward to PIs
        gate_info = dag.gates.get(gate_name)
        if not gate_info: continue

        output_wire = gate_info['output']
        rt_at_output = required_times_at_wires.get(output_wire, target_circuit_delay) # Should be set if output_wire is PO or output of processed gate

        gate_delay_val = calculate_gate_delay(gate_name, current_sizes, dag, p_params, cap_factors, c_load_fixed_rel)
        if math.isinf(gate_delay_val): # If gate delay is infinite, inputs must arrive infinitely early
            rt_at_gate_inputs = -float('inf')
        else:
            rt_at_gate_inputs = rt_at_output - gate_delay_val

        for input_wire_name in gate_info['inputs']:
            # If an input wire fans out to multiple places, its RT is the minimum of the RTs propagated from its fanouts.
            current_rt_for_input_wire = required_times_at_wires.get(input_wire_name, float('inf')) # Default to 'no constraint'
            required_times_at_wires[input_wire_name] = min(current_rt_for_input_wire, rt_at_gate_inputs)
            
    return required_times_at_wires


def calculate_slacks(arrival_times_at_wires: dict, required_times_at_wires: dict, dag: DagCircuit) -> dict:
    """Calculates slacks for all gate *output* pins and PI pins."""
    slacks_at_gate_outputs = {} # gate_name -> slack at its output pin

    # Slacks at gate outputs
    for gate_name, gate_info in dag.gates.items():
        output_wire = gate_info['output']
        at = arrival_times_at_wires.get(output_wire)
        rt = required_times_at_wires.get(output_wire)

        if at is not None and rt is not None:
            slacks_at_gate_outputs[gate_name] = rt - at
        else:
            # print(f"Warning: Missing AT or RT for gate {gate_name} output {output_wire} during slack calc. AT={at}, RT={rt}")
            slacks_at_gate_outputs[gate_name] = -float('inf') # Indicate problem

    # Optionally, calculate slacks at PI pins (slack = RT_at_PI_pin - AT_at_PI_pin (which is 0))
    # slacks_at_pi_pins = {}
    # for pi_wire in dag.primary_inputs:
    #     rt_pi = required_times_at_wires.get(pi_wire)
    #     if rt_pi is not None:
    #         slacks_at_pi_pins[f"PI:{pi_wire}"] = rt_pi - 0.0
    #     else: slacks_at_pi_pins[f"PI:{pi_wire}"] = float('inf') # No constraint if not propagated

    return slacks_at_gate_outputs # Can extend to return slacks_at_pi_pins too


def calculate_circuit_delay_slacks_and_ats_rts(current_sizes: dict, dag: DagCircuit, p_params: dict,
                                               cap_factors: dict, c_load_fixed_rel: float,
                                               t_target: float = None) -> tuple[float, dict, dict, dict]:
    """
    Calculates circuit delay, slacks at gate outputs, arrival times at wires, and required times at wires.
    t_target is used to set the initial required times at POs for slack calculation.
    If t_target is None, uses the calculated actual circuit_delay.
    Returns: (circuit_delay, slacks_at_gate_outputs, arrival_times_at_wires, required_times_at_wires)
    """
    # 1. Calculate Arrival Times (Forward Pass - STA)
    circuit_delay, arrival_times_at_wires = calculate_circuit_delay_discrete(
        current_sizes, dag, p_params, cap_factors, c_load_fixed_rel
    )

    if math.isinf(circuit_delay):
        # print("Warning: Circuit delay is infinite. Slacks, RTs will be problematic.")
        # Create dummy RTs and slacks if delay is infinite
        required_times_at_wires = {wire: (-float('inf') if wire not in dag.primary_inputs else 0) for wire in dag.wire_nodes}
        slacks_at_gate_outputs = {gate: -float('inf') for gate in dag.gates}
        return circuit_delay, slacks_at_gate_outputs, arrival_times_at_wires, required_times_at_wires

    # 2. Calculate Required Times (Backward Pass)
    # Use t_target if provided (e.g., T_spec for optimization), otherwise use actual calculated circuit_delay
    effective_target_delay_for_rts = t_target if t_target is not None else circuit_delay
    required_times_at_wires = calculate_required_times(
        arrival_times_at_wires, effective_target_delay_for_rts, dag,
        current_sizes, p_params, cap_factors, c_load_fixed_rel
    )

    # 3. Calculate Slacks (based on ATs and RTs)
    slacks_at_gate_outputs = calculate_slacks(arrival_times_at_wires, required_times_at_wires, dag)

    return circuit_delay, slacks_at_gate_outputs, arrival_times_at_wires, required_times_at_wires


def find_critical_path(dag: DagCircuit, arrival_times_at_wires: dict, current_sizes: dict,
                       actual_circuit_delay: float, p_params: dict, cap_factors: dict,
                       c_load_fixed_rel: float) -> list:
    """Finds one critical path by backtracking from the PO with max arrival time."""
    critical_path_gates_ordered = []
    critical_po_wire = None

    # Find the primary output determining the circuit delay
    for po_wire in dag.primary_outputs:
        at = arrival_times_at_wires.get(po_wire, -1.0)
        if abs(at - actual_circuit_delay) < TOLERANCE:
            critical_po_wire = po_wire
            break
    
    if critical_po_wire is None:
        if not dag.primary_outputs and dag.gates: # No POs, critical path ends at latest gate
            max_at_internal = -1.0
            latest_internal_wire = None
            for wire, at in arrival_times_at_wires.items():
                if wire not in dag.primary_inputs and at > max_at_internal: # wire is output of some gate
                     if abs(at - actual_circuit_delay) < TOLERANCE : # Check if it matches overall delay
                        max_at_internal = at
                        latest_internal_wire = wire
            if latest_internal_wire:
                critical_po_wire = latest_internal_wire # Treat latest internal wire as end of path
            else:
                # print("Warning: No primary outputs and couldn't identify a critical internal wire for path tracing.")
                return []
        elif actual_circuit_delay < TOLERANCE and any(po in dag.primary_inputs for po in dag.primary_outputs): # PI directly to PO path
             for po_wire in dag.primary_outputs:
                 if po_wire in dag.primary_inputs and arrival_times_at_wires.get(po_wire, -1) < TOLERANCE:
                     critical_path_gates_ordered.append(f"PI_PO_DIRECT:{po_wire}")
                     return critical_path_gates_ordered
        else:
            # print("Warning: Could not identify critical PO for path tracing. Actual delay " + str(actual_circuit_delay) + " PO ATs: " + str({po: arrival_times_at_wires.get(po) for po in dag.primary_outputs}))
            return []


    current_wire_on_path = critical_po_wire
    visited_gates_in_path_trace = set() 
    max_path_len = len(dag.gates) + len(dag.primary_inputs) # Safety break

    while current_wire_on_path is not None and \
          current_wire_on_path not in dag.primary_inputs and \
          len(critical_path_gates_ordered) < max_path_len:
        
        driving_gate_name = dag.wire_to_gate.get(current_wire_on_path)
        if driving_gate_name is None: # Wire not driven by any gate (should be PI or error)
            break
        if driving_gate_name in visited_gates_in_path_trace:
            # print(f"Warning: Cycle detected during critical path trace at gate {driving_gate_name}.")
            break
        
        visited_gates_in_path_trace.add(driving_gate_name)
        critical_path_gates_ordered.append(driving_gate_name)
        
        gate_info = dag.gates[driving_gate_name]
        gate_delay_val = calculate_gate_delay(driving_gate_name, current_sizes, dag, p_params, cap_factors, c_load_fixed_rel)
        current_wire_at = arrival_times_at_wires.get(current_wire_on_path, 0.0)

        latest_prev_wire_on_crit_path = None
        max_prev_at_crit = -float('inf') # Max AT of inputs that are critical for current_wire_at

        if not gate_info['inputs']: # Gate has no inputs, path ends here (should be a PI if so)
             break 

        for input_wire in gate_info['inputs']:
            prev_at = arrival_times_at_wires.get(input_wire, 0.0) # PI arrival is 0
            # Check if this input_wire is on the critical path to current_wire_on_path
            if abs((prev_at + gate_delay_val) - current_wire_at) < TOLERANCE:
                if prev_at > max_prev_at_crit: # Find the latest arriving critical input
                    max_prev_at_crit = prev_at
                    latest_prev_wire_on_crit_path = input_wire
        
        if latest_prev_wire_on_crit_path is None: # Fallback if exact match fails due to precision
            # print(f"Debug: Crit path exact match failed for inputs of {driving_gate_name}. Fallback to latest AT. Current wire AT: {current_wire_at}, gate delay: {gate_delay_val}")
            # for input_wire in gate_info['inputs']: print(f"  Input {input_wire} AT: {arrival_times_at_wires.get(input_wire,0.0)}, Sum: {arrival_times_at_wires.get(input_wire,0.0)+gate_delay_val}")
            max_prev_at_fallback = -float('inf')
            fallback_prev_wire = None
            for input_wire in gate_info['inputs']:
                prev_at = arrival_times_at_wires.get(input_wire, 0.0)
                if prev_at > max_prev_at_fallback:
                     max_prev_at_fallback = prev_at
                     fallback_prev_wire = input_wire
            latest_prev_wire_on_crit_path = fallback_prev_wire
            if latest_prev_wire_on_crit_path is None and gate_info['inputs']: # Still none, but has inputs
                latest_prev_wire_on_crit_path = gate_info['inputs'][0] # Take first input as desperate fallback


        current_wire_on_path = latest_prev_wire_on_crit_path

    if current_wire_on_path in dag.primary_inputs:
        critical_path_gates_ordered.append(f"PI:{current_wire_on_path}")
    
    return critical_path_gates_ordered[::-1] # Reverse to get path from PI to PO


def discretize_sizes(continuous_sizes: dict, min_s: float, max_s: float) -> dict:
    """ Rounds continuous sizes to nearest integer, clamping within bounds. """
    discrete_sizes = {}
    if not continuous_sizes: return {}
    for name, cont_size in continuous_sizes.items():
        if cont_size is None or math.isnan(cont_size):
            # print(f"Warning: Gate {name} has None/NaN continuous size. Defaulting to min_s ({min_s}).")
            discrete_sizes[name] = float(round(min_s)) # Ensure it's float if other sizes are
            continue
        rounded_size = float(round(cont_size))
        discrete_sizes[name] = max(min_s, min(max_s, rounded_size))
    return discrete_sizes

def calculate_area(sizes_dict: dict) -> float:
    """Calculates total area from a dictionary of gate sizes."""
    if not sizes_dict: return 0.0
    return sum(s for s in sizes_dict.values() if s is not None and not math.isnan(s))


# -----------------------------------------------------------------------------
# Phase 1: GP Formulation Functions
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag: DagCircuit, c_load_fixed_rel: float,
                                        t_spec_value: float = None) -> tuple:
    """ Sets up common CVXPY variables, parameters, and constraints for GP. """
    if not dag or not dag.gates:
        # print("Error: DAG or gates missing for GP setup.")
        return None, None, None, [], None, None # Consistent return for failure

    gate_sizes_vars = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    
    # Arrival times at output wires of gates. PIs have AT=0 implicitly.
    # Only create variables for wires that are outputs of gates.
    gate_output_wires = {info['output'] for info in dag.gates.values()}
    arrival_times_vars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in gate_output_wires}

    t_max_delay_var = cp.Variable(pos=True, name='T_circuit_max')

    p_params = {}  # Parasitic delays {gate_name: p_val}
    cap_factors = {}  # Input capacitance factors {gate_name: g_val} ( logical effort per pin)

    for name, info in dag.gates.items():
        gate_type = info['type']
        num_inputs = info['num_inputs']
        p_params[name] = get_gate_parasitic_delay(gate_type, num_inputs)
        cap_factors[name] = get_gate_input_capacitance_factor(gate_type, num_inputs)

    constraints = []

    # 1. Arrival time propagation constraints (AT at gate output)
    for gate_name, gate_info in dag.gates.items():
        s_g = gate_sizes_vars[gate_name]
        p_g = p_params[gate_name] # Parasitic delay of current gate g
        # g_g = cap_factors[gate_name] # Input cap factor of current gate g (not directly used in this delay formulation here)

        output_wire = gate_info['output']
        if output_wire not in arrival_times_vars: # Should be, as we iterated over dag.gates outputs
            # print(f"Critical Warning: Output wire {output_wire} of gate {gate_name} not in arrival_time_vars map. Skipping constraints for this gate.")
            continue
        output_at_var = arrival_times_vars[output_wire]

        # Load capacitance term: sum of (g_fanout_pin * s_fanout) for all fanouts + C_fixed_PO if PO
        load_terms = []
        for fanout_gate_name in dag.wire_fanout_gates.get(output_wire, []):
            if fanout_gate_name in gate_sizes_vars: # Ensure fanout is a gate in the problem
                s_fanout = gate_sizes_vars[fanout_gate_name]
                g_fanout_pin = cap_factors[fanout_gate_name] # cap_factor of the fanout gate's input pin
                load_terms.append(g_fanout_pin * s_fanout)
        
        if output_wire in dag.primary_outputs:
            load_terms.append(c_load_fixed_rel * C_UNIT) # c_load_fixed_rel is already relative to C_UNIT

        # If load_terms is empty (e.g. gate output is dangling or only drives PO with 0 fixed load),
        # C_load_eff_rel must be a small positive constant to ensure posynomial form and avoid div by zero.
        c_load_eff_rel = cp.sum(load_terms) if load_terms else (TOLERANCE * C_UNIT) # Smallest possible load

        # Gate delay expression: p_g + (c_load_eff_rel / s_g)
        # This is a posynomial term for 1/s_g.
        gate_delay_expr = p_g + c_load_eff_rel * (1/s_g)


        # Add constraints: input_arrival_time + gate_delay <= output_arrival_time
        for input_wire in gate_info['inputs']:
            if input_wire in dag.primary_inputs: # Input is a Primary Input, its arrival time is 0
                constraints.append(0 + gate_delay_expr <= output_at_var)
            elif input_wire in arrival_times_vars: # Input is an internal wire driven by another gate
                input_at_var = arrival_times_vars[input_wire]
                constraints.append(input_at_var + gate_delay_expr <= output_at_var)
            else: # Input wire not a PI and not an output of another gate (e.g. floating, error in netlist)
                # print(f"Warning: Input wire {input_wire} for gate {gate_name} is not a PI and not in arrival_time_vars. Constraint might be missed or problem ill-defined.")
                # Option: constraints.append(gate_delay_expr <= output_at_var) (assumes 0 AT for this problematic input)
                # This can lead to overly optimistic results if the wire should have a non-zero AT.
                # Safer to ensure all wires are correctly sourced.
                pass


    # 2. Circuit Delay Capture: t_max_delay_var >= arrival_time_at_POs
    po_constraints_added = False
    if not dag.primary_outputs and dag.gates: # No POs, T_max is max of all gate output ATs
        # print("Warning: No primary outputs. T_max_delay_var constrained by latest internal gate output.")
        for at_var in arrival_times_vars.values():
            constraints.append(at_var <= t_max_delay_var)
            po_constraints_added = True
    else: # Has Primary Outputs
        for po_wire in dag.primary_outputs:
            if po_wire in arrival_times_vars: # PO is driven by a gate, so has an arrival_times_var
                constraints.append(arrival_times_vars[po_wire] <= t_max_delay_var)
                po_constraints_added = True
            elif po_wire in dag.primary_inputs: # PO is directly connected to a PI
                constraints.append(0 <= t_max_delay_var) # Arrival time is 0, this ensures T_max is non-negative
                po_constraints_added = True
            # else: PO not driven by gate and not a PI - dangling PO or error. Max delay won't capture it.

    if not po_constraints_added and (dag.primary_outputs or dag.gates):
        # This state implies issues, e.g. POs exist but are not traceable to PIs or gate outputs in the model
        # print("Warning: No constraints added for primary outputs to T_max_delay_var. T_max_delay_var might be unconstrained if POs are problematic.")
        # Add a fallback constraint to make problem bounded if all else fails, e.g. T_max_delay_var >= 0
        constraints.append(t_max_delay_var >= 0)


    # 3. T_spec Constraint (if provided, for min_area optimization)
    if t_spec_value is not None:
        constraints.append(t_max_delay_var <= t_spec_value)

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
                # The capacitance this gate's input pin presents to the PI is g_inst_pin * s_inst
                g_inst_pin = cap_factors[gate_inst_name] 
                pi_load_terms.append(g_inst_pin * s_inst)
        
        if pi_load_terms:
            total_pi_cap_rel = cp.sum(pi_load_terms)
            # MAX_INPUT_CAP is relative to C_UNIT, so actual cap limit is MAX_INPUT_CAP * C_UNIT
            constraints.append(total_pi_cap_rel <= MAX_INPUT_CAP * C_UNIT) 

    if not constraints and dag.gates: # Should not happen if gates exist
        print("Warning: No constraints generated for GP problem, though gates exist. Problem might be ill-defined.")
        return None, None, None, [], None, None


    return gate_sizes_vars, arrival_times_vars, t_max_delay_var, constraints, p_params, cap_factors


def solve_gp_problem(problem: cp.Problem, gate_sizes_vars: dict, arrival_times_vars: dict,
                     t_max_delay_var: cp.Variable, dag: DagCircuit, total_area_var: cp.Expression = None,
                     verbose_solver_log: bool = False) -> tuple:
    """ Solves the defined CVXPY GP problem. """
    solved_sizes_cont = None
    solved_arrival_times_cont = None
    final_delay_cont = None
    solved_area_cont = None
    status = "Solver Error"

    try:
        # Set solver options if needed, e.g. for MOSEK: problem.solve(solver=cp.MOSEK, mosek_params={'MSK_DPAR_OPTIMIZER_MAX_TIME': 100.0})
        problem.solve(gp=True, solver=SOLVER, verbose=verbose_solver_log, canon_backend=CANON_BACKEND)
        status = problem.status
    except cp.error.SolverError as e:
        print(f"CVXPY Solver Error: {e}. Check solver ({str(SOLVER)}) installation and license.")
        if SOLVER == cp.MOSEK: print("For MOSEK, ensure license file is correctly placed or environment variables are set.")
        return "SolverError", None, None, None, None
    except Exception as e: # Catch other potential errors during solve
        print(f"Unexpected error during CVXPY solve: {e}")
        # import traceback; traceback.print_exc()
        return "UnexpectedSolveError", None, None, None, None

    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        final_delay_cont = t_max_delay_var.value
        if final_delay_cont is None or math.isnan(final_delay_cont):
            status = f"{status}_INVALID_DELAY_VALUE" # Mark status
            # print(f"Warning: Solver status is {problem.status} but delay value is None/NaN.")
            return status, None, None, None, None # Cannot proceed if delay is invalid

        # Get solved gate sizes
        temp_sizes = {name: var.value for name, var in gate_sizes_vars.items()}
        
        # Check for invalid sizes (None, NaN, or significantly out of bounds due to solver tolerance)
        if any(s is None or math.isnan(s) or s < (MIN_GATE_SIZE - TOLERANCE*10) or s > (MAX_GATE_SIZE + TOLERANCE*10) 
               for s in temp_sizes.values()):
            # print(f"Warning: Some gate sizes are None, NaN, or out of bounds post-solve. Status: {status}")
            # print({k:v for k,v in temp_sizes.items() if v is None or math.isnan(v) or v < (MIN_GATE_SIZE - TOLERANCE*10) or v > (MAX_GATE_SIZE + TOLERANCE*10)})
            status = f"{status}_INVALID_SIZES"
            # Attempt to salvage: clamp problematic sizes or use min_size.
            # This might make the solution slightly inconsistent with the solver's reported objective.
            solved_sizes_cont = {}
            for name, s_val in temp_sizes.items():
                if s_val is None or math.isnan(s_val) or s_val < (MIN_GATE_SIZE - TOLERANCE*10):
                    solved_sizes_cont[name] = MIN_GATE_SIZE
                elif s_val > (MAX_GATE_SIZE + TOLERANCE*10):
                    solved_sizes_cont[name] = MAX_GATE_SIZE
                else:
                    solved_sizes_cont[name] = s_val
        else:
            solved_sizes_cont = temp_sizes

        # Populate arrival times, including PIs (AT=0)
        solved_arrival_times_cont = {pi: 0.0 for pi in dag.primary_inputs}
        for wire, var in arrival_times_vars.items(): # These are ATs at gate outputs
            val = var.value
            # Default to 0 if problematic, though this might hide issues.
            # An infinite AT from solver means path is unfeasible or very long.
            solved_arrival_times_cont[wire] = (val if val is not None and not math.isnan(val) else float('inf')) 

        if any(math.isnan(at) for at in solved_arrival_times_cont.values()):
            # This should have been caught by the val check, but as a safeguard:
            status = f"{status}_NAN_ATS"

        if total_area_var is not None:
            solved_area_cont = total_area_var.value
            if solved_area_cont is None or math.isnan(solved_area_cont):
                # If area var value is bad, try recalculating from solved sizes as a fallback
                # print("Warning: Solved area variable is None/NaN. Recalculating from sizes.")
                solved_area_cont = sum(s for s in solved_sizes_cont.values() if s is not None and not math.isnan(s))
                if solved_area_cont is None: # Should not happen if sizes are valid
                    status = f"{status}_INVALID_AREA"
        
        return status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont
    else: # Solver did not find an optimal or optimal_inaccurate solution
        # print(f"Optimization failed or was infeasible. Status: {status}")
        if problem.solution and problem.solution.attr: # Try to get more solver info
             solver_message = problem.solution.attr.get('status_message', "No specific message.")
             # print(f"Solver message: {solver_message}")
        return status, None, None, None, None


def solve_gp_for_twall(dag: DagCircuit, c_load_fixed_rel: float, verbose_s_log: bool = False) -> tuple:
    """ Solves for T_wall (minimum delay) using GP. """
    print("\n--- Phase 1: Solving for T_wall (Minimum Delay) ---")
    setup_results = setup_gp_parameters_and_constraints(dag, c_load_fixed_rel)
    gate_sizes_vars, arrival_times_vars, t_max_delay_var, constraints, p_params, cap_factors = setup_results

    if gate_sizes_vars is None or not constraints : # Check if setup failed or produced no constraints
        print("Error in GP setup for T_wall, or no constraints generated. Cannot solve.")
        # p_params and cap_factors might be partially filled if setup failed mid-way, ensure they are usable or None
        return "SetupError", None, None, None, (p_params or {}), (cap_factors or {})


    if not gate_sizes_vars: # No gates to optimize
        # print("No gates to optimize for T_wall. Circuit delay is likely 0 (PI->PO) or determined by fixed loads.")
        # Calculate delay based on PI->PO if any. For simplicity, assume 0 if no gates and no PIs/POs.
        # This case should be handled by checking dag.gates upfront in main.
        # If only PIs->POs, GP is not needed. STA is enough.
        # However, p_params and cap_factors are still needed for later stages.
        return "NoGates", 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, cap_factors

    objective = cp.Minimize(t_max_delay_var)
    problem = cp.Problem(objective, constraints)

    print(f"Solving for T_wall using CVXPY/{str(SOLVER)} (Canon Backend: {CANON_BACKEND})...")
    status, final_delay_cont, _, solved_sizes_cont, solved_arrival_times_cont = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, t_max_delay_var, dag, verbose_solver_log=verbose_s_log
    )
    return status, final_delay_cont, solved_sizes_cont, solved_arrival_times_cont, p_params, cap_factors


def solve_gp_for_min_area(dag: DagCircuit, c_load_fixed_rel: float, t_spec_val: float, verbose_s_log: bool = False) -> tuple:
    """ Solves for minimum area given T_spec using GP. """
    print(f"\n--- Phase 1: Solving for Minimum Area (T_spec = {t_spec_val:.4f}) ---")
    setup_results = setup_gp_parameters_and_constraints(dag, c_load_fixed_rel, t_spec_value=t_spec_val)
    gate_sizes_vars, arrival_times_vars, t_max_delay_var, constraints, p_params, cap_factors = setup_results

    if gate_sizes_vars is None or not constraints:
        print("Error in GP setup for Min Area, or no constraints generated. Cannot solve.")
        return "SetupError", None, None, None, None, (p_params or {}), (cap_factors or {})

    if not gate_sizes_vars: # No gates
        # print("No gates to optimize for Min Area. Area is 0.")
        # If T_spec is met (e.g. T_spec >= 0 for PI->PO path), this is feasible with 0 area.
        return "NoGates", 0.0, 0.0, {}, {pi:0.0 for pi in dag.primary_inputs}, p_params, cap_factors

    area_terms = [s_var for s_var in gate_sizes_vars.values()] # Area is sum of sizes
    total_area_var = cp.sum(area_terms)
    objective = cp.Minimize(total_area_var)
    problem = cp.Problem(objective, constraints)

    print(f"Solving for Min Area using CVXPY/{str(SOLVER)} (Canon Backend: {CANON_BACKEND})...")
    status, final_delay_cont, solved_area_cont, solved_sizes_cont, solved_arrival_times_cont = solve_gp_problem(
        problem, gate_sizes_vars, arrival_times_vars, t_max_delay_var, dag,
        total_area_var=total_area_var, verbose_solver_log=verbose_s_log
    )

    if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and final_delay_cont is not None:
        # Check if the solved delay actually meets T_spec (solver might be slightly off due to tolerance)
        if final_delay_cont > t_spec_val * (1 + TOLERANCE * 10): # Check T_spec violation with added tolerance
            # print(f"Warning: MinArea solution's reported delay ({final_delay_cont:.4f}) violates T_spec ({t_spec_val:.4f}) by more than tolerance.")
            status = f"{status}_TSPEC_VIOLATED_POST_SOLVE" # Mark status
            # This indicates the problem might be harder than T_spec allows, or solver precision issues.
    
    return status, solved_area_cont, final_delay_cont, solved_sizes_cont, solved_arrival_times_cont, p_params, cap_factors


# -----------------------------------------------------------------------------
# Phase 2: Discrete Gate Sizing Heuristics
# -----------------------------------------------------------------------------

def multi_move_gate_sizing(dag: DagCircuit, p_params: dict, cap_factors: dict, c_load_fixed_rel: float,
                           initial_discrete_sizes: dict, t_spec: float, gate_size_variants: list,
                           max_iterations: int = 10) -> dict:
    """
    Implements the Multi-Move gate sizing algorithm (sensitivity-based iterative improvement).
    Aims to meet t_spec while minimizing area.
    """
    print(f"\n--- Phase 2: Multi-Move Discrete Sizing (Target T_spec = {t_spec:.4f}) ---")
    if not gate_size_variants:
        print("Error (Multi-Move): gate_size_variants list is empty. Returning initial_discrete_sizes.")
        return initial_discrete_sizes
        
    print(f"Gate size variants available: Min={min(gate_size_variants)}, Max={max(gate_size_variants)}")

    current_sizes = initial_discrete_sizes.copy()
    
    # Calculate initial state based on t_spec for slack calculation
    current_delay, current_slacks_at_gate_outputs, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
        current_sizes, dag, p_params, cap_factors, c_load_fixed_rel, t_target=t_spec
    )
    current_area = calculate_area(current_sizes)
    print(f"Multi-Move Initial State: Delay = {current_delay:.4f}, Area = {current_area:.2f}")

    best_sizes_meeting_tspec = {}
    min_area_at_tspec = float('inf')

    if current_delay <= t_spec: # Initial solution already meets T_spec
        min_area_at_tspec = current_area
        best_sizes_meeting_tspec = current_sizes.copy()
        print("Initial solution already meets T_spec.")

    if not dag.gates: return initial_discrete_sizes # No gates to size

    sorted_variants_asc = sorted(list(set(gate_size_variants))) # Ensure unique and sorted

    for iteration in range(max_iterations):
        print(f"Multi-Move Iteration {iteration + 1}/{max_iterations}")
        made_change_in_iter = False

        # Sort gates: critical gates (most negative slack) first for upsizing,
        # then non-critical (most positive slack) for downsizing. Break ties by name.
        # Slacks are based on current_delay and t_spec.
        sorted_gate_names = sorted(
            dag.gates.keys(),
            key=lambda g_name: (current_slacks_at_gate_outputs.get(g_name, 0.0), g_name) # Sort by slack (asc), then name
        )
        
        for gate_name in sorted_gate_names:
            original_size = current_sizes[gate_name]
            
            # Store best move found for *this* gate in *this* iteration
            best_size_for_this_gate = original_size 
            # Evaluate based on the global state (current_delay, current_area)
            best_eval_metric_for_this_gate = (current_delay, current_area) # (delay, area) tuple for comparison

            # Try changing size of current_gate
            for new_size_candidate in sorted_variants_asc:
                if new_size_candidate == original_size:
                    continue

                current_sizes[gate_name] = new_size_candidate # Tentative move
                
                temp_delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                    current_sizes, dag, p_params, cap_factors, c_load_fixed_rel, t_target=t_spec
                ) # No need for full slacks/RTs here, just delay. Fast STA is fine.
                # temp_delay, _ = calculate_circuit_delay_discrete(current_sizes, dag, p_params, cap_factors, c_load_fixed_rel)

                temp_area = calculate_area(current_sizes)
                
                candidate_is_better = False
                # Policy:
                # 1. If current global best_eval_metric_for_this_gate violates T_spec:
                #    Accept if temp_delay is better (closer to T_spec or meets it).
                #    If both violate, prefer lower delay. If one meets, prefer that.
                #    If both meet, prefer lower area.
                # 2. If current global best_eval_metric_for_this_gate meets T_spec:
                #    Accept if temp_delay still meets T_spec AND temp_area is smaller.
                #    Or, if temp_delay is significantly better for similar/slightly worse area.

                current_best_iter_delay, current_best_iter_area = best_eval_metric_for_this_gate

                if current_best_iter_delay > t_spec: # Currently violating T_spec (for this gate's decision)
                    if temp_delay < current_best_iter_delay: # Any reduction in delay is good
                        candidate_is_better = True
                    elif temp_delay == current_best_iter_delay and temp_area < current_best_iter_area: # Same delay, less area
                        candidate_is_better = True
                else: # Currently meeting T_spec (for this gate's decision)
                    if temp_delay <= t_spec: # Candidate also meets T_spec
                        if temp_area < current_best_iter_area: # And reduces area
                            candidate_is_better = True
                        elif temp_area == current_best_iter_area and temp_delay < current_best_iter_delay: # Same area, better delay
                            candidate_is_better = True
                
                if candidate_is_better:
                    best_size_for_this_gate = new_size_candidate
                    best_eval_metric_for_this_gate = (temp_delay, temp_area)
            
            # After checking all variants for gate_name, apply the best move found for it
            if best_size_for_this_gate != original_size:
                current_sizes[gate_name] = best_size_for_this_gate
                made_change_in_iter = True
                # Update global state (delay, slacks, area) after this gate's confirmed change
                current_delay, current_slacks_at_gate_outputs, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                    current_sizes, dag, p_params, cap_factors, c_load_fixed_rel, t_target=t_spec
                )
                current_area = calculate_area(current_sizes)
                # print(f"  Changed {gate_name} from {original_size} to {best_size_for_this_gate}. New Circuit State: Delay={current_delay:.4f}, Area={current_area:.2f}")
            else: # No improvement found for this gate, revert to original size for this iteration if it was changed during variant check
                 current_sizes[gate_name] = original_size


        # After iterating all gates, check if overall T_spec is met and update best_sizes_meeting_tspec
        if current_delay <= t_spec:
            if current_area < min_area_at_tspec:
                min_area_at_tspec = current_area
                best_sizes_meeting_tspec = current_sizes.copy()
                print(f"  Iter {iteration + 1} found new best solution meeting T_spec: Delay={current_delay:.4f}, Area={current_area:.2f}")

        if not made_change_in_iter:
            print(f"Multi-Move converged in iteration {iteration + 1}.")
            break
    
    if iteration == max_iterations - 1 and made_change_in_iter:
        print("Multi-Move reached max iterations without full convergence.")

    # Final decision: if a solution meeting T_spec was found, return it.
    # Otherwise, return the last state of current_sizes (best effort).
    if best_sizes_meeting_tspec: # If we found any solution meeting T_spec
        final_chosen_sizes = best_sizes_meeting_tspec
        final_delay_check, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(final_chosen_sizes, dag, p_params, cap_factors, c_load_fixed_rel, t_target=t_spec)
        final_area_check = calculate_area(final_chosen_sizes)
        print(f"Multi-Move Final (Best T_spec Met): Delay = {final_delay_check:.4f}, Area = {final_area_check:.2f}")
    else: # No solution met T_spec, return the last state from iterations (best effort)
        final_chosen_sizes = current_sizes 
        final_delay_check, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(final_chosen_sizes, dag, p_params, cap_factors, c_load_fixed_rel, t_target=t_spec)
        final_area_check = calculate_area(final_chosen_sizes)
        print(f"Multi-Move Final (T_spec NOT Met, Best Effort): Delay = {final_delay_check:.4f}, Area = {final_area_check:.2f}")
        
    return final_chosen_sizes


def branch_and_bound_gate_sizing(dag: DagCircuit, p_params: dict, cap_factors: dict, c_load_fixed_rel: float,
                                 initial_heuristic_sizes: dict, t_spec: float, gate_size_variants: list,
                                 time_limit_seconds: int = 1800) -> dict:
    """
    Implements an Optimized Branch and Bound for gate sizing to minimize area under T_spec.
    Uses timing-based pruning with optimistic delay calculation.
    """
    print(f"\n--- Phase 2: Optimized Branch & Bound Discrete Sizing (Target T_spec = {t_spec:.4f}) ---")
    start_time_bnb = time.time()

    gate_names_ordered_topo = topological_sort(dag)
    if not gate_names_ordered_topo or len(gate_names_ordered_topo) != len(dag.gates):
        print("Error (B&B): Topological sort failed or incomplete. Aborting B&B, returning heuristic sizes.")
        return initial_heuristic_sizes

    num_total_gates = len(gate_names_ordered_topo)
    if num_total_gates == 0: return {}

    if not gate_size_variants:
        print("Error (B&B): gate_size_variants list cannot be empty. Aborting.")
        return initial_heuristic_sizes

    sorted_gate_variants_asc = sorted(list(set(float(v) for v in gate_size_variants)))
    min_possible_gate_size = sorted_gate_variants_asc[0]
    # Fastest size (largest variant) for optimistic delay calculation
    fastest_gate_size_variant = sorted_gate_variants_asc[-1] 
    print(f"B&B Gate size variants: Min={min_possible_gate_size}, Max={fastest_gate_size_variant}, Count={len(sorted_gate_variants_asc)}")

    best_solution_sizes_bnb = None
    min_known_area_bnb = float('inf')

    # Use the initial heuristic solution to establish an initial upper bound on area
    # This is crucial for effective pruning.
    if initial_heuristic_sizes:
        initial_delay_check_bnb, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
            initial_heuristic_sizes, dag, p_params, cap_factors, c_load_fixed_rel, t_target=t_spec
        )
        if initial_delay_check_bnb <= t_spec:
            min_known_area_bnb = calculate_area(initial_heuristic_sizes)
            best_solution_sizes_bnb = initial_heuristic_sizes.copy()
            print(f"B&B: Using heuristic solution as initial upper bound. Area = {min_known_area_bnb:.2f}, Delay = {initial_delay_check_bnb:.4f}")
        else:
            print(f"B&B: Heuristic solution (Delay={initial_delay_check_bnb:.4f}) does NOT meet T_spec. Seeking a valid solution from scratch.")
    else: # No initial solution provided
        print(f"B&B: No initial heuristic solution provided. Starting search.")


    # Stack for DFS: (current_gate_idx_to_assign, current_assignment_dict_so_far)
    # current_assignment_dict_so_far contains sizes for gates from index 0 up to current_gate_idx_to_assign-1
    bb_stack = [(0, {})] 
    nodes_explored_count = 0
    pruned_by_area = 0
    pruned_by_timing = 0

    while bb_stack:
        if time.time() - start_time_bnb > time_limit_seconds:
            print(f"B&B: Time limit ({time_limit_seconds}s) reached. Explored {nodes_explored_count} nodes.")
            break
        
        nodes_explored_count += 1
        if nodes_explored_count % 50000 == 0: # Progress update for long runs
            print(f"B&B: Explored {nodes_explored_count} nodes... Min area so far: {min_known_area_bnb if best_solution_sizes_bnb else 'inf'}")


        current_gate_idx, current_partial_assignment = bb_stack.pop()

        # --- Pruning Step 1: Area-based Pruning (Optimistic Area Lower Bound) ---
        current_partial_assigned_area = calculate_area(current_partial_assignment)
        # Optimistic total area = current_partial_area + (num_remaining_gates * min_possible_gate_size)
        optimistic_min_total_area = current_partial_assigned_area + \
                                   (num_total_gates - current_gate_idx) * min_possible_gate_size
        
        if optimistic_min_total_area >= min_known_area_bnb:
            pruned_by_area +=1
            continue # Prune this branch

        # --- Pruning Step 2: Timing-based Pruning (Optimistic Delay Lower Bound) ---
        # This is a powerful pruning step. Create a temporary full assignment where undecided
        # gates are given their FASTEST possible size (largest variant). This gives the
        # absolute best-case (lowest) delay for the current partial assignment.
        # Only do this if not at a leaf node already.
        if current_gate_idx < num_total_gates: 
            temp_optimistic_sizes_for_delay_check = current_partial_assignment.copy()
            for i in range(current_gate_idx, num_total_gates): # Assign fastest size to unassigned gates
                gate_name_to_set_fast = gate_names_ordered_topo[i]
                temp_optimistic_sizes_for_delay_check[gate_name_to_set_fast] = fastest_gate_size_variant
            
            # Calculate delay with these optimistic sizes
            optimistic_best_case_delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                temp_optimistic_sizes_for_delay_check, dag, p_params, cap_factors, c_load_fixed_rel, t_target=t_spec
            )

            # If this most optimistic delay already fails T_spec, no solution in this branch can ever succeed. Prune.
            if optimistic_best_case_delay > t_spec + TOLERANCE: # Add small tolerance for float comparison
                pruned_by_timing +=1
                continue # Prune this branch

        # --- Leaf Node Processing: A complete assignment is found ---
        if current_gate_idx == num_total_gates:
            # This is a full assignment. current_partial_assigned_area is its actual area.
            # We must verify its actual delay. The timing prune above was optimistic.
            actual_final_delay, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
                current_partial_assignment, dag, p_params, cap_factors, c_load_fixed_rel, t_target=t_spec
            )

            if actual_final_delay <= t_spec + TOLERANCE: # Meets timing constraint
                # Area was already checked by area pruner (current_partial_assigned_area < min_known_area_bnb)
                # So, this is a new, better solution.
                min_known_area_bnb = current_partial_assigned_area
                best_solution_sizes_bnb = current_partial_assignment.copy()
                # print(f"B&B: Found new best solution! Area = {min_known_area_bnb:.2f}, Delay = {actual_final_delay:.4f} (Explored {nodes_explored_count} nodes)")
            continue # Leaf node processed

        # --- Branching: Explore next level of the search tree (assign next gate) ---
        gate_name_to_assign_now = gate_names_ordered_topo[current_gate_idx]
        
        # Branch on each possible size for the current gate.
        # Iterate from smallest to largest size variant to find low-area solutions faster.
        for size_var_candidate in sorted_gate_variants_asc:
            new_assignment_for_stack = current_partial_assignment.copy()
            new_assignment_for_stack[gate_name_to_assign_now] = size_var_candidate
            bb_stack.append((current_gate_idx + 1, new_assignment_for_stack))
            
    # --- Final Result of B&B ---
    print(f"B&B: Total nodes explored: {nodes_explored_count}. Pruned by area: {pruned_by_area}, Pruned by timing: {pruned_by_timing}.")
    if best_solution_sizes_bnb:
        final_delay_bnb_check, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
            best_solution_sizes_bnb, dag, p_params, cap_factors, c_load_fixed_rel, t_target=t_spec
        )
        print(f"B&B Final: Best solution found. Area = {min_known_area_bnb:.2f}, Delay = {final_delay_bnb_check:.4f}")
        return best_solution_sizes_bnb
    else:
        print("B&B: No solution found meeting T_spec (or within time limit). Returning heuristic sizes as fallback.")
        return initial_heuristic_sizes # Fallback to the input heuristic solution

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python your_script_name.py <path_to_verilog_netlist_file>")
        # Fallback to a default test file if no argument provided (for easy testing)
        # Ensure this file exists or provide a valid path.
        # Example: default_netlist_file = "c17.v" # or "ISCAS_Circuits/c17.txt" from projPhase2v0
        default_netlist_file = "c17.v" # Provide a default for testing
        if not os.path.exists(default_netlist_file):
             print(f"Default netlist {default_netlist_file} not found. Please provide a netlist file as an argument.")
             sys.exit(1)
        print(f"No netlist argument provided. Using default: {default_netlist_file}")
        netlist_file_path = default_netlist_file
    else:
        netlist_file_path = sys.argv[1]

    if not os.path.exists(netlist_file_path):
        print(f"Error: Netlist file '{netlist_file_path}' not found.")
        sys.exit(1)

    print(f"--- Configuration ---")
    print(f"Netlist: {netlist_file_path}")
    print(f"Fixed PO Load (relative to C_UNIT): {DEFAULT_FIXED_OUTPUT_LOAD:.1f}")
    print(f"Max PI Load Constraint (relative to C_UNIT): {MAX_INPUT_CAP:.1f}")
    print(f"Gate Size Range: [{MIN_GATE_SIZE:.1f}, {MAX_GATE_SIZE:.1f}]")
    print(f"C_UNIT (Reference Capacitance): {C_UNIT}")
    print(f"Solver for GP: {str(SOLVER)}")
    print(f"--------------------\n")

    print(f"Parsing Verilog netlist: {netlist_file_path}")
    circuit_dag = parse_verilog_netlist(netlist_file_path)

    if not circuit_dag.gates:
        print("No gates found in the netlist. Exiting.")
        sys.exit(1)
    
    print(f"Parsed {len(circuit_dag.gates)} gates, {len(circuit_dag.primary_inputs)} PIs, {len(circuit_dag.primary_outputs)} POs.")
    # print("Gates:", list(circuit_dag.gates.keys())[:5]) # Print first 5 gates
    # print("PIs:", circuit_dag.primary_inputs[:5])
    # print("POs:", circuit_dag.primary_outputs[:5])


    # --- Phase 1: GP-based Sizing ---
    # 1. Solve for T_wall (minimum possible delay with continuous sizes)
    gp_status_twall, t_wall_cont_delay, sizes_twall_cont, ats_twall_cont, \
        p_params_gp, cap_factors_gp = solve_gp_for_twall(circuit_dag, DEFAULT_FIXED_OUTPUT_LOAD, verbose_s_log=SOLVER_VERBOSE)

    if gp_status_twall not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] or t_wall_cont_delay is None:
        print(f"Error: Failed to solve for T_wall with GP. Status: {gp_status_twall}. Exiting.")
        sys.exit(1)
    
    print(f"GP T_wall (Continuous Sizes): Status = {gp_status_twall}, Delay = {t_wall_cont_delay:.4f}")
    # print(f"GP T_wall Continuous Sizes (sample): {{k: v:.2f} for k, v in list(sizes_twall_cont.items())[:3]}}")

    # Discretize T_wall solution (simple rounding) and evaluate
    sizes_twall_discrete_rounded = discretize_sizes(sizes_twall_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
    delay_twall_discrete_rounded, ats_twall_discrete_rounded = calculate_circuit_delay_discrete(
        sizes_twall_discrete_rounded, circuit_dag, p_params_gp, cap_factors_gp, DEFAULT_FIXED_OUTPUT_LOAD
    )
    area_twall_discrete_rounded = calculate_area(sizes_twall_discrete_rounded)
    print(f"GP T_wall (Simple Rounded Sizes): Delay = {delay_twall_discrete_rounded:.4f}, Area = {area_twall_discrete_rounded:.2f}")
    
    # Store continuous sizes from T_wall for potential use by some heuristics later if needed
    # For now, most discrete algos will start from a discrete MinArea solution or its T_spec.
    
    # Write T_wall continuous and discrete sizes to a file
    output_data_summary = {
        "t_wall_continuous_delay": t_wall_cont_delay,
        "t_wall_continuous_sizes": sizes_twall_cont,
        "t_wall_discrete_rounded_delay": delay_twall_discrete_rounded,
        "t_wall_discrete_rounded_area": area_twall_discrete_rounded,
        "t_wall_discrete_rounded_sizes": sizes_twall_discrete_rounded,
    }


    # 2. Solve for Minimum Area with a T_spec (e.g., T_wall_continuous * 1.3)
    # Define T_spec for MinArea GP based on the continuous T_wall achieved
    t_spec_for_gp_minarea = t_wall_cont_delay * 1.30 
    print(f"\nUsing T_spec = {t_spec_for_gp_minarea:.4f} for GP MinArea optimization (based on T_wall_cont * 1.3).")

    gp_status_minarea, area_minarea_cont, delay_minarea_cont, sizes_minarea_cont, ats_minarea_cont, _, _ = \
        solve_gp_for_min_area(circuit_dag, DEFAULT_FIXED_OUTPUT_LOAD, t_spec_for_gp_minarea, verbose_s_log=SOLVER_VERBOSE)

    initial_sizes_for_phase2_heuristics = None
    t_spec_for_phase2_heuristics = t_spec_for_gp_minarea # Default T_spec for heuristics

    if gp_status_minarea not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE, 
                               f"{cp.OPTIMAL}_TSPEC_VIOLATED_POST_SOLVE", 
                               f"{cp.OPTIMAL_INACCURATE}_TSPEC_VIOLATED_POST_SOLVE"] \
       or area_minarea_cont is None:
        print(f"Warning: GP MinArea optimization had issues (Status: {gp_status_minarea}).")
        print("Proceeding to Phase 2 using T_wall (rounded) solution as initial, and T_wall_cont * 1.3 as T_spec.")
        initial_sizes_for_phase2_heuristics = sizes_twall_discrete_rounded.copy()
        # t_spec_for_phase2_heuristics remains t_wall_cont_delay * 1.30
    else:
        print(f"GP MinArea (Continuous Sizes): Status = {gp_status_minarea}, Area = {area_minarea_cont:.2f}, Achieved Delay = {delay_minarea_cont:.4f}")
        # Discretize MinArea solution (simple rounding)
        sizes_minarea_discrete_rounded = discretize_sizes(sizes_minarea_cont, MIN_GATE_SIZE, MAX_GATE_SIZE)
        delay_minarea_discrete_rounded, ats_minarea_discrete_rounded = calculate_circuit_delay_discrete(
            sizes_minarea_discrete_rounded, circuit_dag, p_params_gp, cap_factors_gp, DEFAULT_FIXED_OUTPUT_LOAD
        )
        area_minarea_discrete_rounded = calculate_area(sizes_minarea_discrete_rounded)
        print(f"GP MinArea (Simple Rounded Sizes): Area = {area_minarea_discrete_rounded:.2f}, Delay = {delay_minarea_discrete_rounded:.4f}")

        output_data_summary["gp_min_area_continuous_target_tspec"] = t_spec_for_gp_minarea
        output_data_summary["gp_min_area_continuous_area"] = area_minarea_cont
        output_data_summary["gp_min_area_continuous_delay"] = delay_minarea_cont
        output_data_summary["gp_min_area_continuous_sizes"] = sizes_minarea_cont
        output_data_summary["gp_min_area_discrete_rounded_area"] = area_minarea_discrete_rounded
        output_data_summary["gp_min_area_discrete_rounded_delay"] = delay_minarea_discrete_rounded
        output_data_summary["gp_min_area_discrete_rounded_sizes"] = sizes_minarea_discrete_rounded
        
        initial_sizes_for_phase2_heuristics = sizes_minarea_discrete_rounded.copy()
        
        # If discretized GP MinArea solution violates the original T_spec significantly, heuristics might struggle.
        # Option: Adjust T_spec for heuristics to be the actual delay of this discrete solution, or stick to original.
        if delay_minarea_discrete_rounded > t_spec_for_gp_minarea * (1 + TOLERANCE * 10) : # Check with tolerance
             print(f"Warning: Discretized GP MinArea solution (Delay={delay_minarea_discrete_rounded:.4f}) violates original T_spec_for_GP ({t_spec_for_gp_minarea:.4f}).")
             # Heuristics will still target t_spec_for_gp_minarea unless changed here.
             # t_spec_for_phase2_heuristics = delay_minarea_discrete_rounded # Target what was discretely achieved if preferred


    # --- Phase 2: Discrete Sizing Heuristics ---
    # Define available discrete gate sizes (e.g., integers from MIN to MAX)
    gate_size_variants_list = list(range(int(MIN_GATE_SIZE), int(MAX_GATE_SIZE) + 1))
    gate_size_variants_list = [float(s) for s in gate_size_variants_list] # Ensure float

    # Check p_params and cap_factors are available (should be from T_wall GP solve)
    if 'p_params_gp' not in locals() or 'cap_factors_gp' not in locals() or \
       not p_params_gp or not cap_factors_gp:
        print("Error: p_params_gp or cap_factors_gp not properly defined before Phase 2. This indicates an issue in Phase 1 GP T_wall solve.")
        sys.exit(1)

    # Check initial solution for Phase 2 heuristics
    if initial_sizes_for_phase2_heuristics is None: # Should not happen if logic above is correct
        print("Error: No valid initial sizes determined for Phase 2 heuristics. Exiting.")
        sys.exit(1)

    delay_check_init_p2, _, _, _ = calculate_circuit_delay_slacks_and_ats_rts(
        initial_sizes_for_phase2_heuristics, circuit_dag, p_params_gp, cap_factors_gp, DEFAULT_FIXED_OUTPUT_LOAD, 
        t_target=t_spec_for_phase2_heuristics)
    area_check_init_p2 = calculate_area(initial_sizes_for_phase2_heuristics)
    print(f"\nInitial solution for Phase 2 Heuristics: Delay={delay_check_init_p2:.4f}, Area={area_check_init_p2:.2f} (Targeting T_spec={t_spec_for_phase2_heuristics:.4f})")


    # 2a. Multi-Move Heuristic
    sizes_multimove = multi_move_gate_sizing(
        circuit_dag, p_params_gp, cap_factors_gp, DEFAULT_FIXED_OUTPUT_LOAD,
        initial_sizes_for_phase2_heuristics, 
        t_spec_for_phase2_heuristics, 
        gate_size_variants_list,
        max_iterations=max(20, len(circuit_dag.gates)//2) # Iterations: e.g. 20 or proportional to num gates
    )
    delay_multimove, slacks_mm, ats_mm, rts_mm = calculate_circuit_delay_slacks_and_ats_rts(
        sizes_multimove, circuit_dag, p_params_gp, cap_factors_gp, DEFAULT_FIXED_OUTPUT_LOAD, 
        t_target=t_spec_for_phase2_heuristics
    )
    area_multimove = calculate_area(sizes_multimove)
    print(f"Multi-Move Heuristic Result: Delay = {delay_multimove:.4f}, Area = {area_multimove:.2f}")
    if delay_multimove > t_spec_for_phase2_heuristics * (1 + TOLERANCE): print(f"  (T_spec {t_spec_for_phase2_heuristics:.4f} NOT met by Multi-Move)")
    else: print(f"  (T_spec {t_spec_for_phase2_heuristics:.4f} met by Multi-Move)")
    
    # crit_path_mm = find_critical_path(circuit_dag, ats_mm, sizes_multimove, delay_multimove, p_params_gp, cap_factors_gp, DEFAULT_FIXED_OUTPUT_LOAD)
    # print(f"Multi-Move Critical Path (sample): {' -> '.join(crit_path_mm[:5])}...")

    output_data_summary["multimove_target_tspec"] = t_spec_for_phase2_heuristics
    output_data_summary["multimove_achieved_delay"] = delay_multimove
    output_data_summary["multimove_achieved_area"] = area_multimove
    output_data_summary["multimove_sizes"] = sizes_multimove


    # 2b. Branch & Bound (Optional, can be very time-consuming for larger circuits)
    run_branch_and_bound_flag = True  # Set to True to run B&B
    # Example: run B&B only for small circuits or if explicitly enabled
    # Adjust circuit size threshold and time limit as needed.
    bnb_circuit_size_threshold = 15 # Run B&B if num_gates <= this
    bnb_time_limit_s = 6 # Short time limit for example, increase for real runs

    if run_branch_and_bound_flag and len(circuit_dag.gates) <= bnb_circuit_size_threshold:
        print(f"\nAttempting Branch & Bound (circuit size {len(circuit_dag.gates)} <= {bnb_circuit_size_threshold}, time limit {bnb_time_limit_s}s)...")
        # Use multi-move solution as a potentially good starting upper bound for B&B
        initial_sizes_for_bnb = sizes_multimove.copy() 
        
        sizes_bnb = branch_and_bound_gate_sizing(
            circuit_dag, p_params_gp, cap_factors_gp, DEFAULT_FIXED_OUTPUT_LOAD,
            initial_sizes_for_bnb, 
            t_spec_for_phase2_heuristics, 
            gate_size_variants_list,
            time_limit_seconds=bnb_time_limit_s 
        )
        delay_bnb, slacks_bnb, ats_bnb, rts_bnb = calculate_circuit_delay_slacks_and_ats_rts(
            sizes_bnb, circuit_dag, p_params_gp, cap_factors_gp, DEFAULT_FIXED_OUTPUT_LOAD, 
            t_target=t_spec_for_phase2_heuristics
        )
        area_bnb = calculate_area(sizes_bnb)
        print(f"Branch & Bound Result: Delay = {delay_bnb:.4f}, Area = {area_bnb:.2f}")
        if delay_bnb > t_spec_for_phase2_heuristics * (1 + TOLERANCE): print(f"  (T_spec {t_spec_for_phase2_heuristics:.4f} NOT met by B&B)")
        else: print(f"  (T_spec {t_spec_for_phase2_heuristics:.4f} met by B&B)")

        # crit_path_bnb = find_critical_path(circuit_dag, ats_bnb, sizes_bnb, delay_bnb, p_params_gp, cap_factors_gp, DEFAULT_FIXED_OUTPUT_LOAD)
        # print(f"Branch & Bound Critical Path (sample): {' -> '.join(crit_path_bnb[:5])}...")

        output_data_summary["bnb_target_tspec"] = t_spec_for_phase2_heuristics
        output_data_summary["bnb_achieved_delay"] = delay_bnb
        output_data_summary["bnb_achieved_area"] = area_bnb
        output_data_summary["bnb_sizes"] = sizes_bnb

    else:
        if run_branch_and_bound_flag:
            print(f"\nSkipping Branch & Bound due to circuit size ({len(circuit_dag.gates)} > {bnb_circuit_size_threshold}) or settings.")

    # --- Summary of Results ---
    print("\n--- Summary of Key Results ---")
    print(f"GP T_wall (Continuous):          Delay = {output_data_summary['t_wall_continuous_delay']:<7.4f}")
    print(f"GP T_wall (Simple Rounded):    Delay = {output_data_summary['t_wall_discrete_rounded_delay']:<7.4f}, Area = {output_data_summary['t_wall_discrete_rounded_area']:<7.2f}")
    
    if "gp_min_area_continuous_area" in output_data_summary:
        print(f"GP MinArea (Continuous, T_spec={output_data_summary['gp_min_area_continuous_target_tspec']:.2f}): Delay = {output_data_summary['gp_min_area_continuous_delay']:<7.4f}, Area = {output_data_summary['gp_min_area_continuous_area']:<7.2f}")
        print(f"GP MinArea (Simple Rounded):   Delay = {output_data_summary['gp_min_area_discrete_rounded_delay']:<7.4f}, Area = {output_data_summary['gp_min_area_discrete_rounded_area']:<7.2f}")

    print(f"Multi-Move (T_spec={output_data_summary['multimove_target_tspec']:.2f}):      Delay = {output_data_summary['multimove_achieved_delay']:<7.4f}, Area = {output_data_summary['multimove_achieved_area']:<7.2f}")
    
    if "bnb_achieved_area" in output_data_summary:
        print(f"Branch & Bound (T_spec={output_data_summary['bnb_target_tspec']:.2f}): Delay = {output_data_summary['bnb_achieved_delay']:<7.4f}, Area = {output_data_summary['bnb_achieved_area']:<7.2f}")

    # Output results to a JSON file
    results_file_name = f"sizing_results_{os.path.basename(netlist_file_path).split('.')[0]}.json"
    try:
        with open(results_file_name, "w") as f_json:
            # Convert numpy types to standard Python types for JSON serialization if any exist (e.g. from cvxpy values)
            # For this script, values are mostly floats, but good practice.
            def convert_numpy_types(obj):
                if isinstance(obj, np.integer): return int(obj)
                elif isinstance(obj, np.floating): return float(obj)
                elif isinstance(obj, np.ndarray): return obj.tolist()
                elif isinstance(obj, dict): return {k: convert_numpy_types(v) for k, v in obj.items()}
                elif isinstance(obj, list): return [convert_numpy_types(i) for i in obj]
                return obj
            
            json_serializable_summary = convert_numpy_types(output_data_summary)
            json.dump(json_serializable_summary, f_json, indent=4)
        print(f"\nFull results summary saved to: {results_file_name}")
    except Exception as e:
        print(f"\nError saving results to JSON file: {e}")


    print("\nScript finished.")

