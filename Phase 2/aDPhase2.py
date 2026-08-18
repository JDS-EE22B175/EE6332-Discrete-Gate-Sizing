"""
EE6332 Full Project - Modified to use CVXPY and run standalone
Converted from Colab notebook to standalone Python script
"""

import re
import math
import time
import numpy as np
from collections import defaultdict, deque
import cvxpy as cp

# Remove Colab-specific imports and installations
# Install required packages with: pip install cvxpy numpy

# Constants
TOLERANCE = 1e-3
P_INV = 1.0
C_unit = 1.0
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0
MAX_INPUT_CAP = 150.0  # Changed from 50 to match original code
MIN_GATE_SIZE = 1.0
MAX_GATE_SIZE = 64.0
SOLVER = cp.MOSEK 
SOLVER_VERBOSE = False

class Gate:
    def __init__(self, gate_type, name, output, inputs):
        self.name = name
        self._type = gate_type
        self.output = output
        self.inputs = inputs
        self.logical_effort = self.compute_logical_effort()
        self.parasitic_effort = self.compute_parasitic_effort()
        self.input_cap = self.compute_input_capacitance()
        self.size_options = list(range(1, 65))
        self.current_size = 1  # Start with minimum size

    def compute_logical_effort(self):
        le_dict = {
            'NAND': {2: 4/3, 3: 5/3, 4: 2},
            'NOR': {2: 5/3, 3: 7/3, 4: 3},
            'NOT': {1: 1},
        }
        gate_type = self._type.upper()
        num_inputs = len(self.inputs)
        
        if gate_type in le_dict and num_inputs in le_dict[gate_type]:
            return le_dict[gate_type][num_inputs]
        return 1

    def compute_parasitic_effort(self):
        return len(self.inputs)

    def compute_input_capacitance(self):
        return 3 * self.compute_logical_effort()

    def __repr__(self):
        return (f"Gate(name={self.name}, type={self._type}, output={self.output}, "
                f"inputs={self.inputs}, LE={self.logical_effort}, PE={self.parasitic_effort})")

class VerilogParser:
    def __init__(self, verilog_code):
        self.graph = defaultdict(list)
        self.reverse_graph = defaultdict(list)
        self.nodes = set()
        self.node_to_gate = {}
        self.gate_type = {}
        self.gates = {}
        self.parse_verilog(verilog_code)

    def parse_verilog(self, verilog_code):
        lines = [line.strip() for line in verilog_code.strip().splitlines() if line.strip()]
        gate_pattern = re.compile(r'(nand|nor|not)\s+(\w+)\s*\(([^)]+)\);')
        
        for line in lines:
            match = gate_pattern.match(line)
            if match:
                gate_type, gate_name, pin_list = match.groups()
                pins = [pin.strip() for pin in pin_list.split(',')]
                output = pins[0]
                inputs = pins[1:]
                
                self.node_to_gate[output] = gate_name
                self.gate_type[gate_name] = gate_type
                self.gates[gate_name] = Gate(gate_type, gate_name, output, inputs)
                self.nodes.add(output)
                self.graph[output].extend(inputs)
                
                for inp in inputs:
                    self.reverse_graph[inp].append(output)
                    self.nodes.add(inp)

    def find_primary_outputs(self):
        return [node for node in self.nodes if node not in self.reverse_graph]

    def find_primary_inputs(self):
        return [node for node in self.nodes if node not in self.graph]

    def print_fanout_list(self):
        fanout_list = defaultdict(list)
        for output_node, gate_name in self.node_to_gate.items():
            if output_node in self.reverse_graph:
                for fanout_node in self.reverse_graph[output_node]:
                    if fanout_node in self.node_to_gate:
                        fanout_list[gate_name].append(self.node_to_gate[fanout_node])
        return {gate: ', '.join(fanouts) for gate, fanouts in fanout_list.items() if fanouts}

    def get_all_gates(self):
        return list(self.gates.keys())

def setup_cvxpy_optimization(parser, mode='twall', T_spec=None):
    """
    Setup CVXPY optimization problem
    mode: 'twall' for minimum delay, 'area' for minimum area with T_spec constraint
    """
    gate_nodes = parser.get_all_gates()
    fanout_dict_raw = parser.print_fanout_list()
    fanout_dict = {
        gate: [fout for fout in fanouts.split(', ') if fout]
        for gate, fanouts in fanout_dict_raw.items()
    }
    
    primary_inputs = parser.find_primary_inputs()
    N = len(gate_nodes)
    
    if N == 0:
        return None, None, None, None, None, None
    
    # Decision variables
    x = cp.Variable(N, pos=True, name='gate_sizes')  # Gate sizes
    T = cp.Variable(N, pos=True, name='arrival_times')  # Arrival times
    
    # Gate parameters
    gate_caps = {gate: parser.gates[gate].input_cap for gate in gate_nodes}
    g_vals = np.array([parser.gates[gate].logical_effort for gate in gate_nodes])
    p_vals = np.array([parser.gates[gate].parasitic_effort for gate in gate_nodes])
    input_caps = np.array([gate_caps[gate] for gate in gate_nodes])
    
    gate_index = {gate: idx for idx, gate in enumerate(gate_nodes)}
    
    C_load_size = 1000
    C_load = 3 * C_load_size
    tau = 5
    
    constraints = []
    
    # Build fanout capacitances and timing constraints
    fanin_indices = {gate: [] for gate in gate_nodes}
    
    for i, gate in enumerate(gate_nodes):
        fanouts = fanout_dict.get(gate, [])
        
        # Fanout capacitance
        if fanouts:
            fanout_cap = cp.sum([gate_caps[fout] * x[gate_index[fout]] for fout in fanouts if fout in gate_caps])
        else:
            fanout_cap = C_load
        
        # Gate delay: (g * C_fan) / (C_in * x) + p
        gate_delay = (g_vals[i] * fanout_cap) / (input_caps[i] * x[i]) + p_vals[i]
        
        # Timing constraints
        for gate2, fanouts2 in fanout_dict.items():
            if gate in fanouts2:
                fanin_indices[gate].append(gate2)
        
        if fanin_indices[gate]:
            for fanin in fanin_indices[gate]:
                constraints.append(T[i] >= T[gate_index[fanin]] + gate_delay)
        else:
            constraints.append(T[i] >= gate_delay)
    
    # Primary input load constraints
    pi_to_gates = {pi: [] for pi in primary_inputs}
    for gate in gate_nodes:
        for inp in parser.gates[gate].inputs:
            if inp in pi_to_gates:
                pi_to_gates[inp].append(gate)
    
    for pi, gates in pi_to_gates.items():
        if gates:
            total_load = cp.sum([gate_caps[g] * x[gate_index[g]] for g in gates])
            constraints.append(total_load <= MAX_INPUT_CAP)
    
    # Gate size bounds
    constraints += [x >= MIN_GATE_SIZE, x <= MAX_GATE_SIZE]
    
    # Final output timing
    final_outputs = [i for i, gate in enumerate(gate_nodes) if not fanout_dict.get(gate)]
    
    if mode == 'twall':
        T_max = cp.Variable(pos=True, name='T_max')
        for i in final_outputs:
            constraints.append(T_max >= T[i])
        objective = cp.Minimize(T_max)
        return cp.Problem(objective, constraints), x, T, T_max, gate_nodes, gate_index
    
    elif mode == 'area' and T_spec is not None:
        for i in final_outputs:
            constraints.append(T[i] <= T_spec)
        objective = cp.Minimize(cp.sum(x))
        return cp.Problem(objective, constraints), x, T, None, gate_nodes, gate_index
    
    else:
        raise ValueError("Invalid mode or missing T_spec for area optimization")

def solve_cvxpy_problem(problem, x, T, T_max, gate_nodes, gate_index, mode='twall'):
    """Solve the CVXPY problem and return results"""
    try:
        problem.solve(solver=SOLVER, verbose=SOLVER_VERBOSE)
        
        if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            print(f"Optimization failed with status: {problem.status}")
            return None, None, None, None
        
        # Extract results
        sizes = {gate_nodes[i]: float(x.value[i]) for i in range(len(gate_nodes))}
        arrival_times = {gate_nodes[i]: float(T.value[i]) for i in range(len(gate_nodes))}
        
        if mode == 'twall':
            T_max_val = float(T_max.value) if T_max is not None else max(arrival_times.values())
            total_area = sum(sizes.values())
            return T_max_val, total_area, sizes, arrival_times
        else:
            total_area = float(problem.value)
            T_max_val = max(arrival_times.values())
            return T_max_val, total_area, sizes, arrival_times
            
    except Exception as e:
        print(f"Solver error: {e}")
        return None, None, None, None

def optimize_critical_path_delay(parser):
    """Phase 1: Find minimum delay (T_wall)"""
    print("=== Phase 1: Finding T_wall ===")
    
    problem, x, T, T_max, gate_nodes, gate_index = setup_cvxpy_optimization(parser, mode='twall')
    
    if problem is None:
        print("No gates to optimize")
        return 0, 0, {}, {}, []
    
    result = solve_cvxpy_problem(problem, x, T, T_max, gate_nodes, gate_index, mode='twall')
    
    if result[0] is None:
        print("Failed to solve T_wall optimization")
        return None, None, None, None, None
    
    T_max_val, total_area, sizes, arrival_times = result
    tau = 5
    T_max_ps = T_max_val * tau
    
    # Find primary outputs for PoG
    pog = []
    fanout_dict_raw = parser.print_fanout_list()
    fanout_dict = {
        gate: [fout for fout in fanouts.split(', ') if fout]
        for gate, fanouts in fanout_dict_raw.items()
    }
    
    for gate in gate_nodes:
        if not fanout_dict.get(gate):
            pog.append(gate)
    
    print(f"T_wall (normalized): {T_max_val:.4f}")
    print(f"T_wall (ps): {T_max_ps:.4f}")
    print(f"Total area: {total_area:.2f}")
    
    return T_max_val, T_max_ps, sizes, arrival_times, pog

def optimize_area_for_Tspec(parser, T_max):
    """Phase 2: Minimize area for different T_spec values"""
    print("=== Phase 2: Area Minimization ===")
    
    factors = [1.05, 1.1, 1.2, 1.3, 1.4, 1.5]
    areas = {}
    
    for factor in factors:
        T_spec = T_max * factor
        print(f"Optimizing for T_spec = {T_spec:.4f} (factor = {factor})")
        
        problem, x, T, T_max_var, gate_nodes, gate_index = setup_cvxpy_optimization(
            parser, mode='area', T_spec=T_spec)
        
        if problem is None:
            areas[factor] = 0
            continue
        
        result = solve_cvxpy_problem(problem, x, T, T_max_var, gate_nodes, gate_index, mode='area')
        
        if result[0] is None:
            areas[factor] = float('inf')
        else:
            _, total_area, _, _ = result
            areas[factor] = round(total_area, 2)
    
    return areas

def discretize_sizes(continuous_sizes):
    """Round continuous sizes to integers"""
    discrete_sizes = {}
    for gate, size in continuous_sizes.items():
        discrete_sizes[gate] = max(1, min(64, round(size)))
    return discrete_sizes

def main():
    """Main function to run the optimization"""
    # Read netlist file
    filename = "ISCAS_Circuits\c17.txt"  # Change this to your netlist file
    
    try:
        with open(filename, 'r') as file:
            verilog_code = file.read()
    except FileNotFoundError:
        print(f"Error: File {filename} not found")
        print("Please ensure the netlist file exists in the current directory")
        return
    
    print(f"Processing: {filename}")
    
    # Parse the netlist
    parser = VerilogParser(verilog_code)
    print("Primary Inputs:", parser.find_primary_inputs())
    print("Primary Outputs:", parser.find_primary_outputs())
    print("Fanout List:", parser.print_fanout_list())
    
    all_gates = parser.get_all_gates()
    print("All gates:", all_gates)
    
    if not all_gates:
        print("No gates found in the netlist")
        return
    
    # Phase 1: Find T_wall
    result = optimize_critical_path_delay(parser)
    if result[0] is None:
        print("Failed to find T_wall")
        return
    
    T_max_val, T_max_ps, sizes, arrival_times, pog = result
    
    # Save results
    with open('gate_sizes_continuous.txt', 'w') as f:
        for key, value in sizes.items():
            f.write(f"{key}: {value}\n")
    
    print(f"Total area (continuous): {sum(sizes.values()):.2f}")
    
    # Discretize sizes
    discrete_sizes = discretize_sizes(sizes)
    with open('gate_sizes_discrete.txt', 'w') as f:
        for key, value in discrete_sizes.items():
            f.write(f"{key}: {value}\n")
    
    print(f"Total area (discrete): {sum(discrete_sizes.values())}")
    
    # Phase 2: Area minimization
    areas = optimize_area_for_Tspec(parser, T_max_val)
    print("Area optimization results:", areas)
    
    print("\n=== Optimization Complete ===")
    print(f"T_wall: {T_max_val:.4f} (normalized), {T_max_ps:.4f} ps")
    print(f"Continuous area: {sum(sizes.values()):.2f}")
    print(f"Discrete area: {sum(discrete_sizes.values())}")

if __name__ == "__main__":
    main()
