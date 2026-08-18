import networkx as nx
import re
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
import sys
sys.setrecursionlimit(100000)
import time
import math
from copy import deepcopy
from gpkit import Variable, Model

def parse_verilog(verilog_code):
    input_pattern = re.compile(r'input\s+([^;]+);')
    output_pattern = re.compile(r'output\s+([^;]+);')
    wire_pattern = re.compile(r'wire\s+([^;]+);')
    gate_pattern = re.compile(r'(\w+)\s+(\w+)\s*\(([^)]+)\);')

    def extract_names(match):
        return set(map(str.strip, match.group(1).replace('\n', '').split(',')))

    primary_inputs = extract_names(input_pattern.search(verilog_code)) if input_pattern.search(verilog_code) else set()
    primary_outputs = extract_names(output_pattern.search(verilog_code)) if output_pattern.search(verilog_code) else set()
    wires = extract_names(wire_pattern.search(verilog_code)) if wire_pattern.search(verilog_code) else set()

    gates = {}
    for match in gate_pattern.finditer(verilog_code):
        gate_type, gate_name, connections_str = match.groups()
        if gate_type.lower() in {'module', 'input', 'output', 'wire', 'endmodule'}:
            continue
        connections = list(map(str.strip, connections_str.replace('\n', '').split(',')))
        output_net, input_nets = connections[0], connections[1:]
        gates[output_net] = {'type': gate_type.lower(), 'inputs': input_nets, 'name': gate_name}

    dag = nx.DiGraph()
    for out_net, info in gates.items():
        dag.add_node(out_net)
        for inp in info['inputs']:
            dag.add_edge(inp, out_net)

    dag.add_nodes_from(primary_inputs)
    dag.add_nodes_from(primary_outputs)

    return dag, list(primary_inputs), list(primary_outputs), list(wires), gates
def compute_fanout(graph, gates):
    fanout = {}
    for out_net, info in gates.items():
        fanout[info['name']] = [gates[succ]['name'] for succ in graph.successors(out_net) if succ in gates]
    return fanout

def find_longest_path(graph, inputs, outputs):
    max_path = []
    for src in inputs:
        for dst in outputs:
            if nx.has_path(graph, src, dst):
                path = nx.dag_longest_path(graph)
                if len(path) > len(max_path):
                    max_path = path
    return max_path
def create_delay_area_model(graph, gates, primary_inputs, primary_outputs, wires, T_spec=None, minimize_area=False, verbosity=0):
    G = {"not": [1.0], "nand": [(i+2)/3 for i in range(1, 6)], "nor": [(2*i+1)/3 for i in range(1, 6)]}
    P = {"not": [1.0], "nand": list(range(1, 6)), "nor": list(range(1, 6))}
    CLoad = 1000
    max_gate_size = 64

    Gsize = {node: Variable(f"x_{node}") for node in gates if node not in primary_inputs}
    delay = {node: Variable(f"t_{node}") for node in graph}
    T0 = Variable("T0")
    constraints = []
    
    for node in primary_inputs:
        constraints.append(delay[node] <= 1e-10)
        input_cap = 0
        for succ in graph.successors(node):
            if succ in gates:
                typ = gates[succ]['type']
                ninputs = len(gates[succ]['inputs'])
                input_cap += G[typ][ninputs-1]*Gsize[succ]
        constraints.append(input_cap <= 50)

    for node in gates:
        constraints.append(Gsize[node] <= max_gate_size)
        constraints.append(Gsize[node] >= 1)
        info = gates[node]
        if node in primary_outputs:
            gate_delay = CLoad*(Gsize[node]-1) + P[info['type']][len(info['inputs'])-1]
            for inputi in info['inputs']:
                constraints.append(delay[node] >= delay[inputi] + gate_delay)
            constraints.append(T0 >= delay[node])
        else:
            fanout_gs = 0
            for succ in graph.successors(node):
                if succ in gates:
                    typ = gates[succ]['type']
                    ninputs = len(gates[succ]['inputs'])
                    fanout_gs += G[typ][ninputs-1]*Gsize[succ]
            gate_delay = fanout_gs*(Gsize[node]-1) + P[info['type']][len(info['inputs'])-1]
            for inputi in info['inputs']:
                constraints.append(delay[node] >= delay[inputi] + gate_delay)

    for node in graph:
        constraints.append(delay[node] >= 1e-20)

    used_nodes = set()
    for src in primary_inputs:
        for dst in primary_outputs:
            if nx.has_path(graph, src, dst):
                used_nodes.update(nx.shortest_path(graph, src, dst))
    all_nodes = set(graph.nodes) | set(wires)
    unused_nodes = all_nodes - used_nodes - set(primary_inputs) - set(primary_outputs)
    for node in unused_nodes:
        constraints.append(delay[node] <= 10000)

    if minimize_area:
        constraints.append(T0 <= T_spec)
        objective = sum(Gsize[node] for node in Gsize)
    else:
        objective = T0

    m = Model(objective, constraints)
    sol = m.solve(verbosity=verbosity)

    result_T = sol["variables"]["T0"]
    gate_sizes = {gates[node]['name']: sol["variables"][f"x_{node}"] for node in Gsize}
    if minimize_area:
        area = sum(gate_sizes.values())
    else:
        area = None  

    return result_T, gate_sizes, area

def get_min_Area(dag, gates, primary_inputs, primary_outputs, wires, additional_constraints, T_spec):
    G = {"not": [1.0], "nand": [(i+2)/3 for i in range(1, 6)], "nor": [(2*i+1)/3 for i in range(1, 6)]}
    P = {"not": [1.0], "nand": list(range(1, 6)), "nor": list(range(1, 6))}
    CLoad = 1000
    max_gate_size = 64

    Gsize = {node: Variable(f"x_{node}") for node in gates if node not in primary_inputs}
    delay = {node: Variable(f"t_{node}") for node in dag}
    T0 = Variable("T0")
    constraints = []
    
    for node in primary_inputs:
        constraints.append(delay[node] <= 1e-10)
        input_cap = 0
        for succ in dag.successors(node):
            if succ in gates:
                typ = gates[succ]['type']
                ninputs = len(gates[succ]['inputs'])
                input_cap += G[typ][ninputs-1]*Gsize[succ]
        constraints.append(input_cap <= 50)

    for node in gates:
        constraints.append(Gsize[node] <= max_gate_size)
        constraints.append(Gsize[node] >= 1)
        info = gates[node]
        if node in primary_outputs:
            gate_delay = CLoad*(Gsize[node]-1) + P[info['type']][len(info['inputs'])-1]
            for inputi in info['inputs']:
                constraints.append(delay[node] >= delay[inputi] + gate_delay)
            constraints.append(T0 >= delay[node])
        else:
            fanout_gs = 0
            for succ in dag.successors(node):
                if succ in gates:
                    typ = gates[succ]['type']
                    ninputs = len(gates[succ]['inputs'])
                    fanout_gs += G[typ][ninputs-1]*Gsize[succ]
            gate_delay = fanout_gs*(Gsize[node]-1) + P[info['type']][len(info['inputs'])-1]
            for inputi in info['inputs']:
                constraints.append(delay[node] >= delay[inputi] + gate_delay)

    for node in dag:
        constraints.append(delay[node] >= 1e-20)

    used_nodes = set()
    for src in primary_inputs:
        for dst in primary_outputs:
            if nx.has_path(dag, src, dst):
                used_nodes.update(nx.shortest_path(dag, src, dst))
    all_nodes = set(dag.nodes) | set(wires)
    unused_nodes = all_nodes - used_nodes - set(primary_inputs) - set(primary_outputs)
    for node in unused_nodes:
        constraints.append(delay[node] <= 10000)

    constraints.append(T0 <= T_spec)
    constraints.extend(additional_constraints)
    
    objective = sum(Gsize[node] for node in Gsize)

    try:
        m = Model(objective, constraints)
        sol = m.solve(verbosity=0)
        area = sum(sol["variables"][f"x_{node}"] for node in gates if node not in primary_inputs)
        sol_vars = sol["variables"]
        return area, sol_vars
    except:
        return None, None

class BranchAndBoundNode:
    def _init_(self, name, constraints, constrained_vars):
        self.name = name
        self.constraints = constraints
        self.constrained_vars = constrained_vars

    def _lt_(self, other):
        return self.constrained_vars < other.constrained_vars

def is_integer_solution(sol_vars, gates, tol=0.05):
    for node in gates:
        key = f"x_{node}"
        if key not in sol_vars:
            continue
        if abs(sol_vars[key] - round(sol_vars[key])) > tol:
            return False
    return True

def select_branching_variable(sol_vars, gates, constrained_vars):
    max_frac = 0
    selected = None
    for node in gates:
        key = f"x_{node}"
        if node in constrained_vars:
            continue
        if key not in sol_vars:
            continue
        val = sol_vars[key]
        frac = abs(val - round(val))
        if frac > max_frac:
            max_frac = frac
            selected = key
    return selected

def branch_and_bound_optimizer_stop_first(dag, gates, primary_inputs, primary_outputs, wires, T_spec):
    start_time = time.time()
    N = len(gates)
    time_limit = min(10 * N, 1800)
    
    G = {"not": [1.0], "nand": [(i+2)/3 for i in range(1, 6)], "nor": [(2*i+1)/3 for i in range(1, 6)]}
    P = {"not": [1.0], "nand": list(range(1, 6)), "nor": list(range(1, 6))}
    CLoad = 1000
    max_gate_size = 64

    Gsize = {node: Variable(f"x_{node}") for node in gates if node not in primary_inputs}
    
    initial_node = BranchAndBoundNode("root", [], [])
    stack = [initial_node]

    visited_nodes = 0

    while stack:
        current_node = stack.pop()
        visited_nodes += 1

        area, sol_vars = get_min_Area(dag, gates, primary_inputs, primary_outputs, wires, current_node.constraints, T_spec)
        #print(sol_vars)
        #print(f"Area for node {current_node.name}: {area}")
        
        if area is None:
            continue

        # Check if integer solution found - STOP IMMEDIATELY
        if is_integer_solution(sol_vars, gates):
            print(f"Best objective: {area}")
            print(f"*** FIRST INTEGER SOLUTION FOUND - STOPPING ***")
            print(f"Explored {visited_nodes} nodes")
            # Round to exact integers for clean output
            return sol_vars, area

        elapsed = time.time() - start_time
        if elapsed > time_limit:
            print(f"Timeout: Exceeded {time_limit} seconds.")
            print(f"Explored {visited_nodes} nodes")
            return sol_vars, area

        branch_var = select_branching_variable(sol_vars, gates, current_node.constrained_vars)
        #print(f"Branching on: {branch_var}")
        
        if branch_var is None:
            continue

        node_name = branch_var[2:]
        var = Gsize[node_name]
        floor_val = math.floor(sol_vars[branch_var])
        ceil_val = math.ceil(sol_vars[branch_var])
        node_constraints = current_node.constrained_vars + [node_name]

        left_constraints = current_node.constraints + [var <= floor_val]
        left_node = BranchAndBoundNode(f"{node_name}-left", left_constraints, node_constraints)

        right_constraints = current_node.constraints + [var >= ceil_val]
        right_node = BranchAndBoundNode(f"{node_name}-right", right_constraints, node_constraints)

        stack.append(left_node)
        stack.append(right_node)

    print(f"Explored {visited_nodes} nodes - no integer solution found")
    return None, None

def solve_gate_sizing_cvxpy_migp(dag, gates, primary_inputs, primary_outputs, wires, T_spec):
    """
    Solve gate sizing optimization using CVXPY with reformulated DCP-compliant constraints.
    """
    # Circuit parameters
    G = {"not": [1.0], "nand": [(i+2)/3 for i in range(1, 6)], "nor": [(2*i+1)/3 for i in range(1, 6)]}
    P = {"not": [1.0], "nand": list(range(1, 6)), "nor": list(range(1, 6))}
    CLoad = 1000
    
    # Allowed discrete gate sizes
    allowed_sizes = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64]
    
    # Create variables
    gate_nodes = [node for node in gates if node not in primary_inputs]
    n_gates = len(gate_nodes)
    node_to_idx = {node: i for i, node in enumerate(gate_nodes)}
    
    print(f"Problem size: {n_gates} discrete variables, {len(dag.nodes)} delay variables")
    
    # Gate sizes as variables (will be constrained to discrete set)
    Gsize = {}
    for node in gate_nodes:
        Gsize[node] = cp.Variable(name=f"x_{node}")
    
    # Delay variables (continuous, positive)
    delay_vars = {}
    for node in dag.nodes:
        delay_vars[node] = cp.Variable(pos=True, name=f"t_{node}")
    
    # Objective: minimize total area
    objective = cp.Minimize(cp.sum([Gsize[node] for node in gate_nodes]))
    
    constraints = []
    
    # FiniteSet constraints for discrete gate sizes
    for node in gate_nodes:
        constraints.append(cp.FiniteSet(Gsize[node], allowed_sizes))
    
    # Primary input delays
    for node in primary_inputs:
        constraints.append(delay_vars[node] <= 1e-12)
        
        # Input capacitance constraints
        successors_in_gates = [succ for succ in dag.successors(node) if succ in gates]
        if successors_in_gates:
            input_cap = 0
            for succ in successors_in_gates:
                gate_type = gates[succ]['type']
                n_inputs = len(gates[succ]['inputs'])
                input_cap += cp.multiply(G[gate_type][n_inputs-1] , Gsize[succ])
            constraints.append(input_cap <= 50)
    
    # Gate delay constraints - REFORMULATED TO BE DCP COMPLIANT
    for node in gate_nodes:
        gate_info = gates[node]
        gate_type = gate_info['type']
        n_inputs = len(gate_info['inputs'])
        
        if node in primary_outputs:
            # Output gate: delay * x >= CLoad + P * x
            # Reformulated as: delay * x - P * x >= CLoad
            for input_node in gate_info['inputs']:
                # delay[node] >= delay[input_node] + CLoad/x + P
                # Reformulated as: (delay[node] - delay[input_node] - P) * x >= CLoad
                constraints.append(
                    cp.multiply((delay_vars[node] - delay_vars[input_node] - P[gate_type][n_inputs-1]) , Gsize[node]) >= CLoad
                )
        else:
            # Internal gate with fanout loading
            gate_successors = [succ for succ in dag.successors(node) if succ in gates]
            if gate_successors:
                # Collect fanout terms
                fanout_terms = []
                for succ in gate_successors:
                    succ_type = gates[succ]['type']
                    succ_inputs = len(gates[succ]['inputs'])
                    fanout_terms.append(cp.multiply(G[succ_type][succ_inputs-1] , Gsize[succ]))
                
                fanout_load = cp.sum(fanout_terms) if len(fanout_terms) > 1 else fanout_terms[0]
                
                # delay[node] >= delay[input_node] + fanout_load/x + P
                # Reformulated as: (delay[node] - delay[input_node] - P) * x >= fanout_load
                for input_node in gate_info['inputs']:
                    constraints.append(
                        cp.multiply((delay_vars[node] - delay_vars[input_node] - P[gate_type][n_inputs-1]) , Gsize[node]) >= fanout_load
                    )
            else:
                # No fanout - minimal delay constraint
                for input_node in gate_info['inputs']:
                    constraints.append(
                        delay_vars[node] >= delay_vars[input_node] + P[gate_type][n_inputs-1]
                    )
    
    # Timing constraints for primary outputs
    for output in primary_outputs:
        constraints.append(delay_vars[output] <= T_spec)
    
    # Delay bounds for numerical stability
    for node in dag.nodes:
        constraints.append(delay_vars[node] >= 1e-15)
        constraints.append(delay_vars[node] <= 1e6)
    
    # Create problem
    prob = cp.Problem(objective, constraints)
    
    start_time = time.time()
    
    # Try solvers in order of preference
    solvers_to_try = [
        ("MOSEK", {"verbose": False}),
        
    ]
    
    solved = False
    solver_used = None
    last_error = None
    
    for solver_name, solver_options in solvers_to_try:
        try:
            print(f"Trying solver: {solver_name}")
            if solver_name == "SCIP":
                prob.solve(solver=cp.SCIP, **solver_options)
            elif solver_name == "ECOS_BB":
                prob.solve(solver=cp.ECOS_BB, **solver_options)
            elif solver_name == "CBC":
                prob.solve(solver=cp.CBC, **solver_options)
            
            solver_used = solver_name
            solved = True
            print(f"Solver {solver_name} completed with status: {prob.status}")
            break
            
        except Exception as e:
            last_error = e
            print(f"Solver {solver_name} failed: {str(e)}")
            continue
    
    if not solved:
        print(f"All solvers failed. Last error: {last_error}")
        try:
            print("Trying default solver...")
            prob.solve(verbose=True)
            solver_used = "DEFAULT"
            solved = True
        except Exception as e:
            print(f"Default solver also failed: {e}")
    
    solve_time = time.time() - start_time
    
    # Check results
    if prob.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        # Extract gate sizes
        gate_sizes = {}
        for node in gate_nodes:
            gate_name = gates[node]['name']
            gate_sizes[gate_name] = int(round(Gsize[node].value))
        
        # Extract delays
        delays = {}
        for node in dag.nodes:
            delays[node] = float(delay_vars[node].value)
        
        area = float(sum(Gsize[node].value for node in gate_nodes))
        
        print(f"CVXPY Status: {prob.status}")
        print(f"Solver: {solver_used}")
        print(f"Area: {area}")
        print(f"Solve Time: {solve_time:.3f}s")
        print(f"Max Output Delay: {max(delays[out] for out in primary_outputs):.3f} ps")
        
        return area, gate_sizes, solve_time
        
    else:
        print(f"CVXPY failed with status: {prob.status}")
        print(f"Solver used: {solver_used}")
        
        return None, None, solve_time


def analyze_circuit_phase1(file_path):
    with open(file_path, "r") as f:
        verilog = f.read()

    dag, inputs, outputs, wires, gates = parse_verilog(verilog)
    fanouts = compute_fanout(dag, gates)
    long_path = find_longest_path(dag, inputs, outputs)
    critical_gate_names = [gates[node]['name'] for node in long_path if node in gates]
    #print(dag)
    print(f"\nAnalyzing {file_path}")
    print(f"Primary Inputs: {inputs}")
    print(f"Primary Outputs: {outputs}")
    print(f"Fanout: {dict(list(fanouts.items()))}")
    print(f"Critical Path Length: {len(long_path) - 1}")
    print(f"Critical Path Gates: {critical_gate_names[:10]}")

    print("\n=== Task 1: Compute Twall ===")
    Twall, cont_sizes, _ = create_delay_area_model(dag, gates, inputs, outputs, wires)
    print(f"Twall: {Twall:.3f} ps")
    print("Gate sizes :", list(cont_sizes.items()))

    ratios = [ 1.3]
    results = []

    print("\n=== Task 2: Minimum Area for Tspec ===")
    for ratio in ratios:
        Tspec = ratio * Twall
        T_arrival, sizes, area = create_delay_area_model(
            dag, gates, inputs, outputs, wires, Tspec, minimize_area=True
        )
        print(f"Tspec/Twall={ratio}, Area={area}")
        results.append((ratio, Tspec, area, sizes))

    print("\n=== Task 3: Critical Path Gate Sizes ===")
    for ratio, Tspec, area, sizes in results:
        print(f"\nTspec/Twall={ratio:.2f} | Tspec={Tspec:.2f} ps")
        for g in critical_gate_names:
            print(f"  {g}: {sizes.get(g, 0):.2f}x")
        non_critical = [(g, sz) for g, sz in sizes.items() if g not in critical_gate_names][:10]
        for g, sz in non_critical:
            print(f"  {g}: {sz:.2f}x")

    print("\n=== Task 4: Discrete Sizes ===")
    allowed = [1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    for ratio, _, area, sizes in results:
        disc = discretize_gate_sizes(sizes, allowed)
        disc_area = sum(disc.values())
        print(f"\nTspec/Twall={ratio}: Cont. Area={area}, Discrete Area={disc_area}")
        print("  First 10 Discretized:")
        for g in list(sizes)[:10]:
            print(f"    {g}: {sizes[g]:.2f}x -> {disc[g]}x")


    print("\n=== Task 5: Drive Strength Recommendation ===")
    for gate_type in ['not', 'nand', 'nor']:
        all_sizes = [
            sz for _, _, _, sizes in results
            for g in critical_gate_names
            if g.lower().startswith(gate_type)
            for sz in [sizes.get(g, 0)]
        ]
        if all_sizes:
            print(f"  {gate_type.upper()} up to {int(np.ceil(max(all_sizes)))}x (avg: {np.mean(all_sizes):.2f}x)")

def analyze_circuit_phase2(file_path):
    with open(file_path, "r") as f:
        verilog = f.read()
    print("\n***PHASE2\n")
    dag, inputs, outputs, wires, gates = parse_verilog(verilog)
    
    print(f"\nAnalyzing {file_path}")
    print(f"Primary Inputs: {inputs}")
    print(f"Primary Outputs: {outputs}")
    print(f"Number of gates: {len(gates)}")

    print("\n=== Computing Twall ===")
    Twall, cont_sizes, _ = create_delay_area_model(dag, gates, inputs, outputs, wires)
    print(f"Twall: {Twall:.3f} ps")

    Tspec = 1.3 * Twall
    print(f"\n=== Phase 2: Branch and Bound for Tspec = 1.3 * Twall = {Tspec:.3f} ps ===")
    print("start\n")
    int_sizes, min_int_area = branch_and_bound_optimizer_stop_first(dag, gates, inputs, outputs, wires, Tspec)
    
    print(f"\nFirst integer area: {min_int_area}")
    print("Integer gate sizes (first 10):", dict(list(int_sizes.items())[:10]) if int_sizes else "None")
    
    print(f"\n=== CVXPY Mixed-Integer GP for Tspec = {Tspec:.3f} ps ===")
    cvxpy_area, cvxpy_sizes, cvxpy_time = solve_gate_sizing_cvxpy_migp(dag, gates, inputs, outputs, wires, Tspec)
    
    if cvxpy_area is not None and min_int_area is not None:
        print(f"\n=== Comparison ===")
        print(f"BnB Area: {min_int_area}")
        print(f"CVXPY Area: {cvxpy_area}")
        print(f"Difference: {cvxpy_area - min_int_area}")
        print(f"Ratio: {cvxpy_area / min_int_area:.3f}")
    return int_sizes, min_int_area, Tspec

if _name_ == "_main_":
    file_path = '/content/gdrive/MyDrive/Colab Notebooks/ISCAS Circuits/c17.txt'
    analyze_circuit_phase2(file_path)
# if _name_ == "_main_":
#     circuits_folder = '/content/gdrive/MyDrive/Colab Notebooks/ISCAS Circuits'
    
#     for filename in os.listdir(circuits_folder):
#         file_path = os.path.join(circuits_folder, filename)
#         if filename.endswith(".txt") and os.path.isfile(file_path):
#             try:
#                 int_sizes, min_int_area, Tspec = analyze_circuit_phase2t(file_path)
                
#                 # output_file = f"/content/gdrive/My Drive/ee6332/assignment2/integer_soln/{filename.replace('.txt', '_int.txt')}"
#                 # os.makedirs(os.path.dirname(output_file), exist_ok=True)
                
#                 # with open(output_file, "w") as f:
#                 #     f.write(f"Circuit: {filename}\n")
#                 #     f.write(f"Tspec = {round(Tspec, 2)} ps\n\n")
#                 #     f.write(f"Minimum area achieved = {round(min_int_area, 1) if min_int_area else 'N/A'}\n\n")
#                 #     f.write("----------------------\n")
#                 #     f.write("Integer Gate Sizes:\n")
#                 #     f.write("----------------------\n")
#                 #     if int_sizes:
#                 #         for var, val in int_sizes.items():
#                 #             if str(var).startswith("x_"):
#                 #                 var_name = str(var).split("x_")[-1]
#                 #                 f.write(f"x_{var_name} = {round(val, 1)}\n")
#                 #     else:
#                 #         f.write("No solution found\n")
                        
#             except Exception as e:
#                 print(f"Error processing {filename}: {e}")
#                 continue