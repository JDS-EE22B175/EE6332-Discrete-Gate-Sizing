import networkx as nx
import re
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
# for running larger files
import sys
sys.setrecursionlimit(100000)

# verilog parser code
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

########################################################################################################################
# a single function to solve for a given timing spec
# if Tspec=None, gives area potimization for Twall
def create_delay_area_model(graph, gates, primary_inputs, primary_outputs, wires, T_spec=None, minimize_area=False, verbosity=0):
    G = {"not": [1.0], "nand": [(i+2)/3 for i in range(1, 6)], "nor": [(2*i+1)/3 for i in range(1, 6)]}
    P = {"not": [1.0], "nand": list(range(1, 6)), "nor": list(range(1, 6))}
    CLoad = 1000
    max_gate_size = 64

    Gsize = {node: Variable(f"x_{node}") for node in gates if node not in primary_inputs}
    delay = {node: Variable(f"t_{node}") for node in graph}
    T0 = Variable("T0")
    constraints = []
    # Input cap constraints
    for node in primary_inputs:
        constraints.append(delay[node] <= 1e-10)
        input_cap = 0
        for succ in graph.successors(node):
            # if succ is output to some gate, which means its a gate with prim. inputs
            if succ in gates:
                typ = gates[succ]['type']
                ninputs = len(gates[succ]['inputs'])
                input_cap += G[typ][ninputs-1]*Gsize[succ]
        constraints.append(input_cap <= 50)

    # Gate delay constraints
    for node in gates:
      # usual gate size constraints
        constraints.append(Gsize[node] <= max_gate_size)
        constraints.append(Gsize[node] >= 1)
        info = gates[node] # has everything from its fan-in gate, number of inputs to that gate, type of gate
        if node in primary_outputs:
            gate_delay = CLoad/Gsize[node] + P[info['type']][len(info['inputs'])-1]
            for inputi in info['inputs']:
                constraints.append(delay[node] >= delay[inputi] + gate_delay)
            constraints.append(T0 >= delay[node])
        else:
            # fanout
            fanout_gs = 0
            # if successor of a given node is output to some gate, it means we got input to the gate
            for succ in graph.successors(node):
                if succ in gates:
                    typ = gates[succ]['type']
                    ninputs = len(gates[succ]['inputs'])
                    fanout_gs += G[typ][ninputs-1]*Gsize[succ]
            gate_delay = fanout_gs/Gsize[node] + P[info['type']][len(info['inputs'])-1]
            for inputi in info['inputs']:
                constraints.append(delay[node] >= delay[inputi] + gate_delay)

    for node in graph:
        constraints.append(delay[node] >= 1e-20)

    # Unused nodes
    # used_nodes = set()
    # for src in primary_inputs:
    #     for dst in primary_outputs:
    #         if nx.has_path(graph, src, dst):
    #             used_nodes.update(nx.shortest_path(graph, src, dst))
    # all_nodes = set(graph.nodes) | set(wires)
    # unused_nodes = all_nodes - used_nodes - set(primary_inputs) - set(primary_outputs)
    # for node in unused_nodes:
    #     constraints.append(delay[node] <= 10000)

      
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
        area=0
        for x in gate_sizes.values():
            area+=x
    else:
        area = None  

    return result_T, gate_sizes, area

def discretize_gate_sizes(gate_sizes, allowed_sizes):
    return {
        gate: min(allowed_sizes, key=lambda s: abs(s - size))
        for gate, size in gate_sizes.items()
    }

def analyze_circuit(file_path):
    with open(file_path, "r") as f:
        verilog = f.read()

    dag, inputs, outputs, wires, gates = parse_verilog(verilog)
    fanouts = compute_fanout(dag, gates)
    long_path = find_longest_path(dag, inputs, outputs)
    long_gate_names = [gates[node]['name'] for node in long_path if node in gates]

    print(f"\nAnalyzing {file_path}")
    print(f"Primary Inputs: {inputs}")
    print(f"Primary Outputs: {outputs}")
    print(f"Fanout (first 10): {dict(list(fanouts.items())[:10])}")
    print(f"Critical Path Length: {len(long_path) - 1}")
    print(f"Critical Path Gates: {long_gate_names}")

    print("\n=== Task 1: Compute Twall ===")
    Twall, cont_sizes, _ = create_delay_area_model(dag, gates, inputs, outputs, wires)
    print(f"Twall: {Twall:.3f} ps")
    print("Gate sizes (first 10):", list(cont_sizes.items())[:10])

    ratios = [1.05, 1.1, 1.2, 1.3, 1.4, 1.5]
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

# ------------------------- Main Entry ------------------------- #
if __name__ == "__main__":
    circuit_files = ['/content/gdrive/MyDrive/Colab Notebooks/ISCAS Circuits/c17.txt']
    for path in circuit_files:
        analyze_circuit(path)
