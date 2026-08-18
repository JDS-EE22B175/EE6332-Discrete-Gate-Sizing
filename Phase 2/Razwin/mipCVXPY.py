import cvxpy as cp
import numpy as np
import networkx as nx

# Assume dag, gates, primary_inputs, primary_outputs, G, P, CLoad, Tspec, max_gate_size are defined

Tspec=1.3*Twall

allowed_sizes = np.arange(1, 65)  # Integers 1 to 64

# Variables
Gsize = {node: cp.Variable(pos=True, name=f"x_{node}") for node in gates}
delay = {node: cp.Variable(pos=True, name=f"delay_{node}") for node in dag.nodes}
T0 = cp.Variable(pos=True, name="T0")
constraints = []

# FiniteSet constraint for each gate
for node in gates:
    constraints.append(cp.FiniteSet(Gsize[node], allowed_sizes))

# Primary input constraints
for node in primary_inputs:
    constraints += [
        delay[node] <= 1e-10,
        cp.sum([G[gates[succ]['type']][len(gates[succ]['inputs'])-1] * Gsize[succ]
               for succ in dag.successors(node)]) <= 50
    ]

# Delay constraints using DGP-compliant expressions
for node in gates:
    gate_type = gates[node]['type']
    input_count = len(gates[node]['inputs'])
    if node in primary_outputs:
        gate_delay = CLoad * cp.inv_pos(Gsize[node]) + P[gate_type][input_count-1]
    else:
        fanout_load = cp.sum([
            G[gates[succ]['type']][len(gates[succ]['inputs'])-1] * Gsize[succ]
            for succ in dag.successors(node) if succ in gates
        ])
        gate_delay = fanout_load * cp.inv_pos(Gsize[node]) + P[gate_type][input_count-1]
    
    for input_node in gates[node]['inputs']:
        constraints.append(delay[node] >= delay[input_node] + gate_delay)
    
    if node in primary_outputs:
        constraints.append(T0 >= delay[node])

# Timing constraints
constraints += [delay[node] >= 1e-20 for node in dag]
constraints.append(T0 <= Tspec)

# Unused nodes constraints
used_nodes = set()
for src in primary_inputs:
    for dst in primary_outputs:
        if nx.has_path(dag, src, dst):
            used_nodes.update(nx.shortest_path(dag, src, dst))
unused_nodes = set(dag.nodes) - used_nodes - set(primary_inputs) - set(primary_outputs)
constraints += [delay[node] <= 10000 for node in unused_nodes]

# Objective: minimize total gate area (sum of gate sizes)
objective = cp.Minimize(cp.sum([Gsize[node] for node in gates]))

# Solve problem as DGP (gp=True) with MOSEK
problem = cp.Problem(objective, constraints)
problem.solve(solver=cp.MOSEK, verbose=True, gp=True)

# Print results
min_int_area=0
if problem.status == 'optimal':
    print(f"Optimal T0: {T0.value:.4e}")
    for node in gates:
        print(f"Gate {node}: Size = {Gsize[node].value:.0f}, Delay = {delay[node].value:.4e}")
        min_int_area+=Gsize[node].value
else:
    print(f"Solver status: {problem.status}")

with open("/content/gdrive/My Drive/ee6332/assignment2/cvxpy_integer/c432_cvxpy.txt", "w") as f:
    f.write(f"The Tspec = {round(Tspec,2)}\n\n")
    f.write(f"The minimum area acheived = {round(min_int_area,1)} \n\n")
    f.write(f"----------------------\n")
    f.write("Integer Gate Sizes: \n")
    f.write(f"----------------------\n")
    for node in gates:
        f.write(f"Gate {node} = {Gsize[node].value:.0f}\n")