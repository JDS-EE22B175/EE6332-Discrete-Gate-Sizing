# EE 6332: Modelling and Optimization in VLSI

## Final Project Phase 1 and Phase 2 Report

### Jonnalagadda Datattreya Sastry

#### EE22B175

-----

# Phase 1: Timing and Area Optimization

This phase focuses on the fundamental trade-offs in VLSI design: optimizing circuit speed (timing) and the physical space occupied by the circuit (area). Efficiently managing these aspects is crucial for creating high-performance and cost-effective integrated circuits.

## Q1: Determination of $T\_{\\text{wall}}$

The initial step in timing optimization involves establishing a baseline for circuit performance. This baseline is the "wall time" ($T\_{\\text{wall}}$), representing the maximum delay through the circuit under a given set of conditions, effectively the critical path delay of the unoptimized circuit. $T\_{\\text{wall}}$ was determined for various ISCAS benchmark circuits. This computation relies on Static Timing Analysis (STA), a method for estimating circuit delay without performing exhaustive simulations. The STA was conducted using a node-based formulation, where the circuit is represented as a graph of interconnected nodes (gates and wires), and delays are calculated for each path. The results from this timing model are presented below:

| **ISCAS Circuit** | **$T\_{\\text{wall}}$ (ns)** |
|-------------------|---------------------------|
| C17               | 28.833                    |
| C432              | 153.47                    |
| C880              | 118.92                    |
| C1908             | 177.58                    |
| C2670             | 178.69                    |
| C3540             | 220.71                    |
| C5315             | 203.07                    |
| C6288             | 564.64                    |
| C7552             | 167.86                    |
*Table 1: $T\_{\\text{wall}}$ results across different ISCAS Benchmark circuits*

-----

## Q2: Area Optimization under Timing Constraints

In practical VLSI design, achieving the fastest possible circuit is often balanced against the need to minimize silicon area, which directly impacts manufacturing cost. This section explores this trade-off. To achieve minimum area ($A\_{\\min}$) while ensuring the circuit delay ($T$) does not exceed a specified timing budget ($T\_{\\text{spec}}$), the STA framework was employed. However, the optimization objective was changed from minimizing delay to minimizing the total gate area.


The timing constraint is defined as $T \leq T_{\text{spec}}$, where $T_{\text{spec}}$ is a target delay, often expressed as a multiple ($\alpha$) of the initial $T_{\text{wall}}$ (i.e., $T_{\text{spec}} = \alpha \cdot T_{\text{wall}}$). Varying $\alpha$ allows for exploring different points on the area-delay trade-off curve. A larger $\alpha$ relaxes the timing constraint, typically allowing for smaller gate sizes and thus reduced area. Conversely, a smaller $\alpha$ imposes a tighter timing constraint, often requiring larger gates and increasing area. The table below shows the optimized area for various $T_{\text{spec}}$ values:

| **Circuit** | $1.05\\times T\_{\\text{wall}}$ | $1.10\\times T\_{\\text{wall}}$ | $1.20\\times T\_{\\text{wall}}$ | $1.30\\times T\_{\\text{wall}}$ | $1.40\\times T\_{\\text{wall}}$ | $1.50\\times T\_{\\text{wall}}$ |
|-------------|-----------------------------|-----------------------------|-----------------------------|-----------------------------|-----------------------------|-----------------------------|
| C17         | 199.13                      | 182.72                      | 156.32                      | 136.11                      | 120.20                      | 107.39                      |
| C432        | 1009.86                     | 782.78                      | 567.11                      | 460.31                      | 397.88                      | 368.31                      |
| C880        | 1305.59                     | 1150.88                     | 984.85                      | 891.27                      | 831.45                      | 789.36                      |
| C1908       | 2429.08                     | 2035.22                     | 1697.96                     | 1531.47                     | 1437.45                     | 1377.09                     |
| C2670       | 3394.52                     | 3028.71                     | 2762.46                     | 2620.49                     | 2525.70                     | 2455.71                     |
| C3540       | 3279.56                     | 2990.69                     | 2810.36                     | 2734.58                     | 2692.98                     | 2665.80                     |
| C5315       | 5123.68                     | 4770.46                     | 4440.02                     | 4265.34                     | 4151.61                     | 4069.35                     |
| C6288       | 3716.87                     | 3277.12                     | 2949.73                     | 2825.95                     | 2769.09                     | 2738.74                     |
| C7552       | 7372.97                     | 6769.09                     | 6253.26                     | 5995.37                     | 5834.92                     | 5722.56                     |
<br>*Table 2: Minimum area for varying $T_{\text{spec}}$ values*

-----

## Q3: Gate Size Trends on Critical vs. Non-Critical Paths

The "critical path" of a circuit is the sequence of gates and interconnects that determines the overall $T\_{\\text{wall}}$; it is the slowest path from any input to any output. Gates located on this critical path are primary candidates for upsizing. Increasing the size of these gates (e.g., by increasing transistor widths) generally reduces their propagation delay, which is essential for meeting stringent timing requirements.

Conversely, gates that are not part of the critical path have more "timing slack," meaning their current delay is comfortably less than what is allowed by the timing constraints for that path. These gates can often be made smaller to conserve silicon area and reduce power consumption (as smaller gates typically have lower switching capacitance and leakage) without jeopardizing the overall circuit speed. This differential sizing strategy is a key technique in timing and area optimization.

-----

## Q4: Discrete Sizing Effects and Feasibility Strategies

Gate sizing optimization can be performed assuming continuous gate sizes, which simplifies the mathematical problem. However, in reality, gates are chosen from a standard cell library with a finite set of discrete sizes and drive strengths. The convex nature of the continuous gate sizing problem (when formulated appropriately, e.g., using geometric programming) means that optimal solutions found in the continuous domain provide a lower bound on what can be achieved with discrete sizes. Discretization, the process of mapping continuous sizes to available discrete sizes, typically leads to an increase in area and can affect timing. As submitted in Phase 1, it was noted that discretizing continuous solutions using a simple rounding function cannot guarantee that timing constraints ($T\_{\\text{spec}}$) will not be violated, especially since the continuous solution was often at the edge of feasibility.

A more robust strategy to handle discretization involves:

1.  Initially solving the continuous optimization problem with a slightly relaxed timing constraint, for instance, $T\_{\\text{spec}} = \\alpha' \\cdot T\_{\\text{wall}}$ where $\\alpha' \> \\alpha$ (the actual target alpha). This intentionally creates extra positive timing slack throughout the circuit. Slack is formally defined as the difference between the Required Arrival Time (RAT) at a node and the Actual Arrival Time (AAT) at that node:
    $$\text{Slack} = \text{Required Arrival Time} - \text{Actual Arrival Time}$$
2.  After obtaining a continuous solution with this extra slack, the gates are mapped to discrete sizes (e.g., by rounding to the nearest available size or a mix of rounding up/down).
3.  If timing violations (negative slack) occur after discretization, an iterative upsizing process is employed. This process starts from any primary output node exhibiting negative slack and works backward towards the inputs along the failing paths. Gates on these paths are selectively upsized to the next available discrete size to recover timing. This backward propagation helps ensure that timing is met while attempting to minimize the area penalty associated with discrete sizing.

-----

## Q5: Cell Library Drive Strength Selection Strategy

A standard cell library contains various types of logic gates (INV, NAND2-4, NOR2-4, etc.), each available in several drive strengths. Drive strength refers to a gate's ability to charge or discharge the capacitive load presented by subsequent gates and interconnects; higher drive strength generally means faster switching but larger area and power.

To decide which drive strengths should be included in a custom standard cell library for a particular design or technology, a useful heuristic is to analyze the distribution of gate sizes obtained from continuous sizing optimizations across various benchmark circuits or representative designs. A histogram plotting the frequency of selected gate sizes (which correlate to drive strengths) can reveal which sizes are most commonly optimal or near-optimal. The sizes that occur most frequently are strong candidates for inclusion in the standard cell library, as they are likely to be widely used.

During the actual synthesis or optimization phase using this discrete library, if an ideally calculated (continuous) gate size is not available, the common practice is to substitute it with the next larger available size from the library. This is generally preferred over choosing a smaller size to avoid timing violations. However, this substitution should be done judiciously to ensure it helps restore positive slack where needed, without significant "over-provisioning" (using a much larger gate than necessary), which would unnecessarily increase area and power.

-----

## Plots

The following plots visually represent the data and trends discussed. Figure 1 likely shows the relationship between the number of gates in a circuit and its unoptimized wall time. Figures 2 through 10 are crucial for visualizing the area versus $T\_{\\text{spec}}$ trade-off for each benchmark circuit. These curves typically show diminishing returns, where achieving incrementally smaller delays (tighter $T\_{\\text{spec}}$) demands progressively larger increases in area.
![TWall Vs No. of Gates](image.png) <br>
*Figure 1: TWall Vs No. of Gates*

![C17](2.png)<br>
*Figure 2: C17 Area vs. $T_{\text{spec}}$ Trade-off Curve*

![C432](3.png)<br>
*Figure 3: C432 Area vs. $T_{\text{spec}}$ Trade-off Curve*

![C880](4.png)<br>
*Figure 4: C880 Area vs. $T_{\text{spec}}$ Trade-off Curve*

![C1908](5.png)<br>
*Figure 5: C1908 Area vs. $T_{\text{spec}}$ Trade-off Curve*

![C2640](6.png)<br>
*Figure 6: C2670 Area vs. $T_{\text{spec}}$ Trade-off Curve* (Assuming C2640 is a typo for C2670 based on tables)

![C3540](7.png)<br>
*Figure 7: C3540 Area vs. $T_{\text{spec}}$ Trade-off Curve*

![C5315](9.png)<br>
*Figure 8: C5315 Area vs. $T_{\text{spec}}$ Trade-off Curve*

![C6288](8.png)<br>
*Figure 9: C6288 Area vs. $T_{\text{spec}}$ Trade-off Curve*

![C7552](10.png)<br>
*Figure 10: C7552 Area vs. $T_{\text{spec}}$ Trade-off Curve*

-----
The new  code introduces a different approach to discrete sizing compared to `projPhase2v0.py`. While `projPhase2v0.py` outlines a Branch & Bound method for exact discrete optimization,  implements an iterative "discrete gate sizing" heuristic. The "multi-move" concept, although mentioned previously as a general technique, is not explicitly implemented in either `projPhase2v0.py` or the newly provided  code. The  code's iterative sizing can be considered a form of local search with single-gate adjustments, which is distinct from multi-move algorithms that make multiple changes simultaneously.

Given this, I will modify the "Phase 2" section of the markdown report again. I will remove the detailed Branch & Bound explanation and code snippets from the report as the new  doesn't implement it. Instead, I will detail the iterative discrete sizing approach and its associated functions from . The "multi-move" section will be adjusted to reflect that this specific code uses an iterative, single-move heuristic rather than a multi-move approach, while still briefly explaining what multi-move generally entails for completeness.

Here's the revised "Phase 2" section, incorporating the logic and code from :

---

# Phase 2: Discrete Sizing and Advanced Optimization

This phase addresses the complexities of gate sizing when real-world constraints, specifically discrete available gate sizes, are introduced. While continuous gate sizing (as explored in Phase 1) provides ideal solutions, practical implementations require mapping these continuous values to a finite set of discrete sizes from a standard cell library. This discretization process necessitates more sophisticated optimization techniques to maintain performance targets.

## Discrete Sizing Effects and Feasibility Strategies

In contrast to the continuous domain, gate sizes in physical implementations are constrained to a finite set of discrete values. This often leads to a performance degradation or area increase when a continuous optimal solution is simply rounded. A direct rounding approach cannot guarantee that timing constraints ($T_{\text{spec}}$) will not be violated, particularly if the continuous solution was already at the very edge of feasibility.

To overcome these challenges, a robust iterative sizing strategy is employed, involving:
1.  **Initial Discretization**: The continuous gate sizes obtained from the Geometric Program (GP) are initially rounded to the nearest available discrete integer sizes, clamped between `MIN_GATE_SIZE` and `MAX_GATE_SIZE`.
    ```python
    def discrete_gate_sizing(dag, initial_sizes, p_params, g_params, C_load_fixed, T_spec):
        # Initialize discrete sizes with rounded continuous solution
        discrete_sizes = {g: max(MIN_GATE_SIZE, min(MAX_GATE_SIZE, round(s)))
                          for g, s in initial_sizes.items()}
        # ...
    ```
2.  **Initial Static Timing Analysis (STA)**: After initial discretization, a static timing analysis is performed using `perform_sta` to determine the circuit's current delay and individual gate arrival times.
    ```python
    def perform_sta(dag, gate_sizes, p_params, g_params, C_load_fixed):
        arrival_times = {}
        # Initialize primary inputs
        for pi in dag.primary_inputs:
            arrival_times[pi] = 0.0
        # Process gates in topological order
        for gate in get_topological_order(dag):
            info = dag.gates[gate]
            max_input_arrival = 0.0
            for inp in info['inputs']:
                max_input_arrival = max(max_input_arrival, arrival_times.get(inp, 0.0))
            delay = calculate_gate_delay(gate, gate_sizes, dag, p_params, g_params, C_load_fixed)
            arrival_times[info['output']] = max_input_arrival + delay
        max_delay = max(arrival_times[po] for po in dag.primary_outputs)
        return arrival_times, max_delay
    ```
3.  **Slack Calculation**: Slack for each gate's output is calculated as $T_{\text{spec}} - \text{Arrival Time}$.
    ```python
    def calculate_slacks(dag, arrival_times, T_spec):
        slacks = {}
        for gate in dag.gates:
            output_wire = dag.gates[gate]['output']
            slacks[gate] = T_spec - arrival_times.get(output_wire, 0)
        return slacks
    ```
4.  **Iterative Adjustment (Upsizing/Downsizing)**: The circuit enters a loop where gates are iteratively resized based on their slack.
    * Gates with **negative slack** (timing violations) are identified and their sizes are tentatively increased by one unit (upsized). If upsizing helps meet the timing constraint without exceeding it, the size is kept; otherwise, it's reverted.
    * Gates with **positive slack** (excess timing margin) are identified and their sizes are tentatively decreased by one unit (downsized). If downsizing maintains feasibility (delay $\le T_{\text{spec}}$), the size is kept to reduce area; otherwise, it's reverted.
    * This process continues until no further beneficial changes can be made, leading to a feasible solution that aims to minimize area while meeting timing constraints.

    ```python
    def discrete_gate_sizing(dag, initial_sizes, p_params, g_params, C_load_fixed, T_spec):
        # ... (initialization)
        changed = True
        while changed:
            changed = False
            slacks = calculate_slacks(dag, arrival_times, T_spec)
            sorted_gates = sorted(slacks.keys(),
                                key=lambda x: (slacks[x], -discrete_sizes[x]),
                                reverse=False) # Prioritize negative slack, then positive
            for gate in sorted_gates:
                current_size = discrete_sizes[gate]
                slack = slacks[gate]

                if slack < -1e-6:  # Negative slack: try to upsize
                    new_size = min(current_size + 1, MAX_GATE_SIZE)
                    if new_size == current_size: continue
                    discrete_sizes[gate] = new_size # Tentative change
                    new_arrival, new_delay = perform_sta(dag, discrete_sizes, p_params, g_params, C_load_fixed)
                    if new_delay <= T_spec: # If timing still met
                        arrival_times = new_arrival; current_delay = new_delay
                        total_area += (new_size - current_size); changed = True
                    else: discrete_sizes[gate] = current_size # Revert
                elif slack > 1e-6: # Positive slack: try to downsize
                    new_size = max(current_size - 1, MIN_GATE_SIZE)
                    if new_size == current_size: continue
                    discrete_sizes[gate] = new_size # Tentative change
                    new_arrival, new_delay = perform_sta(dag, discrete_sizes, p_params, g_params, C_load_fixed)
                    if new_delay <= T_spec: # If timing still met
                        arrival_times = new_arrival; current_delay = new_delay
                        total_area -= (current_size - new_size); changed = True
                    else: discrete_sizes[gate] = current_size # Revert
        return discrete_sizes, total_area, current_delay
    ```
The `calculate_gate_delay` function, fundamental for both STA and optimization, calculates the delay for a specific gate based on its size and the effective capacitance it drives.
```python
def calculate_gate_delay(gate_name, solved_sizes, dag, p_params, g_params, C_load_fixed):
    gate_info = dag.gates[gate_name]
    output_wire = gate_info['output']
    s_g = solved_sizes[gate_name] # Size of the current gate
    p_g = p_params[gate_name] # Parasitic delay of the current gate

    C_load_eff_val = 0.0
    fanout_gate_names = dag.wire_fanout_gates.get(output_wire, [])
    for fanout_gate_name in fanout_gate_names:
        s_fanout = solved_sizes.get(fanout_gate_name) # Size of fanout gate
        g_fanout = g_params.get(fanout_gate_name) # Logical effort of fanout gate
        if s_fanout is not None and g_fanout is not None and s_fanout > 0:
            C_load_eff_val += g_fanout * s_fanout # Fanout gate input capacitance

    if output_wire in dag.primary_outputs:
        C_load_eff_val += C_load_fixed # Add fixed load for primary outputs

    if C_load_eff_val < TOLERANCE: # Handle very small loads
        C_load_eff_val = C_unit

    gate_delay = p_g + C_load_eff_val / s_g # Delay formula: parasitic + logical_effort * (load_cap / size)
    return gate_delay
```
The `get_topological_order` function is also crucial for correctly performing STA by processing gates in the correct sequence (inputs before outputs).
```python
from collections import deque

def get_topological_order(dag):
    """
    Returns gates in topological order using Kahn's algorithm.
    Assumes dag has:
    - dag.gates: Dictionary of gates, each with 'inputs' and 'output' fields
    - dag.primary_inputs: List of primary input wires
    """
    wire_to_gate = {dag.gates[g]['output']: g for g in dag.gates}
    successors = {g: [] for g in dag.gates}
    in_degree = {g: 0 for g in dag.gates}

    for gate in dag.gates:
        for inp_wire in dag.gates[gate]['inputs']:
            if inp_wire in wire_to_gate:
                predecessor = wire_to_gate[inp_wire]
                successors[predecessor].append(gate)
                in_degree[gate] += 1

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
```

## Multi-Move Optimization for Discrete Sizing

While the provided code implements an iterative, single-gate adjustment strategy for discrete sizing, multi-move optimization is a broader class of techniques often applied in discrete sizing problems. These methods aim to improve the discrete solution by making multiple simultaneous changes to gate sizes, as opposed to single-gate adjustments. This approach helps escape local optima that might be encountered with purely iterative, single-move strategies, particularly when dealing with the non-convex nature introduced by discrete variables. Multi-move algorithms often explore a broader design space to find better combinations of discrete gate sizes that satisfy timing while minimizing area. Examples include techniques like genetic algorithms, simulated annealing, or sophisticated neighborhood search algorithms that allow for multiple correlated changes in a single optimization step. The current iterative process, while effective for finding a feasible solution, can be seen as a simpler local search heuristic.

## Local Search Approach

The script also follows a comprehensive approach for circuit analysis and discrete gate sizing:

1.  **Verilog Netlist Parsing**: The `DAG` class and `parse_verilog_netlist` function are used to parse a Verilog netlist file (`c880.txt` in the example) into a Directed Acyclic Graph (DAG) representation. This DAG captures the circuit's gates, their types, inputs, outputs, and connectivity (fan-in/fan-out). It also identifies primary inputs (PIs) and primary outputs (POs).

2.  **Logical Effort Models**: Functions like `get_gate_parasitic_delay`, `get_gate_logical_effort`, and `get_gate_input_capacitance_factor` define the timing and capacitance characteristics of various gate types based on the Logical Effort methodology. These models are essential for accurately calculating gate delays.

3.  **Continuous Optimization (Geometric Programming - GP)**:
    * The script first solves a GP problem to find the minimum possible delay ($T_{\text{wall}}$) for the circuit without considering discrete sizes (`solve_gp_for_twall`). This establishes the theoretical lower bound on delay.
    * Then, it solves another GP problem to find the minimum area for a given timing constraint ($T_{\text{spec}}$, typically a ratio of $T_{\text{wall}}$) (`solve_gp_for_min_area`). This provides a set of continuous gate sizes that are optimized for area while meeting the timing specification.
    * The `setup_gp_parameters_and_constraints` function sets up the CVXPY problem formulation, defining gate sizes as variables and adding constraints for delay propagation, input capacitance limits, and gate size bounds. `solve_gp_problem` then uses a solver (e.g., CVXPY's SCS) to find the optimal values.

4.  **Iterative Discrete Gate Sizing**: This is the core of Phase 2 in this script, implemented by the `discrete_gate_sizing` function.
    * It takes the continuous sizes from the GP solution as a starting point.
    * It iteratively adjusts gate sizes (upsizing or downsizing) by one unit at a time to ensure timing constraints are met while trying to minimize area.
    * The process relies on `perform_sta` (Static Timing Analysis) and `calculate_slacks` to guide the adjustments, prioritizing gates on critical paths (negative slack) for upsizing and gates with excess slack for downsizing. This is a heuristic approach to find a feasible discrete solution.

5.  **Post-Optimization Verification**: The `verify_discrete_sizes_timing` function is used to finally check if the optimized discrete gate sizes meet the specified timing constraints. This ensures the final solution's validity.

## Branch and Bound for Optimal Discrete Sizing

For achieving optimal discrete gate sizing, especially for smaller circuits, the Branch and Bound (B&B) algorithm is a powerful exact optimization method. B&B systematically explores the solution space of discrete variables.

The core idea of B&B is:
1.  **Bounding**: At each node of the search tree, a continuous relaxation of the problem (e.g., a Geometric Program) is solved. This provides a lower bound on the optimal area for the current subproblem. If this lower bound is greater than the current best integer solution found so far, the branch can be pruned (fathomed).
2.  **Branching**: If the continuous solution contains fractional gate sizes, a variable (usually one that is furthest from an integer or on a critical path) is chosen for branching. Two new subproblems are created by adding constraints that force the chosen variable to be either less than or equal to its floor, or greater than or equal to its ceiling. This process continues until all variables are integer or the branch is pruned.
    ```python
    # Inside branch_and_bound_sizing function:
    # ...
    # Choose a critical fractional variable to branch on
    for i, node in enumerate(dag.nodes):
        if dag.out_degree[node] > 0 and (node in critical_path_nodes): # Only branch on gates, and prioritize critical path
            frac_part = abs(round(sizes[i]) - sizes[i])
            if frac_part > eps and frac_part > max_frac_val:
                max_frac_val = frac_part
                branch_var_idx = i # Select this critical fractional variable

    # If no critical fractional variable found, pick any variable with the largest fractional part
    if branch_var_idx is None:
        for i in range(Nvar):
            frac_part = abs(round(sizes[i]) - sizes[i])
            if frac_part > eps and round(sizes[i], 1) != 0 and frac_part > max_frac_val:
                max_frac_val = frac_part
                branch_var_idx = i

    if branch_var_idx is None:
        # No suitable fractional variable to branch on
        continue

    # Create two new branches (subproblems)
    floor_val = int(np.floor(sizes[branch_var_idx]))
    ceil_val = int(np.ceil(sizes[branch_var_idx]))

    # Branch 1: Gsize[branch_var_idx] <= floor_val
    constraints1 = current_constraints.copy()
    constraints1.append(Gsize[branch_var_idx] <= floor_val) # Add floor constraint
    stack.append((constraints1, current_depth + 1)) # Push to stack

    # Branch 2: Gsize[branch_var_idx] >= ceil_val
    constraints2 = current_constraints.copy()
    constraints2.append(Gsize[branch_var_idx] >= ceil_val) # Add ceil constraint
    stack.append((constraints2, current_depth + 1)) # Push to stack
    # ...
    ```
3.  **Feasibility Check**: After a continuous solution is found for a subproblem, its integer feasibility and timing validity are checked.
    ```python
    # Inside branch_and_bound_sizing function:
    # ...
    # Check for integer solution (all sizes within tolerance of integers)
    is_integer_solution = True
    for size_val in sizes:
        if abs(round(size_val) - size_val) > eps:
            is_integer_solution = False
            break

    if is_integer_solution:
        # Calculate discrete delay and area
        discrete_sizes_current = {dag.nodes[i]: round(sizes[i]) for i in range(Nvar)}
        delay_current_discrete, _ = calculate_circuit_delay_discrete(
            discrete_sizes_current, dag, p_params, cap_factors, DEFAULT_FIXED_OUTPUT_LOAD
        )
        area_current_discrete = sum(discrete_sizes_current.values())

        # If it's a feasible integer solution and better than the best found so far
        if delay_current_discrete <= T_spec and area_current_discrete < best_area_found:
            best_area_found = area_current_discrete
            best_sizes_found = discrete_sizes_current.copy()
            # print(f"Found new best integer solution: Area={best_area_found:.2f}, Delay={delay_current_discrete:.4f}")
            # If a new best integer solution is found, update the best_area_found,
            # which will be used to prune other branches in subsequent iterations.
    # ...
    ```
4.  **Optimal Solution Tracking**: The algorithm maintains the best feasible integer solution found so far.

In summary, it combines continuous optimization using Geometric Programming to establish benchmarks and obtain initial solutions, followed by an iterative, slack-driven heuristic to transform these continuous solutions into a practical discrete sizing realization that attempts to meet timing constraints with minimal area.