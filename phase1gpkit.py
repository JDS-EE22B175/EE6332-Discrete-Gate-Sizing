import re
import sys
from collections import defaultdict
import gpkit

# --- Constants ---
C_UNIT = 3.0
MAX_INPUT_CAP = 50.0
DEFAULT_PO_LOAD = 1000.0
MIN_SIZE = 1.0
MAX_SIZE = 64.0

class DAG:
    def __init__(self):
        self.gates = {}
        self.wireToGate = {}
        self.fanout = defaultdict(list)
        self.piFanout = defaultdict(list)
        self.primaryInputs = []
        self.primaryOutputs = []
        self.wireNodes = set()

    def add_gate(self, gate_type, inst, out_wire, in_wires):
        gate_type = {"inverter": "inv", "buffer": "buf"}.get(gate_type, gate_type)
        self.gates[inst] = {'type': gate_type, 'num_inputs': len(in_wires), 'output': out_wire, 'inputs': in_wires}
        self.wireNodes.update([out_wire] + in_wires)
        self.wireToGate[out_wire] = inst
        for inp in in_wires:
            if inp in self.wireToGate:
                src = self.wireToGate[inp]
                self.fanout[src].append(inst)
            elif inp in self.primaryInputs:
                self.piFanout[inp].append(inst)
            self.fanout[inp].append(inst)

def parse_verilog(filePath):
    circuitDag = DAG()
    try:
        with open(filePath, 'r') as file:
            content = file.read()
            
        # Extract inputs/outputs
        inputs = re.search(r'input\s+([^;]+);', content)
        if inputs:
            circuitDag.primaryInputs = [w.strip() for w in inputs.group(1).split(',')]
            
        outputs = re.search(r'output\s+([^;]+);', content)
        if outputs:
            circuitDag.primaryOutputs = [w.strip() for w in outputs.group(1).split(',')]

        # Extract gates - handles both "nand NAND2_1 (N10, N1, N3);" format
        gate_pattern = re.compile(r'\b(nand|nor|inv|buf)\s+(\w+)\s*\(([^)]+)\);', re.IGNORECASE)
        for match in gate_pattern.finditer(content):
            gate_type = match.group(1).lower()
            instance_name = match.group(2)
            ports = [p.strip() for p in match.group(3).split(',')]
            
            if len(ports) < 2:
                continue  # Skip invalid gates
                
            output_wire = ports[0]
            input_wires = ports[1:]
            
            # Handle 2-input gates explicitly
            if gate_type == 'nand' and len(input_wires) == 2:
                circuitDag.add_gate('nand2', instance_name, output_wire, input_wires)
            elif gate_type == 'nor' and len(input_wires) == 2:
                circuitDag.add_gate('nor2', instance_name, output_wire, input_wires)
            else:
                circuitDag.add_gate(gate_type, instance_name, output_wire, input_wires)

        return circuitDag if circuitDag.gates else None
        
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"Parsing error: {str(e)}")
        return None

def get_parasitic_delay(gate_type, num_inputs):
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf"]: return 1.0
    if gate_type in ["nand", "nor"]: return num_inputs * 1.0
    if gate_type in ["xor", "xnor"]: return 4.0
    return 1.0

def get_logical_effort(gate_type, num_inputs):
    gate_type = gate_type.lower()
    if gate_type in ["inv", "buf"]: return 1.0
    if gate_type == "nand": return (num_inputs + 2) / 3
    if gate_type == "nor": return (2 * num_inputs + 1) / 3
    if gate_type in ["xor", "xnor"]: return 4.0
    return 1.0

def optimize_dag(dag, fixed_load, min_delay=True, target_delay=None):
    sizes = {g: gpkit.Variable(f's_{g}', lower=MIN_SIZE, upper=MAX_SIZE) for g in dag.gates}
    arrivals = {w: gpkit.Variable(f'a_{w}') for w in dag.wireNodes if w not in dag.primaryInputs}
    t_max = gpkit.Variable('T_max')
    p_delays = {g: get_parasitic_delay(info['type'], info['num_inputs']) for g, info in dag.gates.items()}
    l_efforts = {g: get_logical_effort(info['type'], info['num_inputs']) for g, info in dag.gates.items()}
    constraints = []
    # Timing constraints
    for gate, info in dag.gates.items():
        out_wire = info['output']
        if out_wire not in arrivals: continue
        load_terms = []
        for fanout in dag.fanout.get(out_wire, []):
            if fanout in sizes:
                load_terms.append(l_efforts[fanout] * sizes[fanout])
        if out_wire in dag.primaryOutputs:
            load_terms.append(fixed_load)
        total_load = sum(load_terms) if load_terms else C_UNIT
        gate_delay = p_delays[gate] + total_load / sizes[gate]
        input_arrs = []
        for in_wire in info['inputs']:
            if in_wire in arrivals:
                input_arrs.append(arrivals[in_wire])
            elif in_wire in dag.primaryInputs:
                input_arrs.append(0)
        if input_arrs:
            for arr in input_arrs:
                constraints.append(arrivals[out_wire] >= arr + gate_delay)
        else:
            constraints.append(arrivals[out_wire] >= gate_delay)
    # Output timing
    for po in dag.primaryOutputs:
        if po in arrivals:
            constraints.append(arrivals[po] <= t_max)
    if target_delay:
        constraints.append(t_max <= target_delay)
    # Input capacitance constraints
    for pi in dag.primaryInputs:
        pi_terms = [l_efforts[g] * sizes[g] for g in dag.piFanout.get(pi, [])]
        if pi_terms:
            constraints.append(sum(pi_terms) <= MAX_INPUT_CAP)
    objective = t_max if min_delay else sum(sizes.values())
    model = gpkit.Model(objective, constraints)
    sol = model.solve(verbosity=0)
    size_vals = {k: v.value for k, v in sizes.items()}
    arrival_vals = {k: v.value for k, v in arrivals.items()}
    max_delay = sol["T_max"] if "T_max" in sol.variables else None
    return sol, size_vals, arrival_vals, max_delay

if __name__ == "__main__":
    file_path = input("Enter Verilog file path: ").strip()
    dag = parse_verilog(file_path)
    if not dag or not dag.gates:
        print("Error: Invalid netlist or no gates found")
        sys.exit(1)
    sol, sizes, arrivals, t_wall = optimize_dag(dag, DEFAULT_PO_LOAD)
    if sol and sol["cost"] < float("inf"):
        print(f"\nMinimum achievable delay: {t_wall:.2f} units")
        print("\nArea optimization at different delay targets:")
        print("Target | Area   | Achieved Delay")
        print("-------|--------|---------------")
        for ratio in [1.1, 1.3, 1.5, 2.0]:
            target = t_wall * ratio
            area_sol, _, _, delay = optimize_dag(
                dag, DEFAULT_PO_LOAD,
                min_delay=False, target_delay=target
            )
            if area_sol:
                print(f"{ratio:5.1f}x | {area_sol['cost']:6.1f} | {delay:6.2f}")
