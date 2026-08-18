import sys, re
from collections import defaultdict

#--------------- Paste your DAG + Verilog parser here ---------------
class DAG:
    def __init__(self):
        self.graph = defaultdict(list)
        self.reverse_graph = defaultdict(list)
        self.gates = {}           # inst_name -> {type, output, inputs}
        self.wire_to_gate = {}    # net -> inst_name
        self.primary_inputs = []  # filled by parser
        self.primary_outputs = []

    def add_gate(self, gate_type, inst_name, output, inputs):
        self.gates[inst_name] = {
            'type':   gate_type.upper(),
            'output': output,
            'inputs': inputs
        }
        self.wire_to_gate[output] = inst_name
        for inp in inputs:
            self.reverse_graph[inst_name].append(inp)
            if inp in self.wire_to_gate:
                src = self.wire_to_gate[inp]
                self.graph[src].append(inst_name)
        if inst_name not in self.graph:
            self.graph[inst_name] = []

def parse_verilog_netlist(file_path):
    """
    Parses a gate-level Verilog (.v) file into a DAG.
    Expects lines like:
      nand NAND2_1 (N10, N1, N3);
      inv INV1 (N5, N2);
    and explicit `input …;` / `output …;` declarations.
    """
    dag = DAG()
    with open(file_path) as f:
        text = f.read()
    # extract PI list
    m = re.search(r"input\s+([^;]+);", text, re.IGNORECASE)
    if m:
        dag.primary_inputs = [w.strip() for w in m.group(1).split(',')]
    # extract PO list
    m = re.search(r"output\s+([^;]+);", text, re.IGNORECASE)
    if m:
        dag.primary_outputs = [w.strip() for w in m.group(1).split(',')]

    # match gate instantiations
    gate_re = re.compile(
        r"\b(nand|nor|and|or|xor|xnor|not|buf|inv)\s+"  # gate type
        r"(\w+)\s*\(\s*([^\),]+)\s*,\s*([^\)]+)\);",      # inst name, first conn, rest
        re.IGNORECASE
    )
    for gt, inst, out, ins in gate_re.findall(text):
        # split ins on commas
        ins_list = [w.strip() for w in ins.split(',')]
        dag.add_gate(gt, inst, out.strip(), ins_list)
    return dag

def identify_primary_io(dag):
    # if parser saw explicit PI/PO, use them
    if dag.primary_inputs and dag.primary_outputs:
        return set(dag.primary_inputs), set(dag.primary_outputs)
    # else infer
    all_w = set()
    outs  = set()
    for info in dag.gates.values():
        all_w |= set(info['inputs'])
        all_w.add(info['output'])
        outs.add(info['output'])
    pi = all_w - outs
    used = set()
    for info in dag.gates.values():
        used |= set(info['inputs'])
    po = outs - used
    return pi, po

#--------------- GPKit sizing code ---------------
from gpkit import Variable, Model, settings, VectorVariable
settings.update({"solver": "mosek"})

# logical effort / parasitic tables
LOG_EFF = {
    'INV':1.0,'BUF':1.0,
    'NAND2':4/3,'NAND3':5/3,'NAND4':6/3,
    'NOR2':5/3,'NOR3':7/3,'NOR4':8/3,
    'AND2':1.0,'OR2':1.0,
    'XOR2':2.0,'XNOR2':2.0
}
PAR = {
    'INV':1,'BUF':1,
    'NAND2':2,'NAND3':3,'NAND4':4,
    'NOR2':2,'NOR3':3,'NOR4':4,
    'AND2':1,'OR2':1,
    'XOR2':3,'XNOR2':3
}

class Gate:
    def __init__(self, name, gtype, inputs, output):
        self.name, self.type = name, gtype
        self.inputs, self.output = inputs, output

def build_fanout(gates):
    driver = {g.output: g.name for g in gates}
    fanout = defaultdict(list)
    for g in gates:
        for n in g.inputs:
            if n in driver:
                fanout[driver[n]].append(g.name)
    return fanout

def find_paths(gates, pi_nets, po_nets, fanout):
    name2g = {g.name:g for g in gates}
    starts = {g.name for g in gates if set(g.inputs)&pi_nets}
    ends   = {g.name for g in gates if g.output in po_nets}
    paths = []
    def dfs(p):
        if p[-1] in ends:
            paths.append(p.copy()); return
        for nxt in fanout[p[-1]]:
            if nxt not in p:
                p.append(nxt); dfs(p); p.pop()
    for s in starts:
        dfs([s])
    return paths

def sta_gpkit(gates, pi_nets, po_nets, α=None,
              load=10.0, min_sz=1.0, max_sz=64.0):
    fanout = build_fanout(gates)
    paths  = find_paths(gates, pi_nets, po_nets, fanout)
    if not paths:
        raise RuntimeError("no PI→PO paths")
    N   = len(gates)
    idx = {g.name:i for i,g in enumerate(gates)}

    x = VectorVariable(N, "x", "-", lower=min_sz, upper=max_sz)
    T = Variable("T", "-", lower=0)
    cons = []
    # PI‐driven gates = min_sz
    for g in gates:
        if set(g.inputs)&pi_nets:
            cons += [x[idx[g.name]]==min_sz]
    # one constraint per path
    for p in paths:
        d = 0
        for i,gn in enumerate(p):
            g = gates[idx[gn]]
            gi = LOG_EFF.get(g.type,1.5)
            pi = PAR.get(g.type,2.0)
            Cin = x[idx[gn]]
            Cout= (x[idx[p[i+1]]] if i<len(p)-1 else load)
            d += gi*(Cout/Cin)+pi
        cons += [T>=d]
    if α is None:
        obj = T
    else:
        cons += [T<=α]  # here α is absolute Tspec
        obj = sum(x)
    m = Model(obj, cons)
    sol = m.solve(verbosity=1)
    Twall = sol("T")
    sizes = {g.name:sol(f"x[{idx[g.name]}]") for g in gates}
    area  = sum(sizes.values())
    return Twall, area, sizes

#--------------- Main ---------------
if __name__=="__main__":
    if len(sys.argv) not in (2,3):
        print("Usage: python sta_with_dag_parser.py <net.v> [alpha]")
        sys.exit(1)
    netfile = sys.argv[1]
    α = float(sys.argv[2]) if len(sys.argv)==3 else None

    dag = parse_verilog_netlist(netfile)
    pi, po = identify_primary_io(dag)

    # build Gate list
    gates = [ Gate(n,info['type'],info['inputs'],info['output'])
              for n,info in dag.gates.items() ]

    # 1) Twall
    Twall,_,_ = sta_gpkit(gates, pi, po)
    print(f"\nTwall = {Twall:.3f}\n")

    # 2) Tspec & area
    if α:
        Tspec = α*Twall
        _,area,sizes = sta_gpkit(gates, pi, po, Tspec)
        print(f"Tspec={α:.3f}·Twall={Tspec:.3f}")
        print(f"Min area = {area:.3f}\n")
    else:
        # no area run
        _,area,sizes = sta_gpkit(gates, pi, po, T0=Twall)
    # print sizes
    print("Gate sizes:")
    for nm,sz in sorted(sizes.items()):
        print(f"  {nm:<10} = {sz:.2f}")
