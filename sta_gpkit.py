# sta_with_opentimer_parser.py

import sys
from collections import defaultdict
from gpkit import Variable, Model, settings

# import the OpenTimer Python bindings
from parser_verilog import VerilogParser    # [2]

settings.update({"solver": "mosek"})

# logical effort / parasitic tables
LOGICAL_EFFORT = {
    "INV":   1.0,
    "NAND2": 4/3, "NAND3": 5/3, "NAND4": 6/3,
    "NOR2":  5/3, "NOR3": 7/3,
}
PARASITIC = {
    "INV":   1.0,
    "NAND2": 2.0, "NAND3": 3.0, "NAND4": 4.0,
    "NOR2":  2.0, "NOR3": 3.0,
}

class Gate:
    def __init__(self, name, gtype, inputs, output):
        self.name, self.type = name, gtype
        self.inputs, self.output = inputs, output

def parse_verilog_netlist(fname):
    """
    Uses OpenTimer/Parser-Verilog to parse a structural Verilog netlist.
    Returns: (gates, PI_nets, PO_nets)
      gates:   list of Gate(name,type,inputs,output)
      PI_nets: set of primary-input net names
      PO_nets: set of primary-output net names
    """
    vp = VerilogParser()
    design = vp.parse_file(fname)             # [2]
    top = design.top_module                   # assume single top
    
    # collect PI/PO nets
    PI_nets = set(top.ports["input"])
    PO_nets = set(top.ports["output"])
    
    gates = []
    for inst in top.instances:
        # inst.module gives gate type, inst.name the instance name
        gtype = inst.module.upper()
        name  = inst.name
        
        # Parser-Verilog gives positional port list in inst.connections
        # first is output net, rest are inputs
        netlist = inst.connections
        output = netlist[0]
        inputs = netlist[1:]
        
        gates.append(Gate(name, gtype, inputs, output))
    return gates, PI_nets, PO_nets

def build_fanout(gates):
    driver = {g.output: g.name for g in gates}
    fanout = defaultdict(list)
    for g in gates:
        for net in g.inputs:
            if net in driver:
                fanout[driver[net]].append(g.name)
    return fanout

def find_paths(gates, PI_nets, PO_nets, fanout):
    gate_map = {g.name: g for g in gates}
    start    = {g.name for g in gates if set(g.inputs)&PI_nets}
    end      = {g.name for g in gates if g.output in PO_nets}
    paths = []
    def dfs(path):
        last = path[-1]
        if last in end:
            paths.append(path.copy())
            return
        for nxt in fanout[last]:
            if nxt not in path:
                path.append(nxt)
                dfs(path)
                path.pop()
    for s in start:
        dfs([s])
    return paths

def sta_gpkit(gates, PI_nets, PO_nets,
              output_load=10.0, min_sz=1.0, max_sz=64.0,
              Tspec=None):
    fanout = build_fanout(gates)
    paths  = find_paths(gates, PI_nets, PO_nets, fanout)
    if not paths:
        raise RuntimeError("No PI→PO paths found")

    N   = len(gates)
    idx = {g.name: i for i, g in enumerate(gates)}

    # GPKit variables
    x = Variable("x", N, "-", lower=min_sz, upper=max_sz)
    T = Variable("T", "-", lower=0)

    constraints = []
    # fix PI-driven gates to min_sz
    for g in gates:
        if set(g.inputs) & PI_nets:
            constraints += [x[idx[g.name]] == min_sz]

    # one constraint per path
    for path in paths:
        d = 0
        for i, gname in enumerate(path):
            g   = gates[idx[gname]]
            gi  = LOGICAL_EFFORT.get(g.type, 1.5)
            pi_ = PARASITIC.get(g.type, 2.0)
            Cin = x[idx[gname]]
            Cout = (x[idx[path[i+1]]] 
                    if i < len(path)-1 else output_load)
            d += gi*(Cout/Cin) + pi_
        constraints += [T >= d]

    # optional timing spec
    if Tspec is not None:
        constraints += [T <= Tspec]
        obj = sum(x)
    else:
        obj = T

    m = Model(obj, constraints)
    sol = m.solve(verbosity=1)

    Twall = sol("T")
    sizes = {g.name: sol(f"x[{idx[g.name]}]") for g in gates}
    area  = sum(sizes.values())
    return Twall, area, sizes

if __name__ == "__main__":
    if len(sys.argv) not in (2,3):
        print("Usage: python sta_with_opentimer_parser.py <netlist.v> [alpha]")
        sys.exit(1)

    netlist = sys.argv[1]
    alpha   = float(sys.argv[2]) if len(sys.argv)==3 else None

    gates, PI_nets, PO_nets = parse_verilog_netlist(netlist)

    # 1) compute Twall
    Twall, _, sizes = sta_gpkit(gates, PI_nets, PO_nets)
    print(f"\nTwall = {Twall:.3f}\n")

    # 2) if alpha given, compute min-area under Tspec
    if alpha:
        Tspec = alpha * Twall
        _, area, sizes = sta_gpkit(gates, PI_nets, PO_nets, Tspec=Tspec)
        print(f"Tspec = {alpha:.2f}·Twall = {Tspec:.3f}")
        print(f"Min total area = {area:.3f}\n")

    # 3) print gate sizes
    print("Gate sizes:")
    for name, sz in sorted(sizes.items()):
        print(f"  {name:<8} = {sz:.2f}")
