#!/usr/bin/env python3
import re
import sys
from collections import defaultdict
from gpkit import Variable, Model, settings

#---------------------------------------
# 1. GPKit → MOSEK settings
#---------------------------------------
settings.update({"solver": "mosek"})

#---------------------------------------
# 2. Logical‐effort and parasitic tables
#---------------------------------------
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

#---------------------------------------
# 3. Gate data class
#---------------------------------------
class Gate:
    def __init__(self, name, gtype, inputs, output):
        self.name   = name   # instance name
        self.type   = gtype  # e.g. "NAND2"
        self.inputs = inputs # list of net names
        self.output = output # net name

#---------------------------------------
# 4. Parse ISCAS-85 .bench file
#---------------------------------------
def parse_bench(fname):
    pi, po = set(), set()
    gates  = []
    with open(fname) as f:
        for L in f:
            L = L.strip()
            if not L or L.startswith("#"):
                continue
            # INPUT(x)
            m = re.match(r"INPUT\((\w+)\)", L)
            if m:
                pi.add(m.group(1)); continue
            # OUTPUT(x)
            m = re.match(r"OUTPUT\((\w+)\)", L)
            if m:
                po.add(m.group(1)); continue
            # y = GTYPE(a,b,...) 
            m = re.match(r"(\w+)\s*=\s*(\w+)\(([\w,]+)\)", L)
            if m:
                out, gtype, ins = m.group(1), m.group(2), m.group(3).split(",")
                # standardize gtype to uppercase
                gates.append(Gate(name=out, gtype=gtype.upper(),
                                  inputs=ins, output=out))
    return gates, pi, po

#---------------------------------------
# 5. Build gate→fanout adjacency
#---------------------------------------
def build_fanout(gates):
    driver = {g.output: g.name for g in gates}
    fanout = defaultdict(list)
    for g in gates:
        for net in g.inputs:
            if net in driver:
                fanout[driver[net]].append(g.name)
    return fanout

#---------------------------------------
# 6. Enumerate all PI→PO paths (DFS)
#---------------------------------------
def find_paths(gates, pi_nets, po_nets, fanout):
    gate_map  = {g.name: g for g in gates}
    start_gs  = {g.name for g in gates if set(g.inputs)&pi_nets}
    end_gs    = {g.name for g in gates if g.output in po_nets}
    paths = []
    def dfs(path):
        last = path[-1]
        if last in end_gs:
            paths.append(path.copy()); return
        for nxt in fanout[last]:
            if nxt not in path:
                path.append(nxt); dfs(path); path.pop()
    for s in start_gs:
        dfs([s])
    return paths

#---------------------------------------
# 7. GPKit model for Twall and Area
#---------------------------------------
def sta_gpkit(gates, pi_nets, po_nets,
              output_load=10.0, min_sz=1.0, max_sz=64.0,
              Tspec=None):
    # adjacency & paths
    fanout = build_fanout(gates)
    paths  = find_paths(gates, pi_nets, po_nets, fanout)
    if not paths:
        raise RuntimeError("No PI→PO paths found")

    # index gates
    N   = len(gates)
    idx = {g.name: i for i, g in enumerate(gates)}

    # GPKit vars
    x = Variable("x", N, "-", lower=min_sz, upper=max_sz)  # gate sizes
    T = Variable("T", "-", lower=0)                        # delay

    constraints = []
    # fix all gates driven by a PI net to min_sz
    for g in gates:
        if set(g.inputs) & pi_nets:
            constraints += [ x[idx[g.name]] == min_sz ]

    # one delay constraint per path
    for path in paths:
        d = 0
        for i, gname in enumerate(path):
            g    = gates[idx[gname]]
            gi   = LOGICAL_EFFORT[g.type]
            pi   = PARASITIC[g.type]
            Cin  = x[idx[gname]]
            Cout = ( x[idx[path[i+1]]] if i < len(path)-1 else output_load )
            d   += gi*(Cout/Cin) + pi
        constraints += [ T >= d ]

    # if Tspec is set, enforce T ≤ Tspec
    if Tspec is not None:
        constraints += [ T <= Tspec ]

    # choose objective
    obj = T if Tspec is None else sum(x)

    # solve
    m = Model(obj, constraints)
    sol = m.solve(verbosity=1)

    # extract results
    Twall = sol("T")
    sizes = {g.name: sol(f"x[{idx[g.name]}]") for g in gates}
    area  = sum(sizes.values())
    return Twall, area, sizes

#---------------------------------------
# 8. Main: parse args, run STA
#---------------------------------------
if __name__ == "__main__":
    if len(sys.argv) not in (2,3):
        print("Usage: sta_gpkit.py <benchfile> [alpha]")
        print("  alpha: Tspec = alpha·Twall  (omit to compute Twall only)")
        sys.exit(1)

    bench = sys.argv[1]
    alpha = float(sys.argv[2]) if len(sys.argv)==3 else None

    # parse bench
    gates, pi_nets, po_nets = parse_bench(bench)
    
    print(f"Gates : {gates}, {pi_nets}, {po_nets}")

    # 1) compute Twall
    Twall, _, sizes = sta_gpkit(gates, pi_nets, po_nets)
    print(f"\nMinimum delay Twall = {Twall:.3f}\n")

    # 2) if alpha given, compute min‐area under Tspec
    if alpha:
        Tspec = alpha * Twall
        _, area, sizes = sta_gpkit(gates, pi_nets, po_nets, Tspec=Tspec)
        print(f"Tspec = {alpha:.3f}·Twall = {Tspec:.3f}")
        print(f"Minimum total area = {area:.3f}\n")

    # 3) print gate sizes
    print("Gate sizes:")
    for name, sz in sorted(sizes.items()):
        print(f"  {name:<8} = {sz:.2f}")
