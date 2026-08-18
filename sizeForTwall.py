# -*- coding: utf-8 -*-
"""
EE6332 Project Phase 1: GP-based Gate Sizing (Twall Sizes & T values - Corrected & Reformatted)

Calculates the T_wall (minimum delay) solution using CVXPY with MOSEK.
Performs discretization (nearest integer rounding) on the T_wall solution.
Calculates the circuit delay resulting from the discretized T_wall sizes.
Saves the continuous T_wall, calculated discrete T, continuous/discrete gate sizes
for the T_wall solution to a separate text file for each circuit.
Removes Minimum Area calculations and Excel output.
Uses standard MIN_GATE_SIZE lower bound.

- Solves for T_wall (continuous).
- Performs Nearest Integer Rounding on T_wall sizes.
- Calculates T_discrete (delay with rounded sizes).
- Creates/overwrites a text file for each circuit containing T_wall, T_discrete, and gate sizes.
- Requires CVXPY and Mosek (installed/licensed).
"""

import re
from collections import defaultdict, deque
import cvxpy as cp
import numpy as np
import math
import sys
import os
# import traceback # Keep commented unless debugging unexpected errors

# --- Constants ---
TOLERANCE = 1e-3
P_INV = 1.0
C_unit = 1.0
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0
MAX_INPUT_CAP = 50.0
MIN_GATE_SIZE = 1.0 # Global minimum size for ALL gates
MAX_GATE_SIZE = 64.0
SOLVER = cp.MOSEK
SOLVER_VERBOSE = False
CANON_BACKEND = cp.SCIPY_CANON_BACKEND # Use SCIPY backend for potential speedup

# -----------------------------------------------------------------------------
# Verilog Netlist Parser (DAG Class)
# -----------------------------------------------------------------------------
class DAG:
    def __init__(self):
        self.graph = defaultdict(list)
        self.reverse_graph = defaultdict(list)
        self.gates = {}
        self.wire_to_gate = {}
        self.wire_fanout_gates = defaultdict(list)
        self.primary_inputs = []
        self.primary_outputs = []
        self.wire_nodes = set()
        self.pi_fanout_gates = defaultdict(list)

    def add_gate(self, gate_type, inst_name, output, inputs):
        gtl = gate_type.lower()
        num_inputs = len(inputs)
        if gtl in ["inverter", "not"]:
            gtl = "inv"
        elif gtl == "buffer":
            gtl = "buf"
        self.gates[inst_name] = {
            'type': gtl, 'num_inputs': num_inputs,
            'output': output, 'inputs': inputs
        }
        self.wire_nodes.add(output)
        self.wire_nodes.update(inputs)
        self.wire_to_gate[output] = inst_name
        for iw in inputs:
            self.wire_fanout_gates[iw].append(inst_name)
            if iw in self.wire_to_gate:
                src = self.wire_to_gate[iw]
                self.graph[src].append(inst_name)
                self.reverse_graph[inst_name].append(src)
            elif iw in self.primary_inputs:
                self.pi_fanout_gates[iw].append(inst_name)

def parse_verilog_netlist(file_path):
    dag = DAG()
    try:
        with open(file_path, 'r') as file:
            lines = [l.strip() for l in file if l.strip() and not l.startswith('//')]
            content = "\n".join(lines)
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return None
    im = re.search(r'input\s+(.*?);', content, re.DOTALL)
    if im:
        istr = im.group(1).replace('\n','').replace(' ','')
        dag.primary_inputs=[i.strip() for i in istr.split(',') if i.strip()]
        dag.wire_nodes.update(dag.primary_inputs)
    om = re.search(r'output\s+(.*?);', content, re.DOTALL)
    if om:
        ostr=om.group(1).replace('\n','').replace(' ','')
        dag.primary_outputs=[o.strip() for o in ostr.split(',') if o.strip()]
        dag.wire_nodes.update(dag.primary_outputs)
    wm = re.search(r'wire\s+(.*?);', content, re.DOTALL)
    if wm:
        wstr=wm.group(1).replace('\n','').replace(' ','')
        dw={w.strip() for w in wstr.split(',') if w.strip()}
        dag.wire_nodes.update(dw)
    gp = re.compile(r'^\s*(\w+)\s+(\w+)\s*\((.*?)\);', re.IGNORECASE | re.MULTILINE)
    for m in gp.finditer(content):
        gt=m.group(1).lower()
        inn=m.group(2)
        if gt in ['module','input','output','wire','endmodule']:
            continue
        ps=m.group(3).replace('\n','').strip()
        ports=[p.strip() for p in ps.split(',') if p.strip()]
        if not ports:
            continue
        ow=ports[0]
        iw=ports[1:]
        if gt in ['inv','buf','not','buffer']:
            if len(ports)==2:
                ow=ports[0]
                iw=[ports[1]]
            else:
                continue
        elif not iw:
            continue
        dag.add_gate(gt, inn, ow, iw)
    dag.wire_nodes.update(dag.primary_inputs)
    dag.wire_nodes.update(dag.primary_outputs)
    if not dag.gates:
        print(f"Warning: No gates parsed from {file_path}.")
    return dag

# -----------------------------------------------------------------------------
# Gate Delay and Capacitance Models
# -----------------------------------------------------------------------------
def get_gate_parasitic_delay(gt, ni):
    gt = gt.lower()
    if gt in ["inv", "buf", "not", "buffer"]: return 1.0 * P_INV
    elif gt == "nand": return ni * P_INV
    elif gt == "nor": return ni * P_INV
    elif gt in ["xor", "xnor"]: return 4.0 * P_INV
    elif gt == "and": return (ni + 1) * P_INV
    elif gt == "or": return (ni + 1) * P_INV
    else: return 1.0 * P_INV

def get_gate_logical_effort(gt, ni):
    gt = gt.lower()
    if ni <= 0: return 1.0
    if gt in ["inv", "buf", "not", "buffer"]: return 1.0
    elif gt == "nand": return (ni + 2.0) / 3.0
    elif gt == "nor": return (2.0 * ni + 1.0) / 3.0
    elif gt in ["xor", "xnor"]: return 4.0
    elif gt == "and": return ((ni + 2.0) / 3.0) * 1.0
    elif gt == "or": return ((2.0 * ni + 1.0) / 3.0) * 1.0
    else: return 1.0

def get_gate_input_capacitance_factor(gt, ni):
    return get_gate_logical_effort(gt, ni)

# -----------------------------------------------------------------------------
# Helper Functions for Post-Optimization Analysis
# -----------------------------------------------------------------------------
def calculate_gate_delay(gn, cs, dag, pp, cf, clfr):
    gi = dag.gates.get(gn)
    if not gi: return float('inf')
    ow = gi['output']
    sg = cs.get(gn)
    pg = pp.get(gn)
    if sg is None or pg is None or sg <= 0: return float('inf')
    cler = 0.0
    fns = dag.wire_fanout_gates.get(ow, [])
    for fn in fns:
        sf = cs.get(fn)
        gf = cf.get(fn)
        if sf is not None and gf is not None and sf > 0:
            cler += gf * sf
    if ow in dag.primary_outputs: cler += clfr
    if cler < TOLERANCE * C_unit: cler = C_unit
    gd = pg + cler / sg
    return gd

def find_critical_path_for_twall(dag, sats, ssizes, md, pp, cf, clfr):
    # Kept for potential analysis
    cp_gates = []
    cpo = None
    ccands = []
    if not sats: return []
    for pow in dag.primary_outputs:
        at = sats.get(pow)
        if at is not None and abs(at - md) < TOLERANCE * 10:
            ccands.append(pow)
    if not ccands:
        maf = -1.0; maw = None
        for w, at in sats.items():
            if at is not None and w not in dag.primary_inputs and at > maf:
                maf = at; maw = w
        if maw and abs(maf - md) < TOLERANCE * 100: cpo = maw
        else: return []
    else: cpo = ccands[0]
    cw = cpo; vg = set(); pd = 0; MPD = len(dag.gates) + len(dag.primary_inputs)
    while cw is not None and cw not in dag.primary_inputs and pd < MPD:
        pd += 1
        dg = dag.wire_to_gate.get(cw)
        if dg is None or dg in vg or dg not in dag.gates: return cp_gates[::-1]
        vg.add(dg); cp_gates.append(dg); gi = dag.gates[dg]
        cat = sats.get(cw)
        if cat is None: return cp_gates[::-1]
        try: gdelay = calculate_gate_delay(dg, ssizes, dag, pp, cf, clfr)
        except Exception as e: print(f"CP Error calc delay {dg}: {e}"); return cp_gates[::-1]
        if math.isinf(gdelay): return cp_gates[::-1]
        liw = None; miat = -1.0; fic = False
        for iw in gi['inputs']:
            iat = 0.0 if iw in dag.primary_inputs else (sats.get(iw, 0.0) or 0.0)
            if abs(cat - (iat + gdelay)) < TOLERANCE:
                if iat >= miat - TOLERANCE: liw = iw; miat = iat; fic = True
        if not fic:
            latf = -1.0; fiw = None
            for iw in gi['inputs']:
                iat = 0.0 if iw in dag.primary_inputs else (sats.get(iw) or 0.0)
                if iat > latf: latf = iat; fiw = iw
            if fiw: liw = fiw
            else: return cp_gates[::-1]
        cw = liw
    if cw in dag.primary_inputs: cp_gates.append(f"PI:{cw}")
    elif pd >= MPD: print("Warn: CP trace depth limit.")
    cp_gates.reverse()
    return cp_gates

# -----------------------------------------------------------------------------
# Discretization and Analysis Functions
# -----------------------------------------------------------------------------
def discretize_sizes(cs, min_s, max_s):
    ds = {}
    if not cs: return {}
    for n, con_s in cs.items():
        if con_s is None or math.isnan(con_s): ds[n] = min_s; continue
        rs = round(con_s); ds[n] = max(min_s, min(max_s, rs))
    return ds

def topological_sort(dag):
    ind = {n: 0 for n in dag.gates}
    for n in dag.gates: ind[n] = len([up for up in dag.reverse_graph.get(n, []) if up in dag.gates])
    q = deque([n for n, d in ind.items() if d == 0])
    sg = []
    while q:
        u = q.popleft(); sg.append(u)
        for v in dag.graph.get(u, []):
            if v in ind: ind[v] -= 1;
            if ind[v] == 0: q.append(v)
    if len(sg) != len(dag.gates): print("Warn: Cycle/disconnect in topo sort.")
    return sg

def calculate_circuit_delay_discrete(ds, dag, pp, cf, clfr):
    if not ds or not dag or not dag.gates: return 0.0, {}
    try:
        sgn = topological_sort(dag)
        if len(sgn) != len(dag.gates): print("Error: Topo sort incomplete."); return float('inf'), {}
    except Exception as e: print(f"Error: Topo sort:{e}"); return float('inf'), {}
    ats = {pi: 0.0 for pi in dag.primary_inputs}; mcd = 0.0
    for gn in sgn:
        gi = dag.gates.get(gn)
        if not gi: continue
        miat = 0.0
        for iw in gi['inputs']: miat = max(miat, ats.get(iw, 0.0))
        try:
            gdelay = calculate_gate_delay(gn, ds, dag, pp, cf, clfr)
            if math.isinf(gdelay): oat = float('inf'); mcd = float('inf'); ats[gi['output']] = oat; continue
            oat = miat + gdelay; ats[gi['output']] = oat
            if gi['output'] in dag.primary_outputs: mcd = max(mcd, oat)
        except Exception as e: print(f"Err calc discrete delay {gn}:{e}"); ats[gi['output']] = float('inf'); mcd = float('inf'); continue
    for pow in dag.primary_outputs:
        if pow not in ats:
            if pow in dag.primary_inputs: mcd = max(mcd, 0.0)
            else: print(f"Warn: PO {pow} no AT."); mcd = max(mcd, 0.0)
        else: mcd = max(mcd, ats[pow])
    if math.isinf(mcd): print("Warn: Discrete delay infinite.")
    return mcd, ats

# -----------------------------------------------------------------------------
# GP Formulation Functions
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, clfr, tsv=None):
    if not dag or not dag.gates: return None
    gs = {n: cp.Variable(pos=True, name=f's_{n}') for n in dag.gates}
    av = {w: cp.Variable(pos=True, name=f'a_{w}') for w in dag.wire_nodes if w not in dag.primary_inputs}
    tmax = cp.Variable(pos=True, name='T_max')
    pp = {}; cf = {}
    for n, i in dag.gates.items():
        pp[n] = get_gate_parasitic_delay(i['type'], i['num_inputs'])
        cf[n] = get_gate_input_capacitance_factor(i['type'], i['num_inputs'])
    cons = []
    # 1. Arrival Time Propagation
    for gn, gi in dag.gates.items():
        ow = gi['output']
        if ow not in av: continue
        sg = gs[gn]; pg = pp[gn]; oav = av[ow]
        lts = []
        fns = dag.wire_fanout_gates.get(ow, [])
        for fn in fns:
            if fn in gs: sf = gs[fn]; gf = cf.get(fn);
            if gf is not None: lts.append(gf * sf)
        if ow in dag.primary_outputs: lts.append(clfr)
        cler = cp.sum(lts) if lts else C_unit
        gdelay = pg + cler / sg
        hpi = False; ial = []
        for iw in gi['inputs']:
            if iw in dag.primary_inputs: hpi = True
            elif iw in av: ial.append(av[iw])
        if not ial: cons.append(0 + gdelay <= oav)
        else:
             for ati in ial: cons.append(ati + gdelay <= oav)
             if hpi: cons.append(0 + gdelay <= oav)
    # 2. Circuit Delay Capture
    pa = False
    for po in dag.primary_outputs:
        if po in av: cons.append(av[po] <= tmax); pa = True
    if not pa and dag.primary_outputs: print("Warn: No POs driven.")
    # 3. Tspec Constraint (not used for Twall)
    if tsv is not None and pa: cons.append(tmax <= tsv)
    # 4. Gate Size Limits (Standard)
    for s in gs.values(): cons.append(s >= MIN_GATE_SIZE); cons.append(s <= MAX_GATE_SIZE)
    # 5. Max Input Capacitance
    for pi in dag.primary_inputs:
        pls = []; gdr = dag.pi_fanout_gates.get(pi, [])
        for gn in gdr:
            if gn in gs: si = gs[gn]; gi = cf.get(gn);
            if gi is not None: pls.append(si * gi)
        if pls: tpc = cp.sum(pls); cons.append(tpc <= MAX_INPUT_CAP)
    if not cons: print("Warn: No constraints generated."); return None
    return gs, av, tmax, cons, pp, cf

# -----------------------------------------------------------------------------
# Solver Function
# -----------------------------------------------------------------------------
def solve_gp_problem(prob, gs, av, tmax, dag, tav=None, verb=False):
    ss = None; sa = None; fd = None; soa = None; stat = "Solver Error"
    try:
        prob.solve(gp=True, solver=SOLVER, verbose=verb, canon_backend=CANON_BACKEND)
        stat = prob.status
        if stat in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            fd = tmax.value
            if fd is None or math.isnan(fd): stat = f"{stat}_INVALID_DELAY"; return stat, None, None, None, None
            ts = {n: v.value for n, v in gs.items()}
            if any(s is None or math.isnan(s) or s <= 0 for s in ts.values()): stat = f"{stat}_INVALID_SIZES"; ss = ts
            else: ss = ts
            sar = {w: v.value for w, v in av.items()}
            sa = {w: (val if val is not None and not math.isnan(val) else 0.0) for w, val in sar.items()}
            for pi in dag.primary_inputs: sa[pi] = 0.0
            if any(at is None or math.isnan(at) for w, at in sa.items() if w not in dag.primary_inputs): stat = f"{stat}_NAN_ATS"
            # Return None for area (soa)
            return stat, fd, None, ss, sa
        else: print(f"Opt failed: {stat}"); return stat, None, None, None, None
    except cp.error.SolverError as e: print(f"CVXPY Solver Error: {e}"); return "SolverError", None, None, None, None
    except Exception as e: print(f"Unexpected solve error: {e}"); return "Unexpected Solve Error", None, None, None, None

# -----------------------------------------------------------------------------
# GP Solving Wrappers - Only T_wall
# -----------------------------------------------------------------------------
def solve_gp_for_twall(dag, clfr, verb=False):
    sr = setup_gp_parameters_and_constraints(dag, clfr)
    if sr is None: return "Setup Error", None, None, None, None, None
    gs, av, tmax, cons, pp, cf = sr
    obj = cp.Minimize(tmax)
    prob = cp.Problem(obj, cons)
    print(f"Solving T_wall using CVXPY/{str(SOLVER)} (Backend: {CANON_BACKEND})...")
    stat, fd, _, ss, sa = solve_gp_problem(prob, gs, av, tmax, dag, verb=verb)
    return stat, fd, ss, sa, pp, cf

# -----------------------------------------------------------------------------
# Text File Output Helper Function - Modified to include T_wall
# -----------------------------------------------------------------------------
def save_sizes_to_file(file_handle, label, cont_sizes, disc_sizes,
                       cont_twall=None, discrete_delay=None): # Added cont_twall
    """ Writes T values and sizes to an open text file handle. """
    if not cont_sizes:
        print(f"Warning: No continuous sizes for label '{label}', skipping save.")
        return
    try:
        file_handle.write(f"--- {label} Results ---\n")

        # Write Continuous T_wall value
        if cont_twall is not None and not math.isnan(cont_twall):
             file_handle.write(f"Continuous Delay (T_wall)       : {cont_twall:.6f}\n")
        else:
             file_handle.write(f"Continuous Delay (T_wall)       : N/A\n")

        # Write Discrete Delay value
        if discrete_delay is not None and not math.isnan(discrete_delay):
             file_handle.write(f"Calculated Discrete Delay (T_discrete): {discrete_delay:.6f}\n")
        else:
             file_handle.write(f"Calculated Discrete Delay (T_discrete): N/A\n")

        file_handle.write("\n") # Blank line before sizes

        # Write sizes header and data
        file_handle.write(f"{'Gate':<15} {'Continuous':<15} {'Discrete':<10}\n")
        file_handle.write("-" * 42 + "\n")
        disc_sizes = disc_sizes if disc_sizes is not None else {}
        for gate_name in sorted(cont_sizes.keys()):
            cont_val = cont_sizes.get(gate_name)
            disc_val = disc_sizes.get(gate_name)
            cont_str = f"{cont_val:.4f}" if cont_val is not None else "N/A"
            disc_str = f"{int(disc_val)}" if disc_val is not None else "N/A"
            file_handle.write(f"{gate_name:<15} {cont_str:<15} {disc_str:<10}\n")
        file_handle.write("\n")
    except Exception as e:
        print(f"Error writing results for '{label}' to text file: {e}")

# -----------------------------------------------------------------------------
# Main Execution Logic - Simplified for T_wall sizes & T values only
# -----------------------------------------------------------------------------
if __name__ == "__main__":

    # Get List of Netlist Files
    if len(sys.argv) > 1:
        nfs = sys.argv[1:]
    else:
        try:
            fls = input("Enter comma-separated Verilog paths: ")
            nfs = [f.strip() for f in fls.split(',') if f.strip()]
        except EOFError:
            print("\nNo input. Exiting.")
            sys.exit(1)
    if not nfs:
        print("No netlist files specified. Exiting.")
        sys.exit(1)

    # Config
    clfr = DEFAULT_FIXED_OUTPUT_LOAD
    micr = MAX_INPUT_CAP
    print(f"\n--- Config ---")
    print(f"Circuits: {', '.join(nfs)}")
    print(f"PO Load (relative): {clfr:.1f}")
    print(f"PI Max Cap (relative): {micr:.1f}")
    print(f"Size Range: [{MIN_GATE_SIZE:.1f}, {MAX_GATE_SIZE:.1f}]")
    print(f"Solver: CVXPY/{str(SOLVER)}")
    print(f"Backend: {CANON_BACKEND}")
    print(f"-----------------\n")

    # Loop Through Each Netlist File
    for nf in nfs:
        print(f"\n\n===== Processing Circuit: {nf} =====")
        cn = os.path.splitext(os.path.basename(nf))[0]
        out_text = f"GateSizes/{cn}_twall_results.txt" # Updated filename
        print(f"Output Text File: {out_text}")

        # Parsing
        print(f"Parsing {nf}...")
        cd = parse_verilog_netlist(nf)
        if not (cd and cd.gates):
            print(f"Parsing failed or no gates found for {cn}. Skipping.")
            continue
        print(f"Parsed {len(cd.gates)} gates.")

        # Open Text File
        try:
            with open(out_text, 'w') as textfile:

                # T_wall Solve
                print(f"\n--- Running T_wall Optimization for {cn} ---")
                st, tw, szt, atst, ppt, cft = solve_gp_for_twall(cd, clfr, verb=SOLVER_VERBOSE)
                istwvalid = (
                    st not in ["Setup Error", "SolverError", "Unexpected Solve Error"] and
                    tw is not None and szt is not None and
                    ppt is not None and cft is not None
                )

                if istwvalid:
                    print(f"Continuous Optimization Status: {st}")
                    print(f"===> Continuous T_wall: {tw:.6f}\n")

                    # Discretization (T_wall)
                    print("--- Discretization for T_wall ---")
                    dszt = discretize_sizes(szt, MIN_GATE_SIZE, MAX_GATE_SIZE)

                    # Calculate discrete delay
                    ddtw, _ = calculate_circuit_delay_discrete(dszt, cd, ppt, cft, clfr)
                    print(f"  Calculated Discrete Delay (T_discrete): {ddtw:.6f}")

                    # Save T_wall, T_discrete, and sizes to Text File
                    # Pass the continuous T_wall (tw) and discrete delay (ddtw)
                    save_sizes_to_file(textfile, f"{cn} Twall", szt, dszt,
                                       cont_twall=tw, discrete_delay=ddtw)
                    print(f"  T_wall results saved to {out_text}")
                    print("-" * 30 + "\n")

                else: # T_wall optimization failed
                    print(f"\nT_wall optimization failed for {cn} (Status: {st}). No results saved.")
                    textfile.write(f"T_wall optimization failed for {cn}.\nStatus: {st}\n")

        except IOError as e:
             print(f"\nError opening or writing text file '{out_text}': {e}")
        except Exception as e:
             print(f"\nUnexpected error during text file operations for {cn}: {e}")
             # traceback.print_exc()

    # End loop
    print(f"\n\n===== Finished processing all circuits. =====")
    print("\nScript finished.")
