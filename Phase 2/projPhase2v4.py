# -*- coding: utf-8 -*-
"""

EE6332 Project: GP-based Gate Sizing & Discrete Sizing
Phases 1 & 2 Combined
(CVXPY + MOSEK + Discretization + Two-Phase Heuristic (Timing Closure & Area Recovery) + Branch & Bound)
MODIFIED TO USE GP FOR TIMING EVALUATION IN DISCRETE SIZING & TWO-PHASE HEURISTIC.

"""
import re
from collections import defaultdict, deque
import cvxpy as cp
import numpy as np
import math
import time
import sys
import os
import json

# --- Constants ---
# Tolerances
TOLERANCE = 1e-3 # Tolerance for floating point comparisons

# Logical Effort Parameters
P_INV = 1.0 # Parasitic delay of a unit inverter

# Technology / Constraint Parameters
C_unit = 1.0 # Reference capacitance unit (e.g., min inverter input cap)
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0 # Fixed load at each Primary Output (relative to C_unit)
MAX_INPUT_CAP = 50.0 # Max allowed capacitance driven by a PI (relative to C_unit)
MIN_GATE_SIZE = 1.0 # Minimum relative size for any gate
MAX_GATE_SIZE = 64.0 # Maximum relative size for any gate

# CVXPY Solver Selection
SOLVER = cp.MOSEK
SOLVER_VERBOSE = False # Set True for detailed solver logs

# CVXPY Canonicalization Backend Setting
CANON_BACKEND = cp.SCIPY_CANON_BACKEND

# -----------------------------------------------------------------------------
# Verilog Netlist Parser (DAG Class)
# -----------------------------------------------------------------------------
class DAG:
    """ Directed Acyclic Graph representation of the circuit netlist. """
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
        gate_type_lower = gate_type.lower()
        if gate_type_lower in ["inverter", "not"]: gate_type_lower = "inv"
        elif gate_type_lower == "buffer": gate_type_lower = "buf"

        num_inputs = len(inputs)
        self.gates[inst_name] = {
            'type': gate_type_lower, 'num_inputs': num_inputs,
            'output': output, 'inputs': inputs
        }

        self.wire_nodes.add(output)
        self.wire_nodes.update(inputs)
        self.wire_to_gate[output] = inst_name

        for inp_wire in inputs:
            self.wire_fanout_gates[inp_wire].append(inst_name)
            if inp_wire in self.wire_to_gate:
                source_gate_inst = self.wire_to_gate[inp_wire]
                self.graph[source_gate_inst].append(inst_name)
                self.reverse_graph[inst_name].append(source_gate_inst)
            elif inp_wire in self.primary_inputs:
                self.pi_fanout_gates[inp_wire].append(inst_name)

def parse_verilog_netlist(file_path):
    dag = DAG()
    with open(file_path, 'r') as file:
        lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]
    content = "\n".join(lines)
    module_match = re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL)
    if not module_match: print("Error: No module definition found."); return dag
    input_match = re.search(r'input\s+(.*?);', content, re.DOTALL)
    if input_match:
        dag.primary_inputs = [inp.strip() for inp in input_match.group(1).replace('\n', '').replace(' ', '').split(',') if inp.strip()]
        dag.wire_nodes.update(dag.primary_inputs)
    output_match = re.search(r'output\s+(.*?);', content, re.DOTALL)
    if output_match:
        dag.primary_outputs = [out.strip() for out in output_match.group(1).replace('\n', '').replace(' ', '').split(',') if out.strip()]
        dag.wire_nodes.update(dag.primary_outputs)
    wire_match = re.search(r'wire\s+(.*?);', content, re.DOTALL)
    if wire_match:
        dag.wire_nodes.update({w.strip() for w in wire_match.group(1).replace('\n', '').replace(' ', '').split(',') if w.strip()})
    gate_pattern = re.compile(r'^\s*(\w+)\s+(\w+)\s*\(\s*(.*?)\s*\);', re.IGNORECASE | re.MULTILINE)
    port_conn_pattern = re.compile(r'\.(\w+)\(([\w\[\]:]+)\)')
    for match in gate_pattern.finditer(content):
        gate_type, inst_name, ports_str = match.groups()
        gate_type = gate_type.lower()
        if gate_type in ['module', 'input', 'output', 'wire', 'endmodule']: continue
        ports_str = ports_str.replace('\n', '').strip()
        port_connections = port_conn_pattern.findall(ports_str)
        output_wire, input_wires = None, []
        if not port_connections: # Ordered ports
            ports_list = [p.strip() for p in ports_str.split(',') if p.strip()]
            if not ports_list: continue
            output_wire = ports_list[0]
            input_wires = ports_list[1:]
        else: # Named ports
            temp_inputs = {}
            for port_name, wire_name in port_connections:
                if port_name.upper() in ['O', 'Y', 'Q', 'Z']: output_wire = wire_name
                else: temp_inputs[port_name] = wire_name # Assume other named ports are inputs
            if not output_wire and port_connections: # Fallback if no typical output name found
                 print(f"Warning: No typical output port name for {gate_type} {inst_name}. Assuming first port is output: .{port_connections[0][0]}({port_connections[0][1]})")
                 output_wire = port_connections[0][1]

            input_wires = [wn for pn, wn in port_connections if wn != output_wire]
            # Special handling for inv/buf if named ports don't make sense
            if gate_type in ['inv', 'buf', 'inverter', 'buffer'] and len(input_wires) != 1:
                 if gate_type == 'inv': gate_type = 'inverter'
                 if gate_type == 'buf': gate_type = 'buffer'
                 if len(port_connections) == 2: # If two ports, one must be input, one output
                    p1_name, p1_wire = port_connections[0]
                    p2_name, p2_wire = port_connections[1]
                    if p1_name.upper() in ['O','Y','Q','Z'] and p2_name.upper() not in ['O','Y','Q','Z']:
                        output_wire, input_wires = p1_wire, [p2_wire]
                    elif p2_name.upper() in ['O','Y','Q','Z'] and p1_name.upper() not in ['O','Y','Q','Z']:
                        output_wire, input_wires = p2_wire, [p1_wire]
                    else: # Ambiguous for inv/buf, e.g. .A(x), .B(y)
                        print(f"Warning: Ambiguous ports for {gate_type} {inst_name}: {ports_str}. Using derived inputs: {input_wires}")
                        # Keep derived input_wires; if still not 1, it will be caught later or cause issues.
                 if len(input_wires) != 1:
                    print(f"Warning: {gate_type} {inst_name} still has {len(input_wires)} inputs after parse. Expected 1. Ports: {ports_str}. Skipping gate.")
                    continue
        if not output_wire: print(f"Warning: Could not determine output for {inst_name}. Skipping."); continue
        dag.add_gate(gate_type, inst_name, output_wire, input_wires)
    if not dag.gates: print("Warning: No gates parsed.")
    return dag

# -----------------------------------------------------------------------------
# Gate Delay and Capacitance Models
# -----------------------------------------------------------------------------
def get_gate_parasitic_delay(gt: str, ni: int) -> float:
    gt = gt.lower()
    if gt in ["inv","buf","inverter","buffer"]: return 1.0*P_INV
    if gt == "nand": return ni*P_INV
    if gt == "nor": return ni*P_INV
    if gt in ["xor","xnor"]: return 4.0*P_INV
    if gt == "and": return (ni+1)*P_INV
    if gt == "or": return (ni+1)*P_INV
    return 1.0*P_INV
def get_gate_logical_effort(gt: str, ni: int) -> float:
    gt = gt.lower()
    if ni<=0 and gt not in ["inv","buf","inverter","buffer"]: return 1.0
    if gt in ["inv","buf","inverter","buffer"]: return 1.0
    if gt == "nand": return (ni+2.0)/3.0
    if gt == "nor": return (2.0*ni+1.0)/3.0
    if gt in ["xor","xnor"]: return 4.0
    if gt == "and": return (ni+2.0)/3.0
    if gt == "or": return (2.0*ni+1.0)/3.0
    return 1.0
def get_gate_input_capacitance_factor(gt: str, ni: int) -> float: return get_gate_logical_effort(gt, ni)

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def calculate_gate_delay(gn, cs, dag, pp, cf, clfr): # Analytical gate delay for RTs and path tracing
    gi = dag.gates.get(gn);
    if not gi: return float('inf')
    sg=cs.get(gn); pg=pp.get(gn)
    if sg is None or pg is None or sg<=0: return float('inf')
    cl=0.0; og=gi['output']
    for fg_n in dag.wire_fanout_gates.get(og,[]):
        sf=cs.get(fg_n); gf=cf.get(fg_n)
        if sf is not None and gf is not None and sf>0: cl+=gf*sf
    if og in dag.primary_outputs: cl+=clfr
    if cl < TOLERANCE*C_unit: cl=C_unit
    return pg + cl/sg

def find_critical_path(dag, arrival_times, current_sizes, circuit_delay, p_params, cap_factors, C_load_fixed_rel):
    cp_gates = []; crit_po = None
    for po in dag.primary_outputs:
        if abs(arrival_times.get(po, -1) - circuit_delay) < TOLERANCE: crit_po = po; break
    if crit_po is None and dag.primary_outputs: # Fallback
        max_at = -1;
        for po in dag.primary_outputs:
            at = arrival_times.get(po, -1)
            if at > max_at: max_at = at; crit_po = po
        if crit_po is None and circuit_delay < TOLERANCE and any(po in dag.primary_inputs for po in dag.primary_outputs): # PI -> PO case
             for po in dag.primary_outputs:
                 if po in dag.primary_inputs: cp_gates.append(f"PI_PO:{po}"); return cp_gates
        if crit_po is None : return [] # No clear path start
    elif not dag.primary_outputs: return []
    curr_w = crit_po; visited = set(); max_len = len(dag.gates) + len(dag.primary_inputs)
    while curr_w not in dag.primary_inputs and len(cp_gates) < max_len:
        drv_g = dag.wire_to_gate.get(curr_w)
        if drv_g is None or drv_g in visited: break
        visited.add(drv_g); cp_gates.append(drv_g)
        g_info = dag.gates[drv_g]
        # Use analytical delay for tracing, consistent with RT calculation logic
        g_del = calculate_gate_delay(drv_g, current_sizes, dag, p_params, cap_factors, C_load_fixed_rel)
        curr_w_at = arrival_times.get(curr_w, 0.0)
        prev_w = None; max_prev_at = -float('inf')
        if not g_info['inputs']: break
        for iw in g_info['inputs']:
            prev_at = arrival_times.get(iw, 0.0)
            if abs((prev_at + g_del) - curr_w_at) < TOLERANCE*10: # Looser tolerance for path trace robustness
                if prev_at > max_prev_at: max_prev_at=prev_at; prev_w=iw
        if prev_w is None: # Fallback if no exact match
            for iw in g_info['inputs']:
                prev_at = arrival_times.get(iw, 0.0)
                if prev_at > max_prev_at: max_prev_at=prev_at; prev_w=iw
        curr_w = prev_w
    if curr_w in dag.primary_inputs: cp_gates.append(f"PI:{curr_w}")
    return cp_gates[::-1]

def discretize_sizes(cs, min_s, max_s):
    ds = {}
    if not cs: return {}
    for n, c_s in cs.items():
        ds[n] = max(min_s, min(max_s, round(c_s))) if c_s is not None and not math.isnan(c_s) and c_s > 0 else round(min_s)
    return ds

def topological_sort(dag):
    if not dag.gates: return []
    in_deg = {gn: 0 for gn in dag.gates}
    for u_gn in dag.gates:
        for v_gn in dag.graph.get(u_gn, []):
            if v_gn in in_deg: in_deg[v_gn] += 1
    q = deque([n for n, d in in_deg.items() if d == 0])
    srt_g = []
    while q:
        ug = q.popleft(); srt_g.append(ug)
        for vg_n in dag.graph.get(ug, []):
            if vg_n in in_deg:
                in_deg[vg_n] -= 1
                if in_deg[vg_n] == 0: q.append(vg_n)
    if len(srt_g) != len(dag.gates): print(f"Error: Topo sort incomplete ({len(srt_g)} vs {len(dag.gates)}). Cycle?"); return None
    return srt_g

def calculate_circuit_delay_discrete_STA(ds, dag, pp, cf, clfr): # STA for quick analysis
    if not ds or not dag.gates: return 0.0, {}
    srt_g = topological_sort(dag)
    if srt_g is None: return float('inf'), {pi: 0.0 for pi in dag.primary_inputs}
    ats_w = {pi: 0.0 for pi in dag.primary_inputs}
    for cg_n in srt_g:
        gi = dag.gates.get(cg_n);
        if not gi: continue
        s_cg=ds.get(cg_n); p_cg=pp.get(cg_n); ge_cg=cf.get(cg_n)
        if any(x is None or (isinstance(x,float) and x<=0) for x in [s_cg,p_cg,ge_cg]):
            ats_w[gi['output']] = float('inf'); continue
        Cfan=0.0; o_w=gi['output']
        for fg_n in dag.wire_fanout_gates.get(o_w,[]):
            sf=ds.get(fg_n); gf=cf.get(fg_n)
            if sf is not None and gf is not None and sf>0: Cfan+=gf*sf
        if o_w in dag.primary_outputs: Cfan+=clfr
        if Cfan<TOLERANCE*C_unit: Cfan=C_unit
        cg_del = p_cg + Cfan/s_cg # Simplified as ge_cg/C_in_factor_cg = 1 (since both are cap_factors[cg_n])
        max_iat=0.0
        for iw_n in gi['inputs']: max_iat = max(max_iat, ats_w.get(iw_n,0.0))
        ats_w[o_w] = max_iat + cg_del
    max_cd=0.0
    if not dag.primary_outputs and dag.gates: # Estimate if no POs
        g_ows = {dag.gates[g]['output'] for g in dag.gates}
        rel_ats = [v for k,v in ats_w.items() if k in g_ows and v is not None]
        if rel_ats: max_cd = max(rel_ats)
    for po_w in dag.primary_outputs:
        po_at = ats_w.get(po_w)
        if po_at is None: po_at = 0.0 if po_w in dag.primary_inputs else 0.0
        max_cd = max(max_cd, po_at)
    return max_cd, ats_w

# -----------------------------------------------------------------------------
# Phase 1: GP Formulation
# -----------------------------------------------------------------------------
def setup_gp_parameters_and_constraints(dag, clfr, Tsv=None, fgs_constr=None):
    if not dag or not dag.gates: return None,None,None,None,None,None,None
    gsv={n:cp.Variable(pos=True,name=f's_{n}') for n in dag.gates}
    atv={w:cp.Variable(pos=True,name=f'a_{w}') for w in dag.wire_nodes if w not in dag.primary_inputs}
    Tmdv=cp.Variable(pos=True,name='T_max')
    pp={n:get_gate_parasitic_delay(i['type'],i['num_inputs']) for n,i in dag.gates.items()}
    cf={n:get_gate_input_capacitance_factor(i['type'],i['num_inputs']) for n,i in dag.gates.items()}
    con=[]
    for gn,gi in dag.gates.items():
        sg=gsv[gn]; pg=pp[gn]; ow=gi['output']
        if ow not in atv: continue
        oatv=atv[ow]; lt=[]
        for fgn in dag.wire_fanout_gates.get(ow,[]):
            if fgn in gsv: lt.append(cf[fgn]*gsv[fgn])
        if ow in dag.primary_outputs: lt.append(clfr*C_unit)
        Cleffr = cp.sum(lt) if lt else C_unit
        gde = pg + Cleffr/sg
        for iw in gi['inputs']:
            if iw in dag.primary_inputs: con.append(0+gde<=oatv)
            elif iw in atv: con.append(atv[iw]+gde<=oatv)
    poc_add=False
    for pow in dag.primary_outputs:
        if pow in atv: con.append(atv[pow]<=Tmdv); poc_add=True
        elif pow in dag.primary_inputs: con.append(0<=Tmdv); poc_add=True
    if not poc_add and dag.primary_outputs: con.append(0<=Tmdv)
    if Tsv is not None: con.append(Tmdv<=Tsv)
    if fgs_constr:
        for n,s_v in fgs_constr.items():
            if n in gsv: con.append(gsv[n]==s_v)
    else:
        for sgv in gsv.values(): con.extend([sgv>=MIN_GATE_SIZE, sgv<=MAX_GATE_SIZE])
        for piw in dag.primary_inputs:
            pil=[];
            for gin in dag.pi_fanout_gates.get(piw,[]):
                if gin in gsv: pil.append(cf[gin]*gsv[gin])
            if pil: con.append(cp.sum(pil)<=MAX_INPUT_CAP*C_unit)
    if not con and dag.gates: return None,None,None,None,None,None,None
    return gsv,atv,Tmdv,con,pp,cf,SOLVER_VERBOSE

def solve_gp_problem(prob,gsv,atv,Tmdv,dag,tav=None,verb=False):
    ss_c,sat_c,fd_c,sa_c,st=None,None,None,None,"SolverErr"
    try:
        prob.solve(gp=True,solver=SOLVER,verbose=verb,canon_backend=CANON_BACKEND)
        st=prob.status
        if st in [cp.OPTIMAL,cp.OPTIMAL_INACCURATE]:
            fd_c=Tmdv.value
            if fd_c is None or math.isnan(fd_c): return f"{st}_InvDelay",None,None,None,None
            tmp_s={n:v.value for n,v in gsv.items()}
            # For fixed size eval, sizes should match inputs. Allow small tolerance.
            # For variable size, check bounds.
            is_fixed_eval = any(isinstance(c, cp.constraints.constraint.Equality) and c.args[0] in gsv.values() for c in prob.constraints if hasattr(c, 'args'))

            for s_val in tmp_s.values():
                if s_val is None or math.isnan(s_val):
                    st = f"{st}_InvSizes"; break
                if not is_fixed_eval: # Only check min/max for non-fixed size problems
                    if s_val < (MIN_GATE_SIZE - TOLERANCE*10) or s_val > (MAX_GATE_SIZE + TOLERANCE*10):
                         st = f"{st}_OutOfBoundsSizes"; break
            if "_InvSizes" in st or "_OutOfBoundsSizes" in st: # If any size is bad
                 # If we are in a fixed size evaluation and sizes are bad, it's a solver issue or impossible fixed sizes
                 # Return the original fixed sizes that were attempted.
                 ss_c = {n: v.value if v.value is not None and not math.isnan(v.value) else MIN_GATE_SIZE for n,v in gsv.items()} # Best effort
            else:
                ss_c = tmp_s

            sat_c={pi:0.0 for pi in dag.primary_inputs}
            for w,v in atv.items():
                val=v.value; sat_c[w]=(val if val is not None and not math.isnan(val) else float('inf'))
            if any(math.isinf(at) for at in sat_c.values()): st=f"{st}_InfATs"
            if tav is not None:
                sa_c=tav.value
                if sa_c is None or math.isnan(sa_c): sa_c = sum(s for s in ss_c.values() if s is not None and not math.isnan(s))
            return st,fd_c,sa_c,ss_c,sat_c
        return st,None,None,None,None
    except cp.error.SolverError as e: print(f"CVXPY SolverErr: {e}"); return "SolverErr",None,None,None,None
    except Exception as e: print(f"Unexpected CVXPY Err: {e}"); return "UnexpectedErr",None,None,None,None

def solve_gp_for_twall(dag,clfr,verb_s=False):
    print("\n--- P1: Solving for T_wall (Min Delay) ---")
    res=setup_gp_parameters_and_constraints(dag,clfr)
    if res is None or res[0] is None: return "SetupErr",None,None,None,None,None
    gsv,atv,Tmdv,con,pp,cf,_=res
    if not gsv: return "NoGates",0.0,{},{pi:0.0 for pi in dag.primary_inputs},pp,cf
    obj=cp.Minimize(Tmdv); prob=cp.Problem(obj,con)
    print(f"Solving T_wall: CVXPY/{str(SOLVER)} (Backend:{CANON_BACKEND})...")
    st,fd_c,_,ss_c,sat_c=solve_gp_problem(prob,gsv,atv,Tmdv,dag,verbose=verb_s)
    return st,fd_c,ss_c,sat_c,pp,cf

def solve_gp_for_min_area(dag,clfr,Tsv,verb_s=False):
    print(f"\n--- P1: Solving for Min Area (T_spec={Tsv:.4f}) ---")
    res=setup_gp_parameters_and_constraints(dag,clfr,T_spec_value=Tsv)
    if res is None or res[0] is None: return "SetupErr",None,None,None,None,None,None
    gsv,atv,Tmdv,con,pp,cf,_=res
    if not gsv: return "NoGates",0.0,0.0,{},{pi:0.0 for pi in dag.primary_inputs},pp,cf
    tav=cp.sum([sv for sv in gsv.values()])
    obj=cp.Minimize(tav); prob=cp.Problem(obj,con)
    print(f"Solving MinArea: CVXPY/{str(SOLVER)} (Backend:{CANON_BACKEND})...")
    st,fd_c,sa_c,ss_c,sat_c=solve_gp_problem(prob,gsv,atv,Tmdv,dag,total_area_var=tav,verbose=verb_s)
    if st in [cp.OPTIMAL,cp.OPTIMAL_INACCURATE] and fd_c is not None:
        if fd_c > Tsv*(1+TOLERANCE*10): st=f"{st}_TspecViolated"
    return st,sa_c,fd_c,ss_c,sat_c,pp,cf

# -----------------------------------------------------------------------------
# Phase 2: Discrete Sizing (GP-Timed Two-Phase Heuristic)
# -----------------------------------------------------------------------------
def evaluate_delay_gp_with_fixed_sizes(dag, clfr, cfs, verb_s=False): # cfs = current_fixed_sizes
    if not dag.gates or not cfs: return float('inf') if dag.gates else 0.0, {pi:0.0 for pi in dag.primary_inputs}
    res=setup_gp_parameters_and_constraints(dag,clfr,T_spec_value=None,fixed_gate_sizes_constraints=cfs)
    if res is None or res[0] is None: return float('inf'),{pi:0.0 for pi in dag.primary_inputs}
    gsv,atv,Tmdv,gp_con,_,_,_=res
    obj=cp.Minimize(Tmdv); prob=cp.Problem(obj,gp_con)
    st,fd,_,_,sa=solve_gp_problem(prob,gsv,atv,Tmdv,dag,verbose=verb_s)
    if st in [cp.OPTIMAL,cp.OPTIMAL_INACCURATE] and fd is not None: return fd,sa
    failed_ats={pi:0.0 for pi in dag.primary_inputs}
    for w in dag.wire_nodes:
        if w not in dag.primary_inputs: failed_ats[w]=float('inf')
    return float('inf'),failed_ats

def calculate_required_times(ats, cdt, dag, ds, pp, cf, clfr): # cdt = circuit_delay_target
    rts={};
    for pow in dag.primary_outputs: rts[pow]=cdt
    srt_g=topological_sort(dag)
    if srt_g is None: return {w:-float('inf') for w in dag.wire_nodes}
    for gn in reversed(srt_g):
        gi=dag.gates.get(gn);
        if not gi: continue
        ow=gi['output']
        rt_o=rts.get(ow,cdt if ow in dag.primary_outputs else float('inf'))
        g_del=calculate_gate_delay(gn,ds,dag,pp,cf,clfr) # Analytical for RTs
        if math.isinf(g_del):
            for iw in gi['inputs']: rts[iw]=-float('inf')
            continue
        rt_i=rt_o-g_del
        for iw in gi['inputs']: rts[iw]=min(rts.get(iw,float('inf')),rt_i)
    return rts

def calculate_slacks(ats,rts,dag):
    sl={f"PI:{piw}":rts.get(piw,float('inf'))-0.0 for piw in dag.primary_inputs}
    for gn,gi in dag.gates.items():
        ow=gi['output']; at=ats.get(ow); rt=rts.get(ow)
        sl[gn]=rt-at if at is not None and rt is not None and not math.isinf(at) and not math.isinf(rt) else -float('inf')
    return sl

def calculate_circuit_delay_slacks_and_ats_rts(ds,dag,pp,cf,clfr,Tt=None,v_gpe=False): # Tt=T_target, v_gpe=verbose_gp_eval
    cd,ats=evaluate_delay_gp_with_fixed_sizes(dag,clfr,ds,verb_s=v_gpe)
    if ats is None or math.isinf(cd):
        rts={w:(-float('inf') if w not in dag.primary_inputs else (Tt if Tt is not None else 0)) for w in dag.wire_nodes}
        sls={g:-float('inf') for g in dag.gates}; sls.update({f"PI:{pi}":-float('inf') for pi in dag.primary_inputs})
        if ats is None: ats={pi:0.0 for pi in dag.primary_inputs}
        for gn in dag.gates:
            ow=dag.gates[gn]['output']
            if ow not in ats or ats[ow] is None: ats[ow]=float('inf')
        return cd,sls,ats,rts
    eff_td_rt = Tt if Tt is not None else cd
    rts=calculate_required_times(ats,eff_td_rt,dag,ds,pp,cf,clfr)
    sls=calculate_slacks(ats,rts,dag)
    return cd,sls,ats,rts

def calculate_area(s_dict): return sum(s for s in s_dict.values() if s is not None and not math.isnan(s)) if s_dict else 0.0

def two_phase_discrete_sizing_heuristic(dag,pp,cf,clfr,ids,Tas,gsv,ttf=0.9,mit=7,mia=7,v_gpe=False): # ids=initial_discrete_sizes, Tas=T_actual_spec, gsv=gate_size_variants, ttf=tighter_tspec_factor, mit=max_iter_timing, mia=max_iter_area
    print(f"\n--- P2a: Timing Closure (T_tight={(Tas*ttf):.4f}, GP Timed) ---")
    Tt=Tas*ttf; cst=ids.copy(); satp=ids.copy() # cst=current_sizes_timing, satp=sizes_after_timing_phase
    dt,slt,_,_=calculate_circuit_delay_slacks_and_ats_rts(cst,dag,pp,cf,clfr,Tt,v_gpe)
    at=calculate_area(cst)
    print(f"Timing Start: Delay={dt:.4f}, Area={at:.2f} (Target T_tight={Tt:.4f})")
    bdtp=dt; sbdp=cst.copy() # bdtp=best_delay_timing_phase, sbdp=sizes_for_best_delay_timing_phase
    for it_t in range(mit):
        print(f"Timing Iter {it_t+1}/{mit}")
        mct=False; srt_gt=sorted(dag.gates.keys(),key=lambda g:(slt.get(g,float('inf')),g))
        for gn in srt_gt:
            os=cst[gn]; bcsg=os;cbdg=dt # os=original_size, bcsg=best_candidate_size_gate, cbdg=current_best_delay_gate_eval
            cand_v=sorted(gsv)
            for ns in cand_v:
                if ns==os: continue
                cst[gn]=ns
                ed,_,_,_=calculate_circuit_delay_slacks_and_ats_rts(cst,dag,pp,cf,clfr,Tt,v_gpe)
                cst[gn]=os # backtrack
                if math.isinf(ed): continue
                imp_t=False
                if cbdg>(Tt+TOLERANCE) or math.isinf(cbdg):
                    if ed<cbdg: imp_t=True
                elif ed<cbd_t: imp_t=True # Further improvement
                elif ed<=(Tt+TOLERANCE) and ed<=(cbdg+TOLERANCE): pass # No significant degradation
                if imp_t: bcsg=ns; cbdg=ed
            if bcsg!=os:
                cst[gn]=bcsg; mct=True
                dt,slt,_,_=calculate_circuit_delay_slacks_and_ats_rts(cst,dag,pp,cf,clfr,Tt,v_gpe)
                at=calculate_area(cst)
        if not math.isinf(dt) and dt<bdtp: bdtp=dt;sbdp=cst.copy();print(f"  TimingIt {it_t+1}: BestDelay {bdtp:.4f} (Area {at:.2f})")
        if not mct: print(f"Timing Phase converged iter {it_t+1}."); break
        if it_t==mit-1: print("Timing Phase max iters.")
    if not math.isinf(dt) and dt<=(Tt+TOLERANCE): satp=cst.copy();print(f"Timing End: Met T_tight. D={dt:.4f}, A={calculate_area(satp):.2f}")
    else: satp=sbdp.copy();print(f"Timing End: NOT Met T_tight. BestD={bdtp:.4f}, A={calculate_area(satp):.2f}")

    print(f"\n--- P2b: Area Recovery (T_actual={(Tas):.4f}, GP Timed) ---")
    csa=satp.copy(); # csa=current_sizes_area
    da,sla,_,_=calculate_circuit_delay_slacks_and_ats_rts(csa,dag,pp,cf,clfr,Tas,v_gpe)
    aa=calculate_area(csa);print(f"AreaRec Start: Delay={da:.4f}, Area={aa:.2f} (Target T_actual={Tas:.4f})")
    bmat=float('inf'); sbat=csa.copy() # bmat=best_area_meeting_actual_tspec, sbat=sizes_for_best_area_actual_tspec
    if not math.isinf(da) and da<=(Tas+TOLERANCE): bmat=aa
    for it_a in range(mia):
        print(f"AreaRec Iter {it_a+1}/{mia}")
        mca=False;srt_ga=sorted(dag.gates.keys(),key=lambda g:(-sla.get(g,-float('inf')),-csa.get(g,0))) # Largest, most slacky
        for gn in srt_ga:
            os=csa[gn];bcag=os;cbag=aa;crdg=da # bcag=best_cand_area_gate, cbag=curr_best_area_gate_eval, crdg=curr_ref_delay_gate_eval
            cand_v=sorted(gsv)
            for ns in cand_v:
                if ns>=os and ns!=min(gsv):continue # Only consider downsizing unless original is already min
                csa[gn]=ns
                ed,_,_,_=calculate_circuit_delay_slacks_and_ats_rts(csa,dag,pp,cf,clfr,Tas,v_gpe)
                ea=calculate_area(csa);csa[gn]=os # backtrack
                if math.isinf(ed):continue
                icba=False # is_cand_better_area
                if ed<=(Tas+TOLERANCE):
                    if ea<cbag: icba=True
                    elif abs(ea-cbag)<TOLERANCE and ed<crdg : icba=True
                if icba: bcag=ns;cbag=ea;crdg=ed
            if bcag!=os:
                csa[gn]=bcag;mca=True
                da,sla,_,_=calculate_circuit_delay_slacks_and_ats_rts(csa,dag,pp,cf,clfr,Tas,v_gpe)
                aa=calculate_area(csa)
        if not math.isinf(da) and da<=(Tas+TOLERANCE):
            if aa<bmat:bmat=aa;sbat=csa.copy();print(f"  AreaRecIt {it_a+1}: BestArea {bmat:.2f} (Delay {da:.4f})")
        if not mca:print(f"AreaRec converged iter {it_a+1}.");break
        if it_a==mia-1:print("AreaRec max iters.")
    fs=sbat.copy() # fs = final_sizes
    fdc,_,_,_=calculate_circuit_delay_slacks_and_ats_rts(fs,dag,pp,cf,clfr,Tas,v_gpe)
    fac=calculate_area(fs)
    if not math.isinf(fdc) and fdc<=(Tas+TOLERANCE):print(f"TwoPhaseEnd: Met T_actual. D={fdc:.4f}, A={fac:.2f}")
    else:
        print(f"TwoPhaseEnd: Warn - Final D={fdc:.4f} MAY NOT meet T_actual ({Tas:.4f}). A={fac:.2f}")
        dcat,_,_,_=calculate_circuit_delay_slacks_and_ats_rts(satp,dag,pp,cf,clfr,Tas,v_gpe) # delay_check_after_timing
        if not math.isinf(dcat) and dcat<=(Tas+TOLERANCE):
            if math.isinf(fdc) or fdc>(Tas+TOLERANCE) or calculate_area(satp)<fac:
                print("  Fallback to TimingPhaseEnd solution."); fs=satp.copy()
    return fs

def branch_and_bound_gate_sizing(dag,pp,cf,clfr,isz,Ts,gsv,tlim=1800,v_gpe_b=False): #isz=initial_sizes, Ts=T_spec, tlim=time_limit
    print(f"\n--- P2c: B&B (T_spec={Ts:.4f}, GP Timed, EXTREMELY SLOW) ---")
    st_t=time.time(); gno=topological_sort(dag)
    if not gno or len(gno)!=len(dag.gates): print("Err: Topo fail. Abort B&B."); return isz
    ng=len(gno);
    if ng==0 or not gsv: return {} if ng==0 else isz
    sgsv=sorted(gsv);mgs=sgsv[0];fgs=sgsv[-1] # mgs=min_gate_size, fgs=fastest_gate_size (largest)
    bs=None;mka=float('inf') # bs=best_solution, mka=min_known_area
    if isz and len(isz)==ng:
        idc,_,_,_=calculate_circuit_delay_slacks_and_ats_rts(isz,dag,pp,cf,clfr,Ts,v_gpe_b)
        if not math.isinf(idc) and idc<=(Ts+TOLERANCE):mka=calculate_area(isz);bs=isz.copy();print(f"B&B: Init sol good. A={mka:.2f},D={idc:.4f}")
        else:print(f"B&B: Init sol (D={idc:.4f}) bad vs T_spec ({Ts:.4f}).")
    stk=[(0,{})];ne=0 # stk=stack, ne=nodes_explored
    while stk:
        if time.time()-st_t > tlim: print(f"B&B: Time limit ({tlim}s) after {ne} nodes.");break
        ne+=1;
        if ne%50==0: print(f"B&B: {ne} nodes... BestArea: {mka if bs else 'inf'}") # Reduced B&B print freq
        ci,ca=stk.pop() # ci=current_idx, ca=current_assignment
        cpa=calculate_area(ca);ota=cpa+(ng-ci)*mgs # cpa=current_partial_area, ota=optimistic_total_area
        if ota>=mka:continue
        if ci<ng: # Timing Pruning
            osfd=ca.copy() # osfd=optimistic_sizes_for_delay
            for i in range(ci,ng):osfd[gno[i]]=fgs
            opd,_,_,_=calculate_circuit_delay_slacks_and_ats_rts(osfd,dag,pp,cf,clfr,Ts,v_gpe_b)
            if opd>(Ts+TOLERANCE):continue
        if ci==ng: # Leaf
            fd,_,_,_=calculate_circuit_delay_slacks_and_ats_rts(ca,dag,pp,cf,clfr,Ts,v_gpe_b)
            ara=cpa
            if not math.isinf(fd) and fd<=(Ts+TOLERANCE):
                if ara<mka:mka=ara;bs=ca.copy();print(f"B&B: New Best! A={mka:.2f},D={fd:.4f} (Nodes:{ne})")
            continue
        gta=gno[ci] # gta=gate_to_assign
        for sv in sgsv:
            na=ca.copy();na[gta]=sv;stk.append((ci+1,na))
    if bs:
        fdb,_,_,_=calculate_circuit_delay_slacks_and_ats_rts(bs,dag,pp,cf,clfr,Ts,v_gpe_b)
        print(f"B&B Final: Best A={mka:.2f},D={fdb:.4f}");return bs
    print("B&B: No sol found. Return init.");return isz

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    netlist_file = "ISCAS_Circuits/c17.txt" # Default
    if len(sys.argv) > 1: netlist_file = sys.argv[1]
    if not os.path.exists(netlist_file): print(f"Err: Netlist '{netlist_file}' not found."); sys.exit(1)
    
    print(f"Parsing Verilog netlist: {netlist_file}")
    dag = parse_verilog_netlist(netlist_file)
    if not dag.gates: print("No gates. Exiting."); sys.exit(1)
    print(f"Parsed {len(dag.gates)} gates, {len(dag.primary_inputs)} PIs, {len(dag.primary_outputs)} POs.")

    status_tw,t_wall_c,sizes_tw_c,ats_tw_c,p_p,cap_f=solve_gp_for_twall(dag,DEFAULT_FIXED_OUTPUT_LOAD,SOLVER_VERBOSE)
    if status_tw not in [cp.OPTIMAL,cp.OPTIMAL_INACCURATE] or t_wall_c is None: print(f"Err: T_wall fail. Status: {status_tw}. Exit."); sys.exit(1)
    print(f"GP T_wall (Cont): Status={status_tw}, Delay={t_wall_c:.4f}")
    sizes_tw_d=discretize_sizes(sizes_tw_c,MIN_GATE_SIZE,MAX_GATE_SIZE)
    delay_tw_d_STA,ats_tw_d_STA=calculate_circuit_delay_discrete_STA(sizes_tw_d,dag,p_p,cap_f,DEFAULT_FIXED_OUTPUT_LOAD)
    area_tw_d=calculate_area(sizes_tw_d)
    print(f"GP T_wall (Discrete, STA timed): Delay={delay_tw_d_STA:.4f}, Area={area_tw_d:.2f}")
    
    output_filename = os.path.join(os.path.dirname(netlist_file) if os.path.dirname(netlist_file) else ".", 
                                   os.path.basename(netlist_file).split('.')[0] + "_sizes_file.txt")
    try:
        with open(output_filename, "w") as f:
            f.write(f"Netlist: {netlist_file}\n")
            f.write("Continuous Sizes (T_wall):\n")
            f.write(json.dumps(sizes_tw_c, indent=4) if sizes_tw_c else "{}\n")
            f.write("\n\nDiscrete Sizes (T_wall):\n")
            f.write(json.dumps(sizes_tw_d, indent=4) if sizes_tw_d else "{}\n")
        print(f"T_wall sizes written to {output_filename}")
    except Exception as e: print(f"Error writing T_wall sizes: {e}")

    T_spec_factor=1.30; T_spec_gp_target=t_wall_c*T_spec_factor
    print(f"\nUsing T_spec_gp_target={T_spec_gp_target:.4f} (T_wall_c*{T_spec_factor}) for GP MinArea.")
    st_ma,area_ma_c,delay_ma_c,sizes_ma_c,ats_ma_c,_,_=solve_gp_for_min_area(dag,DEFAULT_FIXED_OUTPUT_LOAD,T_spec_gp_target,SOLVER_VERBOSE)
    
    initial_sizes_p2=sizes_tw_d.copy(); T_spec_p2_actual=T_spec_gp_target # Defaults
    if st_ma in [cp.OPTIMAL,cp.OPTIMAL_INACCURATE,"optimal_inaccurate_TspecViolated","optimal_TspecViolated"] and area_ma_c is not None:
        print(f"GP MinArea (Cont): Status={st_ma}, Area={area_ma_c:.2f}, Delay={delay_ma_c:.4f}")
        sizes_ma_d=discretize_sizes(sizes_ma_c,MIN_GATE_SIZE,MAX_GATE_SIZE)
        delay_ma_d_STA,ats_ma_d_STA=calculate_circuit_delay_discrete_STA(sizes_ma_d,dag,p_p,cap_f,DEFAULT_FIXED_OUTPUT_LOAD)
        area_ma_d=calculate_area(sizes_ma_d)
        print(f"GP MinArea (Discrete, STA timed): Area={area_ma_d:.2f}, Delay={delay_ma_d_STA:.4f}")
        initial_sizes_p2=sizes_ma_d.copy()
        if delay_ma_d_STA > T_spec_gp_target*(1+TOLERANCE*10):
            print(f"Warn: Discrete GP MinArea (STA Delay={delay_ma_d_STA:.4f}) violates T_spec_gp_target ({T_spec_gp_target:.4f}).")
            # T_spec_p2_actual = delay_ma_d_STA # Option: Adjust actual T_spec for Phase 2
    else: print(f"Warn: GP MinArea issue (Status:{st_ma}). Using T_wall discrete for Phase 2 init.")

    print("\n--- Starting Phase 2: Two-Phase Discrete Sizing (GP-Timed) ---")
    gsv_list=list(range(int(MIN_GATE_SIZE),int(MAX_GATE_SIZE)+1))
    if not p_p or not cap_f:print("Err: p_params/cap_factors missing. Exit.");sys.exit(1)
    
    delay_init_p2_gp,_,_,_=calculate_circuit_delay_slacks_and_ats_rts(initial_sizes_p2,dag,p_p,cap_f,DEFAULT_FIXED_OUTPUT_LOAD,T_spec_p2_actual,False)
    area_init_p2=calculate_area(initial_sizes_p2)
    print(f"Init Sol for P2 (GP Timed): Delay={delay_init_p2_gp:.4f}, Area={area_init_p2:.2f} (Actual T_spec Goal={T_spec_p2_actual:.4f})")

    sizes_2phase=two_phase_discrete_sizing_heuristic(dag,p_p,cap_f,DEFAULT_FIXED_OUTPUT_LOAD,initial_sizes_p2,T_spec_p2_actual,gsv_list,
                                                    tighter_tspec_factor=0.92, mit=5,mia=5,v_gpe=False) # mit, mia reduced
    delay_2phase_gp,_,ats_2phase_gp,_=calculate_circuit_delay_slacks_and_ats_rts(sizes_2phase,dag,p_p,cap_f,DEFAULT_FIXED_OUTPUT_LOAD,T_spec_p2_actual,False)
    area_2phase=calculate_area(sizes_2phase)
    print(f"Two-Phase Heuristic Result (GP Timed): Delay={delay_2phase_gp:.4f}, Area={area_2phase:.2f}")
    if math.isinf(delay_2phase_gp) or delay_2phase_gp>(T_spec_p2_actual+TOLERANCE): print(f"  (Actual T_spec {T_spec_p2_actual:.4f} NOT met)")
    else: print(f"  (Actual T_spec {T_spec_p2_actual:.4f} met)")

    run_bnb=False # Default B&B to False due to extreme slowness with GP timing
    if len(dag.gates)>5: print("\nSkipping B&B with GP timing: circuit too large (>5 gates).") # Further limit for GP-timed B&B
    elif not run_bnb : print("\nB&B with GP timing manually disabled (run_bnb=False).")
    if run_bnb and len(dag.gates)<=5:
        sizes_bnb=branch_and_bound_gate_sizing(dag,p_p,cap_f,DEFAULT_FIXED_OUTPUT_LOAD,sizes_2phase.copy(),T_spec_p2_actual,gsv_list,tlim=120,v_gpe_b=False) # Short B&B time
        delay_bnb_gp,_,ats_bnb_gp,_=calculate_circuit_delay_slacks_and_ats_rts(sizes_bnb,dag,p_p,cap_f,DEFAULT_FIXED_OUTPUT_LOAD,T_spec_p2_actual,False)
        area_bnb=calculate_area(sizes_bnb)
        print(f"B&B Result (GP Timed): Delay={delay_bnb_gp:.4f}, Area={area_bnb:.2f}")
        if math.isinf(delay_bnb_gp) or delay_bnb_gp>(T_spec_p2_actual+TOLERANCE):print(f"  (Actual T_spec {T_spec_p2_actual:.4f} NOT met)")
        else:print(f"  (Actual T_spec {T_spec_p2_actual:.4f} met)")

    print("\n--- Summary of Results (STA for P1 discrete, GP for P2 Heuristics) ---")
    print(f"GP T_wall (Discrete, STA):      Delay={delay_tw_d_STA:<7.4f}, Area={area_tw_d:<7.2f}")
    if 'area_ma_d' in locals(): print(f"GP MinArea (Discrete, STA, T_spec={T_spec_gp_target:.2f}): Delay={delay_ma_d_STA:<7.4f}, Area={area_ma_d:<7.2f}")
    else: print(f"GP MinArea (Discrete, STA, T_spec={T_spec_gp_target:.2f}): Not computed/applicable.")
    print(f"Two-Phase (GP Timed, T_spec={T_spec_p2_actual:.2f}): Delay={delay_2phase_gp:<7.4f}, Area={area_2phase:<7.2f}")
    if run_bnb and 'area_bnb' in locals() and len(dag.gates)<=5: print(f"B&B (GP Timed, T_spec={T_spec_p2_actual:.2f}): Delay={delay_bnb_gp:<7.4f}, Area={area_bnb:<7.2f}")
    print("\nScript finished.")

