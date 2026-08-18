# -*- coding: utf-8 -*-
import re, sys, math
from collections import defaultdict
import cvxpy as cp

# --- Constants ---
FLOAT_TOLERANCE = 1e-6
PARASITIC_DELAY_INV = 1.0
C_UNIT_CAP = 3.0
MAX_INPUT_CAP_CONSTRAINT = 50.0
DEFAULT_FIXED_OUTPUT_LOAD_CAP = 1000.0
MIN_GATE_SIZE = 1.0
MAX_GATE_SIZE = 64.0

# -----------------------------------------------------------------------------
# DAG Representation & Verilog Parser
# -----------------------------------------------------------------------------
class Dag:
    def __init__(self):
        self.gates, self.wireToDrivingGateMap = {}, {}
        self.graph, self.reverseGraph = defaultdict(list), defaultdict(list)
        self.wireFanoutGatesMap = defaultdict(list)
        self.piFanoutGates = defaultdict(list)
        self.primaryInputs, self.primaryOutputs, self.wireNodes = [], [], set()

    def addGate(self, gateType, instanceName, outputWire, inputWires):
        gateType = "inv" if gateType == "inverter" else "buf" if gateType == "buffer" else gateType.lower()
        self.gates[instanceName] = {'type': gateType, 'numInputs': len(inputWires), 'output': outputWire, 'inputs': inputWires}
        self.wireNodes.update([outputWire] + inputWires)
        self.wireToDrivingGateMap[outputWire] = instanceName
        for inputWire in inputWires:
            if inputWire in self.wireToDrivingGateMap:
                srcGate = self.wireToDrivingGateMap[inputWire]
                self.graph[srcGate].append(instanceName); self.reverseGraph[instanceName].append(srcGate)
            elif inputWire in self.primaryInputs: self.piFanoutGates[inputWire].append(instanceName)
            self.wireFanoutGatesMap[inputWire].append(instanceName)

def parseVerilogNetlist(filePath):
    circuitDag = Dag()
    try:
        with open(filePath, 'r') as f: content = "".join(l.strip() for l in f if l.strip() and not l.strip().startswith('//'))
        inputs = re.search(r'input\s+(.*?);', content, re.DOTALL)
        if inputs: circuitDag.primaryInputs = [i.strip() for i in inputs.group(1).replace('\n','').split(',') if i.strip()]
        outputs = re.search(r'output\s+(.*?);', content, re.DOTALL)
        if outputs: circuitDag.primaryOutputs = [o.strip() for o in outputs.group(1).replace('\n','').split(',') if o.strip()]
        circuitDag.wireNodes.update(circuitDag.primaryInputs + circuitDag.primaryOutputs)
        wires = re.search(r'wire\s+(.*?);', content, re.DOTALL)
        if wires: circuitDag.wireNodes.update(w.strip() for w in wires.group(1).replace('\n','').split(',') if w.strip())

        gatePattern = re.compile(r'^(\w+)\s+(\w+)\s*\((.*?)\);', re.IGNORECASE | re.MULTILINE)
        for match in gatePattern.finditer(content):
            gType, instName, portsStr = match.groups()
            gType = gType.lower()
            if gType in ['module', 'input', 'output', 'wire', 'endmodule']: continue
            ports = [p.strip() for p in portsStr.replace('\n', '').split(',') if p.strip()]
            if not ports: continue
            outW, inWs = ports[0], ports[1:]
            if not inWs and gType in ['inv', 'buf', 'not', 'buffer']:
                 if len(ports) == 2: outW, inWs = ports[0], [ports[1]]
                 else: continue
            elif not inWs: continue
            circuitDag.addGate(gType, instName, outW, inWs)
        return circuitDag if circuitDag.gates else None
    except: return None

# -----------------------------------------------------------------------------
# Logical Effort Model
# -----------------------------------------------------------------------------
def getParasiticDelay(gType, nIn):
    gType = gType.lower()
    if gType in ["inv", "buf", "not", "buffer"]: return PARASITIC_DELAY_INV
    if gType in ["nand", "nor"]: return nIn * PARASITIC_DELAY_INV
    if gType in ["xor", "xnor"]: return 4.0 * PARASITIC_DELAY_INV
    if gType == "and": return (nIn + 1) * PARASITIC_DELAY_INV
    if gType == "or": return (nIn + 1) * PARASITIC_DELAY_INV
    return PARASITIC_DELAY_INV

def getLogicalEffort(gType, nIn):
    gType = gType.lower()
    if nIn <= 0: return 1.0
    if gType in ["inv", "buf", "not", "buffer"]: return 1.0
    if gType == "nand": return (nIn + 2.0) / 3.0
    if gType == "nor": return (2.0 * nIn + 1.0) / 3.0
    if gType in ["xor", "xnor"]: return 4.0
    if gType == "and": return (nIn + 2.0) / 3.0
    if gType == "or": return (2.0 * nIn + 1.0) / 3.0
    return 1.0

# -----------------------------------------------------------------------------
# Post-Optimization Analysis
# -----------------------------------------------------------------------------
def calculateGateDelay(gateName, sizes, dag, pMap, gMap, loadCap):
    if gateName not in sizes or gateName not in dag.gates: return 0.0
    info = dag.gates[gateName]; s = sizes.get(gateName); p = pMap.get(gateName)
    if s is None or p is None or s <= 0: return 0.0
    load = sum(gMap.get(fName, 0) * sizes.get(fName, 0) for fName in dag.wireFanoutGatesMap.get(info['output'], []))
    if info['output'] in dag.primaryOutputs: load += loadCap
    load = max(load, C_UNIT_CAP) # Use C_UNIT_CAP if load is effectively zero
    return p + load / s

def findTwallCriticalPath(dag, arrivalTimes, sizes, maxDelay, pMap, gMap, loadCap):
    path = []; critPO = next((po for po in dag.primaryOutputs if abs(arrivalTimes.get(po, -1) - maxDelay) < FLOAT_TOLERANCE), None)
    if not critPO: # Fallback if no PO matches
        maxAtWire = max(((w, at) for w, at in arrivalTimes.items() if w not in dag.primaryInputs), key=lambda item: item[1], default=(None, -1))[0]
        if maxAtWire and abs(arrivalTimes[maxAtWire] - maxDelay) < FLOAT_TOLERANCE * 10: critPO = maxAtWire
        else: return []
    currW = critPO; visited = set()
    while currW and currW not in dag.primaryInputs:
        driver = dag.wireToDrivingGateMap.get(currW)
        if not driver or driver in visited or driver not in dag.gates: return path[::-1] # Error or cycle
        visited.add(driver); path.append(driver); info = dag.gates[driver]; currAT = arrivalTimes.get(currW)
        if currAT is None: return path[::-1] # Error
        delay = calculateGateDelay(driver, sizes, dag, pMap, gMap, loadCap); nextW = None; maxInAT = -1.0
        for inW in info['inputs']:
            inAT = arrivalTimes.get(inW, 0.0) or 0.0
            if abs(currAT - (inAT + delay)) < FLOAT_TOLERANCE and inAT >= maxInAT - FLOAT_TOLERANCE:
                nextW, maxInAT = inW, inAT
        if not nextW: # Fallback if tolerance fails
            nextW = max(((w, arrivalTimes.get(w, 0.0) or 0.0) for w in info['inputs']), key=lambda item: item[1], default=(None, -1))[0]
        if not nextW: return path[::-1] # Error
        currW = nextW
    if currW in dag.primaryInputs: path.append(f"PI:{currW}")
    return path[::-1]

# -----------------------------------------------------------------------------
# GP Formulation & Solving
# -----------------------------------------------------------------------------
def setupAndSolveGP(dag, loadCap, isMinDelay, targetDelay=None):
    if not dag or not dag.gates: return "Setup Error", None, None, None, None, None
    sizesV = {n: cp.Variable(pos=True, name=f's_{n}') for n in dag.gates}
    arrivalTV = {w: cp.Variable(pos=True, name=f'a_{w}') for w in dag.wireNodes if w not in dag.primaryInputs}
    maxDelayV = cp.Variable(pos=True, name='Tmax'); constraints = []
    pMap, gMap = {}, {}
    for n, info in dag.gates.items(): pMap[n], gMap[n] = getParasiticDelay(info['type'], info['numInputs']), getLogicalEffort(info['type'], info['numInputs'])

    for name, info in dag.gates.items():
        outW = info['output']; sVar = sizesV.get(name)
        if not sVar or outW not in arrivalTV: continue
        load = sum(gMap[fName] * sizesV[fName] for fName in dag.wireFanoutGatesMap.get(outW, []) if fName in sizesV)
        if outW in dag.primaryOutputs: load += loadCap
        load = load if load else C_UNIT_CAP # Ensure load is not empty for cp.sum
        delay = pMap[name] + (1 / sVar) * load; outATV = arrivalTV[outW]
        inATVs = [arrivalTV[inW] for inW in info['inputs'] if inW in arrivalTV]
        hasPI = any(inW in dag.primaryInputs for inW in info['inputs'])
        if not inATVs: constraints.append(delay <= outATV)
        else:
            for inATV in inATVs: constraints.append(inATV + delay <= outATV)
            if hasPI: constraints.append(delay <= outATV)

    if not any(po in arrivalTV for po in dag.primaryOutputs): return "Setup Error: No timed POs", None, None, None, None, None
    for po in dag.primaryOutputs:
        if po in arrivalTV: constraints.append(arrivalTV[po] <= maxDelayV)
    if targetDelay: constraints.append(maxDelayV <= targetDelay)
    for sVar in sizesV.values(): constraints.extend([sVar >= MIN_GATE_SIZE, sVar <= MAX_GATE_SIZE])
    for pi in dag.primaryInputs:
        piLoad = sum(gMap[gName] * sizesV[gName] for gName in dag.piFanoutGates.get(pi, []) if gName in sizesV)
        if isinstance(piLoad, cp.Expression): constraints.append(piLoad <= MAX_INPUT_CAP_CONSTRAINT) # Check if sum is not just 0

    if not constraints: return "Setup Error: No constraints", None, None, None, None, None
    obj = cp.Minimize(maxDelayV if isMinDelay else cp.sum(list(sizesV.values())))
    prob = cp.Problem(obj, constraints); status = "Setup Error"; result = [None]*5 # delay, area, sizes, arrivalTs

    try:
        prob.solve(gp=True, solver=cp.SCS, verbose=False, max_iters=10000)
        status = prob.status
        if status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            delay = maxDelayV.value
            if delay is None or math.isnan(delay): status = "Invalid Delay"
            else:
                sizes = {n: v.value for n, v in sizesV.items()}
                if any(s is None or math.isnan(s) or s <= 0 for s in sizes.values()): status = "Invalid Sizes"
                else:
                    arrivalTs = {w: v.value for w, v in arrivalTV.items() if v.value is not None}
                    for pi in dag.primaryInputs: arrivalTs[pi] = 0.0
                    area = prob.value if not isMinDelay else None
                    result = [delay, area, sizes, arrivalTs]
    except Exception as e: status = f"Solver Error: {e}"
    return status, result[0], result[1], result[2], result[3], (pMap, gMap)

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    netlistFP = ""
    try:
        # netlistFP = "c17.v" # For testing
        if not netlistFP: netlistFP = input("Enter Verilog netlist file path: ")
    except EOFError: sys.exit("No input file provided.")

    print(f"--- Config: {netlistFP}, PO Load={DEFAULT_FIXED_OUTPUT_LOAD_CAP}, Max PI Cap={MAX_INPUT_CAP_CONSTRAINT}, Sizes=[{MIN_GATE_SIZE},{MAX_GATE_SIZE}] ---\n")
    dag = parseVerilogNetlist(netlistFP)

    if dag:
        print("--- Running Min Delay (T_wall) ---")
        status, tWall, _, sizesTWall, atsTWall, (pMap, gMap) = setupAndSolveGP(dag, DEFAULT_FIXED_OUTPUT_LOAD_CAP, isMinDelay=True)
        print(f"Status: {status}")

        if tWall and sizesTWall and atsTWall:
            print(f"===> Min Delay (T_wall): {tWall:.6f}")
            path = findTwallCriticalPath(dag, atsTWall, sizesTWall, tWall, pMap, gMap, DEFAULT_FIXED_OUTPUT_LOAD_CAP)
            if path:
                print("Critical Path: " + " -> ".join(path))
                print("Sizes on Path:", ", ".join(f"{g}: {sizesTWall[g]:.4f}" for g in path if not g.startswith("PI:")))
            else: print("Could not determine critical path.")
            print("-" * 20 + "\n")

            print("--- Running Min Area Optimizations ---")
            print("Ratio | T_spec   | Min Area | Achieved Delay | Status")
            print("------|----------|----------|----------------|---------------------")
            for ratio in [1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]:
                tSpec = tWall * ratio
                statusA, delayA, areaA, _, _, _ = setupAndSolveGP(dag, DEFAULT_FIXED_OUTPUT_LOAD_CAP, isMinDelay=False, targetDelay=tSpec)
                areaS = f"{areaA:.4f}" if areaA else "N/A"; delayS = f"{delayA:.6f}" if delayA else "N/A"
                print(f"{ratio:<5.2f} | {tSpec:<8.6f} | {areaS:<8} | {delayS:<14} | {statusA}")
        else: print("T_wall calculation failed or produced invalid results.")
    else: print("Netlist parsing failed or no gates found.")
    print("\nScript finished.")
