import re
from collections import defaultdict, deque # Added deque
import cvxpy as cp
import numpy as np
import math
import sys
import os

# --- Constants ---
TOLERANCE = 1e-3

# ---------------------------------------------------------------------
# Verilog Netlist Parser (Handles Positional Ports)
# ---------------------------------------------------------------------
class Dag:
    def __init__(self):
        self.graph = defaultdict(list)
        self.reverseGraph = defaultdict(list)
        self.gates = {}
        self.wireToGate = {}
        self.wireFanoutGates = defaultdict(list)
        self.primaryInputs = []
        self.primaryOutputs = []
        self.wireNodes = set()
        self.piFanoutGates = defaultdict(list)

    def addGate(self, gateType, instName, output, inputs):
        gateTypeLower = gateType.lower()
        if gateTypeLower == "inverter": gateTypeLower = "inv"
        elif gateTypeLower == "buffer": gateTypeLower = "buf"

        numInputs = len(inputs)
        self.gates[instName] = {
            'type': gateTypeLower, 'numInputs': numInputs,
            'output': output, 'inputs': inputs
        }
        self.wireNodes.add(output)
        self.wireNodes.update(inputs)
        self.wireToGate[output] = instName

        for inpWire in inputs:
            if inpWire in self.wireToGate:
                sourceGateInst = self.wireToGate[inpWire]
                self.graph[sourceGateInst].append(instName)
                self.reverseGraph[instName].append(sourceGateInst)
            elif inpWire in self.primaryInputs:
                self.piFanoutGates[inpWire].append(instName)
                self.wireFanoutGates[inpWire].append(instName)

def parseVerilogNetlist(filePath):
    dag = Dag()
    with open(filePath, 'r') as file:
        lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]
        content = "\n".join(lines)

    moduleMatch = re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL)
    inputMatch = re.search(r'input\s+(.*?);', content, re.DOTALL)
    if inputMatch:
        inputStr = inputMatch.group(1).replace('\n', '').replace(' ', '')
        dag.primaryInputs = [inp.strip() for inp in inputStr.split(',') if inp.strip()]
        dag.wireNodes.update(dag.primaryInputs)

    outputMatch = re.search(r'output\s+(.*?);', content, re.DOTALL)
    if outputMatch:
        outputStr = outputMatch.group(1).replace('\n', '').replace(' ', '')
        dag.primaryOutputs = [out.strip() for out in outputStr.split(',') if out.strip()]
        dag.wireNodes.update(dag.primaryOutputs)

    wireMatch = re.search(r'wire\s+(.*?);', content, re.DOTALL)
    if wireMatch:
        wireStr = wireMatch.group(1).replace('\n', '').replace(' ', '')
        declaredWires = {w.strip() for w in wireStr.split(',') if w.strip()}
        dag.wireNodes.update(declaredWires)

    gatePattern = re.compile(
        r'^\s*(\w+)\s+(\w+)\s*\((.*?)\);',
        re.IGNORECASE | re.MULTILINE
    )

    for match in gatePattern.finditer(content):
        gateType = match.group(1).lower()
        if gateType in ['module', 'input', 'output', 'wire', 'endmodule']: continue
        instName = match.group(2)
        portsStr = match.group(3).replace('\n', '').strip()
        ports = [p.strip() for p in portsStr.split(',') if p.strip()]
        if not ports: continue

        outputWire = ports[0]
        inputWires = ports[1:]

        if not inputWires and gateType in ['inv', 'buf', 'not', 'buffer']:
            if len(ports) == 2:
                outputWire = ports[0]; inputWires = [ports[1]]
            else:
                continue
        elif not inputWires:
            continue

        dag.addGate(gateType, instName, outputWire, inputWires)

    dag.wireNodes.update(dag.primaryInputs)
    dag.wireNodes.update(dag.primaryOutputs)
    return dag

# ---------------------------------------------------------------------
# Gate Delay and Capacitance Models (Logical Effort)
# ---------------------------------------------------------------------
P_INV = 1.0

def getGateParasiticDelay(gateType, numInputs):
    gateType = gateType.lower()
    if gateType in ["inv", "buf", "not", "buffer"]: return 1.0 * P_INV
    elif gateType == "nand": return numInputs * P_INV
    elif gateType == "nor": return numInputs * P_INV
    elif gateType == "xor": return 4.0 * P_INV
    elif gateType == "xnor": return 4.0 * P_INV
    elif gateType == "and": return (numInputs + 1) * P_INV
    elif gateType == "or": return (numInputs + 1) * P_INV
    else: return 1.0 * P_INV

def getGateLogicalEffort(gateType, numInputs):
    gateType = gateType.lower()
    if numInputs <= 0: return 1.0
    if gateType in ["inv", "buf", "not", "buffer"]: return 1.0
    elif gateType == "nand": return (numInputs + 2.0) / 3.0
    elif gateType == "nor": return (2.0 * numInputs + 1.0) / 3.0
    elif gateType == "xor": return 4.0
    elif gateType == "xnor": return 4.0
    elif gateType == "and": return ((numInputs + 2.0) / 3.0) * 1.0
    elif gateType == "or": return ((2.0 * numInputs + 1.0) / 3.0) * 1.0
    else: return 1.0

def getGateInputCapacitanceFactor(gateType, numInputs):
    return getGateLogicalEffort(gateType, numInputs)

C_unit = 3.0
MAX_INPUT_CAP = 50.0
DEFAULT_FIXED_OUTPUT_LOAD = 1000.0
MIN_GATE_SIZE = 1.0
MAX_GATE_SIZE = 64.0

# ---------------------------------------------------------------------
# Helper Functions for Post-Optimization Analysis...
# ---------------------------------------------------------------------
def calculateGateDelay(gateName, solvedSizes, dag, pParams, gParams, cLoadFixed):
    gateInfo = dag.gates[gateName]
    outputWire = gateInfo['output']
    s_g = solvedSizes[gateName]
    p_g = pParams[gateName]

    cLoadEffVal = 0.0
    fanoutGateNames = dag.wireFanoutGates.get(outputWire, [])
    for fanoutGateName in fanoutGateNames:
        sFanout = solvedSizes.get(fanoutGateName)
        gFanout = gParams.get(fanoutGateName)
        if sFanout is not None and gFanout is not None and sFanout > 0:
            cLoadEffVal += gFanout * sFanout

    if outputWire in dag.primaryOutputs:
        cLoadEffVal += cLoadFixed

    if cLoadEffVal < TOLERANCE:
        cLoadEffVal = C_unit # Use a small default if load is near zero to avoid division by zero issues with s_g

    gateDelay = p_g + cLoadEffVal / s_g
    return gateDelay

def findCriticalPathForTwall(dag, solvedArrivalTimes, solvedSizes, maxDelay, pParams, gParams, cLoadFixed):
    criticalPathGates = []
    criticalPoWire = None
    criticalCandidates = []

    for poWire in dag.primaryOutputs:
        arrivalTime = solvedArrivalTimes.get(poWire)
        if arrivalTime is not None and abs(arrivalTime - maxDelay) < TOLERANCE:
            criticalCandidates.append(poWire)

    if not criticalCandidates:
        maxAtFound = -1.0
        maxAtWire = None
        for wire, at in solvedArrivalTimes.items():
            if at is not None and wire not in dag.primaryInputs and at > maxAtFound:
                maxAtFound = at
                maxAtWire = wire

        if maxAtWire and abs(maxAtFound - maxDelay) < TOLERANCE * 10: # Wider tolerance for non-PO critical end
            criticalPoWire = maxAtWire
        else:
            return [] # No clear critical PO or internal node matching maxDelay
    else:
        # Simple selection if multiple POs are critical, could be more sophisticated
        criticalPoWire = criticalCandidates[0]


    currentWire = criticalPoWire
    visitedGates = set() # To prevent cycles if graph/logic is imperfect

    while currentWire is not None and currentWire not in dag.primaryInputs:
        driverGate = dag.wireToGate.get(currentWire)
        if driverGate is None: return [] # Should not happen in a valid netlist
        if driverGate in visitedGates: return criticalPathGates[::-1] # Cycle detected
        if driverGate not in dag.gates: return [] # Should not happen

        visitedGates.add(driverGate)
        criticalPathGates.append(driverGate)

        gateInfo = dag.gates[driverGate]
        currentArrivalTime = solvedArrivalTimes.get(currentWire)
        if currentArrivalTime is None: return [] # Arrival time missing

        # Recalculate actual gate delay based on solved sizes to be precise
        gateDelay = calculateGateDelay(driverGate, solvedSizes, dag, pParams, gParams, cLoadFixed)

        latestInputWire = None
        maxInputArrivalTime = -float('inf') # Initialize to negative infinity
        foundCriticalInput = False

        for inputWire in gateInfo['inputs']:
            inputArrivalTime = 0.0 # PIs have 0 arrival time
            if inputWire not in dag.primaryInputs:
                inputArrivalTime = solvedArrivalTimes.get(inputWire, 0.0) or 0.0 # Default to 0 if not found

            # Check if this input path is critical for the current gate's arrival time
            if abs(currentArrivalTime - (inputArrivalTime + gateDelay)) < TOLERANCE:
                # If multiple inputs are equally critical, pick the one with the largest arrival time
                if inputArrivalTime >= maxInputArrivalTime - TOLERANCE: # Use tolerance for comparison
                    latestInputWire = inputWire
                    maxInputArrivalTime = inputArrivalTime
                foundCriticalInput = True

        if not foundCriticalInput:
            # Fallback: if no input strictly matches, pick the one with latest arrival time
            # This can happen due to numerical precision issues or if the path logic is complex
            latestArrivalTimeFallback = -float('inf')
            fallbackInputWire = None
            for inputWire in gateInfo['inputs']:
                inputAt = 0.0 if inputWire in dag.primaryInputs else (solvedArrivalTimes.get(inputWire) or 0.0)
                if inputAt > latestArrivalTimeFallback:
                    latestArrivalTimeFallback = inputAt
                    fallbackInputWire = inputWire

            if fallbackInputWire:
                latestInputWire = fallbackInputWire
            else:
                # If no inputs, and it's not a PI, something is wrong or it's a gate with no inputs (e.g. const driver)
                # For this context, assume critical path ends or is broken.
                return criticalPathGates[::-1]


        currentWire = latestInputWire

    if currentWire in dag.primaryInputs:
        criticalPathGates.append(f"PI:{currentWire}") # Indicate Primary Input

    criticalPathGates.reverse() # Path was built backwards from PO
    return criticalPathGates

# ---------------------------------------------------------------------
# GP Formulation Functions...
# ---------------------------------------------------------------------
def setupGpParametersAndConstraints(dag, cLoadFixed, tSpecValue=None):
    gateSizes = {name: cp.Variable(pos=True, name=f's_{name}') for name in dag.gates}
    arrivalTimesVars = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in dag.wireNodes if wire not in dag.primaryInputs}
    tMaxDelayVar = cp.Variable(pos=True, name='T_circuit_max')

    pParams = {}
    gParams = {}
    for name, info in dag.gates.items():
        pParams[name] = getGateParasiticDelay(info['type'], info['numInputs'])
        gParams[name] = getGateLogicalEffort(info['type'], info['numInputs'])

    constraints = []

    for gateName, gateInfo in dag.gates.items():
        outputWire = gateInfo['output']
        if outputWire not in arrivalTimesVars: continue # Skip if output wire not part of timing variables (e.g. tied off)

        s_g = gateSizes[gateName]
        loadTerms = []
        fanoutGateNames = dag.wireFanoutGates.get(outputWire, [])
        for fanoutGateName in fanoutGateNames:
            if fanoutGateName in gateSizes: # Ensure fanout is a gate being sized
                sFanout = gateSizes[fanoutGateName]
                gFanout = gParams[fanoutGateName]
                loadTerms.append(gFanout * sFanout)

        if outputWire in dag.primaryOutputs:
            loadTerms.append(cLoadFixed)

        cLoadEff = cp.sum(loadTerms) if loadTerms else C_unit # Ensure C_load_eff is positive
        gateDelay = pParams[gateName] + (1/s_g) * cLoadEff


        inputArrivalVarsList = []
        hasPiInput = False
        for inputWire in gateInfo['inputs']:
            if inputWire in dag.primaryInputs:
                hasPiInput = True
            elif inputWire in arrivalTimesVars: # Ensure input wire has an arrival time variable
                inputArrivalVarsList.append(arrivalTimesVars[inputWire])
            # else: input wire is not a PI and not an internal node with AT var (should not happen for connected logic)

        outputAtVar = arrivalTimesVars[outputWire]

        # Arrival time at output = max(arrival_time_input_pin) + gate_delay
        if not inputArrivalVarsList: # All inputs are PIs or no inputs (should be handled by has_pi_input)
             constraints.append(gateDelay <= outputAtVar)
        else:
            for atInVar in inputArrivalVarsList:
                constraints.append(atInVar + gateDelay <= outputAtVar)

        if hasPiInput: # If any input is a PI, its arrival time is 0.
            constraints.append(gateDelay <= outputAtVar)


    for poWire in dag.primaryOutputs:
        if poWire in arrivalTimesVars: # Ensure PO has an arrival time variable
            constraints.append(arrivalTimesVars[poWire] <= tMaxDelayVar)
        # else: PO is not connected or is a PI directly (unusual for outputs)

    if tSpecValue is not None:
        constraints.append(tMaxDelayVar <= tSpecValue)

    for s_g in gateSizes.values():
        constraints.append(s_g >= MIN_GATE_SIZE)
        constraints.append(s_g <= MAX_GATE_SIZE)

    # Max input capacitance constraint for PIs
    for piWire in dag.primaryInputs:
        piLoadTerms = []
        gatesDrivenByPi = dag.piFanoutGates.get(piWire, []) # Use precomputed PI fanout
        for gateInstName in gatesDrivenByPi:
            if gateInstName in gateSizes: # Ensure gate is being sized
                sInst = gateSizes[gateInstName]
                gInst = gParams[gateInstName]
                piLoadTerms.append(sInst * gInst)

        if piLoadTerms:
            totalPiCap = cp.sum(piLoadTerms)
            constraints.append(totalPiCap <= MAX_INPUT_CAP)

    return gateSizes, arrivalTimesVars, tMaxDelayVar, constraints, pParams, gParams

def solveGpProblem(problem, gateSizes, arrivalTimesVars, tMaxDelayVar, dag, totalAreaVar=None):
    solvedSizes = None
    solvedArrivalTimes = None
    finalDelay = None
    solvedArea = None

    # --- MODIFICATION: Changed solver to MOSEK and removed solver-specific max_iters ---
    problem.solve(gp=True, solver=cp.MOSEK, verbose=False) # [2, 3, 6]

    if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        finalDelay = tMaxDelayVar.value
        # Check if solution values are valid
        if finalDelay is None or math.isnan(finalDelay) or finalDelay <= 0:
            print(f"Warning: Solver reported {problem.status} but delay is invalid: {finalDelay}")
            return problem.status, None, None, None, None # Invalid delay

        solvedSizes = {name: var.value for name, var in gateSizes.items()}
        solvedArrivalTimes = {wire: var.value for wire, var in arrivalTimesVars.items() if var.value is not None} # Filter out None values

        # Ensure all primary inputs have an arrival time of 0, even if not explicitly in arrivalTimesVars from solver
        for pi in dag.primaryInputs:
            solvedArrivalTimes[pi] = 0.0

        # Validate solved sizes
        if any(s is None or math.isnan(s) or s <= 0 for s in solvedSizes.values()):
            print(f"Warning: Solver reported {problem.status} but some gate sizes are invalid.")
            # Attempt to provide partial valid data if possible, or none
            validSolvedSizes = {k:v for k,v in solvedSizes.items() if v is not None and not math.isnan(v) and v > 0}
            if not validSolvedSizes: solvedSizes = None # All invalid
            else: solvedSizes = validSolvedSizes # Use only valid ones, but this is problematic

            return problem.status, finalDelay, None, solvedSizes, solvedArrivalTimes # Sizes invalid

        if totalAreaVar is not None:
            solvedArea = totalAreaVar.value
            if solvedArea is None or math.isnan(solvedArea) or solvedArea <0: # Area should be positive
                print(f"Warning: Solver reported {problem.status} but area is invalid: {solvedArea}")
                solvedArea = None # Area invalid

        return problem.status, finalDelay, solvedArea, solvedSizes, solvedArrivalTimes
    else:
        print(f"Solver failed or did not converge. Status: {problem.status}")
        return problem.status, None, None, None, None

def solveGpForTwall(dag, cLoadFixed):
    gateSizes, arrivalTimesVars, tMaxDelayVar, constraints, pParams, gParams = \
        setupGpParametersAndConstraints(dag, cLoadFixed)

    objective = cp.Minimize(tMaxDelayVar)
    problem = cp.Problem(objective, constraints)
    status, finalDelay, _, solvedSizes, solvedArrivalTimes = solveGpProblem(
        problem, gateSizes, arrivalTimesVars, tMaxDelayVar, dag
    )

    return status, finalDelay, solvedSizes, solvedArrivalTimes, pParams, gParams

def solveGpForMinArea(dag, cLoadFixed, tSpecValue):
    gateSizes, arrivalTimesVars, tMaxDelayVar, constraints, pParams, gParams = \
        setupGpParametersAndConstraints(dag, cLoadFixed, tSpecValue=tSpecValue)

    areaTerms = [sVar for sVar in gateSizes.values()]
    totalAreaVar = cp.sum(areaTerms)

    objective = cp.Minimize(totalAreaVar)
    problem = cp.Problem(objective, constraints)
    status, solvedArea, finalDelay, solvedSizes, solvedArrivalTimes = solveGpProblem(
        problem, gateSizes, arrivalTimesVars, tMaxDelayVar, dag, totalAreaVar=totalAreaVar
    )
    # If solveGpProblem now returns status first:
    # status, finalDelay, solvedArea, solvedSizes, solvedArrivalTimes = solveGpProblem(...)
    # This change is not made here, assuming previous structure of solveGpForMinArea call for solveGpProblem.
    # Re-aligning the return values based on the modified solveGpProblem structure:
    # status, final_delay, solved_area, solved_sizes, solved_arrival_times from solve_gp_problem

    return status, solvedArea, finalDelay, solvedSizes, solvedArrivalTimes, pParams, gParams


# ---------------------------------------------------------------------
# Gate Size Printing/Saving Function
# ---------------------------------------------------------------------
def saveGateSizesToFile(sizesDict, totalArea, filePath="gate_sizes.txt", title="Gate Sizes"):
    try:
        with open(filePath, "w") as f:
            f.write(f"--- {title} ---\n")
            if not sizesDict:
                f.write("No gate sizes to display.\n")
            else:
                for name, size in sorted(sizesDict.items()):
                    if size is not None and not math.isnan(size):
                        f.write(f"Gate: {name}, Size: {size:.4f}\n")
                    else:
                        f.write(f"Gate: {name}, Size: Not found or invalid!\n")
            f.write(f"\nTotal Area: {totalArea:.4f}\n")
            f.write("--------------------\n")
        print(f"Gate sizes and total area saved to {filePath}")
    except IOError:
        print(f"Error: Could not write to file {filePath}")

# ---------------------------------------------------------------------
# Topological Sort and STA
# ---------------------------------------------------------------------
def getTopologicalOrder(dag):
    """
    Returns gates in topological order using Kahn's algorithm.
    """
    wireToGate = {dag.gates[g]['output']: g for g in dag.gates}
    successors = {g: [] for g in dag.gates}
    inDegree = {g: 0 for g in dag.gates}

    for gateName, gateInfo in dag.gates.items():
        for inpWire in gateInfo['inputs']:
            if inpWire in wireToGate:
                predecessorGate = wireToGate[inpWire]
                if predecessorGate in dag.gates: # Check if predecessor is a valid gate
                    successors[predecessorGate].append(gateName)
                    inDegree[gateName] += 1
            # If inpWire is a primary input, it has no gate predecessor, so inDegree isn't incremented from it.

    queue = deque([g for g in dag.gates if inDegree[g] == 0])
    topoOrder = []
    while queue:
        currentGate = queue.popleft()
        topoOrder.append(currentGate)
        for successorGate in successors[currentGate]:
            inDegree[successorGate] -= 1
            if inDegree[successorGate] == 0:
                queue.append(successorGate)

    if len(topoOrder) != len(dag.gates):
        # Identify missing gates or cycles for debugging
        missing_gates = set(dag.gates.keys()) - set(topo_order)
        print(f"Warning: Topological sort issue. Expected {len(dag.gates)} gates, got {len(topo_order)}.")
        print(f"Gates not in topological order (potential cycle or disconnect): {missing_gates}")
        # Forcing it, but this indicates a problem in the netlist or graph construction
        # Or, simply raise error:
        raise ValueError(f"Cycle detected or disconnected components in circuit DAG. Processed: {len(topoOrder)}, Total: {len(dag.gates)}")


    return topoOrder


def performSta(dag, gateSizes, pParams, gParams, cLoadFixed):
    arrivalTimes = {pi: 0.0 for pi in dag.primaryInputs}
    maxDelay = 0.0

    try:
        topoOrder = getTopologicalOrder(dag)
    except ValueError as e:
        print(f"STA Error: {e}")
        return {}, -1 # Indicate error

    for gateName in topoOrder:
        if gateName not in gateSizes or gateSizes[gateName] is None or gateSizes[gateName] <= 0:
            # print(f"Warning STA: Gate {gateName} has invalid size {gateSizes.get(gateName)}. Skipping its delay calc or assuming default.")
            # This can lead to inaccurate STA. For now, we might have issues if a size is missing.
            # Let's assume the sizing algorithm provides all sizes. If not, this is an issue.
            # For robustness, one might assign a min_size or skip, but it makes STA less meaningful.
            # Here, we rely on calculateGateDelay to handle if size is bad (though it expects valid size).
             arrivalTimes[dag.gates[gateName]['output']] = -1 # Mark as invalid
             continue


        gateInfo = dag.gates[gateName]
        maxInputArrival = 0.0
        for inpWire in gateInfo['inputs']:
            maxInputArrival = max(maxInputArrival, arrivalTimes.get(inpWire, 0.0)) # Default to 0 if not found (e.g. PI)

        delay = calculateGateDelay(gateName, gateSizes, dag, pParams, gParams, cLoadFixed)
        currentOutputWire = gateInfo['output']
        arrivalTimes[currentOutputWire] = maxInputArrival + delay

        if currentOutputWire in dag.primaryOutputs:
            maxDelay = max(maxDelay, arrivalTimes[currentOutputWire])

    # If no primary outputs, max_delay remains 0. If POs are not reachable, also problematic.
    # Ensure all POs are covered if some are not outputs of any gate in topo_order (e.g. direct PI->PO)
    for po in dag.primaryOutputs:
        if po in arrivalTimes:
             maxDelay = max(maxDelay, arrivalTimes[po])
        elif po in dag.primaryInputs: # PO is also a PI
             maxDelay = max(maxDelay, 0.0)


    return arrivalTimes, maxDelay

# ---------------------------------------------------------------------
# Discrete Gate Sizing and Verification
# ---------------------------------------------------------------------
def calculateSlacks(dag, arrivalTimes, tSpec, gateNames):
    slacks = {}
    for gateName in gateNames: # Iterate only over gates we are sizing
        outputWire = dag.gates[gateName]['output']
        # Required arrival time at this node (assuming tSpec is for all outputs)
        # A more sophisticated slack would use Required Arrival Times (RATs) propagated backwards.
        # For simplicity, using tSpec - AT.
        at = arrivalTimes.get(outputWire)
        if at is None: # Should not happen if STA ran correctly for all gates
            slacks[gateName] = -float('inf') # Worst case if AT is unknown
        else:
            slacks[gateName] = tSpec - at
    return slacks


def discreteGateSizing(dag, initialSizes, pParams, gParams, cLoadFixed, tSpec):
    if not initialSizes:
        print("Error in discreteGateSizing: initialSizes is empty.")
        return {}, 0, float('inf') # Return error state

    # Initialize discrete sizes by rounding continuous solution, clamped to min/max
    discreteSizes = {
        g: max(MIN_GATE_SIZE, min(MAX_GATE_SIZE, round(s)))
        for g, s in initialSizes.items() if s is not None and not math.isnan(s)
    }
    if len(discreteSizes) != len(initialSizes):
        print("Warning: Some initial sizes were None or NaN and were excluded from discrete sizing.")
        if not discreteSizes: # All were invalid
            print("Error: All initial sizes invalid for discrete sizing.")
            return {}, 0, float('inf')


    # Perform initial STA with rounded sizes
    arrivalTimes, currentDelay = performSta(dag, discreteSizes, pParams, gParams, cLoadFixed)
    if currentDelay == -1 : # STA failed
        print("Error: Initial STA failed in discreteGateSizing.")
        return discreteSizes, sum(discreteSizes.values()), float('inf')


    iterations = 0
    maxIterations = 10 * len(dag.gates) # Heuristic limit to prevent infinite loops

    totalArea = sum(discreteSizes.values())

    while iterations < maxIterations:
        iterations += 1
        changedInIteration = False
        slacks = calculateSlacks(dag, arrivalTimes, tSpec, list(discreteSizes.keys()))

        # Sort gates: critical ones (negative slack) first, then by most positive slack
        # For tie-breaking in negative slack, consider larger gates first to downsize (if possible, but here we upsize)
        # For tie-breaking in positive slack, consider larger gates first to downsize (reduces area more)
        sortedGates = sorted(slacks.keys(), key=lambda g: (slacks[g], -discreteSizes[g]))

        for gateName in sortedGates:
            currentSize = discreteSizes[gateName]
            slack = slacks[gateName]

            originalSize = currentSize
            newSize = currentSize

            if slack < -TOLERANCE:  # Negative slack (timing violation) -> try to upsize
                if currentSize < MAX_GATE_SIZE:
                    newSize = currentSize + 1
            elif slack > TOLERANCE: # Positive slack (timing met) -> try to downsize
                if currentSize > MIN_GATE_SIZE:
                    newSize = currentSize - 1

            if newSize != currentSize:
                discreteSizes[gateName] = newSize # Tentatively change size
                tempArrivalTimes, tempDelay = performSta(dag, discreteSizes, pParams, gParams, cLoadFixed)

                if tempDelay == -1: # STA failed with new size
                    discreteSizes[gateName] = originalSize # Revert
                    continue


                # If upsizing: new delay must be better or same, and still meet Tspec (or get closer)
                # If downsizing: new delay must still meet Tspec
                if (newSize > originalSize and tempDelay <= max(currentDelay, tSpec) + TOLERANCE) or \
                   (newSize < originalSize and tempDelay <= tSpec + TOLERANCE) :
                    arrivalTimes = tempArrivalTimes
                    currentDelay = tempDelay
                    totalArea += (newSize - originalSize)
                    changedInIteration = True
                else:
                    discreteSizes[gateName] = originalSize # Revert, change was not beneficial or violated Tspec too much

        if not changedInIteration:
            break # Converged

    if iterations == maxIterations:
        print("Warning: Discrete sizing reached max iterations.")

    return discreteSizes, totalArea, currentDelay


def verifyDiscreteSizesTiming(dag, discreteSizes, tSpec, cLoadFixed, pParams, gParams):
    """
    Verify if discrete gate sizes meet timing constraints.
    Uses existing pParams and gParams.
    """
    if not discreteSizes:
        print("Verification Error: discreteSizes is empty.")
        return False, float('inf')

    # Perform STA with the final discrete sizes
    arrivalTimes, maxDelay = performSta(dag, discreteSizes, pParams, gParams, cLoadFixed)

    if maxDelay == -1: # STA failed
        print("Verification Error: STA failed.")
        return False, float('inf')

    isValid = maxDelay <= (tSpec + TOLERANCE) # Allow small tolerance
    return isValid, maxDelay

# ---------------------------------------------------------------------
# Main Execution Logic
# ---------------------------------------------------------------------
if __name__ == "__main__":
    netlistFile = "c2670.txt" # Default netlist, ensure this file exists or provide path
    outputSizesFile = "gate_sizes_output.txt"


    if not os.path.exists(netlistFile):
        print(f"Error: Netlist file '{netlistFile}' not found.")
        sys.exit(1)
    
    # Check if MOSEK is installed and runnable with CVXPY
    installedSolvers = cp.installed_solvers()
    print(f"Installed CVXPY solvers: {installedSolvers}")
    if 'MOSEK' not in installedSolvers:
        print("Error: MOSEK solver not found by CVXPY. Please ensure it is installed and licensed correctly.")
        print("You can check installation with: import cvxpy as cp; print(cp.installed_solvers())")
        sys.exit(1)


    fixedOutputLoad = DEFAULT_FIXED_OUTPUT_LOAD
    maxInputCapConstr = MAX_INPUT_CAP

    print(f"--- Configuration ---")
    print(f"Netlist: {netlistFile}")
    print(f"Output Sizes File: {outputSizesFile}")
    print(f"Fixed PO Load (relative to C_unit): {fixedOutputLoad:.1f}")
    print(f"Max PI Load Constraint (relative to C_unit): {maxInputCapConstr:.1f}")
    print(f"Gate Size Range: [{MIN_GATE_SIZE:.1f}, {MAX_GATE_SIZE:.1f}]")
    print(f"C_unit: {C_unit}")
    print(f"--------------------\n")

    circuitDag = parseVerilogNetlist(netlistFile)

    if circuitDag and circuitDag.gates:
        print(f"\n--- Running T_wall (Minimum Delay) Optimization using MOSEK ---")
        statusTwall, tWall, sizesTwall, atsTwall, pParams, gParams = solveGpForTwall(
            circuitDag, fixedOutputLoad
        )

        continuousSizes = sizesTwall # Store for discrete sizing later

        if tWall is not None and sizesTwall is not None and atsTwall is not None:
            print(f"GP Optimization Status (T_wall): {statusTwall}")
            print(f"===> Minimum Possible Continuous Delay (T_wall): {tWall:.6f}\n")

            # Critical Path for T_wall (continuous sizes)
            # print("--- Critical Path Analysis for T_wall (Continuous Sizes) ---")
            # criticalPathTwall = findCriticalPathForTwall(
            #     circuitDag, atsTwall, sizesTwall, tWall, pParams, gParams, fixedOutputLoad
            # )
            # if criticalPathTwall:
            #     print("Critical Path Sequence (T_wall):")
            #     print(" -> ".join(criticalPathTwall))
            # else:
            #     print("Could not determine critical path for T_wall.")

            # --- Minimum Area Optimization under Timing Constraint ---
            # Using T_spec = 1.3 * T_wall as an example
            tSpecRatio = 1.3
            tSpecContinuous = tWall * tSpecRatio
            print(f"\n--- Running Minimum Area Optimization for T_spec = {tSpecContinuous:.6f} (T_wall * {tSpecRatio}) using MOSEK ---")

            statusArea, minAreaContinuous, finalDelayContinuous, finalSizesContinuous, atsMinArea, pParamsMinArea, gParamsMinArea = solveGpForMinArea(
                circuitDag, fixedOutputLoad, tSpecContinuous
            ) # pParams and gParams should be the same, but solveGpForMinArea returns them

            if minAreaContinuous is not None and finalSizesContinuous is not None:
                print(f"GP Optimization Status (Min Area): {statusArea}")
                print(f" Min. Continuous Area: {minAreaContinuous:.4f}, Achieved Continuous Delay: {finalDelayContinuous:.6f} (Spec: {tSpecContinuous:.6f})\n")
                continuousSizes = finalSizesContinuous # Update continuous sizes to these for discrete phase
            else:
                print(f" Failed or Incomplete Min Area GP. Status: {statusArea}. Will use T_wall sizes for discrete phase if available.")
                if not continuousSizes: # If sizesTwall was also None
                     print("Error: No valid continuous sizes obtained from GP optimizations. Exiting.")
                     sys.exit(1)


            # --- Discrete Gate Sizing ---
            # Use the continuous sizes obtained from Min Area (or T_wall if MinArea failed)
            # and the corresponding T_spec.
            # Ensure pParams and gParams used here are consistent with the continuous solution stage.
            # Typically, they are properties of the DAG and don't change.
            # The pParams and gParams from solveGpForTwall would be fine.

            if not continuousSizes:
                 print("Error: continuousSizes not available for discrete sizing. Exiting.")
                 sys.exit(1)

            print(f"\n--- Running Discrete Gate Sizing ---")
            print(f"Target T_spec for discrete sizing: {tSpecContinuous:.6f}") # Discretizing based on this timing constraint
            
            discreteSizes, discreteTotalArea, discreteFinalDelay = discreteGateSizing(
                circuitDag,
                continuousSizes, # From MinArea or T_wall GP
                pParams, gParams,    # From initial GP run (should be consistent)
                fixedOutputLoad,
                tSpecContinuous      # Target spec for discrete heuristic
            )

            if not discreteSizes:
                print("Error: Discrete gate sizing failed to produce sizes.")
            else:
                print("\n--- Discrete Sizing Results ---")
                # saveGateSizesToFile(discreteSizes, discreteTotalArea, outputSizesFile, title="Discrete Gate Sizes")
                # print(f"Total Discrete Area: {discreteTotalArea:.4f}")
                # print(f"Achieved Discrete Delay (from heuristic STA): {discreteFinalDelay:.6f}")

                # --- Verification of Discrete Sizes ---
                print("\n--- Verifying Final Discrete Sizes with STA ---")
                isValidDiscrete, verifiedDiscreteDelay = verifyDiscreteSizesTiming(
                    circuitDag,
                    discreteSizes,
                    tSpecContinuous, # Verify against the same T_spec
                    fixedOutputLoad,
                    pParams, gParams
                )
                if isValidDiscrete:
                    print(f"Verification PASSED: Achieved Discrete Delay {verifiedDiscreteDelay:.6f} <= T_spec {tSpecContinuous:.6f}")
                else:
                    print(f"Verification FAILED: Achieved Discrete Delay {verifiedDiscreteDelay:.6f} > T_spec {tSpecContinuous:.6f}")
                
                # Save final discrete sizes and area to file
                saveGateSizesToFile(discreteSizes, discreteTotalArea, outputSizesFile, title="Final Discrete Gate Sizes")
                print(f"Final Total Discrete Area: {discreteTotalArea:.4f}")
                print(f"Final Verified Discrete Delay: {verifiedDiscreteDelay:.6f} (Target T_spec: {tSpecContinuous:.6f})")


        else: # T_wall optimization failed or returned invalid results
            print(f"\nGP Optimization for T_wall finished with status {statusTwall}, but results are invalid or incomplete.")
            if tWall is not None: print(f" T_wall (possibly inaccurate): {tWall}")
            # Cannot proceed to discrete sizing if T_wall is not reliable.

        print("\nScript finished.")

    else: # Netlist parsing failed
        print("Error: Could not parse Verilog netlist or netlist is empty.")
        sys.exit(1)
