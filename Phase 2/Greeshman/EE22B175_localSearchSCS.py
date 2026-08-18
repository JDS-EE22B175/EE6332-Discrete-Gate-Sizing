import re
from collections import defaultdict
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
        cLoadEffVal = C_unit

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

        if maxAtWire and abs(maxAtFound - maxDelay) < TOLERANCE * 10:
            criticalPoWire = maxAtWire
        else:
            return []
    else:
        criticalPoWire = criticalCandidates[0]

    currentWire = criticalPoWire
    visitedGates = set()

    while currentWire is not None and currentWire not in dag.primaryInputs:
        driverGate = dag.wireToGate.get(currentWire)
        if driverGate is None: return []
        if driverGate in visitedGates: return criticalPathGates[::-1]
        if driverGate not in dag.gates: return []

        visitedGates.add(driverGate)
        criticalPathGates.append(driverGate)

        gateInfo = dag.gates[driverGate]
        currentArrivalTime = solvedArrivalTimes.get(currentWire)
        if currentArrivalTime is None: return []

        gateDelay = calculateGateDelay(driverGate, solvedSizes, dag, pParams, gParams, cLoadFixed)

        latestInputWire = None
        maxInputArrivalTime = -1.0
        foundCriticalInput = False

        for inputWire in gateInfo['inputs']:
            inputArrivalTime = 0.0
            if inputWire not in dag.primaryInputs:
                inputArrivalTime = solvedArrivalTimes.get(inputWire, 0.0) or 0.0

            if abs(currentArrivalTime - (inputArrivalTime + gateDelay)) < TOLERANCE:
                if inputArrivalTime >= maxInputArrivalTime - TOLERANCE:
                    latestInputWire = inputWire
                    maxInputArrivalTime = inputArrivalTime
                foundCriticalInput = True

        if not foundCriticalInput:
            latestArrivalTimeFallback = -1.0
            fallbackInputWire = None
            for inputWire in gateInfo['inputs']:
                inputAt = 0.0 if inputWire in dag.primaryInputs else (solvedArrivalTimes.get(inputWire) or 0.0)
                if inputAt > latestArrivalTimeFallback:
                    latestArrivalTimeFallback = inputAt
                    fallbackInputWire = inputWire

            if fallbackInputWire:
                latestInputWire = fallbackInputWire
            else:
                return criticalPathGates[::-1]

        currentWire = latestInputWire

    if currentWire in dag.primaryInputs:
        criticalPathGates.append(f"PI:{currentWire}")

    criticalPathGates.reverse()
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
        if outputWire not in arrivalTimesVars: continue

        s_g = gateSizes[gateName]
        loadTerms = []
        fanoutGateNames = dag.wireFanoutGates.get(outputWire, [])
        for fanoutGateName in fanoutGateNames:
            if fanoutGateName in gateSizes:
                sFanout = gateSizes[fanoutGateName]
                gFanout = gParams[fanoutGateName]
                loadTerms.append(gFanout * sFanout)

        if outputWire in dag.primaryOutputs:
            loadTerms.append(cLoadFixed)

        cLoadEff = cp.sum(loadTerms) if loadTerms else C_unit
        gateDelay = pParams[gateName] + (1/s_g) * cLoadEff

        inputArrivalVarsList = []
        hasPiInput = False
        for inputWire in gateInfo['inputs']:
            if inputWire in dag.primaryInputs:
                hasPiInput = True
            elif inputWire in arrivalTimesVars:
                inputArrivalVarsList.append(arrivalTimesVars[inputWire])

        outputAtVar = arrivalTimesVars[outputWire]

        if not inputArrivalVarsList:
            constraints.append(gateDelay <= outputAtVar)
        else:
            for atInVar in inputArrivalVarsList:
                constraints.append(atInVar + gateDelay <= outputAtVar)

        if hasPiInput:
            constraints.append(gateDelay <= outputAtVar)

    for poWire in dag.primaryOutputs:
        if poWire in arrivalTimesVars:
            constraints.append(arrivalTimesVars[poWire] <= tMaxDelayVar)

    if tSpecValue is not None:
        constraints.append(tMaxDelayVar <= tSpecValue)

    for s_g in gateSizes.values():
        constraints.append(s_g >= MIN_GATE_SIZE)
        constraints.append(s_g <= MAX_GATE_SIZE)

    for piWire in dag.primaryInputs:
        piLoadTerms = []
        gatesDrivenByPi = dag.piFanoutGates.get(piWire, [])
        for gateInstName in gatesDrivenByPi:
            if gateInstName in gateSizes:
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

    problem.solve(gp=True, solver=cp.SCS, verbose=False, max_iters=10000)

    if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        finalDelay = tMaxDelayVar.value
        if finalDelay is None or math.isnan(finalDelay):
            return problem.status, None, None, None, None

        solvedSizes = {name: var.value for name, var in gateSizes.items()}
        solvedArrivalTimes = {wire: var.value for wire, var in arrivalTimesVars.items() if var.value is not None}

        for pi in dag.primaryInputs:
            solvedArrivalTimes[pi] = 0.0

        if any(s is None or math.isnan(s) or s <= 0 for s in solvedSizes.values()):
            return problem.status, finalDelay, None, None, None

        if totalAreaVar is not None:
            solvedArea = totalAreaVar.value
            if solvedArea is None or math.isnan(solvedArea):
                solvedArea = None

        return problem.status, finalDelay, solvedArea, solvedSizes, solvedArrivalTimes
    else:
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

    return status, solvedArea, finalDelay, solvedSizes, solvedArrivalTimes, pParams, gParams

# ---------------------------------------------------------------------
# Gate Size Printing Function
# ---------------------------------------------------------------------
def printGateSizes(sizesDict, title="Gate Sizes"):
    print(f"\n--- {title} ---")
    if not sizesDict:
        print("No gate sizes to display.")
        return

    for name, size in sorted(sizesDict.items()):
        if size is not None and not math.isnan(size):
            print(f" {name}: {size:.4f}")
        else:
            print(f" {name}: Size not found or invalid!")
    print("-" * 20 + "\n")

# ---------------------------------------------------------------------
# Main Execution Logic
# ---------------------------------------------------------------------
if __name__ == "__main__":
    netlistFile = "c2670.txt"
    if not netlistFile:
        netlistFile = input("Enter the path to the Verilog netlist file: ")

    fixedOutputLoad = DEFAULT_FIXED_OUTPUT_LOAD
    maxInputCapConstr = MAX_INPUT_CAP

    print(f"--- Configuration ---")
    print(f"Netlist: {netlistFile}")
    print(f"Fixed PO Load (relative to C_unit): {fixedOutputLoad:.1f}")
    print(f"Max PI Load Constraint (relative to C_unit): {maxInputCapConstr:.1f}")
    print(f"Gate Size Range: [{MIN_GATE_SIZE:.1f}, {MAX_GATE_SIZE:.1f}]")
    print(f"C_unit: {C_unit}")
    print(f"--------------------\n")

    circuitDag = parseVerilogNetlist(netlistFile)

    if circuitDag and circuitDag.gates:
        print(f"\n--- Running T_wall (Minimum Delay) Optimization ---")
        statusTwall, tWall, sizesTwall, atsTwall, pParams, gParams = solveGpForTwall(
            circuitDag, fixedOutputLoad
        )

        # Store the gate sizes as continuous_sizes
        continuousSizes = sizesTwall

        if tWall is not None and sizesTwall is not None and atsTwall is not None:
            print(f"Optimization Status: {statusTwall}")
            print(f"===> Minimum Possible Delay (T_wall): {tWall:.6f}\n")

            print("--- Critical Path Analysis for T_wall ---")
            criticalPathTwall = findCriticalPathForTwall(
                circuitDag, atsTwall, sizesTwall, tWall, pParams, gParams, fixedOutputLoad
            )

            if criticalPathTwall:
                print("Critical Path Sequence:")
                print(" -> ".join(criticalPathTwall))
            else:
                print("Could not determine critical path for T_wall.")

            # Do NOT print gate sizes for T_wall as per user request

            tSpecRatios = [1.3]
            resultsMinArea = {}

            print(f"\n--- Running Minimum Area Optimizations for T_spec = T_wall * Ratio ---")
            for ratio in tSpecRatios:
                tSpec = tWall * ratio
                print(f"-- Ratio {ratio:.2f} (T_spec = {tSpec:.6f}) --")

                statusArea, minArea, finalDelay, finalSizes, _, _, _ = solveGpForMinArea(
                    circuitDag, fixedOutputLoad, tSpec
                )

                resultsMinArea[ratio] = {
                    'status': statusArea, 'tSpec': tSpec,
                    'minArea': minArea, 'finalDelay': finalDelay,
                }

                if minArea is not None and finalDelay is not None:
                    print(f" Status: {statusArea}, Min Area: {minArea:.4f}, Achieved Delay: {finalDelay:.6f}\n")

                    # Store and print gate sizes for T_spec = 1.3 * T_wall
                    if abs(ratio - 1.3) < 1e-6:
                        sizesTspec1_3 = finalSizes
                        printGateSizes(sizesTspec1_3, title=f"Gate Sizes for Min Area (Ratio {ratio:.2f})")
                else:
                    print(f" Failed or Incomplete. Status: {statusArea}\n")

            print("\n\n--- Summary of Minimum Area Results ---")
            print("Ratio | T_spec | Min Area | Achieved Delay | Status")
            print("------|----------|----------|----------------|---------------------")
            for ratio in tSpecRatios:
                data = resultsMinArea.get(ratio, {})
                areaStr = f"{data.get('minArea'):.4f}" if data.get('minArea') is not None else "N/A"
                delayStr = f"{data.get('finalDelay'):.6f}" if data.get('finalDelay') is not None else "N/A"
                statusStr = str(data.get('status', 'Not Run'))
                print(f"{ratio:<5.2f} | {data.get('tSpec', 0.0):<8.6f} | {areaStr:<8} | {delayStr:<14} | {statusStr}")
        else:
            print(f"\nOptimization for T_wall finished with status {statusTwall}, but results are invalid.")
            if tWall is not None: print(f" Achieved Delay (possibly inaccurate): {tWall}")
            if sizesTwall:
                print(" Partial Gate Sizes (Results Invalid):")
                printGateSizes(sizesTwall, title="Partial Gate Sizes (Invalid Results)")

        print("\n finished.")

        def calculateSlacks(dag, arrivalTimes, tSpec):
            """Calculate slack for each gate's output node"""
            slacks = {}
            for gate in dag.gates:
                outputWire = dag.gates[gate]['output']
                slacks[gate] = tSpec - arrivalTimes.get(outputWire, 0)
            return slacks

        def discreteGateSizing(dag, initialSizes, pParams, gParams, cLoadFixed, tSpec):
            # Initialize discrete sizes with rounded continuous solution
            discreteSizes = {g: max(MIN_GATE_SIZE, min(MAX_GATE_SIZE, round(s)))
                              for g, s in initialSizes.items()}

            # Perform initial STA
            arrivalTimes, currentDelay = performSta(dag, discreteSizes,
                                                        pParams, gParams, cLoadFixed)

            # Track changes and area
            changed = True
            totalArea = sum(discreteSizes.values())

            while changed:
                changed = False
                slacks = calculateSlacks(dag, arrivalTimes, tSpec)

                # Sort gates by slack (most negative first, then most positive)
                sortedGates = sorted(slacks.keys(),
                                      key=lambda x: (slacks[x], -discreteSizes[x]),
                                      reverse=False)

                for gate in sortedGates:
                    currentSize = discreteSizes[gate]
                    slack = slacks[gate]

                    if slack < -1e-6:  # Negative slack
                        newSize = min(currentSize + 1, MAX_GATE_SIZE)
                        if newSize == currentSize:
                            continue

                        # Tentative size increase
                        discreteSizes[gate] = newSize
                        newArrival, newDelay = performSta(dag, discreteSizes,
                                                              pParams, gParams,
                                                              cLoadFixed)
                        if newDelay <= tSpec:
                            arrivalTimes = newArrival
                            currentDelay = newDelay
                            totalArea += (newSize - currentSize)
                            changed = True
                        else:
                            discreteSizes[gate] = currentSize  # Revert

                    elif slack > 1e-6:  # Positive slack
                        newSize = max(currentSize - 1, MIN_GATE_SIZE)
                        if newSize == currentSize:
                            continue

                        # Tentative size decrease
                        discreteSizes[gate] = newSize
                        newArrival, newDelay = performSta(dag, discreteSizes,
                                                              pParams, gParams,
                                                              cLoadFixed)
                        if newDelay <= tSpec:
                            arrivalTimes = newArrival
                            currentDelay = newDelay
                            totalArea -= (currentSize - newSize)
                            changed = True
                        else:
                            discreteSizes[gate] = currentSize  # Revert

            return discreteSizes, totalArea, currentDelay

        def performSta(dag, gateSizes, pParams, gParams, cLoadFixed):
            """Static Timing Analysis with current gate sizes"""
            arrivalTimes = {}

            # Initialize primary inputs
            for pi in dag.primaryInputs:
                arrivalTimes[pi] = 0.0

            # Process gates in topological order
            for gate in getTopologicalOrder(dag):
                info = dag.gates[gate]
                maxInputArrival = 0.0

                # Find maximum input arrival time
                for inp in info['inputs']:
                    maxInputArrival = max(maxInputArrival, arrivalTimes.get(inp, 0.0))

                # Calculate gate delay
                delay = calculateGateDelay(gate, gateSizes, dag, pParams, gParams, cLoadFixed)
                arrivalTimes[info['output']] = maxInputArrival + delay

            # Find maximum output delay
            maxDelay = max(arrivalTimes[po] for po in dag.primaryOutputs)

            return arrivalTimes, maxDelay

        from collections import deque

        def getTopologicalOrder(dag):
            """
            Returns gates in topological order using Kahn's algorithm.
            Assumes dag has:
            - dag.gates: Dictionary of gates, each with 'inputs' and 'output' fields
            - dag.primary_inputs: List of primary input wires
            """
            # Map output wires to their producing gates
            wireToGate = {dag.gates[g]['output']: g for g in dag.gates}

            # Build successor list and in-degree count
            successors = {g: [] for g in dag.gates}
            inDegree = {g: 0 for g in dag.gates}
            for gate in dag.gates:
                for inpWire in dag.gates[gate]['inputs']:
                    if inpWire in wireToGate:  # Ignore primary inputs
                        predecessor = wireToGate[inpWire]
                        successors[predecessor].append(gate)
                        inDegree[gate] += 1

            # Initialize queue with gates having no predecessor dependencies
            queue = deque([g for g in dag.gates if inDegree[g] == 0])

            topoOrder = []
            while queue:
                currentGate = queue.popleft()
                topoOrder.append(currentGate)
                for successor in successors[currentGate]:
                    inDegree[successor] -= 1
                    if inDegree[successor] == 0:
                        queue.append(successor)

            if len(topoOrder) != len(dag.gates):
                raise ValueError("Cycle detected in circuit DAG")

            return topoOrder

        def performSta(dag, gateSizes, pParams, gParams, cLoadFixed):
            """Static Timing Analysis with current gate sizes"""
            arrivalTimes = {}

            # Initialize primary inputs
            for pi in dag.primaryInputs:
                arrivalTimes[pi] = 0.0

            # Process gates in topological order
            for gate in getTopologicalOrder(dag): # Now using the implemented function
                info = dag.gates[gate]
                maxInputArrival = 0.0

                # Find maximum input arrival time
                for inp in info['inputs']:
                    maxInputArrival = max(maxInputArrival, arrivalTimes.get(inp, 0.0))

                # Calculate gate delay
                delay = calculateGateDelay(gate, gateSizes, dag, pParams, gParams, cLoadFixed)
                arrivalTimes[info['output']] = maxInputArrival + delay

            # Find maximum output delay
            maxDelay = max(arrivalTimes[po] for po in dag.primaryOutputs)

            return arrivalTimes, maxDelay

        # Run the discrete gate sizing optimization
        discreteSizes, totalArea, finalDelay = discreteGateSizing(
            circuitDag,
            continuousSizes,
            pParams,
            gParams,
            fixedOutputLoad,
            tSpec
        )

        # Print each gate's size
        print("Gate Sizes after Discrete Sizing:")
        for gate, size in discreteSizes.items():
            print(f"Gate {gate}: Size {size}")

        # Print the total area
        print(f"\nTotal Area: {totalArea}")

        # Optionally, print the final achieved delay
        print(f"Final Achieved Delay: {finalDelay:.2f} (Spec: {tSpec:.2f})")

        def verifyDiscreteSizesTiming(dag, discreteSizes, tSpec, cLoadFixed):
            """
            Verify if discrete gate sizes meet timing constraints.

            Args:
                dag (Dag): Circuit DAG structure.
                discreteSizes (dict): Dictionary of gate sizes (e.g., {'G1': 2.0, '
            Returns:
                tuple: (is_valid, max_delay)
            """
            # Recompute pParams and gParams for verification
            pParams = {}
            gParams = {}
            for gateName, gateInfo in dag.gates.items():
                pParams[gateName] = getGateParasiticDelay(gateInfo['type'], gateInfo['numInputs'])
                gParams[gateName] = getGateLogicalEffort(gateInfo['type'], gateInfo['numInputs'])

            # Initialize arrival times (PIs = 0)
            arrivalTimes = {wire: 0.0 for wire in dag.primaryInputs}

            # Process gates in topological order
            for gate in getTopologicalOrder(dag):
                gateInfo = dag.gates[gate]
                inputWires = gateInfo['inputs']

                # Get max input arrival time
                inputArrivals = [arrivalTimes.get(inpWire, 0.0) for inpWire in inputWires]
                maxInputArrival = max(inputArrivals) if inputArrivals else 0.0

                # Calculate gate delay with discrete size
                if gate not in discreteSizes:
                    raise ValueError(f"Discrete size not provided for gate {gate}")

                # Calculate load capacitance from fanout gates
                outputWire = gateInfo['output']
                cLoad = 0.0
                for fanoutGate in dag.wireFanoutGates.get(outputWire, []):
                    if fanoutGate in discreteSizes:
                        cLoad += gParams[fanoutGate] * discreteSizes[fanoutGate]

                if outputWire in dag.primaryOutputs:
                    cLoad += cLoadFixed

                # Calculate delay for this gate
                gateDelay = pParams[gate] + cLoad / discreteSizes[gate]

                # Update output wire arrival time
                arrivalTimes[outputWire] = maxInputArrival + gateDelay

            # Check primary outputs
            poArrivals = [arrivalTimes.get(po, 0.0) for po in dag.primaryOutputs]
            maxDelay = max(poArrivals) if poArrivals else 0.0

            isValid = maxDelay <= tSpec

            return isValid, maxDelay

        # After obtaining T_spec (e.g., 1.3 * T_wall)
        isValid, achievedDelay = verifyDiscreteSizesTiming(
            circuitDag,
            discreteSizes,
            tSpec,
            fixedOutputLoad
        )

        if isValid:
            print("Valid gate sizes meet timing constraints")
        else:
            print(f"Invalid gate sizes: Achieved delay {achievedDelay:.2f} > T_spec {tSpec:.2f}")

        # Saving the gate sizes to a txt file
        with open("gate_sizes.txt", "w") as f:
            totalArea = 0
            f.write("Gate Sizes:\n")
            for gate, size in discreteSizes.items():
                f.write(f"Gate: {gate}, Size: {size}\n")
                totalArea += size
            f.write(f"\nTotal Area: {totalArea}\n")
        print("Gate sizes saved to gate_sizes.txt")
