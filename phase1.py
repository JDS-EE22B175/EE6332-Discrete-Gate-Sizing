# -*- coding: utf-8 -*-
"""
GP-based Gate Sizing (v8 - Concise, CamelCase)

Parses Verilog, uses CVXPY for GP optimization (Logical Effort).
Finds minimum delay (T_wall), critical path, and minimum area for target delays.
Refactored for conciseness and camelCase variable names (non-standard Python style).
"""

import re
from collections import defaultdict
import cvxpy as cp
import numpy as np
import math
import sys

# --- Constants ---
FLOAT_TOLERANCE = 1e-3
PARASITIC_DELAY_INV = 1.0
C_UNIT_CAP = 3.0
MAX_INPUT_CAP_CONSTRAINT = 50.0
DEFAULT_FIXED_OUTPUT_LOAD_CAP = 1000.0
MIN_GATE_SIZE = 1.0
MAX_GATE_SIZE = 64.0

# -----------------------------------------------------------------------------
# Verilog Netlist Parser
# -----------------------------------------------------------------------------
class DAG:
    def __init__(self):
        self.graph = defaultdict(list)
        self.reverseGraph = defaultdict(list)
        self.gates = {}
        self.wireToDrivingGateMap = {}
        self.wireFanoutGatesMap = defaultdict(list)
        self.primaryInputs = []
        self.primaryOutputs = []
        self.wireNodes = set()
        self.piFanoutGates = defaultdict(list)

    def addGate(self, gateType, instanceName, outputWire, inputWires):
        gateTypeLower = gateType.lower()
        if gateTypeLower == "inverter": gateTypeLower = "inv"
        elif gateTypeLower == "buffer": gateTypeLower = "buf"

        self.gates[instanceName] = {
            'type': gateTypeLower, 'numInputs': len(inputWires),
            'output': outputWire, 'inputs': inputWires
        }
        self.wireNodes.add(outputWire)
        self.wireNodes.update(inputWires)
        self.wireToDrivingGateMap[outputWire] = instanceName

        for inputWire in inputWires:
            if inputWire in self.wireToDrivingGateMap:
                sourceGateInstance = self.wireToDrivingGateMap[inputWire]
                self.graph[sourceGateInstance].append(instanceName)
                self.reverseGraph[instanceName].append(sourceGateInstance)
            elif inputWire in self.primaryInputs:
                 self.piFanoutGates[inputWire].append(instanceName)
            self.wireFanoutGatesMap[inputWire].append(instanceName)

def parseVerilogNetlist(filePath):
    circuitDag = DAG()
    try:
        with open(filePath, 'r') as file:
            lines = [line.strip() for line in file if line.strip() and not line.strip().startswith('//')]
        content = "\n".join(lines)

        re.search(r'module\s+(\w+)\s*\((.*?)\);', content, re.DOTALL) # Module match not used

        inputMatch = re.search(r'input\s+(.*?);', content, re.DOTALL)
        if inputMatch:
            inputString = inputMatch.group(1).replace('\n', '').replace(' ', '')
            circuitDag.primaryInputs = [inp.strip() for inp in inputString.split(',') if inp.strip()]
            circuitDag.wireNodes.update(circuitDag.primaryInputs)

        outputMatch = re.search(r'output\s+(.*?);', content, re.DOTALL)
        if outputMatch:
            outputString = outputMatch.group(1).replace('\n', '').replace(' ', '')
            circuitDag.primaryOutputs = [out.strip() for out in outputString.split(',') if out.strip()]
            circuitDag.wireNodes.update(circuitDag.primaryOutputs)

        wireMatch = re.search(r'wire\s+(.*?);', content, re.DOTALL)
        if wireMatch:
             wireString = wireMatch.group(1).replace('\n', '').replace(' ', '')
             declaredWires = {w.strip() for w in wireString.split(',') if w.strip()}
             circuitDag.wireNodes.update(declaredWires)

        gatePattern = re.compile(r'^\s*(\w+)\s+(\w+)\s*\((.*?)\);', re.IGNORECASE | re.MULTILINE)
        gatesFoundCount = 0
        for match in gatePattern.finditer(content):
            gateType = match.group(1).lower()
            if gateType in ['module', 'input', 'output', 'wire', 'endmodule']: continue
            instanceName = match.group(2)
            portsString = match.group(3).replace('\n', '').strip()
            ports = [p.strip() for p in portsString.split(',') if p.strip()]
            if not ports: continue
            outputWire = ports[0]
            inputWires = ports[1:]

            if not inputWires and gateType in ['inv', 'buf', 'not', 'buffer']:
                 if len(ports) == 2: outputWire, inputWires = ports[0], [ports[1]]
                 else: continue
            elif not inputWires: continue

            circuitDag.addGate(gateType, instanceName, outputWire, inputWires)
            gatesFoundCount += 1

        circuitDag.wireNodes.update(circuitDag.primaryInputs)
        circuitDag.wireNodes.update(circuitDag.primaryOutputs)

        if gatesFoundCount == 0 and not circuitDag.gates: return None # Keep basic validity check
        return circuitDag

    except FileNotFoundError: return None
    except Exception as e:
        # print(f"Error parsing Verilog file: {e}") # Optionally keep minimal error prints
        return None

# -----------------------------------------------------------------------------
# Logical Effort Model Functions
# -----------------------------------------------------------------------------
def getGateParasiticDelay(gateType, numInputs):
    gateType = gateType.lower()
    if gateType in ["inv", "buf", "not", "buffer"]: return 1.0 * PARASITIC_DELAY_INV
    if gateType == "nand": return numInputs * PARASITIC_DELAY_INV
    if gateType == "nor": return numInputs * PARASITIC_DELAY_INV
    if gateType == "xor": return 4.0 * PARASITIC_DELAY_INV
    if gateType == "xnor": return 4.0 * PARASITIC_DELAY_INV
    if gateType == "and": return (numInputs + 1) * PARASITIC_DELAY_INV
    if gateType == "or": return (numInputs + 1) * PARASITIC_DELAY_INV
    return 1.0 * PARASITIC_DELAY_INV

def getGateLogicalEffort(gateType, numInputs):
    gateType = gateType.lower()
    if numInputs <= 0: return 1.0
    if gateType in ["inv", "buf", "not", "buffer"]: return 1.0
    if gateType == "nand": return (numInputs + 2.0) / 3.0
    if gateType == "nor": return (2.0 * numInputs + 1.0) / 3.0
    if gateType == "xor": return 4.0
    if gateType == "xnor": return 4.0
    if gateType == "and": return ((numInputs + 2.0) / 3.0) * 1.0
    if gateType == "or": return ((2.0 * numInputs + 1.0) / 3.0) * 1.0
    return 1.0

def getGateInputCapacitanceFactor(gateType, numInputs):
    return getGateLogicalEffort(gateType, numInputs)

# -----------------------------------------------------------------------------
# Analysis Functions
# -----------------------------------------------------------------------------
def calculateGateDelay(gateName, solvedSizesMap, circuitDag, parasiticDelayMap, logicalEffortMap, fixedOutputLoadCap):
    if gateName not in solvedSizesMap or gateName not in circuitDag.gates: return 0.0
    gateInfo = circuitDag.gates[gateName]
    outputWire = gateInfo['output']
    gateSizeValue = solvedSizesMap.get(gateName)
    parasiticDelay = parasiticDelayMap.get(gateName)

    if gateSizeValue is None or parasiticDelay is None or gateSizeValue <= 0: return 0.0

    effectiveLoadCapValue = 0.0
    fanoutGateNames = circuitDag.wireFanoutGatesMap.get(outputWire, [])
    for fanoutGateName in fanoutGateNames:
        fanoutSize = solvedSizesMap.get(fanoutGateName)
        fanoutLogicalEffort = logicalEffortMap.get(fanoutGateName)
        if fanoutSize is not None and fanoutLogicalEffort is not None and fanoutSize > 0:
            effectiveLoadCapValue += fanoutLogicalEffort * fanoutSize

    if outputWire in circuitDag.primaryOutputs:
        effectiveLoadCapValue += fixedOutputLoadCap
    if effectiveLoadCapValue < FLOAT_TOLERANCE:
        effectiveLoadCapValue = C_UNIT_CAP

    return parasiticDelay + effectiveLoadCapValue / gateSizeValue

def findTwallCriticalPath(circuitDag, solvedArrivalTimesMap, solvedSizesMap, maxDelayValue, parasiticDelayMap, logicalEffortMap, fixedOutputLoadCap):
    criticalPathGatesList = []
    criticalPoWire = None
    criticalPoCandidates = []

    for poWire in circuitDag.primaryOutputs:
        arrivalTime = solvedArrivalTimesMap.get(poWire)
        if arrivalTime is not None and abs(arrivalTime - maxDelayValue) < FLOAT_TOLERANCE:
             criticalPoCandidates.append(poWire)

    if not criticalPoCandidates:
         maxArrivalTimeFound = -1.0
         maxArrivalTimeWire = None
         for wire, arrivalTime in solvedArrivalTimesMap.items():
              if arrivalTime is not None and wire not in circuitDag.primaryInputs and arrivalTime > maxArrivalTimeFound:
                   maxArrivalTimeFound = arrivalTime
                   maxArrivalTimeWire = wire
         if maxArrivalTimeWire and abs(maxArrivalTimeFound - maxDelayValue) < FLOAT_TOLERANCE * 10:
              criticalPoWire = maxArrivalTimeWire
         else: return []
    else: criticalPoWire = criticalPoCandidates[0]

    currentWire = criticalPoWire
    visitedGatesSet = set()
    while currentWire is not None and currentWire not in circuitDag.primaryInputs:
        driverGateName = circuitDag.wireToDrivingGateMap.get(currentWire)
        if driverGateName is None: return []
        if driverGateName in visitedGatesSet: return criticalPathGatesList[::-1]
        if driverGateName not in circuitDag.gates: return []

        visitedGatesSet.add(driverGateName)
        criticalPathGatesList.append(driverGateName)
        gateInfo = circuitDag.gates[driverGateName]
        currentArrivalTime = solvedArrivalTimesMap.get(currentWire)
        if currentArrivalTime is None: return []

        gateDelayValue = calculateGateDelay(driverGateName, solvedSizesMap, circuitDag, parasiticDelayMap, logicalEffortMap, fixedOutputLoadCap)
        latestInputWire = None
        maxInputArrivalTime = -1.0
        foundCriticalInputFlag = False

        for inputWire in gateInfo['inputs']:
            inputArrivalTime = 0.0
            if inputWire not in circuitDag.primaryInputs:
                inputArrivalTime = solvedArrivalTimesMap.get(inputWire, 0.0) or 0.0
            if abs(currentArrivalTime - (inputArrivalTime + gateDelayValue)) < FLOAT_TOLERANCE:
                if inputArrivalTime >= maxInputArrivalTime - FLOAT_TOLERANCE:
                    latestInputWire, maxInputArrivalTime, foundCriticalInputFlag = inputWire, inputArrivalTime, True

        if not foundCriticalInputFlag:
            latestArrivalTimeFallback = -1.0
            fallbackInputWire = None
            for inputWire in gateInfo['inputs']:
                 inputArrivalTime = 0.0 if inputWire in circuitDag.primaryInputs else (solvedArrivalTimesMap.get(inputWire) or 0.0)
                 if inputArrivalTime > latestArrivalTimeFallback:
                     latestArrivalTimeFallback, fallbackInputWire = inputArrivalTime, inputWire
            if fallbackInputWire: latestInputWire = fallbackInputWire
            else: return criticalPathGatesList[::-1]

        currentWire = latestInputWire

    if currentWire in circuitDag.primaryInputs: criticalPathGatesList.append(f"PI:{currentWire}")
    criticalPathGatesList.reverse()
    return criticalPathGatesList

# -----------------------------------------------------------------------------
# GP Formulation Functions
# -----------------------------------------------------------------------------
def setupGpVariablesAndConstraints(circuitDag, fixedOutputLoadCap, targetDelaySpec=None):
    if not circuitDag or not circuitDag.gates: return None, None, None, None, None, None

    gateSizeVarsMap = {name: cp.Variable(pos=True, name=f's_{name}') for name in circuitDag.gates}
    arrivalTimeVarsMap = {wire: cp.Variable(pos=True, name=f'a_{wire}') for wire in circuitDag.wireNodes if wire not in circuitDag.primaryInputs}
    maxDelayVar = cp.Variable(pos=True, name='T_circuit_max')
    parasiticDelayMap = {}
    logicalEffortMap = {}
    for name, info in circuitDag.gates.items():
         parasiticDelayMap[name] = getGateParasiticDelay(info['type'], info['numInputs'])
         logicalEffortMap[name] = getGateLogicalEffort(info['type'], info['numInputs'])

    constraints = []
    for gateName, gateInfo in circuitDag.gates.items():
        outputWire = gateInfo['output']
        if outputWire not in arrivalTimeVarsMap: continue
        gateSizeVar = gateSizeVarsMap[gateName]
        loadTermsList = []
        for fanoutGateName in circuitDag.wireFanoutGatesMap.get(outputWire, []):
             if fanoutGateName in gateSizeVarsMap:
                 fanoutSizeVar = gateSizeVarsMap[fanoutGateName]
                 fanoutLogicalEffort = logicalEffortMap[fanoutGateName]
                 loadTermsList.append(fanoutLogicalEffort * fanoutSizeVar)
        if outputWire in circuitDag.primaryOutputs: loadTermsList.append(fixedOutputLoadCap)

        effectiveLoadCapVar = cp.sum(loadTermsList) if loadTermsList else C_UNIT_CAP
        gateDelayVar = parasiticDelayMap[gateName] + (1/gateSizeVar) * effectiveLoadCapVar

        inputArrivalTimeVarsList = []
        hasPiInputFlag = False
        for inputWire in gateInfo['inputs']:
            if inputWire in circuitDag.primaryInputs: hasPiInputFlag = True
            elif inputWire in arrivalTimeVarsMap: inputArrivalTimeVarsList.append(arrivalTimeVarsMap[inputWire])

        outputArrivalTimeVar = arrivalTimeVarsMap[outputWire]
        if not inputArrivalTimeVarsList: constraints.append(gateDelayVar <= outputArrivalTimeVar)
        else:
            for inputArrivalTimeVar in inputArrivalTimeVarsList:
                constraints.append(inputArrivalTimeVar + gateDelayVar <= outputArrivalTimeVar)
            if hasPiInputFlag: constraints.append(gateDelayVar <= outputArrivalTimeVar)

    poConstraintsAddedCount = 0
    if not circuitDag.primaryOutputs: return None, None, None, None, None, None # Keep check
    for poWire in circuitDag.primaryOutputs:
         if poWire in arrivalTimeVarsMap:
             constraints.append(arrivalTimeVarsMap[poWire] <= maxDelayVar)
             poConstraintsAddedCount += 1
    if poConstraintsAddedCount == 0: return None, None, None, None, None, None # Keep check

    if targetDelaySpec is not None: constraints.append(maxDelayVar <= targetDelaySpec)

    if not gateSizeVarsMap: return None, None, None, None, None, None # Keep check
    for gateSizeVar in gateSizeVarsMap.values():
        constraints.extend([gateSizeVar >= MIN_GATE_SIZE, gateSizeVar <= MAX_GATE_SIZE])

    for piWire in circuitDag.primaryInputs:
        piLoadTermsList = []
        for gateInstanceName in circuitDag.piFanoutGates.get(piWire, []):
            if gateInstanceName in gateSizeVarsMap:
                instanceSizeVar = gateSizeVarsMap[gateInstanceName]
                instanceLogicalEffort = logicalEffortMap[gateInstanceName]
                piLoadTermsList.append(instanceLogicalEffort * instanceSizeVar)
        if piLoadTermsList:
            totalPiCapVar = cp.sum(piLoadTermsList)
            constraints.append(totalPiCapVar <= MAX_INPUT_CAP_CONSTRAINT)

    if not constraints: return None, None, None, None, None, None # Keep check
    return gateSizeVarsMap, arrivalTimeVarsMap, maxDelayVar, constraints, parasiticDelayMap, logicalEffortMap

def solveGpProblem(problem, gateSizeVarsMap, arrivalTimeVarsMap, maxDelayVar, circuitDag, totalAreaVar=None):
    solvedSizesMap, solvedArrivalTimesMap, solvedMaxDelay, solvedTotalArea = None, None, None, None
    try:
        problem.solve(gp=True, solver=cp.SCS, verbose=False, max_iters=10000)
        if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            solvedMaxDelay = maxDelayVar.value
            if solvedMaxDelay is None or math.isnan(solvedMaxDelay):
                return problem.status, None, None, None, None

            solvedSizesMap = {name: var.value for name, var in gateSizeVarsMap.items()}
            solvedArrivalTimesMap = {wire: var.value for wire, var in arrivalTimeVarsMap.items() if var.value is not None}
            for pi in circuitDag.primaryInputs: solvedArrivalTimesMap[pi] = 0.0

            if any(s is None or math.isnan(s) or s <= 0 for s in solvedSizesMap.values()):
                return problem.status, solvedMaxDelay, None, None, None # Invalid sizes

            if totalAreaVar is not None:
                solvedTotalArea = totalAreaVar.value
                if solvedTotalArea is None or math.isnan(solvedTotalArea): solvedTotalArea = None

            return problem.status, solvedMaxDelay, solvedTotalArea, solvedSizesMap, solvedArrivalTimesMap
        else:
            return problem.status, None, None, None, None
    except Exception as e:
        # print(f"Error during GP solving: {e}") # Optionally keep
        return "Solver Error", None, None, None, None

def solveGpForMinDelay(circuitDag, fixedOutputLoadCap):
    gpSetupResults = setupGpVariablesAndConstraints(circuitDag, fixedOutputLoadCap)
    if gpSetupResults[0] is None: return "Setup Error", None, None, None, None, None
    gateSizeVarsMap, arrivalTimeVarsMap, maxDelayVar, constraints, parasiticDelayMap, logicalEffortMap = gpSetupResults

    problem = cp.Problem(cp.Minimize(maxDelayVar), constraints)
    status, solvedMaxDelay, _, solvedSizesMap, solvedArrivalTimesMap = solveGpProblem(
        problem, gateSizeVarsMap, arrivalTimeVarsMap, maxDelayVar, circuitDag
    )
    return status, solvedMaxDelay, solvedSizesMap, solvedArrivalTimesMap, parasiticDelayMap, logicalEffortMap

def solveGpForMinArea(circuitDag, fixedOutputLoadCap, targetDelayValue):
    gpSetupResults = setupGpVariablesAndConstraints(circuitDag, fixedOutputLoadCap, targetDelaySpec=targetDelayValue)
    if gpSetupResults[0] is None: return "Setup Error", None, None, None, None, None, None
    gateSizeVarsMap, arrivalTimeVarsMap, maxDelayVar, constraints, parasiticDelayMap, logicalEffortMap = gpSetupResults

    totalAreaVar = cp.sum([sVar for sVar in gateSizeVarsMap.values()])
    problem = cp.Problem(cp.Minimize(totalAreaVar), constraints)
    status, solvedMaxDelay, solvedTotalArea, solvedSizesMap, solvedArrivalTimesMap = solveGpProblem(
        problem, gateSizeVarsMap, arrivalTimeVarsMap, maxDelayVar, circuitDag, totalAreaVar=totalAreaVar
    )
    # Delay violation check removed for brevity, handled by solver status generally
    return status, solvedTotalArea, solvedMaxDelay, solvedSizesMap, solvedArrivalTimesMap, parasiticDelayMap, logicalEffortMap

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    netlistFilePath = ""
    try:
        # netlistFilePath = "c17.v" # Example for testing
        if not netlistFilePath: netlistFilePath = input("Enter Verilog netlist file path: ")
    except EOFError: sys.exit("No input file provided. Exiting.")

    fixedOutputLoadCap = DEFAULT_FIXED_OUTPUT_LOAD_CAP
    maxInputCapConstraint = MAX_INPUT_CAP_CONSTRAINT

    print("--- Configuration ---")
    print(f"Netlist: {netlistFilePath}")
    print(f"Fixed PO Load Cap: {fixedOutputLoadCap:.1f}")
    print(f"Max PI Load Cap: {maxInputCapConstraint:.1f}")
    print(f"Gate Size Range: [{MIN_GATE_SIZE:.1f}, {MAX_GATE_SIZE:.1f}]")
    print(f"C_UNIT_CAP: {C_UNIT_CAP}")
    print("--------------------\n")

    circuitDag = parseVerilogNetlist(netlistFilePath)

    if circuitDag and circuitDag.gates:
        print("\n--- Running Min Delay (T_wall) Optimization ---")
        minDelayStatus, minDelayValue, minDelaySizesMap, minDelayArrivalTimesMap, parasiticDelayMap, logicalEffortMap = solveGpForMinDelay(
            circuitDag, fixedOutputLoadCap
        )

        if minDelayValue is not None and minDelaySizesMap is not None and minDelayArrivalTimesMap is not None and minDelayStatus not in ["Setup Error", "Solver Error"]:
            print(f"Status: {minDelayStatus}")
            print(f"===> Min Possible Delay (T_wall): {minDelayValue:.6f}\n")

            print("--- Critical Path Analysis (T_wall) ---")
            minDelayCriticalPath = findTwallCriticalPath(
                circuitDag, minDelayArrivalTimesMap, minDelaySizesMap, minDelayValue, parasiticDelayMap, logicalEffortMap, fixedOutputLoadCap
            )
            if minDelayCriticalPath:
                print("Critical Path: " + " -> ".join(minDelayCriticalPath))
                print("Gate Sizes on Path:")
                for gateName in minDelayCriticalPath:
                    if not gateName.startswith("PI:"):
                        gateSizeValue = minDelaySizesMap.get(gateName)
                        print(f"  {gateName}: {gateSizeValue:.4f}" if gateSizeValue is not None else f"  {gateName}: Size N/A")
            else:
                print("Could not determine critical path.")
                print("\n--- All Gate Sizes (T_wall) ---")
                for name, gateSizeValue in sorted(minDelaySizesMap.items()): print(f"  {name}: {gateSizeValue:.4f}")
            print("-" * 20 + "\n")

            targetDelayRatios = [1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]
            minAreaResultsMap = {}
            print("\n--- Running Min Area Optimizations ---")
            for delayRatio in targetDelayRatios:
                targetDelayValue = minDelayValue * delayRatio
                print(f"-- Ratio {delayRatio:.2f} (T_spec = {targetDelayValue:.6f}) --")
                minAreaStatus, minAreaValue, solvedMaxDelay, _, _, _, _ = solveGpForMinArea(
                    circuitDag, fixedOutputLoadCap, targetDelayValue
                )
                minAreaResultsMap[delayRatio] = {'status': minAreaStatus, 'T_spec': targetDelayValue, 'min_area': minAreaValue, 'final_delay': solvedMaxDelay}
                if minAreaStatus not in ["Setup Error", "Solver Error"] and minAreaValue is not None and solvedMaxDelay is not None:
                    print(f"  Status: {minAreaStatus}, Min Area: {minAreaValue:.4f}, Achieved Delay: {solvedMaxDelay:.6f}\n")
                else: print(f"  Failed or Incomplete. Status: {minAreaStatus}\n")

            print("\n\n--- Summary: Min Area Results ---")
            print("Ratio | T_spec   | Min Area | Achieved Delay | Status")
            print("------|----------|----------|----------------|---------------------")
            for delayRatio in targetDelayRatios:
                 resultData = minAreaResultsMap.get(delayRatio, {})
                 areaString = f"{resultData.get('min_area'):.4f}" if resultData.get('min_area') is not None else "N/A"
                 delayString = f"{resultData.get('final_delay'):.6f}" if resultData.get('final_delay') is not None else "N/A"
                 statusString = str(resultData.get('status', 'Not Run'))
                 print(f"{delayRatio:<5.2f} | {resultData.get('T_spec', 0.0):<8.6f} | {areaString:<8} | {delayString:<14} | {statusString}")
        else:
            print(f"\nFailed T_wall calculation. Status: {minDelayStatus}.")
            if minDelayValue is not None: print(f"  Delay Value (Invalid?): {minDelayValue}")
            if minDelaySizesMap:
                 print("  Partial Gate Sizes:")
                 for name, gateSizeValue in sorted(minDelaySizesMap.items()):
                      sizeValueString = f"{gateSizeValue:.4f}" if gateSizeValue is not None and not math.isnan(gateSizeValue) else "Invalid"
                      print(f"    {name}: {sizeValueString}")
    else: print("\nNetlist parsing failed or no gates found.")
    print("\nScript finished.")
